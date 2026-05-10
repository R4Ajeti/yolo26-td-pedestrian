import time
from pathlib import Path

import cv2

from fps_statistic import FpsStatistic
from temporal_iou_validator import TemporalIouValidator
from temporal_similarity_filter import TemporalSimilarityFilter
from yolo26_inference_runner import Yolo26InferenceRunner


class ImprovedYolo26Runner:
    def __init__(
        self,
        modelPath,
        frameDir,
        outputDir,
        similarityMethod="ssim",
        similarityThreshold=0.95,
        pixelDifferenceThreshold=0.05,
        featureSimilarityThreshold=0.90,
        temporalIouThreshold=0.50,
        recoveredConfidence=0.50,
        confidenceThreshold=0.25,
        imageSizeInt=640,
    ):
        self.modelPath = Path(modelPath)
        self.frameDir = Path(frameDir)
        self.outputDir = Path(outputDir)
        self.labelDir = self.outputDir / "label"
        self.labelDir.mkdir(parents=True, exist_ok=True)

        self.similarityFilter = TemporalSimilarityFilter(
            similarityMethod=similarityMethod,
            similarityThreshold=similarityThreshold,
            pixelDifferenceThreshold=pixelDifferenceThreshold,
            featureSimilarityThreshold=featureSimilarityThreshold,
        )
        self.temporalValidator = TemporalIouValidator(
            temporalIouThreshold=temporalIouThreshold,
            recoveredConfidence=recoveredConfidence,
        )
        self.runner = Yolo26InferenceRunner(
            self.modelPath,
            confidenceThreshold=confidenceThreshold,
            imageSizeInt=imageSizeInt,
        )

    def runOnVideo(self, videoName):
        frameFolder = self.frameDir / videoName
        if not frameFolder.exists():
            raise FileNotFoundError(f"Frame folder not found: {frameFolder}")

        framePaths = self._collectFramePaths(frameFolder)
        if not framePaths:
            raise FileNotFoundError(f"No frames found in {frameFolder}")

        outputVideoLabelDir = self.labelDir / videoName
        outputVideoLabelDir.mkdir(parents=True, exist_ok=True)

        fpsStat = FpsStatistic()
        similarityRows = []
        framePredictions = {}
        frameTimingMap = {}
        processedFrameIds = []

        processedFrames = 0
        skippedFrames = 0
        lastProcessedPreds = []
        lastProcessedFrameId = None

        prevFrame = None

        for framePath in framePaths:
            frameId = framePath.stem
            startTotal = time.perf_counter()

            frame = cv2.imread(str(framePath))
            if frame is None:
                continue

            similarityScore = 0.0
            threshold = self.similarityFilter.getActiveThreshold()
            wasSkipped = False
            sourceFrameId = frameId

            if prevFrame is not None:
                similarityScore, threshold, shouldSkip = self.similarityFilter.compareFrames(
                    prevFrame, frame
                )
                if shouldSkip and lastProcessedFrameId is not None:
                    wasSkipped = True
                    skippedFrames += 1
                    sourceFrameId = lastProcessedFrameId

            if wasSkipped:
                predictions = self._clonePredictions(lastProcessedPreds)
                inferenceTimeMs = 0.0
            else:
                result = self.runner.runOnFrame(framePath)
                predictions = result["predictions"]
                inferenceTimeMs = result["timing"].inferenceTimeMs
                processedFrames += 1
                processedFrameIds.append(frameId)
                lastProcessedPreds = self._clonePredictions(predictions)
                lastProcessedFrameId = frameId

            endTotal = time.perf_counter()
            totalTimeMs = (endTotal - startTotal) * 1000.0

            fpsRow = fpsStat.addFrameTiming(
                videoName=videoName,
                frameId=frameId,
                inferenceTimeMs=inferenceTimeMs,
                totalTimeMs=totalTimeMs,
            )
            frameTimingMap[frameId] = fpsRow

            framePredictions[frameId] = predictions
            similarityRows.append(
                {
                    "video_name": videoName,
                    "frame_id": frameId,
                    "similarity_method": self.similarityFilter.similarityMethod,
                    "similarity_score": similarityScore,
                    "threshold": threshold,
                    "was_skipped": wasSkipped,
                    "source_frame_id": sourceFrameId,
                }
            )

            prevFrame = frame

        frameIds = [path.stem for path in framePaths]
        validation = self.temporalValidator.validateVideo(framePredictions, frameIds)
        validatedPredictions = validation["predictions"]
        temporalRows = validation["temporalRows"]

        for frameId, predictions in validatedPredictions.items():
            labelPath = outputVideoLabelDir / f"{frameId}.txt"
            self._writePredictionLabel(labelPath, predictions)

        summary = {
            "videoName": videoName,
            "totalFrames": len(frameIds),
            "processedFrames": processedFrames,
            "skippedFrames": skippedFrames,
            "removedUnstableCount": validation["removedUnstableCount"],
            "recoveredCount": validation["recoveredCount"],
        }

        return {
            "summary": summary,
            "similarityRows": similarityRows,
            "temporalRows": temporalRows,
            "fpsRows": fpsStat.getRows(),
            "frameTimingMap": frameTimingMap,
            "processedFrameIds": processedFrameIds,
        }

    def _collectFramePaths(self, frameFolder):
        frameFolder = Path(frameFolder)
        framePaths = list(frameFolder.glob("*.jpg"))
        framePaths += list(frameFolder.glob("*.png"))
        framePaths += list(frameFolder.glob("*.jpeg"))
        return sorted(framePaths, key=lambda path: path.name)

    def _writePredictionLabel(self, labelPath, predictions):
        with open(labelPath, "w", encoding="utf-8") as fileHandle:
            for pred in predictions:
                xCenter, yCenter, widthNorm, heightNorm = pred["bboxYolo"]
                confidence = pred.get("confidence", 0.0)
                classId = pred.get("classId", 0)
                recoveredInt = 1 if bool(pred.get("recovered", False)) else 0
                line = (
                    f"{classId} {xCenter:.6f} {yCenter:.6f} {widthNorm:.6f} "
                    f"{heightNorm:.6f} {confidence:.4f} {recoveredInt}"
                )
                fileHandle.write(line + "\n")

    def _clonePredictions(self, predictions):
        return [
            {
                "classId": pred.get("classId", 0),
                "bboxYolo": list(pred.get("bboxYolo", [])),
                "confidence": float(pred.get("confidence", 0.0)),
                "recovered": bool(pred.get("recovered", False)),
            }
            for pred in predictions
        ]
