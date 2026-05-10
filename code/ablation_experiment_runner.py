import csv
import json
import shutil
import time
from pathlib import Path

import cv2

from detection_evaluator import DetectionEvaluator
from fps_statistic import FpsStatistic
from temporal_iou_validator import TemporalIouValidator
from temporal_similarity_filter import TemporalSimilarityFilter
from prediction_visualizer import PredictionVisualizer
from yolo26_inference_runner import Yolo26InferenceRunner


class AblationExperimentRunner:
    def __init__(
        self,
        modelPath,
        frameDir,
        groundTruthLabelDir,
        baselineOutputDir,
        similarityOutputDir,
        iouOutputDir,
        confidenceThreshold=0.25,
        iouThreshold=0.50,
        imageSizeInt=640,
        similarityMethod="ssim",
        similarityThreshold=0.95,
        pixelDifferenceThreshold=0.05,
        featureSimilarityThreshold=0.90,
        temporalIouThreshold=0.30,
        adaptiveIouMinThreshold=0.12,
        localMotionEnabled=True,
        localMotionRadiusMultiplier=8.0,
        localMotionMinNeighbors=1,
        localMotionBlend=0.50,
        recoveredConfidence=0.50,
        recoveryConfidencePenalty=0.30,
        unstableRemovalConfidenceThreshold=0.20,
        enableTemporalRecovery=True,
        enableUnstableRemoval=True,
        contextWindowInt=1,
        maxVideosInt=5,
        visualizeBool=False,
        forceRerunBool=True,
    ):
        self.modelPath = Path(modelPath)
        self.frameDir = Path(frameDir)
        self.groundTruthLabelDir = Path(groundTruthLabelDir)
        self.baselineOutputDir = Path(baselineOutputDir)
        self.similarityOutputDir = Path(similarityOutputDir)
        self.iouOutputDir = Path(iouOutputDir)
        self.confidenceThreshold = float(confidenceThreshold)
        self.iouThreshold = float(iouThreshold)
        self.imageSizeInt = int(imageSizeInt)
        self.similarityMethod = str(similarityMethod)
        self.similarityThreshold = float(similarityThreshold)
        self.pixelDifferenceThreshold = float(pixelDifferenceThreshold)
        self.featureSimilarityThreshold = float(featureSimilarityThreshold)
        self.temporalIouThreshold = float(temporalIouThreshold)
        self.adaptiveIouMinThreshold = float(adaptiveIouMinThreshold)
        self.localMotionEnabled = bool(localMotionEnabled)
        self.localMotionRadiusMultiplier = float(localMotionRadiusMultiplier)
        self.localMotionMinNeighbors = max(1, int(localMotionMinNeighbors))
        self.localMotionBlend = min(1.0, max(0.0, float(localMotionBlend)))
        self.recoveredConfidence = float(recoveredConfidence)
        self.recoveryConfidencePenalty = float(recoveryConfidencePenalty)
        self.unstableRemovalConfidenceThreshold = float(unstableRemovalConfidenceThreshold)
        self.enableTemporalRecovery = bool(enableTemporalRecovery)
        self.enableUnstableRemoval = bool(enableUnstableRemoval)
        self.contextWindowInt = max(1, int(contextWindowInt))
        self.maxVideosInt = int(maxVideosInt) if maxVideosInt is not None else None
        self.visualizeBool = bool(visualizeBool)
        self.forceRerunBool = bool(forceRerunBool)
        self.selectedVideoNamesList = []

    def validateInputs(self):
        if not self.modelPath.exists():
            raise FileNotFoundError(f"Model not found: {self.modelPath}")
        if not self.frameDir.exists():
            raise FileNotFoundError(f"Frame directory not found: {self.frameDir}")
        if not self.groundTruthLabelDir.exists():
            raise FileNotFoundError(
                f"Ground-truth label directory not found: {self.groundTruthLabelDir}"
            )

    def selectVideos(self):
        videoNamesList = sorted(path.name for path in self.frameDir.iterdir() if path.is_dir())
        if not videoNamesList:
            raise FileNotFoundError(f"No video folders found in {self.frameDir}")

        if self.maxVideosInt is not None and self.maxVideosInt > 0:
            videoNamesList = videoNamesList[: self.maxVideosInt]

        self.selectedVideoNamesList = videoNamesList
        return list(self.selectedVideoNamesList)

    def resetOutputFolders(self, comparisonOutputDir=None):
        outputDirsList = [
            self.baselineOutputDir,
            self.similarityOutputDir,
            self.iouOutputDir,
        ]
        if comparisonOutputDir is not None:
            outputDirsList.append(Path(comparisonOutputDir))

        if self.forceRerunBool:
            for outputDir in outputDirsList:
                if outputDir.exists():
                    shutil.rmtree(outputDir)

        for outputDir in outputDirsList:
            self._createStandardFolders(outputDir)

    def runBaselineExperiment(self):
        self._ensureVideosSelected()
        print("[OK] Running baseline YOLO26n ablation experiment")
        return self._runInferenceExperiment(
            experimentName="baseline",
            outputDir=self.baselineOutputDir,
            useSimilarityBool=False,
        )

    def runSimilarityExperiment(self):
        self._ensureVideosSelected()
        print("[OK] Running YOLO26n + frame similarity filtering only")
        return self._runInferenceExperiment(
            experimentName="similarity",
            outputDir=self.similarityOutputDir,
            useSimilarityBool=True,
        )

    def runTemporalIouExperiment(self):
        self._ensureVideosSelected()
        print("[OK] Running YOLO26n + Temporal IoU validation only")

        baselineLabelDir = self.baselineOutputDir / "label"
        if not baselineLabelDir.exists():
            raise FileNotFoundError(
                "Baseline labels are required before Temporal IoU validation. "
                f"Missing: {baselineLabelDir}"
            )

        self._createStandardFolders(self.iouOutputDir)
        labelDir = self.iouOutputDir / "label"
        resultDir = self.iouOutputDir / "result"
        metadataDir = self.iouOutputDir / "metadata"

        validator = TemporalIouValidator(
            temporalIouThreshold=self.temporalIouThreshold,
            recoveredConfidence=self.recoveredConfidence,
            recoveryConfidencePenalty=self.recoveryConfidencePenalty,
            unstableRemovalConfidenceThreshold=self.unstableRemovalConfidenceThreshold,
            enableTemporalRecovery=self.enableTemporalRecovery,
            enableUnstableRemoval=self.enableUnstableRemoval,
            contextWindowInt=self.contextWindowInt,
            adaptiveIouMinThreshold=self.adaptiveIouMinThreshold,
            localMotionEnabled=self.localMotionEnabled,
            localMotionRadiusMultiplier=self.localMotionRadiusMultiplier,
            localMotionMinNeighbors=self.localMotionMinNeighbors,
            localMotionBlend=self.localMotionBlend,
        )

        temporalRowsList = []
        recoveredTotalInt = 0
        removedTotalInt = 0

        for videoName in self.selectedVideoNamesList:
            baselineVideoLabelDir = baselineLabelDir / videoName
            outputVideoLabelDir = labelDir / videoName
            outputVideoLabelDir.mkdir(parents=True, exist_ok=True)

            frameIdsList = self._collectFrameIdsFromLabels(baselineVideoLabelDir)
            framePredictionsDict = {
                frameId: self._readPredictionLabel(baselineVideoLabelDir / f"{frameId}.txt")
                for frameId in frameIdsList
            }

            validationResultDict = validator.validateVideo(
                framePredictions=framePredictionsDict,
                frameIds=frameIdsList,
            )

            for frameId, predictionsList in validationResultDict["predictions"].items():
                self._writePredictionLabel(outputVideoLabelDir / f"{frameId}.txt", predictionsList)

            recoveredInt = int(validationResultDict["recoveredCount"])
            removedInt = int(validationResultDict["removedUnstableCount"])
            recoveredTotalInt += recoveredInt
            removedTotalInt += removedInt

            for rowDict in validationResultDict["temporalRows"]:
                temporalRowsList.append({"video_name": videoName, **rowDict})

            print(
                f"[OK] {videoName} | recovered={recoveredInt} | "
                f"removed_unstable={removedInt}"
            )

        temporalValidationPath = resultDir / "temporal_validation.csv"
        self._writeCsv(
            temporalValidationPath,
            [
                "video_name",
                "frame_id",
                "original_pred_count",
                "filtered_pred_count",
                "recovered_pred_count",
                "removed_unstable_count",
            ],
            temporalRowsList,
        )

        temporalSummaryDict = {
            "total_frames": len(temporalRowsList),
            "processed_frames": len(temporalRowsList),
            "skipped_frames": 0,
            "inference_reduction_percent": 0.0,
            "temporal_iou_threshold": self.temporalIouThreshold,
            "adaptive_iou_min_threshold": self.adaptiveIouMinThreshold,
            "local_motion_enabled": self.localMotionEnabled,
            "local_motion_radius_multiplier": self.localMotionRadiusMultiplier,
            "local_motion_min_neighbors": self.localMotionMinNeighbors,
            "local_motion_blend": self.localMotionBlend,
            "recovered_confidence": self.recoveredConfidence,
            "recovery_confidence_penalty": self.recoveryConfidencePenalty,
            "unstable_removal_confidence_threshold": self.unstableRemovalConfidenceThreshold,
            "enable_temporal_recovery": self.enableTemporalRecovery,
            "enable_unstable_removal": self.enableUnstableRemoval,
            "context_window": self.contextWindowInt,
            "recovered_detections": recoveredTotalInt,
            "removed_unstable_detections": removedTotalInt,
        }
        self._writeJson(resultDir / "temporal_summary.json", temporalSummaryDict)

        baselineFpsSummaryPath = self.baselineOutputDir / "result" / "fps_summary.json"
        fpsSummaryDict = self._readJson(baselineFpsSummaryPath) if baselineFpsSummaryPath.exists() else {}
        self._writeJson(resultDir / "fps_summary.json", fpsSummaryDict)

        baselineFrameRowsPath = self.baselineOutputDir / "result" / "evaluation_per_frame.csv"
        timingMapDict = self._readTimingMap(baselineFrameRowsPath)
        evaluationSummaryDict = self._evaluateAndSave(
            outputDir=self.iouOutputDir,
            timingMapDict=timingMapDict,
            fpsSummaryDict=fpsSummaryDict,
            extraSummaryDict={
                "inference_reduction_percent": 0.0,
                "recovered_detections": recoveredTotalInt,
                "removed_unstable_detections": removedTotalInt,
            },
        )

        self._visualizeExperiment(self.iouOutputDir, self._timingMapToRows(timingMapDict))

        metadataDict = self._buildConfigDict("temporal_iou")
        self._writeJson(metadataDir / "ablation_temporal_iou_config.json", metadataDict)
        return evaluationSummaryDict

    def getConfigurationRows(self, comparisonOutputDir=None):
        return [
            {"Parameter": "model path", "Value": str(self.modelPath)},
            {"Parameter": "frame directory", "Value": str(self.frameDir)},
            {"Parameter": "ground-truth label directory", "Value": str(self.groundTruthLabelDir)},
            {"Parameter": "baseline output path", "Value": str(self.baselineOutputDir)},
            {"Parameter": "similarity output path", "Value": str(self.similarityOutputDir)},
            {"Parameter": "IoU output path", "Value": str(self.iouOutputDir)},
            {"Parameter": "comparison output path", "Value": str(comparisonOutputDir) if comparisonOutputDir else ""},
            {"Parameter": "confidence threshold", "Value": self.confidenceThreshold},
            {"Parameter": "IoU threshold", "Value": self.iouThreshold},
            {"Parameter": "image size", "Value": self.imageSizeInt},
            {"Parameter": "similarity method", "Value": self.similarityMethod},
            {"Parameter": "similarity threshold", "Value": self.similarityThreshold},
            {"Parameter": "temporal IoU threshold", "Value": self.temporalIouThreshold},
            {"Parameter": "adaptive IoU min threshold", "Value": self.adaptiveIouMinThreshold},
            {"Parameter": "local motion enabled", "Value": self.localMotionEnabled},
            {"Parameter": "local motion radius multiplier", "Value": self.localMotionRadiusMultiplier},
            {"Parameter": "local motion min neighbors", "Value": self.localMotionMinNeighbors},
            {"Parameter": "local motion blend", "Value": self.localMotionBlend},
            {"Parameter": "recovered confidence", "Value": self.recoveredConfidence},
            {"Parameter": "recovery confidence penalty", "Value": self.recoveryConfidencePenalty},
            {"Parameter": "unstable removal confidence threshold", "Value": self.unstableRemovalConfidenceThreshold},
            {"Parameter": "enable temporal recovery", "Value": self.enableTemporalRecovery},
            {"Parameter": "enable unstable removal", "Value": self.enableUnstableRemoval},
            {"Parameter": "context window", "Value": self.contextWindowInt},
            {"Parameter": "maxVideosInt", "Value": self.maxVideosInt},
            {"Parameter": "selected video count", "Value": len(self.selectedVideoNamesList)},
            {"Parameter": "forceRerunBool", "Value": self.forceRerunBool},
        ]

    def _runInferenceExperiment(self, experimentName, outputDir, useSimilarityBool):
        self._createStandardFolders(outputDir)
        labelDir = outputDir / "label"
        resultDir = outputDir / "result"
        metadataDir = outputDir / "metadata"

        runner = Yolo26InferenceRunner(
            self.modelPath,
            confidenceThreshold=self.confidenceThreshold,
            imageSizeInt=self.imageSizeInt,
        )
        similarityFilter = TemporalSimilarityFilter(
            similarityMethod=self.similarityMethod,
            similarityThreshold=self.similarityThreshold,
            pixelDifferenceThreshold=self.pixelDifferenceThreshold,
            featureSimilarityThreshold=self.featureSimilarityThreshold,
        )

        fpsStat = FpsStatistic()
        similarityRowsList = []
        timingMapDict = {}
        processedFrameKeysSet = set()
        totalFramesInt = 0
        processedFramesInt = 0
        skippedFramesInt = 0

        for videoName in self.selectedVideoNamesList:
            frameFolder = self.frameDir / videoName
            framePathsList = self._collectFramePaths(frameFolder)
            if not framePathsList:
                print(f"[WARN] No frames found for {videoName}: {frameFolder}")
                continue

            outputVideoLabelDir = labelDir / videoName
            outputVideoLabelDir.mkdir(parents=True, exist_ok=True)

            previousFrameObj = None
            previousProcessedPredictionsList = []
            previousProcessedFrameIdStr = None
            videoProcessedInt = 0
            videoSkippedInt = 0

            for framePath in framePathsList:
                frameId = framePath.stem
                totalFramesInt += 1
                startTotalFloat = time.perf_counter()

                predictionsList = []
                inferenceTimeMsFloat = 0.0
                similarityScoreFloat = 0.0
                thresholdFloat = similarityFilter.getActiveThreshold()
                wasSkippedBool = False
                sourceFrameIdStr = frameId

                frameObj = cv2.imread(str(framePath))
                if frameObj is None:
                    print(f"[WARN] Failed to read frame: {framePath}")
                    continue

                if useSimilarityBool and previousFrameObj is not None:
                    similarityScoreFloat, thresholdFloat, shouldSkipBool = similarityFilter.compareFrames(
                        previousFrameObj,
                        frameObj,
                    )
                    if shouldSkipBool and previousProcessedFrameIdStr is not None:
                        wasSkippedBool = True
                        sourceFrameIdStr = previousProcessedFrameIdStr

                if wasSkippedBool:
                    predictionsList = self._clonePredictions(previousProcessedPredictionsList)
                    skippedFramesInt += 1
                    videoSkippedInt += 1
                else:
                    resultDict = runner.runOnFrame(framePath)
                    predictionsList = resultDict["predictions"]
                    inferenceTimeMsFloat = resultDict["timing"].inferenceTimeMs
                    processedFramesInt += 1
                    videoProcessedInt += 1
                    processedFrameKeysSet.add((videoName, frameId))
                    previousProcessedPredictionsList = self._clonePredictions(predictionsList)
                    previousProcessedFrameIdStr = frameId

                endTotalFloat = time.perf_counter()
                totalTimeMsFloat = (endTotalFloat - startTotalFloat) * 1000.0
                fpsRowObj = fpsStat.addFrameTiming(
                    videoName,
                    frameId,
                    inferenceTimeMsFloat,
                    totalTimeMsFloat,
                )
                timingMapDict[(videoName, frameId)] = fpsRowObj

                self._writePredictionLabel(outputVideoLabelDir / f"{frameId}.txt", predictionsList)

                if useSimilarityBool:
                    similarityRowsList.append(
                        {
                            "video_name": videoName,
                            "frame_id": frameId,
                            "similarity_method": similarityFilter.similarityMethod,
                            "similarity_score": similarityScoreFloat,
                            "threshold": thresholdFloat,
                            "was_skipped": wasSkippedBool,
                            "source_frame_id": sourceFrameIdStr,
                        }
                    )

                previousFrameObj = frameObj

            videoTotalInt = len(framePathsList)
            reductionFloat = (videoSkippedInt / videoTotalInt * 100.0) if videoTotalInt else 0.0
            if useSimilarityBool:
                print(
                    f"[OK] {videoName} | total={videoTotalInt} | processed={videoProcessedInt} | "
                    f"skipped={videoSkippedInt} | reduction={reductionFloat:.2f}%"
                )
            else:
                print(f"[OK] {videoName} | total={videoTotalInt} | processed={videoProcessedInt}")

        fpsSummaryDict = self._summarizeFpsRows(fpsStat.getRows(), processedFrameKeysSet)
        self._writeJson(resultDir / "fps_summary.json", fpsSummaryDict)

        if useSimilarityBool:
            self._writeCsv(
                resultDir / "similarity_summary.csv",
                [
                    "video_name",
                    "frame_id",
                    "similarity_method",
                    "similarity_score",
                    "threshold",
                    "was_skipped",
                    "source_frame_id",
                ],
                similarityRowsList,
            )

        temporalSummaryDict = {
            "total_frames": totalFramesInt,
            "processed_frames": processedFramesInt,
            "skipped_frames": skippedFramesInt,
            "inference_reduction_percent": (skippedFramesInt / totalFramesInt * 100.0) if totalFramesInt else 0.0,
            "similarity_method": self.similarityMethod if useSimilarityBool else None,
            "similarity_threshold": self.similarityThreshold if useSimilarityBool else None,
            "recovered_detections": 0,
            "removed_unstable_detections": 0,
        }
        self._writeJson(resultDir / "temporal_summary.json", temporalSummaryDict)

        extraSummaryDict = {
            "inference_reduction_percent": temporalSummaryDict["inference_reduction_percent"],
            "recovered_detections": 0,
            "removed_unstable_detections": 0,
            "total_frames": totalFramesInt,
            "processed_frames": processedFramesInt,
            "skipped_frames": skippedFramesInt,
        }
        evaluationSummaryDict = self._evaluateAndSave(
            outputDir=outputDir,
            timingMapDict=timingMapDict,
            fpsSummaryDict=fpsSummaryDict,
            extraSummaryDict=extraSummaryDict,
        )

        self._visualizeExperiment(outputDir, fpsStat.getRows())

        configDict = self._buildConfigDict(experimentName)
        self._writeJson(metadataDir / f"ablation_{experimentName}_config.json", configDict)
        return evaluationSummaryDict

    def _evaluateAndSave(self, outputDir, timingMapDict, fpsSummaryDict, extraSummaryDict):
        outputDir = Path(outputDir)
        labelDir = outputDir / "label"
        resultDir = outputDir / "result"
        evaluator = DetectionEvaluator(iouThreshold=self.iouThreshold)

        allFrameRowsList = []
        videoMetricsList = []
        for videoName in self.selectedVideoNamesList:
            videoEvalDict = evaluator.evaluateVideo(videoName, self.groundTruthLabelDir, labelDir)
            allFrameRowsList.extend(videoEvalDict["frameRows"])
            videoMetricsList.append(videoEvalDict["metrics"])

        overallDict = self._aggregateVideoMetrics(videoMetricsList, allFrameRowsList)

        self._writeEvaluationFrameCsv(resultDir / "evaluation_per_frame.csv", allFrameRowsList, timingMapDict)
        self._writeEvaluationVideoCsv(resultDir / "evaluation_per_video.csv", videoMetricsList, timingMapDict)

        averageFpsFloat = float(
            fpsSummaryDict.get(
                "average_effective_pipeline_fps_all_frames",
                fpsSummaryDict.get("average_fps", 0.0),
            )
        )
        averageLatencyFloat = float(
            fpsSummaryDict.get(
                "average_effective_latency_ms_all_frames",
                fpsSummaryDict.get("average_latency_ms", 0.0),
            )
        )

        evaluationSummaryDict = {
            "model_path": str(self.modelPath),
            "dataset_frame_dir": str(self.frameDir),
            "ground_truth_label_dir": str(self.groundTruthLabelDir),
            "prediction_label_dir": str(labelDir),
            "selected_videos": list(self.selectedVideoNamesList),
            "iou_threshold": self.iouThreshold,
            "confidence_threshold": self.confidenceThreshold,
            "total_frames": overallDict["totalFrames"],
            "total_ground_truth_boxes": overallDict["gtBoxes"],
            "total_predicted_boxes": overallDict["predBoxes"],
            "true_positives": overallDict["tp"],
            "false_positives": overallDict["fp"],
            "false_negatives": overallDict["fn"],
            "precision": overallDict["precision"],
            "recall": overallDict["recall"],
            "f1_score": overallDict["f1"],
            "map50": overallDict["map50"],
            "map5095": overallDict["map5095"],
            "average_iou": overallDict["averageIou"],
            "average_fps": averageFpsFloat,
            "average_latency_ms": averageLatencyFloat,
            **extraSummaryDict,
        }
        self._writeJson(resultDir / "evaluation_summary.json", evaluationSummaryDict)
        return evaluationSummaryDict

    def _writeEvaluationFrameCsv(self, outputPath, frameRowsList, timingMapDict):
        fieldNamesList = [
            "video_name",
            "frame_id",
            "gt_count",
            "pred_count",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "average_iou",
            "inference_time_ms",
            "total_time_ms",
            "fps",
        ]
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        with open(outputPath, "w", encoding="utf-8", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=fieldNamesList)
            writer.writeheader()
            for rowDict in frameRowsList:
                timingObj = timingMapDict.get((rowDict["videoName"], rowDict["frameId"]))
                writer.writerow(
                    {
                        "video_name": rowDict["videoName"],
                        "frame_id": rowDict["frameId"],
                        "gt_count": rowDict["gtCount"],
                        "pred_count": rowDict["predCount"],
                        "tp": rowDict["tp"],
                        "fp": rowDict["fp"],
                        "fn": rowDict["fn"],
                        "precision": f"{rowDict['precision']:.6f}",
                        "recall": f"{rowDict['recall']:.6f}",
                        "f1": f"{rowDict['f1']:.6f}",
                        "average_iou": f"{rowDict['averageIou']:.6f}",
                        "inference_time_ms": f"{timingObj.inferenceTimeMs:.3f}" if timingObj else "0.000",
                        "total_time_ms": f"{timingObj.totalTimeMs:.3f}" if timingObj else "0.000",
                        "fps": f"{timingObj.fps:.3f}" if timingObj else "0.000",
                    }
                )

    def _writeEvaluationVideoCsv(self, outputPath, videoMetricsList, timingMapDict):
        fieldNamesList = [
            "video_name",
            "total_frames",
            "gt_boxes",
            "pred_boxes",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "map50",
            "map5095",
            "average_iou",
            "average_fps",
            "average_latency_ms",
        ]
        fpsByVideoDict = self._summarizeTimingByVideo(timingMapDict)
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        with open(outputPath, "w", encoding="utf-8", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=fieldNamesList)
            writer.writeheader()
            for metricDict in videoMetricsList:
                fpsRowDict = fpsByVideoDict.get(metricDict["videoName"], {})
                writer.writerow(
                    {
                        "video_name": metricDict["videoName"],
                        "total_frames": metricDict["totalFrames"],
                        "gt_boxes": metricDict["gtBoxes"],
                        "pred_boxes": metricDict["predBoxes"],
                        "tp": metricDict["tp"],
                        "fp": metricDict["fp"],
                        "fn": metricDict["fn"],
                        "precision": f"{metricDict['precision']:.6f}",
                        "recall": f"{metricDict['recall']:.6f}",
                        "f1": f"{metricDict['f1']:.6f}",
                        "map50": f"{metricDict['map50']:.6f}",
                        "map5095": f"{metricDict['map5095']:.6f}",
                        "average_iou": f"{metricDict['averageIou']:.6f}",
                        "average_fps": f"{fpsRowDict.get('averageFps', 0.0):.3f}",
                        "average_latency_ms": f"{fpsRowDict.get('averageLatencyMs', 0.0):.3f}",
                    }
                )

    def _aggregateVideoMetrics(self, videoMetricsList, frameRowsList):
        totalTpInt = sum(int(rowDict["tp"]) for rowDict in videoMetricsList)
        totalFpInt = sum(int(rowDict["fp"]) for rowDict in videoMetricsList)
        totalFnInt = sum(int(rowDict["fn"]) for rowDict in videoMetricsList)
        totalGtInt = sum(int(rowDict["gtBoxes"]) for rowDict in videoMetricsList)
        totalPredInt = sum(int(rowDict["predBoxes"]) for rowDict in videoMetricsList)
        totalFramesInt = sum(int(rowDict["totalFrames"]) for rowDict in videoMetricsList)
        precisionFloat = self._safeDivide(totalTpInt, totalTpInt + totalFpInt)
        recallFloat = self._safeDivide(totalTpInt, totalTpInt + totalFnInt)
        f1Float = self._safeDivide(2 * precisionFloat * recallFloat, precisionFloat + recallFloat)

        iouWeightedSumFloat = 0.0
        iouMatchCountInt = 0
        for rowDict in frameRowsList:
            if rowDict["tp"] > 0 and rowDict["averageIou"] > 0:
                iouWeightedSumFloat += rowDict["averageIou"] * rowDict["tp"]
                iouMatchCountInt += rowDict["tp"]
        averageIouFloat = self._safeDivide(iouWeightedSumFloat, iouMatchCountInt)

        map50Float = self._weightedAverage(videoMetricsList, "map50", "totalFrames")
        map5095Float = self._weightedAverage(videoMetricsList, "map5095", "totalFrames")

        return {
            "totalFrames": totalFramesInt,
            "gtBoxes": totalGtInt,
            "predBoxes": totalPredInt,
            "tp": totalTpInt,
            "fp": totalFpInt,
            "fn": totalFnInt,
            "precision": precisionFloat,
            "recall": recallFloat,
            "f1": f1Float,
            "map50": map50Float,
            "map5095": map5095Float,
            "averageIou": averageIouFloat,
        }

    def _summarizeFpsRows(self, fpsRowsList, processedFrameKeysSet):
        if not fpsRowsList:
            return {
                "total_frames": 0,
                "average_fps": 0.0,
                "median_fps": 0.0,
                "min_fps": 0.0,
                "max_fps": 0.0,
                "average_latency_ms": 0.0,
                "median_latency_ms": 0.0,
                "min_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "average_model_fps_processed_frames": 0.0,
                "average_effective_pipeline_fps_all_frames": 0.0,
                "average_latency_ms_processed_frames": 0.0,
                "average_effective_latency_ms_all_frames": 0.0,
            }

        fpsValuesList = sorted(row.fps for row in fpsRowsList)
        latencyValuesList = sorted(row.totalTimeMs for row in fpsRowsList)
        totalFramesInt = len(fpsRowsList)
        processedRowsList = [
            row for row in fpsRowsList if (row.videoName, row.frameId) in processedFrameKeysSet
        ]
        processedLatencyValuesList = [row.inferenceTimeMs for row in processedRowsList if row.inferenceTimeMs > 0]
        processedFpsValuesList = [1000.0 / value for value in processedLatencyValuesList if value > 0]

        return {
            "total_frames": totalFramesInt,
            "average_fps": sum(fpsValuesList) / totalFramesInt,
            "median_fps": self._median(fpsValuesList),
            "min_fps": fpsValuesList[0],
            "max_fps": fpsValuesList[-1],
            "average_latency_ms": sum(latencyValuesList) / totalFramesInt,
            "median_latency_ms": self._median(latencyValuesList),
            "min_latency_ms": latencyValuesList[0],
            "max_latency_ms": latencyValuesList[-1],
            "average_model_fps_processed_frames": self._average(processedFpsValuesList),
            "average_effective_pipeline_fps_all_frames": sum(fpsValuesList) / totalFramesInt,
            "average_latency_ms_processed_frames": self._average(processedLatencyValuesList),
            "average_effective_latency_ms_all_frames": sum(latencyValuesList) / totalFramesInt,
        }

    def _summarizeTimingByVideo(self, timingMapDict):
        groupedDict = {}
        for (videoName, _frameId), timingObj in timingMapDict.items():
            groupedDict.setdefault(videoName, []).append(timingObj)

        summaryDict = {}
        for videoName, timingRowsList in groupedDict.items():
            if not timingRowsList:
                continue
            summaryDict[videoName] = {
                "averageFps": sum(row.fps for row in timingRowsList) / len(timingRowsList),
                "averageLatencyMs": sum(row.totalTimeMs for row in timingRowsList) / len(timingRowsList),
            }
        return summaryDict

    def _readTimingMap(self, frameCsvPath):
        timingMapDict = {}
        frameCsvPath = Path(frameCsvPath)
        if not frameCsvPath.exists():
            return timingMapDict

        class TimingObject:
            def __init__(self, inferenceTimeMs, totalTimeMs, fps):
                self.inferenceTimeMs = inferenceTimeMs
                self.totalTimeMs = totalTimeMs
                self.fps = fps

        with open(frameCsvPath, "r", encoding="utf-8", newline="") as fileHandle:
            reader = csv.DictReader(fileHandle)
            for rowDict in reader:
                videoName = rowDict.get("video_name", "")
                frameId = rowDict.get("frame_id", "")
                timingMapDict[(videoName, frameId)] = TimingObject(
                    self._toFloat(rowDict.get("inference_time_ms")),
                    self._toFloat(rowDict.get("total_time_ms")),
                    self._toFloat(rowDict.get("fps")),
                )
        return timingMapDict


    def _visualizeExperiment(self, outputDir, fpsRowsList):
        if not self.visualizeBool:
            return

        outputDir = Path(outputDir)
        visualizer = PredictionVisualizer(
            frameDir=self.frameDir,
            groundTruthLabelDir=self.groundTruthLabelDir,
            predictionLabelDir=outputDir / "label",
            outputDir=outputDir,
            iouThreshold=self.iouThreshold,
        )

        for videoName in self.selectedVideoNamesList:
            try:
                visualizer.visualizePredictionVideo(videoName, fpsRowsList)
                visualizer.visualizeComparisonVideo(videoName, [], fpsRowsList)
            except Exception as errorObj:
                print(f"[WARN] Visualization failed for {videoName}: {errorObj}")

    def visualizeComparationVideo(self, comparisonOutputDir):
        if not self.visualizeBool:
            return

        comparisonOutputDir = Path(comparisonOutputDir)
        baselineLabelDir = self.baselineOutputDir / "label"
        currentLabelDir = self.iouOutputDir / "label"

        if not baselineLabelDir.exists() or not currentLabelDir.exists():
            print("[WARN] Comparation video skipped because baseline or current labels are missing")
            return

        baselineFrameRowsPath = self.baselineOutputDir / "result" / "evaluation_per_frame.csv"
        timingMapDict = self._readTimingMap(baselineFrameRowsPath)

        visualizer = PredictionVisualizer(
            frameDir=self.frameDir,
            groundTruthLabelDir=self.groundTruthLabelDir,
            predictionLabelDir=currentLabelDir,
            outputDir=comparisonOutputDir,
            iouThreshold=self.iouThreshold,
        )

        try:
            visualizer.visualizeComparationVideo(
                baselineLabelDir=baselineLabelDir,
                currentLabelDir=currentLabelDir,
                outputDir=comparisonOutputDir / "visualization",
                outputFileName="comparation.mp4",
                selectedVideoNamesList=self.selectedVideoNamesList,
                fpsRowsList=self._timingMapToRows(timingMapDict),
            )
        except Exception as errorObj:
            print(f"[WARN] Comparation visualization failed: {errorObj}")

    def _timingMapToRows(self, timingMapDict):
        rowsList = []
        for keyTuple, timingObj in timingMapDict.items():
            videoName, frameId = keyTuple
            rowsList.append(
                type(
                    "FpsRowLike",
                    (),
                    {
                        "videoName": videoName,
                        "frameId": frameId,
                        "inferenceTimeMs": float(getattr(timingObj, "inferenceTimeMs", 0.0)),
                        "totalTimeMs": float(getattr(timingObj, "totalTimeMs", 0.0)),
                        "fps": float(getattr(timingObj, "fps", 0.0)),
                    },
                )()
            )
        return rowsList

    def _createStandardFolders(self, outputDir):
        outputDir = Path(outputDir)
        for folderNameStr in ["label", "result", "visualization", "metadata"]:
            (outputDir / folderNameStr).mkdir(parents=True, exist_ok=True)

    def _collectFramePaths(self, frameFolder):
        frameFolder = Path(frameFolder)
        framePathsList = list(frameFolder.glob("*.jpg"))
        framePathsList += list(frameFolder.glob("*.png"))
        framePathsList += list(frameFolder.glob("*.jpeg"))
        return sorted(framePathsList, key=lambda path: path.name)

    def _collectFrameIdsFromLabels(self, labelDir):
        labelDir = Path(labelDir)
        if not labelDir.exists():
            raise FileNotFoundError(f"Label directory not found: {labelDir}")
        return sorted(path.stem for path in labelDir.glob("*.txt"))

    def _readPredictionLabel(self, labelPath):
        labelPath = Path(labelPath)
        if not labelPath.exists():
            return []
        predictionsList = []
        with open(labelPath, "r", encoding="utf-8") as fileHandle:
            for lineStr in fileHandle:
                tokensList = lineStr.strip().split()
                if len(tokensList) < 5:
                    continue
                try:
                    classIdInt = int(float(tokensList[0]))
                    bboxList = [float(tokensList[index]) for index in range(1, 5)]
                    confidenceFloat = float(tokensList[5]) if len(tokensList) >= 6 else 1.0
                except ValueError:
                    continue

                recoveredBool = False
                if len(tokensList) >= 7:
                    recoveredBool = tokensList[6].strip().lower() in {
                        "1",
                        "true",
                        "yes",
                        "recovered",
                    }

                predictionsList.append(
                    {
                        "classId": classIdInt,
                        "bboxYolo": bboxList,
                        "confidence": confidenceFloat,
                        "recovered": recoveredBool,
                    }
                )
        return predictionsList

    def _writePredictionLabel(self, labelPath, predictionsList):
        labelPath = Path(labelPath)
        labelPath.parent.mkdir(parents=True, exist_ok=True)
        with open(labelPath, "w", encoding="utf-8") as fileHandle:
            for predDict in predictionsList:
                bboxList = predDict.get("bboxYolo", [0.0, 0.0, 0.0, 0.0])
                if len(bboxList) != 4:
                    continue
                classIdInt = int(predDict.get("classId", 0))
                confidenceFloat = float(predDict.get("confidence", 0.0))
                recoveredInt = 1 if bool(predDict.get("recovered", False)) else 0
                fileHandle.write(
                    f"{classIdInt} {bboxList[0]:.6f} {bboxList[1]:.6f} "
                    f"{bboxList[2]:.6f} {bboxList[3]:.6f} {confidenceFloat:.4f} "
                    f"{recoveredInt}\n"
                )

    def _clonePredictions(self, predictionsList):
        return [
            {
                "classId": int(predDict.get("classId", 0)),
                "bboxYolo": list(predDict.get("bboxYolo", [])),
                "confidence": float(predDict.get("confidence", 0.0)),
                "recovered": bool(predDict.get("recovered", False)),
            }
            for predDict in predictionsList
        ]

    def _writeCsv(self, outputPath, fieldNamesList, rowsList):
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        with open(outputPath, "w", encoding="utf-8", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=fieldNamesList)
            writer.writeheader()
            for rowDict in rowsList:
                writer.writerow({fieldName: rowDict.get(fieldName, "") for fieldName in fieldNamesList})

    def _writeJson(self, outputPath, dataDict):
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)
        with open(outputPath, "w", encoding="utf-8") as fileHandle:
            json.dump(dataDict, fileHandle, indent=2, ensure_ascii=True)

    def _readJson(self, inputPath):
        with open(inputPath, "r", encoding="utf-8") as fileHandle:
            return json.load(fileHandle)

    def _buildConfigDict(self, experimentName):
        return {
            "experiment_name": experimentName,
            "model_path": str(self.modelPath),
            "frame_dir": str(self.frameDir),
            "ground_truth_label_dir": str(self.groundTruthLabelDir),
            "baseline_output_dir": str(self.baselineOutputDir),
            "similarity_output_dir": str(self.similarityOutputDir),
            "iou_output_dir": str(self.iouOutputDir),
            "confidence_threshold": self.confidenceThreshold,
            "iou_threshold": self.iouThreshold,
            "image_size": self.imageSizeInt,
            "similarity_method": self.similarityMethod,
            "similarity_threshold": self.similarityThreshold,
            "pixel_difference_threshold": self.pixelDifferenceThreshold,
            "feature_similarity_threshold": self.featureSimilarityThreshold,
            "temporal_iou_threshold": self.temporalIouThreshold,
            "adaptive_iou_min_threshold": self.adaptiveIouMinThreshold,
            "local_motion_enabled": self.localMotionEnabled,
            "local_motion_radius_multiplier": self.localMotionRadiusMultiplier,
            "local_motion_min_neighbors": self.localMotionMinNeighbors,
            "local_motion_blend": self.localMotionBlend,
            "recovered_confidence": self.recoveredConfidence,
            "recovery_confidence_penalty": self.recoveryConfidencePenalty,
            "unstable_removal_confidence_threshold": self.unstableRemovalConfidenceThreshold,
            "enable_temporal_recovery": self.enableTemporalRecovery,
            "enable_unstable_removal": self.enableUnstableRemoval,
            "context_window": self.contextWindowInt,
            "max_videos": self.maxVideosInt,
            "selected_videos": list(self.selectedVideoNamesList),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _ensureVideosSelected(self):
        if not self.selectedVideoNamesList:
            self.selectVideos()

    def _safeDivide(self, numeratorFloat, denominatorFloat):
        if denominatorFloat == 0:
            return 0.0
        return numeratorFloat / denominatorFloat

    def _weightedAverage(self, rowsList, valueKeyStr, weightKeyStr):
        weightSumFloat = sum(float(rowDict.get(weightKeyStr, 0.0)) for rowDict in rowsList)
        if weightSumFloat == 0.0:
            return 0.0
        return sum(
            float(rowDict.get(valueKeyStr, 0.0)) * float(rowDict.get(weightKeyStr, 0.0))
            for rowDict in rowsList
        ) / weightSumFloat

    def _average(self, valuesList):
        if not valuesList:
            return 0.0
        return sum(valuesList) / len(valuesList)

    def _median(self, valuesList):
        if not valuesList:
            return 0.0
        midpointInt = len(valuesList) // 2
        if len(valuesList) % 2 == 1:
            return valuesList[midpointInt]
        return (valuesList[midpointInt - 1] + valuesList[midpointInt]) / 2.0

    def _toFloat(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
