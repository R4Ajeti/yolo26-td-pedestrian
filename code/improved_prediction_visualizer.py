from pathlib import Path
import csv

import cv2


class ImprovedPredictionVisualizer:
    def __init__(
        self,
        frameDir,
        groundTruthLabelDir,
        predictionLabelDir,
        outputDir,
        similaritySummaryPath,
        recoveredConfidence=0.50,
        iouThreshold=0.50,
    ):
        self.frameDir = Path(frameDir)
        self.groundTruthLabelDir = Path(groundTruthLabelDir)
        self.predictionLabelDir = Path(predictionLabelDir)
        self.outputDir = Path(outputDir)
        self.visualizationDir = self.outputDir / "visualization"
        self.visualizationDir.mkdir(parents=True, exist_ok=True)
        self.recoveredConfidence = float(recoveredConfidence)
        self.iouThreshold = float(iouThreshold)
        self.similaritySummaryMap = self._loadSimilaritySummary(similaritySummaryPath)
        self.videoFpsMap = self._loadVideoFps()

    def visualizePredictionVideo(self, videoName, fpsRowsList):
        frameFolder = self.frameDir / videoName
        framePaths = self._collectFramePaths(frameFolder)
        if not framePaths:
            raise FileNotFoundError(f"No frames found for {videoName}")

        fpsValue = self.videoFpsMap.get(videoName, 30.0)
        firstFrame = cv2.imread(str(framePaths[0]))
        if firstFrame is None:
            raise RuntimeError(f"Failed to read {framePaths[0]}")

        height, width = firstFrame.shape[:2]
        outputPath = self.visualizationDir / f"{videoName}_improved_prediction.mp4"
        writer = cv2.VideoWriter(
            str(outputPath),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fpsValue,
            (width, height),
        )

        fpsMap = self._buildFpsMap(fpsRowsList)

        for framePath in framePaths:
            frameId = framePath.stem
            frame = cv2.imread(str(framePath))
            if frame is None:
                continue

            predictions = self._loadLabelFile(
                self.predictionLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=True,
            )

            for pred in predictions:
                x1Val, y1Val, x2Val, y2Val = self._yoloToXyxyPixel(
                    pred, width, height
                )
                color = (0, 0, 255)
                if pred.get("recovered", False) or self._isRecovered(pred.get("confidence")):
                    color = (0, 165, 255)

                cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), color, 2)
                label = f"{pred.get('confidence', 0.0):.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1Val, max(0, y1Val - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            fpsValue = fpsMap.get((videoName, frameId), 0.0)
            wasSkipped = self.similaritySummaryMap.get((videoName, frameId), False)
            self._drawFpsOverlay(frame, fpsValue)
            self._drawStatusOverlay(frame, wasSkipped)

            writer.write(frame)

        writer.release()
        print(f"[ImprovedPredictionVisualizer] Wrote {outputPath.name}")

    def visualizeComparisonVideo(self, videoName, fpsRowsList):
        frameFolder = self.frameDir / videoName
        framePaths = self._collectFramePaths(frameFolder)
        if not framePaths:
            raise FileNotFoundError(f"No frames found for {videoName}")

        fpsValue = self.videoFpsMap.get(videoName, 30.0)
        firstFrame = cv2.imread(str(framePaths[0]))
        if firstFrame is None:
            raise RuntimeError(f"Failed to read {framePaths[0]}")

        height, width = firstFrame.shape[:2]
        outputPath = self.visualizationDir / f"{videoName}_improved_comparison.mp4"
        writer = cv2.VideoWriter(
            str(outputPath),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fpsValue,
            (width, height),
        )

        fpsMap = self._buildFpsMap(fpsRowsList)

        for framePath in framePaths:
            frameId = framePath.stem
            frame = cv2.imread(str(framePath))
            if frame is None:
                continue

            gtBoxes = self._loadLabelFile(
                self.groundTruthLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=False,
            )
            predBoxes = self._loadLabelFile(
                self.predictionLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=True,
            )

            matches, unmatchedPred, unmatchedGt = self._matchBoxes(gtBoxes, predBoxes)

            for gtIdx, gt in enumerate(gtBoxes):
                x1Val, y1Val, x2Val, y2Val = self._yoloToXyxyPixel(gt, width, height)
                cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), (0, 255, 0), 2)

                if gtIdx in unmatchedGt:
                    cv2.putText(
                        frame,
                        "FN",
                        (x1Val, max(0, y1Val - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

            for predIdx, pred in enumerate(predBoxes):
                x1Val, y1Val, x2Val, y2Val = self._yoloToXyxyPixel(
                    pred, width, height
                )
                color = (0, 0, 255)
                thickness = 2
                label = "FP"

                if pred.get("recovered", False) or self._isRecovered(pred.get("confidence")):
                    color = (0, 165, 255)

                for match in matches:
                    if match["predIndex"] == predIdx:
                        thickness = 3
                        label = "TP"
                        break

                cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), color, thickness)
                cv2.putText(
                    frame,
                    label,
                    (x1Val, max(0, y1Val - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            fpsValue = fpsMap.get((videoName, frameId), 0.0)
            wasSkipped = self.similaritySummaryMap.get((videoName, frameId), False)
            self._drawFpsOverlay(frame, fpsValue)
            self._drawStatusOverlay(frame, wasSkipped)

            writer.write(frame)

        writer.release()
        print(f"[ImprovedPredictionVisualizer] Wrote {outputPath.name}")

    def _collectFramePaths(self, frameFolder):
        frameFolder = Path(frameFolder)
        framePaths = list(frameFolder.glob("*.jpg"))
        framePaths += list(frameFolder.glob("*.png"))
        framePaths += list(frameFolder.glob("*.jpeg"))
        return sorted(framePaths, key=lambda path: path.name)

    def _loadLabelFile(self, labelPath, hasConfidence):
        labelPath = Path(labelPath)
        if not labelPath.exists():
            return []

        boxes = []
        with open(labelPath, "r", encoding="utf-8") as fileHandle:
            for line in fileHandle:
                tokens = line.strip().split()
                if len(tokens) < 5:
                    continue

                try:
                    classId = int(float(tokens[0]))
                    xCenter = float(tokens[1])
                    yCenter = float(tokens[2])
                    width = float(tokens[3])
                    height = float(tokens[4])
                    confidence = None
                    if hasConfidence and len(tokens) >= 6:
                        confidence = float(tokens[5])
                except ValueError:
                    continue

                recoveredBool = False
                if hasConfidence and len(tokens) >= 7:
                    recoveredBool = tokens[6].strip().lower() in {
                        "1",
                        "true",
                        "yes",
                        "recovered",
                    }

                boxes.append(
                    {
                        "classId": classId,
                        "xCenter": xCenter,
                        "yCenter": yCenter,
                        "width": width,
                        "height": height,
                        "confidence": confidence,
                        "recovered": recoveredBool,
                    }
                )

        return boxes

    def _matchBoxes(self, groundTruthBoxes, predictionBoxes):
        matches = []
        unmatchedPred = []
        unmatchedGt = list(range(len(groundTruthBoxes)))

        predIndices = list(range(len(predictionBoxes)))
        predIndices.sort(
            key=lambda idx: predictionBoxes[idx].get("confidence", 1.0),
            reverse=True,
        )

        for predIdx in predIndices:
            pred = predictionBoxes[predIdx]
            bestIou = 0.0
            bestGtIdx = None
            for gtIdx in unmatchedGt:
                gt = groundTruthBoxes[gtIdx]
                if gt["classId"] != pred["classId"]:
                    continue
                iou = self._computeIou(
                    self._yoloToXyxy(pred),
                    self._yoloToXyxy(gt),
                )
                if iou > bestIou:
                    bestIou = iou
                    bestGtIdx = gtIdx

            if bestGtIdx is not None and bestIou >= self.iouThreshold:
                matches.append({"predIndex": predIdx, "gtIndex": bestGtIdx, "iou": bestIou})
                unmatchedGt.remove(bestGtIdx)
            else:
                unmatchedPred.append(predIdx)

        return matches, unmatchedPred, unmatchedGt

    def _yoloToXyxy(self, box):
        x1Val = box["xCenter"] - box["width"] / 2.0
        y1Val = box["yCenter"] - box["height"] / 2.0
        x2Val = box["xCenter"] + box["width"] / 2.0
        y2Val = box["yCenter"] + box["height"] / 2.0

        x1Val = max(0.0, min(1.0, x1Val))
        y1Val = max(0.0, min(1.0, y1Val))
        x2Val = max(0.0, min(1.0, x2Val))
        y2Val = max(0.0, min(1.0, y2Val))

        return [x1Val, y1Val, x2Val, y2Val]

    def _yoloToXyxyPixel(self, box, frameWidth, frameHeight):
        xCenter = box["xCenter"]
        yCenter = box["yCenter"]
        width = box["width"]
        height = box["height"]

        x1Val = int(round((xCenter - width / 2.0) * frameWidth))
        y1Val = int(round((yCenter - height / 2.0) * frameHeight))
        x2Val = int(round((xCenter + width / 2.0) * frameWidth))
        y2Val = int(round((yCenter + height / 2.0) * frameHeight))

        x1Val = max(0, min(frameWidth - 1, x1Val))
        y1Val = max(0, min(frameHeight - 1, y1Val))
        x2Val = max(0, min(frameWidth - 1, x2Val))
        y2Val = max(0, min(frameHeight - 1, y2Val))

        return x1Val, y1Val, x2Val, y2Val

    def _computeIou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interWidth = max(0.0, xB - xA)
        interHeight = max(0.0, yB - yA)
        interArea = interWidth * interHeight

        areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
        areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

        union = areaA + areaB - interArea
        if union <= 0.0:
            return 0.0
        return interArea / union

    def _drawFpsOverlay(self, frame, fpsValue):
        text = f"FPS: {fpsValue:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 1
        textSize, _ = cv2.getTextSize(text, font, scale, thickness)
        textWidth, textHeight = textSize

        padding = 6
        x2Val = frame.shape[1] - padding
        y1Val = padding
        x1Val = x2Val - textWidth - 2 * padding
        y2Val = y1Val + textHeight + 2 * padding

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1Val, y1Val), (x2Val, y2Val), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(
            frame,
            text,
            (x1Val + padding, y2Val - padding),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    def _drawStatusOverlay(self, frame, wasSkipped):
        label = "Processed" if not wasSkipped else "Skipped: reused previous detections"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        textSize, _ = cv2.getTextSize(label, font, scale, thickness)
        textWidth, textHeight = textSize

        padding = 6
        x1Val = padding
        y1Val = padding
        x2Val = x1Val + textWidth + 2 * padding
        y2Val = y1Val + textHeight + 2 * padding

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1Val, y1Val), (x2Val, y2Val), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(
            frame,
            label,
            (x1Val + padding, y2Val - padding),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    def _buildFpsMap(self, fpsRowsList):
        fpsMap = {}
        for row in fpsRowsList:
            fpsMap[(row.videoName, row.frameId)] = row.fps
        return fpsMap

    def _loadSimilaritySummary(self, summaryPath):
        summaryMap = {}
        summaryPath = Path(summaryPath)
        if not summaryPath.exists():
            return summaryMap

        with open(summaryPath, "r", encoding="utf-8") as fileHandle:
            reader = csv.DictReader(fileHandle)
            for row in reader:
                videoName = row.get("video_name")
                frameId = row.get("frame_id")
                wasSkipped = row.get("was_skipped", "False")
                if not videoName or not frameId:
                    continue
                summaryMap[(videoName, frameId)] = wasSkipped.lower() == "true"

        return summaryMap

    def _loadVideoFps(self):
        fpsMap = {}
        metadataDir = self.groundTruthLabelDir.parent / "metadata"
        videoCsvPath = metadataDir / "video.csv"
        if not videoCsvPath.exists():
            return fpsMap

        with open(videoCsvPath, "r", encoding="utf-8") as fileHandle:
            reader = csv.DictReader(fileHandle)
            for row in reader:
                videoName = row.get("video_name")
                fpsValue = row.get("fps")
                if videoName and fpsValue:
                    try:
                        fpsMap[videoName] = float(fpsValue)
                    except ValueError:
                        continue

        return fpsMap

    def _isRecovered(self, confidenceValue):
        if confidenceValue is None:
            return False
        return abs(float(confidenceValue) - self.recoveredConfidence) < 1e-6
