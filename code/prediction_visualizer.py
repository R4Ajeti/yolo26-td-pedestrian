from pathlib import Path
import csv

import cv2


class PredictionVisualizer:
    def __init__(self, frameDir, groundTruthLabelDir, predictionLabelDir, outputDir, iouThreshold=0.50):
        self.frameDir = Path(frameDir)
        self.groundTruthLabelDir = Path(groundTruthLabelDir)
        self.predictionLabelDir = Path(predictionLabelDir)
        self.outputDir = Path(outputDir)
        self.visualizationDir = self.outputDir / "visualization"
        self.visualizationDir.mkdir(parents=True, exist_ok=True)
        self.iouThreshold = float(iouThreshold)
        self.videoFpsMap = self._loadVideoFps()

    def visualizePredictionVideo(self, videoName, fpsRowsList):
        frameFolder = self.frameDir / videoName
        framePaths = self._collectFramePaths(frameFolder)
        if not framePaths:
            raise FileNotFoundError(f"No frames found for {videoName}")

        fpsValue = self.videoFpsMap.get(videoName, 30.0)
        frame = cv2.imread(str(framePaths[0]))
        if frame is None:
            raise RuntimeError(f"Failed to read {framePaths[0]}")

        height, width = frame.shape[:2]
        outputPath = self.visualizationDir / f"{videoName}_prediction.mp4"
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
                cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), (0, 0, 255), 2)

                label = f"{pred['confidence']:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1Val, max(0, y1Val - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

            fpsValue = fpsMap.get((videoName, frameId), 0.0)
            self._drawFpsOverlay(frame, fpsValue)
            writer.write(frame)

        writer.release()
        print(f"[PredictionVisualizer] Wrote {outputPath.name}")

    def visualizeComparisonVideo(self, videoName, frameEvaluationRowsList, fpsRowsList):
        _ = frameEvaluationRowsList
        frameFolder = self.frameDir / videoName
        framePaths = self._collectFramePaths(frameFolder)
        if not framePaths:
            raise FileNotFoundError(f"No frames found for {videoName}")

        fpsValue = self.videoFpsMap.get(videoName, 30.0)
        firstFrame = cv2.imread(str(framePaths[0]))
        if firstFrame is None:
            raise RuntimeError(f"Failed to read {framePaths[0]}")

        height, width = firstFrame.shape[:2]
        outputPath = self.visualizationDir / f"{videoName}_comparison.mp4"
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
            self._drawFpsOverlay(frame, fpsValue)
            writer.write(frame)

        writer.release()
        print(f"[PredictionVisualizer] Wrote {outputPath.name}")

    def visualizeComparationVideo(
        self,
        baselineLabelDir,
        currentLabelDir,
        outputDir=None,
        outputFileName="comparation.mp4",
        selectedVideoNamesList=None,
        fpsRowsList=None,
    ):
        baselineLabelDir = Path(baselineLabelDir)
        currentLabelDir = Path(currentLabelDir)
        outputDir = Path(outputDir) if outputDir is not None else self.visualizationDir
        outputDir.mkdir(parents=True, exist_ok=True)

        correctPredictionColor = (255, 0, 255)
        baseModelColor = (0, 165, 255)
        currentModelColor = (255, 0, 0)
        correctRestorationColor = (0, 255, 0)
        wrongRestorationColor = (0, 0, 255)

        videoNamesList = self._resolveVideoNames(selectedVideoNamesList)
        framePathsList = []
        for videoName in videoNamesList:
            for framePath in self._collectFramePaths(self.frameDir / videoName):
                framePathsList.append((videoName, framePath))

        if not framePathsList:
            raise FileNotFoundError("No frames found for comparation video")

        firstFrame = cv2.imread(str(framePathsList[0][1]))
        if firstFrame is None:
            raise RuntimeError(f"Failed to read {framePathsList[0][1]}")

        height, width = firstFrame.shape[:2]
        outputPath = outputDir / outputFileName
        videoFpsValue = self.videoFpsMap.get(framePathsList[0][0], 30.0)

        writer = cv2.VideoWriter(
            str(outputPath),
            cv2.VideoWriter_fourcc(*"mp4v"),
            videoFpsValue,
            (width, height),
        )

        fpsMap = self._buildFpsMap(fpsRowsList or [])

        for videoName, framePath in framePathsList:
            frameId = framePath.stem
            frame = cv2.imread(str(framePath))
            if frame is None:
                continue

            frameHeight, frameWidth = frame.shape[:2]
            if frameWidth != width or frameHeight != height:
                frame = cv2.resize(frame, (width, height))

            gtBoxes = self._loadLabelFile(
                self.groundTruthLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=False,
            )
            baselineBoxes = self._loadLabelFile(
                baselineLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=True,
            )
            currentBoxes = self._loadLabelFile(
                currentLabelDir / videoName / f"{frameId}.txt",
                hasConfidence=True,
            )

            currentMatches, _, _ = self._matchBoxes(gtBoxes, currentBoxes)
            currentMatchedPredIndexesSet = {
                match["predIndex"] for match in currentMatches
            }

            self._drawBoxes(
                frame,
                gtBoxes,
                width,
                height,
                correctPredictionColor,
                "CORRECT",
                4,
                -22,
            )
            self._drawBoxes(
                frame,
                baselineBoxes,
                width,
                height,
                baseModelColor,
                "BASE",
                2,
                -8,
            )

            for predIndex, pred in enumerate(currentBoxes):
                isRecoveredBool = bool(pred.get("recovered", False))

                if isRecoveredBool and predIndex in currentMatchedPredIndexesSet:
                    colorTuple = correctRestorationColor
                    labelStr = "RESTORE OK"
                    thicknessInt = 3
                    labelYOffsetInt = 14
                elif isRecoveredBool:
                    colorTuple = wrongRestorationColor
                    labelStr = "RESTORE WRONG"
                    thicknessInt = 3
                    labelYOffsetInt = 14
                else:
                    colorTuple = currentModelColor
                    labelStr = "CURRENT"
                    thicknessInt = 2
                    labelYOffsetInt = 14

                self._drawSingleBox(
                    frame,
                    pred,
                    width,
                    height,
                    colorTuple,
                    labelStr,
                    thicknessInt,
                    labelYOffsetInt,
                )

            fpsValue = fpsMap.get((videoName, frameId), 0.0)
            self._drawFpsOverlay(frame, fpsValue)
            self._drawComparationLegend(frame, videoName, frameId)
            writer.write(frame)

        writer.release()
        print(f"[PredictionVisualizer] Wrote {outputPath.name}")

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
        if "xCenter" in box:
            xCenter = box["xCenter"]
            yCenter = box["yCenter"]
            width = box["width"]
            height = box["height"]
        else:
            xCenter, yCenter, width, height = box

        x1Val = int(round((xCenter - width / 2.0) * frameWidth))
        y1Val = int(round((yCenter - height / 2.0) * frameHeight))
        x2Val = int(round((xCenter + width / 2.0) * frameWidth))
        y2Val = int(round((yCenter + height / 2.0) * frameHeight))

        x1Val = max(0, min(frameWidth - 1, x1Val))
        y1Val = max(0, min(frameHeight - 1, y1Val))
        x2Val = max(0, min(frameWidth - 1, x2Val))
        y2Val = max(0, min(frameHeight - 1, y2Val))

        return x1Val, y1Val, x2Val, y2Val

    def _resolveVideoNames(self, selectedVideoNamesList):
        if selectedVideoNamesList:
            return list(selectedVideoNamesList)

        videoNamesSet = set()

        if self.frameDir.exists():
            videoNamesSet.update(path.name for path in self.frameDir.iterdir() if path.is_dir())

        if self.groundTruthLabelDir.exists():
            videoNamesSet.update(
                path.name for path in self.groundTruthLabelDir.iterdir() if path.is_dir()
            )

        return sorted(videoNamesSet)

    def _drawBoxes(
        self,
        frame,
        boxesList,
        frameWidth,
        frameHeight,
        colorTuple,
        labelPrefixStr,
        thicknessInt,
        labelYOffsetInt=0,
    ):
        for box in boxesList:
            self._drawSingleBox(
                frame,
                box,
                frameWidth,
                frameHeight,
                colorTuple,
                labelPrefixStr,
                thicknessInt,
                labelYOffsetInt,
            )

    def _drawSingleBox(
        self,
        frame,
        box,
        frameWidth,
        frameHeight,
        colorTuple,
        labelStr,
        thicknessInt,
        labelYOffsetInt=0,
    ):
        x1Val, y1Val, x2Val, y2Val = self._yoloToXyxyPixel(
            box,
            frameWidth,
            frameHeight,
        )

        cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), colorTuple, thicknessInt)

        confidenceValue = box.get("confidence")
        if confidenceValue is not None:
            textStr = f"{labelStr} {confidenceValue:.2f}"
        else:
            textStr = labelStr

        cv2.putText(
            frame,
            textStr,
            (x1Val, max(0, y1Val - 6 + labelYOffsetInt)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colorTuple,
            1,
            cv2.LINE_AA,
        )

    def _drawComparationLegend(self, frame, videoName, frameId):
        legendItemsList = [
            ("Correct prediction", (255, 0, 255)),
            ("Base model prediction", (0, 165, 255)),
            ("Current filter/model", (255, 0, 0)),
            ("Correct restoration", (0, 255, 0)),
            ("Wrong restoration", (0, 0, 255)),
        ]

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        padding = 8
        lineHeight = 20
        maxTextWidth = 0

        for textStr, _ in legendItemsList:
            textSize, _ = cv2.getTextSize(textStr, font, scale, thickness)
            maxTextWidth = max(maxTextWidth, textSize[0])

        headerText = f"{videoName} | {frameId}"
        headerSize, _ = cv2.getTextSize(headerText, font, scale, thickness)
        boxWidth = max(maxTextWidth + 42, headerSize[0] + 2 * padding)
        boxHeight = padding * 2 + lineHeight * (len(legendItemsList) + 1)

        x1Val = padding
        y1Val = padding
        x2Val = x1Val + boxWidth
        y2Val = y1Val + boxHeight

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1Val, y1Val), (x2Val, y2Val), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        yTextVal = y1Val + padding + 13

        cv2.putText(
            frame,
            headerText,
            (x1Val + padding, yTextVal),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        for labelText, colorTuple in legendItemsList:
            yTextVal += lineHeight

            cv2.rectangle(
                frame,
                (x1Val + padding, yTextVal - 11),
                (x1Val + padding + 20, yTextVal - 1),
                colorTuple,
                -1,
            )

            cv2.putText(
                frame,
                labelText,
                (x1Val + padding + 28, yTextVal),
                font,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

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

    def _buildFpsMap(self, fpsRowsList):
        fpsMap = {}
        for row in fpsRowsList:
            if isinstance(row, dict):
                videoName = row.get("videoName") or row.get("video_name")
                frameId = row.get("frameId") or row.get("frame_id")
                fpsValue = row.get("fps", 0.0)
            else:
                videoName = row.videoName
                frameId = row.frameId
                fpsValue = row.fps

            if videoName is None or frameId is None:
                continue

            fpsMap[(str(videoName), str(frameId))] = float(fpsValue)
        return fpsMap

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
