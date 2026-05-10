from dataclasses import dataclass
from pathlib import Path


@dataclass
class DetectionBox:
    classId: int
    xCenter: float
    yCenter: float
    width: float
    height: float
    confidence: float | None = None


class DetectionEvaluator:
    def __init__(self, iouThreshold=0.50):
        self.iouThreshold = float(iouThreshold)

    def evaluateFrame(self, groundTruthBoxesList, predictionBoxesList):
        matches, unmatchedPred, unmatchedGt = self._matchBoxes(
            groundTruthBoxesList,
            predictionBoxesList,
            self.iouThreshold,
        )

        tpCount = len(matches)
        fpCount = len(unmatchedPred)
        fnCount = len(unmatchedGt)
        precision = self._safeDivide(tpCount, tpCount + fpCount)
        recall = self._safeDivide(tpCount, tpCount + fnCount)
        f1Score = self._safeDivide(2 * precision * recall, precision + recall)

        averageIou = 0.0
        if matches:
            averageIou = sum(match["iou"] for match in matches) / len(matches)

        return {
            "tp": tpCount,
            "fp": fpCount,
            "fn": fnCount,
            "precision": precision,
            "recall": recall,
            "f1": f1Score,
            "averageIou": averageIou,
            "matches": matches,
        }

    def evaluateVideo(self, videoName, groundTruthDir, predictionDir):
        groundTruthDir = Path(groundTruthDir)
        predictionDir = Path(predictionDir)

        gtVideoDir = groundTruthDir / videoName
        predVideoDir = predictionDir / videoName

        gtFrameIds = self._collectFrameIds(gtVideoDir)
        predFrameIds = self._collectFrameIds(predVideoDir)
        frameIds = sorted(set(gtFrameIds + predFrameIds))

        frameRows = []
        totalTp = 0
        totalFp = 0
        totalFn = 0
        totalGt = 0
        totalPred = 0
        matchedIous = []

        predictionsAll = []
        groundTruthAll = []

        for frameId in frameIds:
            gtBoxes = self._loadLabelFile(gtVideoDir / f"{frameId}.txt", False)
            predBoxes = self._loadLabelFile(predVideoDir / f"{frameId}.txt", True)

            result = self.evaluateFrame(gtBoxes, predBoxes)
            tpCount = result["tp"]
            fpCount = result["fp"]
            fnCount = result["fn"]

            totalTp += tpCount
            totalFp += fpCount
            totalFn += fnCount
            totalGt += len(gtBoxes)
            totalPred += len(predBoxes)

            for match in result["matches"]:
                matchedIous.append(match["iou"])

            frameRows.append(
                {
                    "videoName": videoName,
                    "frameId": frameId,
                    "gtCount": len(gtBoxes),
                    "predCount": len(predBoxes),
                    "tp": tpCount,
                    "fp": fpCount,
                    "fn": fnCount,
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "f1": result["f1"],
                    "averageIou": result["averageIou"],
                }
            )

            for pred in predBoxes:
                predictionsAll.append(
                    {
                        "frameId": frameId,
                        "classId": pred.classId,
                        "confidence": pred.confidence if pred.confidence is not None else 1.0,
                        "bboxXyxy": self._yoloToXyxy(pred),
                    }
                )

            for gt in gtBoxes:
                groundTruthAll.append(
                    {
                        "frameId": frameId,
                        "classId": gt.classId,
                        "bboxXyxy": self._yoloToXyxy(gt),
                    }
                )

        map50 = self._computeMap(predictionsAll, groundTruthAll, [0.50])
        map5095 = self._computeMap(
            predictionsAll,
            groundTruthAll,
            [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        )

        averageIou = sum(matchedIous) / len(matchedIous) if matchedIous else 0.0
        precision = self._safeDivide(totalTp, totalTp + totalFp)
        recall = self._safeDivide(totalTp, totalTp + totalFn)
        f1Score = self._safeDivide(2 * precision * recall, precision + recall)

        metrics = {
            "videoName": videoName,
            "totalFrames": len(frameIds),
            "gtBoxes": totalGt,
            "predBoxes": totalPred,
            "tp": totalTp,
            "fp": totalFp,
            "fn": totalFn,
            "precision": precision,
            "recall": recall,
            "f1": f1Score,
            "map50": map50,
            "map5095": map5095,
            "averageIou": averageIou,
        }

        return {
            "frameRows": frameRows,
            "metrics": metrics,
            "predictions": predictionsAll,
            "groundTruths": groundTruthAll,
        }

    def evaluateDataset(self, groundTruthLabelDir, predictionLabelDir):
        groundTruthLabelDir = Path(groundTruthLabelDir)
        predictionLabelDir = Path(predictionLabelDir)

        gtVideos = self._collectVideoNames(groundTruthLabelDir)
        predVideos = self._collectVideoNames(predictionLabelDir)
        videoNames = sorted(set(gtVideos + predVideos))

        allFrameRows = []
        videoMetrics = []
        predictionsAll = []
        groundTruthAll = []

        for videoName in videoNames:
            result = self.evaluateVideo(videoName, groundTruthLabelDir, predictionLabelDir)
            allFrameRows.extend(result["frameRows"])
            videoMetrics.append(result["metrics"])
            predictionsAll.extend(result["predictions"])
            groundTruthAll.extend(result["groundTruths"])

        totalTp = sum(metric["tp"] for metric in videoMetrics)
        totalFp = sum(metric["fp"] for metric in videoMetrics)
        totalFn = sum(metric["fn"] for metric in videoMetrics)
        totalGt = sum(metric["gtBoxes"] for metric in videoMetrics)
        totalPred = sum(metric["predBoxes"] for metric in videoMetrics)

        averageIou = 0.0
        iouWeightedSum = 0.0
        iouMatchCount = 0
        for row in allFrameRows:
            if row["tp"] > 0 and row["averageIou"] > 0:
                iouWeightedSum += row["averageIou"] * row["tp"]
                iouMatchCount += row["tp"]
        if iouMatchCount > 0:
            averageIou = iouWeightedSum / iouMatchCount

        precision = self._safeDivide(totalTp, totalTp + totalFp)
        recall = self._safeDivide(totalTp, totalTp + totalFn)
        f1Score = self._safeDivide(2 * precision * recall, precision + recall)

        map50 = self._computeMap(predictionsAll, groundTruthAll, [0.50])
        map5095 = self._computeMap(
            predictionsAll,
            groundTruthAll,
            [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        )

        overall = {
            "totalFrames": len(allFrameRows),
            "gtBoxes": totalGt,
            "predBoxes": totalPred,
            "tp": totalTp,
            "fp": totalFp,
            "fn": totalFn,
            "precision": precision,
            "recall": recall,
            "f1": f1Score,
            "map50": map50,
            "map5095": map5095,
            "averageIou": averageIou,
        }

        return {
            "frameRows": allFrameRows,
            "videoMetrics": videoMetrics,
            "overall": overall,
        }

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

                boxes.append(
                    DetectionBox(
                        classId=classId,
                        xCenter=xCenter,
                        yCenter=yCenter,
                        width=width,
                        height=height,
                        confidence=confidence,
                    )
                )

        return boxes

    def _collectVideoNames(self, labelDir):
        return [path.name for path in labelDir.iterdir() if path.is_dir()]

    def _collectFrameIds(self, frameDir):
        if not frameDir.exists():
            return []

        frameIds = []
        for path in frameDir.glob("*.txt"):
            frameIds.append(path.stem)
        return sorted(frameIds)

    def _matchBoxes(self, groundTruthBoxes, predictionBoxes, iouThreshold):
        if not groundTruthBoxes and not predictionBoxes:
            return [], [], []

        matches = []
        unmatchedPred = []
        unmatchedGt = list(range(len(groundTruthBoxes)))

        predIndices = list(range(len(predictionBoxes)))
        predIndices.sort(
            key=lambda idx: predictionBoxes[idx].confidence
            if predictionBoxes[idx].confidence is not None
            else 1.0,
            reverse=True,
        )

        for predIdx in predIndices:
            pred = predictionBoxes[predIdx]
            bestIou = 0.0
            bestGtIdx = None
            for gtIdx in unmatchedGt:
                gt = groundTruthBoxes[gtIdx]
                if gt.classId != pred.classId:
                    continue

                iou = self._computeIou(self._yoloToXyxy(gt), self._yoloToXyxy(pred))
                if iou > bestIou:
                    bestIou = iou
                    bestGtIdx = gtIdx

            if bestGtIdx is not None and bestIou >= iouThreshold:
                matches.append({"predIndex": predIdx, "gtIndex": bestGtIdx, "iou": bestIou})
                unmatchedGt.remove(bestGtIdx)
            else:
                unmatchedPred.append(predIdx)

        return matches, unmatchedPred, unmatchedGt

    def _computeMap(self, predictionsAll, groundTruthAll, thresholds):
        apValues = []
        for threshold in thresholds:
            apValues.append(
                self._computeAveragePrecision(predictionsAll, groundTruthAll, threshold)
            )

        if not apValues:
            return 0.0
        return sum(apValues) / len(apValues)

    def _computeAveragePrecision(self, predictionsAll, groundTruthAll, iouThreshold):
        if not groundTruthAll:
            return 0.0

        filteredPreds = [pred for pred in predictionsAll if pred["classId"] == 0]
        filteredGts = [gt for gt in groundTruthAll if gt["classId"] == 0]

        if not filteredGts:
            return 0.0

        gtByFrame = {}
        for gt in filteredGts:
            key = gt["frameId"]
            gtByFrame.setdefault(key, []).append(
                {
                    "bboxXyxy": gt["bboxXyxy"],
                    "matched": False,
                }
            )

        filteredPreds.sort(key=lambda pred: pred["confidence"], reverse=True)

        tpList = []
        fpList = []
        for pred in filteredPreds:
            gtList = gtByFrame.get(pred["frameId"], [])
            bestIou = 0.0
            bestGt = None
            for gt in gtList:
                if gt["matched"]:
                    continue
                iou = self._computeIou(pred["bboxXyxy"], gt["bboxXyxy"])
                if iou > bestIou:
                    bestIou = iou
                    bestGt = gt

            if bestGt is not None and bestIou >= iouThreshold:
                bestGt["matched"] = True
                tpList.append(1)
                fpList.append(0)
            else:
                tpList.append(0)
                fpList.append(1)

        if not tpList:
            return 0.0

        cumTp = 0
        cumFp = 0
        precisions = []
        recalls = []
        totalGt = len(filteredGts)

        for tpVal, fpVal in zip(tpList, fpList):
            cumTp += tpVal
            cumFp += fpVal
            precision = self._safeDivide(cumTp, cumTp + cumFp)
            recall = self._safeDivide(cumTp, totalGt)
            precisions.append(precision)
            recalls.append(recall)

        ap = 0.0
        for step in range(101):
            recallThreshold = step / 100.0
            precisionAtRecall = [
                prec for prec, rec in zip(precisions, recalls) if rec >= recallThreshold
            ]
            ap += max(precisionAtRecall) if precisionAtRecall else 0.0

        ap = ap / 101.0
        return ap

    def _yoloToXyxy(self, box):
        x1Val = box.xCenter - box.width / 2.0
        y1Val = box.yCenter - box.height / 2.0
        x2Val = box.xCenter + box.width / 2.0
        y2Val = box.yCenter + box.height / 2.0

        x1Val = max(0.0, min(1.0, x1Val))
        y1Val = max(0.0, min(1.0, y1Val))
        x2Val = max(0.0, min(1.0, x2Val))
        y2Val = max(0.0, min(1.0, y2Val))

        return [x1Val, y1Val, x2Val, y2Val]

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

    def _safeDivide(self, numerator, denominator):
        if denominator == 0:
            return 0.0
        return numerator / denominator
