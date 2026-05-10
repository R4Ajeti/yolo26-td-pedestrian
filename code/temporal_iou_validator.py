from statistics import median

class TemporalIouValidator:
    def __init__(
        self,
        temporalIouThreshold=0.50,
        recoveredConfidence=0.50,
        recoveryConfidencePenalty=0.30,
        unstableRemovalConfidenceThreshold=0.20,
        enableTemporalRecovery=True,
        enableUnstableRemoval=True,
        contextWindowInt=1,
        recoveryOverlapThreshold=0.0,
        maxRecoveredConfidence=0.95,
        adaptiveIouMinThreshold=0.12,
        localMotionEnabled=True,
        localMotionRadiusMultiplier=8.0,
        localMotionMinNeighbors=1,
        localMotionBlend=0.50,
    ):
        self.temporalIouThreshold = float(temporalIouThreshold)
        self.recoveredConfidence = float(recoveredConfidence)
        self.recoveryConfidencePenalty = max(0.0, float(recoveryConfidencePenalty))
        self.unstableRemovalConfidenceThreshold = float(unstableRemovalConfidenceThreshold)
        self.enableTemporalRecovery = bool(enableTemporalRecovery)
        self.enableUnstableRemoval = bool(enableUnstableRemoval)
        self.contextWindowInt = max(1, int(contextWindowInt))
        self.recoveryOverlapThreshold = max(0.0, float(recoveryOverlapThreshold))
        self.maxRecoveredConfidence = max(
            self.recoveredConfidence,
            float(maxRecoveredConfidence),
        )
        self.adaptiveIouMinThreshold = max(0.0, float(adaptiveIouMinThreshold))
        self.localMotionEnabled = bool(localMotionEnabled)
        self.localMotionRadiusMultiplier = float(localMotionRadiusMultiplier)
        self.localMotionMinNeighbors = max(1, int(localMotionMinNeighbors))
        self.localMotionBlend = min(1.0, max(0.0, float(localMotionBlend)))

    def validateVideo(self, framePredictions, frameIds):
        validated = {}
        temporalRows = []
        removedUnstableTotal = 0
        recoveredTotal = 0

        for idx, frameId in enumerate(frameIds):
            current = framePredictions.get(frameId, [])
            previous = self._getNeighborPredictions(
                framePredictions=framePredictions,
                frameIds=frameIds,
                frameIndexInt=idx,
                directionInt=-1,
            )
            nextFrame = self._getNeighborPredictions(
                framePredictions=framePredictions,
                frameIds=frameIds,
                frameIndexInt=idx,
                directionInt=1,
            )

            originalCount = len(current)
            filtered = []

            if idx == 0 or idx == len(frameIds) - 1:
                filtered = list(current)
            elif not previous or not nextFrame:
                filtered = list(current)
            else:
                filtered = self._softFilterUnstableDetections(current, previous, nextFrame)

            removedCount = originalCount - len(filtered)
            removedUnstableTotal += max(0, removedCount)

            recovered = []
            if self.enableTemporalRecovery and previous and nextFrame:
                recovered = self._recoverMissing(filtered, previous, nextFrame)

            recoveredCount = len(recovered)
            recoveredTotal += recoveredCount

            finalPreds = list(filtered) + recovered
            validated[frameId] = finalPreds

            temporalRows.append(
                {
                    "frame_id": frameId,
                    "original_pred_count": originalCount,
                    "filtered_pred_count": len(filtered),
                    "recovered_pred_count": recoveredCount,
                    "removed_unstable_count": max(0, removedCount),
                }
            )

        return {
            "predictions": validated,
            "temporalRows": temporalRows,
            "removedUnstableCount": removedUnstableTotal,
            "recoveredCount": recoveredTotal,
        }

    def _getNeighborPredictions(self, framePredictions, frameIds, frameIndexInt, directionInt):
        neighborPredictionsList = []

        for offsetInt in range(1, self.contextWindowInt + 1):
            neighborIndexInt = frameIndexInt + (directionInt * offsetInt)
            if neighborIndexInt < 0 or neighborIndexInt >= len(frameIds):
                continue

            neighborFrameId = frameIds[neighborIndexInt]
            for predictionDict in framePredictions.get(neighborFrameId, []):
                neighborPredictionDict = dict(predictionDict)
                neighborPredictionDict["_temporalDistanceInt"] = offsetInt
                neighborPredictionsList.append(neighborPredictionDict)

        return neighborPredictionsList

    def _softFilterUnstableDetections(self, current, previous, nextFrame):
        if not self.enableUnstableRemoval:
            return list(current)

        filtered = []
        for pred in current:
            _, prevCandidate, bestPrev = self._findBestCandidate(pred, previous)
            _, nextCandidate, bestNext = self._findBestCandidate(pred, nextFrame)

            prevThreshold = self._getAdaptiveIouThreshold(pred, prevCandidate)
            nextThreshold = self._getAdaptiveIouThreshold(pred, nextCandidate)

            hasPreviousMatch = prevCandidate is not None and bestPrev >= prevThreshold
            hasNextMatch = nextCandidate is not None and bestNext >= nextThreshold
            confidence = float(pred.get("confidence", 1.0))

            shouldRemove = (
                confidence < self.unstableRemovalConfidenceThreshold
                and not hasPreviousMatch
                and not hasNextMatch
            )

            if not shouldRemove:
                filtered.append(pred)

        return filtered

    def _recoverMissing(self, filtered, previous, nextFrame):
        recovered = []
        matchedNext = set()

        for prevIdx, prevPred in enumerate(previous):
            bestNextIdx, nextPred, bestNextIou = self._findBestCandidate(
                prevPred,
                nextFrame,
                usedIndexSet=matchedNext,
            )

            if nextPred is None:
                continue

            pairThreshold = self._getAdaptiveIouThreshold(prevPred, nextPred)
            if bestNextIou < pairThreshold:
                continue

            supportDistanceInt = max(
                int(prevPred.get("_temporalDistanceInt", 1)),
                int(nextPred.get("_temporalDistanceInt", 1)),
            )
            dynamicRecoveredConfidence = self._calculateDynamicRecoveredConfidence(
                supportDistanceInt
            )
            supportConfidence = min(
                self._safeConfidence(prevPred),
                self._safeConfidence(nextPred),
            )

            if supportConfidence < dynamicRecoveredConfidence:
                continue

            recoveredBoxYolo = self._buildRecoveredBox(
                prevPred=prevPred,
                nextPred=nextPred,
                previous=previous,
                nextFrame=nextFrame,
            )

            recoveredPred = {
                "classId": prevPred["classId"],
                "bboxYolo": recoveredBoxYolo,
                "confidence": dynamicRecoveredConfidence,
                "recovered": True,
                "recoveryDistance": supportDistanceInt,
                "recoverySupportConfidence": supportConfidence,
            }

            hasMatchInCurrent = False
            for currentPred in filtered:
                if currentPred["classId"] != recoveredPred["classId"]:
                    continue

                iou = self._computeIou(
                    self._yoloToXyxy(recoveredPred),
                    self._yoloToXyxy(currentPred),
                )
                currentThreshold = self._getAdaptiveIouThreshold(
                    recoveredPred,
                    currentPred,
                )
                if iou >= currentThreshold:
                    hasMatchInCurrent = True
                    break

            if hasMatchInCurrent:
                continue

            if self._hasOverlappingDetection(filtered, recoveredPred):
                continue

            if self._hasOverlappingDetection(recovered, recoveredPred):
                continue

            matchedNext.add(bestNextIdx)
            recovered.append(recoveredPred)

        return recovered

    def _calculateDynamicRecoveredConfidence(self, supportDistanceInt):
        distanceRatio = min(
            1.0,
            max(0.0, float(supportDistanceInt) / float(self.contextWindowInt)),
        )

        return min(
            self.maxRecoveredConfidence,
            self.recoveredConfidence + distanceRatio * self.recoveryConfidencePenalty,
        )

    def _safeConfidence(self, pred):
        confidenceValue = pred.get("confidence", 0.0)
        if confidenceValue is None:
            return 0.0
        return float(confidenceValue)

    def _findBestCandidate(self, pred, candidates, usedIndexSet=None):
        bestIou = 0.0
        bestIdx = None
        bestCandidate = None

        for idx, candidate in enumerate(candidates):
            if usedIndexSet is not None and idx in usedIndexSet:
                continue
            if pred["classId"] != candidate["classId"]:
                continue

            iou = self._computeIou(self._yoloToXyxy(pred), self._yoloToXyxy(candidate))
            if iou > bestIou:
                bestIou = iou
                bestIdx = idx
                bestCandidate = candidate

        return bestIdx, bestCandidate, bestIou

    def _getAdaptiveIouThreshold(self, predA, predB):
        if predA is None or predB is None:
            return self.temporalIouThreshold

        widthA = float(predA["bboxYolo"][2])
        heightA = float(predA["bboxYolo"][3])
        widthB = float(predB["bboxYolo"][2])
        heightB = float(predB["bboxYolo"][3])

        avgWidth = (widthA + widthB) / 2.0
        avgHeight = (heightA + heightB) / 2.0
        avgArea = max(1e-6, avgWidth * avgHeight)
        areaFactor = min(1.0, avgArea / 0.02)

        return max(
            self.adaptiveIouMinThreshold,
            self.temporalIouThreshold * (0.35 + (0.65 * areaFactor)),
        )

    def _buildRecoveredBox(self, prevPred, nextPred, previous, nextFrame):
        prevBox = list(prevPred["bboxYolo"])
        nextBox = list(nextPred["bboxYolo"])

        prevDistance = max(1, int(prevPred.get("_temporalDistanceInt", 1)))
        nextDistance = max(1, int(nextPred.get("_temporalDistanceInt", 1)))
        interpolationRatio = float(prevDistance) / float(prevDistance + nextDistance)

        objectDx = float(nextBox[0]) - float(prevBox[0])
        objectDy = float(nextBox[1]) - float(prevBox[1])

        motionDx = objectDx
        motionDy = objectDy

        if self.localMotionEnabled:
            localMotion = self._estimateLocalMotion(prevPred, previous, nextFrame)
            if localMotion is not None:
                localDx, localDy = localMotion
                motionDx = ((1.0 - self.localMotionBlend) * objectDx) + (
                    self.localMotionBlend * localDx
                )
                motionDy = ((1.0 - self.localMotionBlend) * objectDy) + (
                    self.localMotionBlend * localDy
                )

        xCenter = float(prevBox[0]) + (motionDx * interpolationRatio)
        yCenter = float(prevBox[1]) + (motionDy * interpolationRatio)
        width = ((1.0 - interpolationRatio) * float(prevBox[2])) + (
            interpolationRatio * float(nextBox[2])
        )
        height = ((1.0 - interpolationRatio) * float(prevBox[3])) + (
            interpolationRatio * float(nextBox[3])
        )

        width = max(1e-6, min(1.0, width))
        height = max(1e-6, min(1.0, height))
        xCenter = max(width / 2.0, min(1.0 - width / 2.0, xCenter))
        yCenter = max(height / 2.0, min(1.0 - height / 2.0, yCenter))

        return [xCenter, yCenter, width, height]

    def _estimateLocalMotion(self, referencePred, previous, nextFrame):
        refWidth = float(referencePred["bboxYolo"][2])
        refHeight = float(referencePred["bboxYolo"][3])
        contextRadius = max(refWidth, refHeight) * self.localMotionRadiusMultiplier

        dxValues = []
        dyValues = []
        usedNext = set()

        for prevIdx, prevNeighbor in enumerate(previous):
            if prevNeighbor["classId"] != referencePred["classId"]:
                continue

            if self._centerDistance(referencePred, prevNeighbor) > contextRadius:
                continue

            bestIdx = None
            bestScore = None

            for nextIdx, nextNeighbor in enumerate(nextFrame):
                if nextIdx in usedNext:
                    continue
                if nextNeighbor["classId"] != prevNeighbor["classId"]:
                    continue
                if self._centerDistance(referencePred, nextNeighbor) > (
                    contextRadius * 1.5
                ):
                    continue

                widthRatio = min(
                    float(prevNeighbor["bboxYolo"][2]),
                    float(nextNeighbor["bboxYolo"][2]),
                ) / max(
                    float(prevNeighbor["bboxYolo"][2]),
                    float(nextNeighbor["bboxYolo"][2]),
                    1e-6,
                )
                heightRatio = min(
                    float(prevNeighbor["bboxYolo"][3]),
                    float(nextNeighbor["bboxYolo"][3]),
                ) / max(
                    float(prevNeighbor["bboxYolo"][3]),
                    float(nextNeighbor["bboxYolo"][3]),
                    1e-6,
                )

                if widthRatio < 0.50 or heightRatio < 0.50:
                    continue

                centerDistance = self._centerDistance(prevNeighbor, nextNeighbor)
                if bestScore is None or centerDistance < bestScore:
                    bestScore = centerDistance
                    bestIdx = nextIdx

            if bestIdx is None:
                continue

            usedNext.add(bestIdx)
            prevCenterX = float(prevNeighbor["bboxYolo"][0])
            prevCenterY = float(prevNeighbor["bboxYolo"][1])
            nextCenterX = float(nextFrame[bestIdx]["bboxYolo"][0])
            nextCenterY = float(nextFrame[bestIdx]["bboxYolo"][1])

            dxValues.append(nextCenterX - prevCenterX)
            dyValues.append(nextCenterY - prevCenterY)

        if len(dxValues) < self.localMotionMinNeighbors:
            return None

        return median(dxValues), median(dyValues)

    def _centerDistance(self, predA, predB):
        centerAx = float(predA["bboxYolo"][0])
        centerAy = float(predA["bboxYolo"][1])
        centerBx = float(predB["bboxYolo"][0])
        centerBy = float(predB["bboxYolo"][1])

        dx = centerAx - centerBx
        dy = centerAy - centerBy
        return (dx * dx + dy * dy) ** 0.5


        return min(
            self.maxRecoveredConfidence,
            self.recoveredConfidence + distanceRatio * self.recoveryConfidencePenalty,
        )

    def _hasOverlappingDetection(self, existingPredictions, candidatePred):
        candidateBox = self._yoloToXyxy(candidatePred)

        for existingPred in existingPredictions:
            if existingPred["classId"] != candidatePred["classId"]:
                continue

            existingBox = self._yoloToXyxy(existingPred)
            iou = self._computeIou(candidateBox, existingBox)
            overlapThreshold = self._getAdaptiveIouThreshold(candidatePred, existingPred)

            if iou > max(self.recoveryOverlapThreshold, overlapThreshold):
                return True

        return False

    def _bestIou(self, pred, candidates):
        bestIou = 0.0
        for candidate in candidates:
            if pred["classId"] != candidate["classId"]:
                continue
            iou = self._computeIou(self._yoloToXyxy(pred), self._yoloToXyxy(candidate))
            if iou > bestIou:
                bestIou = iou
        return bestIou

    def _yoloToXyxy(self, pred):
        xCenter, yCenter, width, height = pred["bboxYolo"]
        x1Val = xCenter - width / 2.0
        y1Val = yCenter - height / 2.0
        x2Val = xCenter + width / 2.0
        y2Val = yCenter + height / 2.0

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
