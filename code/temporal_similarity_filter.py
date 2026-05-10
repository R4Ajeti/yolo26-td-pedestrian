import cv2
import numpy as np


class TemporalSimilarityFilter:
    def __init__(
        self,
        similarityMethod="ssim",
        similarityThreshold=0.95,
        pixelDifferenceThreshold=0.05,
        featureSimilarityThreshold=0.90,
        resizeWidthInt=320,
    ):
        self.similarityMethod = str(similarityMethod).lower()
        self.similarityThreshold = float(similarityThreshold)
        self.pixelDifferenceThreshold = float(pixelDifferenceThreshold)
        self.featureSimilarityThreshold = float(featureSimilarityThreshold)
        self.resizeWidthInt = int(resizeWidthInt) if resizeWidthInt else None

    def compareFrames(self, prevFrame, currentFrame):
        method = self.similarityMethod
        if method == "ssim":
            score = self._computeSsim(prevFrame, currentFrame)
            threshold = self.similarityThreshold
            shouldSkip = score > threshold
        elif method == "pixel":
            score = self._computePixelDifference(prevFrame, currentFrame)
            threshold = self.pixelDifferenceThreshold
            shouldSkip = score < threshold
        elif method == "feature":
            score = self._computeHistogramSimilarity(prevFrame, currentFrame)
            threshold = self.featureSimilarityThreshold
            shouldSkip = score > threshold
        else:
            raise ValueError(f"Unsupported similarity method: {method}")

        return score, threshold, shouldSkip

    def getActiveThreshold(self):
        method = self.similarityMethod
        if method == "ssim":
            return self.similarityThreshold
        if method == "pixel":
            return self.pixelDifferenceThreshold
        return self.featureSimilarityThreshold

    def _prepareGray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.resizeWidthInt and gray.shape[1] > self.resizeWidthInt:
            scale = self.resizeWidthInt / float(gray.shape[1])
            newHeight = max(1, int(gray.shape[0] * scale))
            gray = cv2.resize(gray, (self.resizeWidthInt, newHeight))
        return gray

    def _computeSsim(self, prevFrame, currentFrame):
        grayA = self._prepareGray(prevFrame).astype(np.float32)
        grayB = self._prepareGray(currentFrame).astype(np.float32)

        if grayA.shape != grayB.shape:
            grayB = cv2.resize(grayB, (grayA.shape[1], grayA.shape[0]))

        meanA = float(np.mean(grayA))
        meanB = float(np.mean(grayB))
        varA = float(np.var(grayA))
        varB = float(np.var(grayB))
        covAB = float(np.mean((grayA - meanA) * (grayB - meanB)))

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        numerator = (2 * meanA * meanB + c1) * (2 * covAB + c2)
        denominator = (meanA**2 + meanB**2 + c1) * (varA + varB + c2)

        if denominator == 0:
            return 0.0

        return float(numerator / denominator)

    def _computePixelDifference(self, prevFrame, currentFrame):
        grayA = self._prepareGray(prevFrame).astype(np.float32)
        grayB = self._prepareGray(currentFrame).astype(np.float32)

        if grayA.shape != grayB.shape:
            grayB = cv2.resize(grayB, (grayA.shape[1], grayA.shape[0]))

        diff = np.mean(np.abs(grayA - grayB)) / 255.0
        return float(diff)

    def _computeHistogramSimilarity(self, prevFrame, currentFrame):
        grayA = self._prepareGray(prevFrame)
        grayB = self._prepareGray(currentFrame)

        if grayA.shape != grayB.shape:
            grayB = cv2.resize(grayB, (grayA.shape[1], grayA.shape[0]))

        histA = cv2.calcHist([grayA], [0], None, [64], [0, 256])
        histB = cv2.calcHist([grayB], [0], None, [64], [0, 256])
        histA = cv2.normalize(histA, histA).flatten()
        histB = cv2.normalize(histB, histB).flatten()

        similarity = cv2.compareHist(histA, histB, cv2.HISTCMP_CORREL)
        similarity = (similarity + 1.0) / 2.0
        return float(similarity)
