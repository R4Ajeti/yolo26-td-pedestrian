from dataclasses import dataclass
from pathlib import Path
import time

import cv2


try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "ultralytics is required for YOLO inference. Install it in your environment."
    ) from exc


@dataclass
class InferenceTiming:
    preprocessTimeMs: float
    inferenceTimeMs: float
    postprocessTimeMs: float
    totalTimeMs: float
    fps: float


class Yolo26InferenceRunner:
    def __init__(self, modelPath, confidenceThreshold, imageSizeInt=640):
        self.modelPath = Path(modelPath)
        self.confidenceThreshold = float(confidenceThreshold)
        self.imageSizeInt = int(imageSizeInt)
        self.model = self._loadModel()

    def runOnFrame(self, framePath):
        framePath = Path(framePath)
        if not framePath.exists():
            raise FileNotFoundError(f"Frame not found: {framePath}")

        startTotal = time.perf_counter()
        frame = cv2.imread(str(framePath))
        if frame is None:
            raise RuntimeError(f"Failed to read frame: {framePath}")

        frameHeight, frameWidth = frame.shape[:2]
        startInference = time.perf_counter()

        results = self.model.predict(
            source=frame,
            imgsz=self.imageSizeInt,
            conf=self.confidenceThreshold,
            verbose=False,
        )

        endInference = time.perf_counter()
        predictions = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy()

            for idx in range(xyxy.shape[0]):
                x1Val, y1Val, x2Val, y2Val = xyxy[idx]
                x1Val = max(0.0, min(x1Val, frameWidth - 1))
                y1Val = max(0.0, min(y1Val, frameHeight - 1))
                x2Val = max(0.0, min(x2Val, frameWidth - 1))
                y2Val = max(0.0, min(y2Val, frameHeight - 1))

                boxWidth = max(0.0, x2Val - x1Val)
                boxHeight = max(0.0, y2Val - y1Val)
                if boxWidth == 0.0 or boxHeight == 0.0:
                    continue

                xCenter = (x1Val + x2Val) / 2.0 / frameWidth
                yCenter = (y1Val + y2Val) / 2.0 / frameHeight
                widthNorm = boxWidth / frameWidth
                heightNorm = boxHeight / frameHeight

                predictions.append(
                    {
                        "classId": int(classes[idx]),
                        "bboxYolo": [xCenter, yCenter, widthNorm, heightNorm],
                        "confidence": float(confs[idx]),
                        "bboxXyxy": [
                            float(x1Val),
                            float(y1Val),
                            float(x2Val),
                            float(y2Val),
                        ],
                    }
                )

        endTotal = time.perf_counter()
        preprocessTimeMs = (startInference - startTotal) * 1000.0
        inferenceTimeMs = (endInference - startInference) * 1000.0
        postprocessTimeMs = (endTotal - endInference) * 1000.0
        totalTimeMs = (endTotal - startTotal) * 1000.0
        fps = 1000.0 / totalTimeMs if totalTimeMs > 0 else 0.0

        timing = InferenceTiming(
            preprocessTimeMs=preprocessTimeMs,
            inferenceTimeMs=inferenceTimeMs,
            postprocessTimeMs=postprocessTimeMs,
            totalTimeMs=totalTimeMs,
            fps=fps,
        )

        return {
            "predictions": predictions,
            "timing": timing,
            "frameWidth": frameWidth,
            "frameHeight": frameHeight,
        }

    def runOnVideoFrames(self, frameFolderPath, outputLabelDir=None):
        frameFolderPath = Path(frameFolderPath)
        if not frameFolderPath.exists():
            raise FileNotFoundError(f"Frame folder not found: {frameFolderPath}")

        if outputLabelDir is not None:
            outputLabelDir = Path(outputLabelDir)
            outputLabelDir.mkdir(parents=True, exist_ok=True)

        framePaths = list(frameFolderPath.glob("*.jpg"))
        framePaths += list(frameFolderPath.glob("*.png"))
        framePaths = sorted(framePaths, key=lambda path: path.name)

        if not framePaths:
            raise FileNotFoundError(f"No frames found in {frameFolderPath}")

        results = []
        for framePath in framePaths:
            frameId = framePath.stem
            result = self.runOnFrame(framePath)
            predictions = result["predictions"]

            if outputLabelDir is not None:
                labelPath = outputLabelDir / f"{frameId}.txt"
                self._writePredictionLabel(labelPath, predictions)

            results.append(
                {
                    "frameId": frameId,
                    "predictions": predictions,
                    "timing": result["timing"],
                }
            )

        return results

    def _loadModel(self):
        if not self.modelPath.exists():
            raise FileNotFoundError(f"Model not found: {self.modelPath}")

        print(f"[Yolo26InferenceRunner] Loading model: {self.modelPath}")
        return YOLO(str(self.modelPath))

    def _writePredictionLabel(self, labelPath, predictions):
        with open(labelPath, "w", encoding="utf-8") as fileHandle:
            for pred in predictions:
                xCenter, yCenter, widthNorm, heightNorm = pred["bboxYolo"]
                confidence = pred["confidence"]
                classId = pred["classId"]
                line = (
                    f"{classId} {xCenter:.6f} {yCenter:.6f} {widthNorm:.6f} "
                    f"{heightNorm:.6f} {confidence:.4f}"
                )
                fileHandle.write(line + "\n")
