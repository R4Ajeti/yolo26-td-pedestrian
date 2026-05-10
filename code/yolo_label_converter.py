from pathlib import Path
import json

import cv2


class YoloLabelConverter:
    def __init__(self, datasetDir, outputDir):
        self.datasetDir = Path(datasetDir)
        self.outputDir = Path(outputDir)
        self.labelDir = self.outputDir / "label"
        self.frameDir = self.outputDir / "frame"
        self.metadataDir = self.outputDir / "metadata"

    def convertDataset(self, parsedAnnotationDict):
        self.labelDir.mkdir(parents=True, exist_ok=True)
        self.frameDir.mkdir(parents=True, exist_ok=True)
        self.metadataDir.mkdir(parents=True, exist_ok=True)

        self._writeClassNames()

        annotationJson = {}
        for videoName, videoData in parsedAnnotationDict.items():
            videoPath = self.datasetDir / f"{videoName}.mp4"
            if not videoPath.exists():
                print(f"[YoloLabelConverter] Missing video: {videoPath.name}")
                continue

            cap = cv2.VideoCapture(str(videoPath))
            if not cap.isOpened():
                print(f"[YoloLabelConverter] Failed to open {videoPath.name}")
                continue

            frameWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frameHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            videoLabelDir = self.labelDir / videoName
            videoFrameDir = self.frameDir / videoName
            videoLabelDir.mkdir(parents=True, exist_ok=True)
            videoFrameDir.mkdir(parents=True, exist_ok=True)

            frames = videoData.get("frames", {})
            annotationSource = videoData.get("annotationSource", "unknown")

            annotationJson[videoName] = {
                "frame_width": frameWidth,
                "frame_height": frameHeight,
                "fps": fps,
                "frame_count": frameCount,
                "annotation_source": annotationSource,
                "frames": {},
            }

            frameIndex = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frameIndex += 1
                frameIdStr = f"{frameIndex:06d}"

                framePath = videoFrameDir / f"{frameIdStr}.jpg"
                cv2.imwrite(str(framePath), frame)

                labelPath = videoLabelDir / f"{frameIdStr}.txt"
                frameObjects = frames.get(frameIdStr, [])

                labelLines = []
                jsonObjects = []
                for obj in frameObjects:
                    bbox = obj.get("bboxXYXY", [])
                    yoloBox = self.convertBoxToYolo(bbox, frameWidth, frameHeight)
                    if yoloBox is None:
                        continue

                    xCenter, yCenter, boxWidth, boxHeight = yoloBox
                    labelLines.append(
                        f"0 {xCenter:.6f} {yCenter:.6f} {boxWidth:.6f} {boxHeight:.6f}"
                    )

                    jsonObjects.append(
                        {
                            "class_id": 0,
                            "class_name": "text",
                            "bbox_xyxy": [
                                float(bbox[0]),
                                float(bbox[1]),
                                float(bbox[2]),
                                float(bbox[3]),
                            ],
                            "bbox_yolo": [xCenter, yCenter, boxWidth, boxHeight],
                            "transcription": obj.get("transcription"),
                            "source": obj.get("source", annotationSource),
                        }
                    )

                with open(labelPath, "w", encoding="utf-8") as fileHandle:
                    if labelLines:
                        fileHandle.write("\n".join(labelLines))

                if jsonObjects:
                    annotationJson[videoName]["frames"][frameIdStr] = jsonObjects

            cap.release()

            print(f"[YoloLabelConverter] Converted {videoName}")

        annotationPath = self.metadataDir / "annotation.json"
        with open(annotationPath, "w", encoding="utf-8") as fileHandle:
            json.dump(annotationJson, fileHandle, indent=2, ensure_ascii=True)

        return annotationJson

    def convertBoxToYolo(self, bboxList, frameWidthInt, frameHeightInt):
        if not bboxList or len(bboxList) != 4:
            return None

        x1Val, y1Val, x2Val, y2Val = [float(value) for value in bboxList]

        x1Val = max(0.0, min(x1Val, frameWidthInt - 1))
        y1Val = max(0.0, min(y1Val, frameHeightInt - 1))
        x2Val = max(0.0, min(x2Val, frameWidthInt - 1))
        y2Val = max(0.0, min(y2Val, frameHeightInt - 1))

        if x2Val <= x1Val or y2Val <= y1Val:
            return None

        xCenter = (x1Val + x2Val) / 2.0 / frameWidthInt
        yCenter = (y1Val + y2Val) / 2.0 / frameHeightInt
        boxWidth = (x2Val - x1Val) / frameWidthInt
        boxHeight = (y2Val - y1Val) / frameHeightInt

        return [xCenter, yCenter, boxWidth, boxHeight]

    def _writeClassNames(self):
        classPath = self.metadataDir / "class_name.txt"
        with open(classPath, "w", encoding="utf-8") as fileHandle:
            fileHandle.write("text\n")
