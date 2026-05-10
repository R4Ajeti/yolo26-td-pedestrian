from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw


class VideoLabelVisualizer:
    def __init__(self, datasetDir, outputDir):
        self.datasetDir = Path(datasetDir)
        self.outputDir = Path(outputDir)
        self.annotationPath = self.outputDir / "metadata" / "annotation.json"
        self.visualizationDir = self.outputDir / "visualization"
        self.visualizationDir.mkdir(parents=True, exist_ok=True)

    def visualizeVideo(self, videoName):
        annotationJson = self._loadAnnotationJson()
        if videoName not in annotationJson:
            raise ValueError(f"No annotation data found for {videoName}")

        videoPath = self.datasetDir / f"{videoName}.mp4"
        if not videoPath.exists():
            raise FileNotFoundError(f"Missing video file: {videoPath}")

        cap = cv2.VideoCapture(str(videoPath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {videoPath}")

        frameWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frameHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        outputPath = self.visualizationDir / f"{videoName}_labeled.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(outputPath), fourcc, fps, (frameWidth, frameHeight))

        frames = annotationJson[videoName].get("frames", {})
        frameIndex = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frameIndex += 1
            frameIdStr = f"{frameIndex:06d}"
            for obj in frames.get(frameIdStr, []):
                bbox = obj.get("bbox_xyxy", [])
                if len(bbox) != 4:
                    continue

                x1Val, y1Val, x2Val, y2Val = [int(round(val)) for val in bbox]
                cv2.rectangle(frame, (x1Val, y1Val), (x2Val, y2Val), (0, 0, 255), 2)

                transcription = obj.get("transcription")
                if transcription:
                    frame = self._drawText(frame, transcription, x1Val, max(0, y1Val - 14))

            writer.write(frame)

        writer.release()
        cap.release()

        print(f"[VideoLabelVisualizer] Wrote {outputPath.name}")

    def visualizeAllVideos(self):
        annotationJson = self._loadAnnotationJson()
        for videoName in sorted(annotationJson.keys()):
            self.visualizeVideo(videoName)

    def _loadAnnotationJson(self):
        if not self.annotationPath.exists():
            raise FileNotFoundError(f"Missing annotation JSON: {self.annotationPath}")

        with open(self.annotationPath, "r", encoding="utf-8") as fileHandle:
            return json.load(fileHandle)

    def _drawText(self, frame, text, xPos, yPos):
        rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgbFrame)
        drawer = ImageDraw.Draw(image)
        drawer.text((xPos, yPos), text, fill=(255, 0, 0))
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def parseArgs():
    parser = argparse.ArgumentParser(description="Visualize labeled videos")
    parser.add_argument("--datasetDir", default="dataset/ch3_train")
    parser.add_argument("--outputDir", default="output/ch3_train")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Visualize all videos")
    group.add_argument("--videoName", type=str, help="Visualize a single video")
    return parser.parse_args()


def main():
    args = parseArgs()
    visualizer = VideoLabelVisualizer(args.datasetDir, args.outputDir)

    if args.all:
        visualizer.visualizeAllVideos()
    else:
        visualizer.visualizeVideo(args.videoName)


if __name__ == "__main__":
    main()
