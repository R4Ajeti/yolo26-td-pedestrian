from pathlib import Path
import csv
import json

import cv2


class DatasetSummary:
    def __init__(self, datasetDir, outputDir):
        self.datasetDir = Path(datasetDir)
        self.outputDir = Path(outputDir)
        self.metadataDir = self.outputDir / "metadata"
        self.metadataDir.mkdir(parents=True, exist_ok=True)

    def generateSummary(self, parsedAnnotationDict):
        videoPaths = sorted(self.datasetDir.glob("*.mp4"))
        videoNames = [videoPath.stem for videoPath in videoPaths]

        annotationFiles = list(self.datasetDir.glob("*_GT.xml"))
        annotationFiles += list(self.datasetDir.glob("*_GT_voc.txt"))
        annotationFiles += list(self.datasetDir.glob("*_GT.txt"))

        annotatedFrameCount = 0
        totalBoxCount = 0
        for videoData in parsedAnnotationDict.values():
            frames = videoData.get("frames", {})
            for frameObjects in frames.values():
                if not frameObjects:
                    continue
                annotatedFrameCount += 1
                totalBoxCount += len(frameObjects)

        avgBoxesPerFrame = 0.0
        if annotatedFrameCount > 0:
            avgBoxesPerFrame = totalBoxCount / annotatedFrameCount

        missingAnnotationFiles = []
        for videoName in videoNames:
            missingForVideo = []
            for suffix in ["_GT.xml", "_GT_voc.txt", "_GT.txt"]:
                filePath = self.datasetDir / f"{videoName}{suffix}"
                if not filePath.exists():
                    missingForVideo.append(filePath.name)
            if missingForVideo:
                missingAnnotationFiles.append(
                    {"video": videoName, "missing": missingForVideo}
                )

        missingVideoFiles = []
        missingVideoSet = set()
        for annotationPath in annotationFiles:
            name = annotationPath.name
            baseName = name
            baseName = baseName.replace("_GT.xml", "")
            baseName = baseName.replace("_GT_voc.txt", "")
            baseName = baseName.replace("_GT.txt", "")
            videoPath = self.datasetDir / f"{baseName}.mp4"
            if not videoPath.exists() and videoPath.name not in missingVideoSet:
                missingVideoSet.add(videoPath.name)
                missingVideoFiles.append(videoPath.name)

        videoRows = []
        for videoPath in videoPaths:
            videoName = videoPath.stem
            cap = cv2.VideoCapture(str(videoPath))
            if not cap.isOpened():
                print(f"[DatasetSummary] Failed to open {videoPath.name}")
                continue

            frameWidth = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frameHeight = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frameCount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            videoData = parsedAnnotationDict.get(videoName, {})
            annotationSource = videoData.get("annotationSource", "unknown")
            frames = videoData.get("frames", {})
            videoRows.append(
                {
                    "video_name": videoName,
                    "frame_width": frameWidth,
                    "frame_height": frameHeight,
                    "fps": fps,
                    "frame_count": frameCount,
                    "annotation_source": annotationSource,
                    "annotated_frames": len(frames),
                    "total_boxes": sum(len(value) for value in frames.values()),
                }
            )

        summary = {
            "dataset_dir": str(self.datasetDir),
            "video_count": len(videoNames),
            "annotation_file_count": len(annotationFiles),
            "annotated_frame_count": annotatedFrameCount,
            "total_bounding_boxes": totalBoxCount,
            "avg_boxes_per_annotated_frame": avgBoxesPerFrame,
            "missing_annotation_files": missingAnnotationFiles,
            "missing_video_files": missingVideoFiles,
        }

        summaryPath = self.metadataDir / "dataset_summary.json"
        with open(summaryPath, "w", encoding="utf-8") as fileHandle:
            json.dump(summary, fileHandle, indent=2, ensure_ascii=True)

        videoCsvPath = self.metadataDir / "video.csv"
        with open(videoCsvPath, "w", encoding="utf-8", newline="") as fileHandle:
            writer = csv.DictWriter(
                fileHandle,
                fieldnames=list(videoRows[0].keys()) if videoRows else [],
            )
            if videoRows:
                writer.writeheader()
                writer.writerows(videoRows)

        print(f"[DatasetSummary] Wrote {summaryPath.name}")
        print(f"[DatasetSummary] Wrote {videoCsvPath.name}")

        return summary
