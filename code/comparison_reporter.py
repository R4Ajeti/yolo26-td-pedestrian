from pathlib import Path
import csv
import json


class ComparisonReporter:
    def __init__(self, baseResultDir, improvedResultDir):
        self.baseResultDir = Path(baseResultDir)
        self.improvedResultDir = Path(improvedResultDir)

    def createComparison(self, outputPath):
        outputPath = Path(outputPath)
        outputPath.parent.mkdir(parents=True, exist_ok=True)

        baseVideo = self._loadVideoCsv(self.baseResultDir / "evaluation_per_video.csv")
        improvedVideo = self._loadVideoCsv(
            self.improvedResultDir / "evaluation_per_video.csv"
        )

        videoNames = sorted(set(baseVideo.keys()) | set(improvedVideo.keys()))

        rows = []
        for videoName in videoNames:
            baseRow = baseVideo.get(videoName, {})
            improvedRow = improvedVideo.get(videoName, {})

            basePrecision = self._toFloat(baseRow.get("precision"))
            improvedPrecision = self._toFloat(improvedRow.get("precision"))
            baseRecall = self._toFloat(baseRow.get("recall"))
            improvedRecall = self._toFloat(improvedRow.get("recall"))
            baseF1 = self._toFloat(baseRow.get("f1"))
            improvedF1 = self._toFloat(improvedRow.get("f1"))
            baseMap50 = self._toFloat(baseRow.get("map50"))
            improvedMap50 = self._toFloat(improvedRow.get("map50"))
            baseMap5095 = self._toFloat(baseRow.get("map5095"))
            improvedMap5095 = self._toFloat(improvedRow.get("map5095"))
            baseAverageIou = self._toFloat(baseRow.get("average_iou"))
            improvedAverageIou = self._toFloat(improvedRow.get("average_iou"))
            baseAverageFps = self._toFloat(baseRow.get("average_fps"))
            improvedAverageFps = self._toFloat(improvedRow.get("average_fps"))
            baseAverageLatency = self._toFloat(baseRow.get("average_latency_ms"))
            improvedAverageLatency = self._toFloat(improvedRow.get("average_latency_ms"))

            rows.append(
                {
                    "video_name": videoName,
                    "base_precision": basePrecision,
                    "improved_precision": improvedPrecision,
                    "precision_delta": improvedPrecision - basePrecision,
                    "base_recall": baseRecall,
                    "improved_recall": improvedRecall,
                    "recall_delta": improvedRecall - baseRecall,
                    "base_f1": baseF1,
                    "improved_f1": improvedF1,
                    "f1_delta": improvedF1 - baseF1,
                    "base_map50": baseMap50,
                    "improved_map50": improvedMap50,
                    "map50_delta": improvedMap50 - baseMap50,
                    "base_map5095": baseMap5095,
                    "improved_map5095": improvedMap5095,
                    "map5095_delta": improvedMap5095 - baseMap5095,
                    "base_average_iou": baseAverageIou,
                    "improved_average_iou": improvedAverageIou,
                    "average_iou_delta": improvedAverageIou - baseAverageIou,
                    "base_average_fps": baseAverageFps,
                    "improved_effective_fps": improvedAverageFps,
                    "fps_delta": improvedAverageFps - baseAverageFps,
                    "base_average_latency_ms": baseAverageLatency,
                    "improved_effective_latency_ms": improvedAverageLatency,
                    "latency_delta": improvedAverageLatency - baseAverageLatency,
                }
            )

        with open(outputPath, "w", encoding="utf-8", newline="") as fileHandle:
            writer = csv.DictWriter(fileHandle, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)

        return rows

    def _loadVideoCsv(self, csvPath):
        csvPath = Path(csvPath)
        if not csvPath.exists():
            return {}

        mapping = {}
        with open(csvPath, "r", encoding="utf-8") as fileHandle:
            reader = csv.DictReader(fileHandle)
            for row in reader:
                videoName = row.get("video_name")
                if videoName:
                    mapping[videoName] = row

        return mapping

    def _toFloat(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
