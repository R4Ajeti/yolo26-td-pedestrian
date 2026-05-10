from dataclasses import dataclass
import json


@dataclass
class FpsRow:
    videoName: str
    frameId: str
    inferenceTimeMs: float
    totalTimeMs: float
    fps: float


class FpsStatistic:
    def __init__(self):
        self.rows = []

    def addFrameTiming(self, videoName, frameId, inferenceTimeMs, totalTimeMs):
        totalTimeMs = float(totalTimeMs)
        fps = 1000.0 / totalTimeMs if totalTimeMs > 0 else 0.0
        row = FpsRow(
            videoName=str(videoName),
            frameId=str(frameId),
            inferenceTimeMs=float(inferenceTimeMs),
            totalTimeMs=totalTimeMs,
            fps=fps,
        )
        self.rows.append(row)
        return row

    def getSummary(self):
        if not self.rows:
            return {
                "total_frames": 0,
                "average_fps": 0.0,
                "median_fps": 0.0,
                "min_fps": 0.0,
                "max_fps": 0.0,
                "average_latency_ms": 0.0,
                "median_latency_ms": 0.0,
                "min_latency_ms": 0.0,
                "max_latency_ms": 0.0,
            }

        fpsValues = sorted(row.fps for row in self.rows)
        latencyValues = sorted(row.totalTimeMs for row in self.rows)
        totalFrames = len(self.rows)

        averageFps = sum(fpsValues) / totalFrames
        averageLatency = sum(latencyValues) / totalFrames
        medianFps = self._median(fpsValues)
        medianLatency = self._median(latencyValues)

        return {
            "total_frames": totalFrames,
            "average_fps": averageFps,
            "median_fps": medianFps,
            "min_fps": fpsValues[0],
            "max_fps": fpsValues[-1],
            "average_latency_ms": averageLatency,
            "median_latency_ms": medianLatency,
            "min_latency_ms": latencyValues[0],
            "max_latency_ms": latencyValues[-1],
        }

    def saveSummary(self, outputPath):
        summary = self.getSummary()
        with open(outputPath, "w", encoding="utf-8") as fileHandle:
            json.dump(summary, fileHandle, indent=2, ensure_ascii=True)
        return summary

    def getRows(self):
        return list(self.rows)

    def _median(self, values):
        count = len(values)
        if count == 0:
            return 0.0
        midpoint = count // 2
        if count % 2 == 1:
            return values[midpoint]
        return (values[midpoint - 1] + values[midpoint]) / 2.0
