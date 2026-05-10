import json
from pathlib import Path

import pandas as pd


class AblationReporter:
    def __init__(self, baselineOutputDir, similarityOutputDir, iouOutputDir, comparisonOutputDir):
        self.baselineOutputDir = Path(baselineOutputDir)
        self.similarityOutputDir = Path(similarityOutputDir)
        self.iouOutputDir = Path(iouOutputDir)
        self.comparisonOutputDir = Path(comparisonOutputDir)
        self.tableDir = self.comparisonOutputDir / "table"
        self.summaryDir = self.comparisonOutputDir / "summary"
        self.tableDir.mkdir(parents=True, exist_ok=True)
        self.summaryDir.mkdir(parents=True, exist_ok=True)

    def buildUnifiedComparisonTable(self):
        baselineDict = self._loadSummary(self.baselineOutputDir)
        similarityDict = self._loadSummary(self.similarityOutputDir)
        iouDict = self._loadSummary(self.iouOutputDir)

        metricRowsList = [
            ("Precision", "precision", "higher"),
            ("Recall", "recall", "higher"),
            ("F1-score", "f1_score", "higher"),
            ("mAP@50", "map50", "higher"),
            ("mAP@50:95", "map5095", "higher"),
            ("Average IoU", "average_iou", "higher"),
            ("Average FPS", "average_fps", "higher"),
            ("Average latency (ms/frame)", "average_latency_ms", "lower"),
            ("Inference reduction (%)", "inference_reduction_percent", "higher"),
            ("Recovered detections", "recovered_detections", "informative"),
            ("Removed unstable detections", "removed_unstable_detections", "informative"),
        ]

        rowsList = []
        for metricNameStr, metricKeyStr, directionStr in metricRowsList:
            valuesDict = {
                "Baseline YOLO26n": self._toFloat(baselineDict.get(metricKeyStr)),
                "YOLO26n + Similarity Filtering": self._toFloat(similarityDict.get(metricKeyStr)),
                "YOLO26n + Temporal IoU": self._toFloat(iouDict.get(metricKeyStr)),
            }
            bestMethodStr = self._getBestMethod(valuesDict, directionStr)
            rowsList.append(
                {
                    "Metric": metricNameStr,
                    "Baseline YOLO26n": valuesDict["Baseline YOLO26n"],
                    "YOLO26n + Similarity Filtering": valuesDict[
                        "YOLO26n + Similarity Filtering"
                    ],
                    "YOLO26n + Temporal IoU": valuesDict["YOLO26n + Temporal IoU"],
                    "Best Method": bestMethodStr,
                    "Observation": self._buildObservation(metricKeyStr, valuesDict, bestMethodStr),
                }
            )

        dataframeObj = pd.DataFrame(rowsList)
        dataframeObj.to_csv(self.tableDir / "summary_comparison.csv", index=False)
        return dataframeObj

    def buildPerVideoComparisonTable(self):
        baselineDf = self._loadVideoDataframe(self.baselineOutputDir, "baseline")
        similarityDf = self._loadVideoDataframe(self.similarityOutputDir, "similarity")
        iouDf = self._loadVideoDataframe(self.iouOutputDir, "iou")

        mergedDf = baselineDf.merge(similarityDf, on="video_name", how="outer")
        mergedDf = mergedDf.merge(iouDf, on="video_name", how="outer")

        similaritySummaryPath = self.similarityOutputDir / "result" / "temporal_summary.json"
        iouSummaryPath = self.iouOutputDir / "result" / "temporal_validation.csv"

        if similaritySummaryPath.exists():
            similarityFrameDf = pd.read_csv(
                self.similarityOutputDir / "result" / "similarity_summary.csv"
            )
            similarityAggDf = similarityFrameDf.groupby("video_name").agg(
                total_frames=("frame_id", "count"),
                skipped_frames=("was_skipped", lambda values: values.astype(str).str.lower().eq("true").sum()),
            )
            similarityAggDf["similarity_inference_reduction_percent"] = (
                similarityAggDf["skipped_frames"] / similarityAggDf["total_frames"] * 100.0
            )
            similarityAggDf = similarityAggDf.reset_index()[
                ["video_name", "similarity_inference_reduction_percent"]
            ]
            mergedDf = mergedDf.merge(similarityAggDf, on="video_name", how="left")
        else:
            mergedDf["similarity_inference_reduction_percent"] = 0.0

        if iouSummaryPath.exists():
            temporalDf = pd.read_csv(iouSummaryPath)
            temporalAggDf = temporalDf.groupby("video_name").agg(
                iou_recovered_detections=("recovered_pred_count", "sum"),
                iou_removed_unstable_detections=("removed_unstable_count", "sum"),
            ).reset_index()
            mergedDf = mergedDf.merge(temporalAggDf, on="video_name", how="left")
        else:
            mergedDf["iou_recovered_detections"] = 0
            mergedDf["iou_removed_unstable_detections"] = 0

        requiredColumnsList = [
            "video_name",
            "baseline_precision",
            "similarity_precision",
            "iou_precision",
            "baseline_recall",
            "similarity_recall",
            "iou_recall",
            "baseline_f1",
            "similarity_f1",
            "iou_f1",
            "baseline_map50",
            "similarity_map50",
            "iou_map50",
            "baseline_map5095",
            "similarity_map5095",
            "iou_map5095",
            "baseline_average_iou",
            "similarity_average_iou",
            "iou_average_iou",
            "baseline_average_fps",
            "similarity_average_fps",
            "iou_average_fps",
            "baseline_average_latency_ms",
            "similarity_average_latency_ms",
            "iou_average_latency_ms",
            "similarity_inference_reduction_percent",
            "iou_recovered_detections",
            "iou_removed_unstable_detections",
        ]
        for columnNameStr in requiredColumnsList:
            if columnNameStr not in mergedDf.columns:
                mergedDf[columnNameStr] = 0.0

        mergedDf = mergedDf[requiredColumnsList].fillna(0.0)
        mergedDf.to_csv(self.tableDir / "per_video_comparison.csv", index=False)
        return mergedDf

    def generatePaperReadySummary(self):
        baselineDict = self._loadSummary(self.baselineOutputDir)
        similarityDict = self._loadSummary(self.similarityOutputDir)
        iouDict = self._loadSummary(self.iouOutputDir)

        bestEfficiencyMethodStr = self._getBestMethod(
            {
                "Baseline YOLO26n": self._toFloat(baselineDict.get("average_fps")),
                "YOLO26n + Similarity Filtering": self._toFloat(similarityDict.get("average_fps")),
                "YOLO26n + Temporal IoU": self._toFloat(iouDict.get("average_fps")),
            },
            "higher",
        )
        bestQualityMethodStr = self._getBestMethod(
            {
                "Baseline YOLO26n": self._toFloat(baselineDict.get("f1_score")),
                "YOLO26n + Similarity Filtering": self._toFloat(similarityDict.get("f1_score")),
                "YOLO26n + Temporal IoU": self._toFloat(iouDict.get("f1_score")),
            },
            "higher",
        )

        paragraphStr = (
            "The ablation study shows that frame similarity filtering mainly affects efficiency, "
            f"changing the average FPS from {self._toFloat(baselineDict.get('average_fps')):.2f} "
            f"to {self._toFloat(similarityDict.get('average_fps')):.2f} and reducing redundant "
            f"inference by {self._toFloat(similarityDict.get('inference_reduction_percent')):.2f}%. "
            f"Its detection-quality effect changed F1-score from {self._toFloat(baselineDict.get('f1_score')):.4f} "
            f"to {self._toFloat(similarityDict.get('f1_score')):.4f}. Temporal IoU validation mainly "
            f"affects prediction stability, recovering {int(self._toFloat(iouDict.get('recovered_detections')))} "
            f"missed detections and removing {int(self._toFloat(iouDict.get('removed_unstable_detections')))} "
            "unstable detections. Compared with the baseline, Temporal IoU changed precision from "
            f"{self._toFloat(baselineDict.get('precision')):.4f} to {self._toFloat(iouDict.get('precision')):.4f} "
            f"and recall from {self._toFloat(baselineDict.get('recall')):.4f} to "
            f"{self._toFloat(iouDict.get('recall')):.4f}. Overall, {bestEfficiencyMethodStr} achieved "
            f"the best efficiency, while {bestQualityMethodStr} achieved the best detection quality "
            "based on F1-score."
        )

        outputPath = self.summaryDir / "paper_ready_ablation_summary.txt"
        outputPath.write_text(paragraphStr, encoding="utf-8")
        return paragraphStr

    def _loadSummary(self, outputDir):
        summaryPath = Path(outputDir) / "result" / "evaluation_summary.json"
        if not summaryPath.exists():
            raise FileNotFoundError(f"Evaluation summary not found: {summaryPath}")
        with open(summaryPath, "r", encoding="utf-8") as fileHandle:
            return json.load(fileHandle)

    def _loadVideoDataframe(self, outputDir, prefixStr):
        inputPath = Path(outputDir) / "result" / "evaluation_per_video.csv"
        if not inputPath.exists():
            raise FileNotFoundError(f"Per-video evaluation file not found: {inputPath}")
        dataframeObj = pd.read_csv(inputPath)
        renameDict = {
            "precision": f"{prefixStr}_precision",
            "recall": f"{prefixStr}_recall",
            "f1": f"{prefixStr}_f1",
            "map50": f"{prefixStr}_map50",
            "map5095": f"{prefixStr}_map5095",
            "average_iou": f"{prefixStr}_average_iou",
            "average_fps": f"{prefixStr}_average_fps",
            "average_latency_ms": f"{prefixStr}_average_latency_ms",
        }
        columnsList = ["video_name"] + list(renameDict.keys())
        dataframeObj = dataframeObj[columnsList].rename(columns=renameDict)
        return dataframeObj

    def _getBestMethod(self, valuesDict, directionStr):
        if directionStr == "informative":
            return "Informative only"
        if directionStr == "lower":
            return min(valuesDict, key=valuesDict.get)
        return max(valuesDict, key=valuesDict.get)

    def _buildObservation(self, metricKeyStr, valuesDict, bestMethodStr):
        if metricKeyStr == "average_fps":
            return f"{bestMethodStr} has the highest throughput."
        if metricKeyStr == "average_latency_ms":
            return f"{bestMethodStr} has the lowest latency."
        if metricKeyStr == "inference_reduction_percent":
            return "Similarity filtering should be the main source of inference reduction."
        if metricKeyStr == "recovered_detections":
            return "Recovered detections measure the Temporal IoU recovery effect."
        if metricKeyStr == "removed_unstable_detections":
            return "Removed detections measure the Temporal IoU stability filter effect."
        return f"{bestMethodStr} performs best for this detection-quality metric."

    def _toFloat(self, value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
