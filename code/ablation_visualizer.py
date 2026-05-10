from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


class AblationVisualizer:
    def __init__(self, comparisonOutputDir):
        self.comparisonOutputDir = Path(comparisonOutputDir)
        self.tableDir = self.comparisonOutputDir / "table"
        self.plotDir = self.comparisonOutputDir / "plot"
        self.plotDir.mkdir(parents=True, exist_ok=True)

    def createAllPlots(self):
        summaryDf = pd.read_csv(self.tableDir / "summary_comparison.csv")
        perVideoDf = pd.read_csv(self.tableDir / "per_video_comparison.csv")

        self.createDetectionQualityPlot(summaryDf)
        self.createEfficiencyPlot(summaryDf)
        self.createPerVideoF1Plot(perVideoDf)
        self.createPerVideoFpsPlot(perVideoDf)
        self.createSimilarityReductionPlot(perVideoDf)
        self.createTemporalIouEffectPlot(perVideoDf)

    def createDetectionQualityPlot(self, summaryDf):
        metricsList = ["Precision", "Recall", "F1-score", "mAP@50", "mAP@50:95", "Average IoU"]
        plotDf = summaryDf[summaryDf["Metric"].isin(metricsList)].set_index("Metric")
        methodColumnsList = [
            "Baseline YOLO26n",
            "YOLO26n + Similarity Filtering",
            "YOLO26n + Temporal IoU",
        ]
        axObj = plotDf[methodColumnsList].plot(kind="bar", figsize=(12, 6))
        axObj.set_title("Detection Quality Comparison")
        axObj.set_xlabel("Metric")
        axObj.set_ylabel("Score")
        axObj.grid(axis="y", alpha=0.25)
        axObj.legend(title="Method")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(self.plotDir / "detection_quality_comparison.png", dpi=300)
        plt.close()

    def createEfficiencyPlot(self, summaryDf):
        indexedDf = summaryDf.set_index("Metric")
        methodsList = [
            "Baseline YOLO26n",
            "YOLO26n + Similarity Filtering",
            "YOLO26n + Temporal IoU",
        ]
        fpsValuesList = [indexedDf.loc["Average FPS", method] for method in methodsList]
        latencyValuesList = [indexedDf.loc["Average latency (ms/frame)", method] for method in methodsList]

        figObj, axisList = plt.subplots(1, 2, figsize=(12, 5))
        axisList[0].bar(methodsList, fpsValuesList)
        axisList[0].set_title("Average FPS")
        axisList[0].set_ylabel("FPS")
        axisList[0].grid(axis="y", alpha=0.25)
        axisList[0].tick_params(axis="x", rotation=25)

        axisList[1].bar(methodsList, latencyValuesList)
        axisList[1].set_title("Average Latency")
        axisList[1].set_ylabel("ms/frame")
        axisList[1].grid(axis="y", alpha=0.25)
        axisList[1].tick_params(axis="x", rotation=25)

        plt.tight_layout()
        plt.savefig(self.plotDir / "efficiency_comparison.png", dpi=300)
        plt.close(figObj)

    def createPerVideoF1Plot(self, perVideoDf):
        axObj = perVideoDf.plot(
            x="video_name",
            y=["baseline_f1", "similarity_f1", "iou_f1"],
            kind="line",
            marker="o",
            figsize=(12, 5),
        )
        axObj.set_title("Per-Video F1-score Comparison")
        axObj.set_xlabel("Video")
        axObj.set_ylabel("F1-score")
        axObj.grid(alpha=0.25)
        axObj.legend(["Baseline", "Similarity Filtering", "Temporal IoU"])
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(self.plotDir / "per_video_f1_comparison.png", dpi=300)
        plt.close()

    def createPerVideoFpsPlot(self, perVideoDf):
        axObj = perVideoDf.plot(
            x="video_name",
            y=["baseline_average_fps", "similarity_average_fps", "iou_average_fps"],
            kind="line",
            marker="o",
            figsize=(12, 5),
        )
        axObj.set_title("Per-Video FPS Comparison")
        axObj.set_xlabel("Video")
        axObj.set_ylabel("Average FPS")
        axObj.grid(alpha=0.25)
        axObj.legend(["Baseline", "Similarity Filtering", "Temporal IoU"])
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(self.plotDir / "per_video_fps_comparison.png", dpi=300)
        plt.close()

    def createSimilarityReductionPlot(self, perVideoDf):
        axObj = perVideoDf.plot(
            x="video_name",
            y="similarity_inference_reduction_percent",
            kind="bar",
            figsize=(12, 5),
            legend=False,
        )
        axObj.set_title("Similarity Filtering Inference Reduction")
        axObj.set_xlabel("Video")
        axObj.set_ylabel("Inference reduction (%)")
        axObj.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(self.plotDir / "similarity_inference_reduction.png", dpi=300)
        plt.close()

    def createTemporalIouEffectPlot(self, perVideoDf):
        axObj = perVideoDf.plot(
            x="video_name",
            y=["iou_recovered_detections", "iou_removed_unstable_detections"],
            kind="bar",
            figsize=(12, 5),
        )
        axObj.set_title("Temporal IoU Effect")
        axObj.set_xlabel("Video")
        axObj.set_ylabel("Detection count")
        axObj.grid(axis="y", alpha=0.25)
        axObj.legend(["Recovered detections", "Removed unstable detections"])
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(self.plotDir / "temporal_iou_effect.png", dpi=300)
        plt.close()
