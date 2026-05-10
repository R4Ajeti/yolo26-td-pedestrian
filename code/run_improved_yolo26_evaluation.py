import argparse
import csv
import json
import time
from pathlib import Path

from comparison_reporter import ComparisonReporter
from detection_evaluator import DetectionEvaluator
from improved_prediction_visualizer import ImprovedPredictionVisualizer
from prediction_visualizer import PredictionVisualizer
from improved_yolo26_runner import ImprovedYolo26Runner


def parseArgs():
    parser = argparse.ArgumentParser(description="Run improved YOLO26n temporal evaluation")
    parser.add_argument(
        "--modelPath",
        default="weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt",
    )
    parser.add_argument("--frameDir", default="output/ch3_train/frame")
    parser.add_argument("--groundTruthLabelDir", default="output/ch3_train/label")
    parser.add_argument("--baseOutputDir", default="output/yolo26n")
    parser.add_argument("--outputDir", default="output/yolo26n-improved")
    parser.add_argument("--similarityMethod", default="ssim", choices=["ssim", "pixel", "feature"])
    parser.add_argument("--similarityThreshold", type=float, default=0.95)
    parser.add_argument("--pixelDifferenceThreshold", type=float, default=0.05)
    parser.add_argument("--featureSimilarityThreshold", type=float, default=0.90)
    parser.add_argument("--temporalIouThreshold", type=float, default=0.50)
    parser.add_argument("--recoveredConfidence", type=float, default=0.50)
    parser.add_argument("--confidenceThreshold", type=float, default=0.25)
    parser.add_argument("--imageSize", type=int, default=640)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--videoName", type=str, default=None)
    return parser.parse_args()


def runImprovedEvaluation(
    modelPath,
    frameDir,
    groundTruthLabelDir,
    baseOutputDir,
    outputDir,
    similarityMethod="ssim",
    similarityThreshold=0.95,
    pixelDifferenceThreshold=0.05,
    featureSimilarityThreshold=0.90,
    temporalIouThreshold=0.50,
    recoveredConfidence=0.50,
    confidenceThreshold=0.25,
    imageSizeInt=640,
    videoName=None,
    visualize=False,
):
    modelPath = Path(modelPath)
    frameDir = Path(frameDir)
    groundTruthLabelDir = Path(groundTruthLabelDir)
    baseOutputDir = Path(baseOutputDir)
    outputDir = Path(outputDir)

    labelDir = outputDir / "label"
    resultDir = outputDir / "result"
    metadataDir = outputDir / "metadata"
    visualizationDir = outputDir / "visualization"

    labelDir.mkdir(parents=True, exist_ok=True)
    resultDir.mkdir(parents=True, exist_ok=True)
    metadataDir.mkdir(parents=True, exist_ok=True)
    visualizationDir.mkdir(parents=True, exist_ok=True)

    config = {
        "model_path": str(modelPath),
        "frame_dir": str(frameDir),
        "ground_truth_label_dir": str(groundTruthLabelDir),
        "base_output_dir": str(baseOutputDir),
        "output_dir": str(outputDir),
        "similarity_method": similarityMethod,
        "similarity_threshold": similarityThreshold,
        "pixel_difference_threshold": pixelDifferenceThreshold,
        "feature_similarity_threshold": featureSimilarityThreshold,
        "temporal_iou_threshold": temporalIouThreshold,
        "recovered_confidence": recoveredConfidence,
        "confidence_threshold": confidenceThreshold,
        "image_size": imageSizeInt,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(metadataDir / "improved_inference_config.json", "w", encoding="utf-8") as fileHandle:
        json.dump(config, fileHandle, indent=2, ensure_ascii=True)

    runner = ImprovedYolo26Runner(
        modelPath=modelPath,
        frameDir=frameDir,
        outputDir=outputDir,
        similarityMethod=similarityMethod,
        similarityThreshold=similarityThreshold,
        pixelDifferenceThreshold=pixelDifferenceThreshold,
        featureSimilarityThreshold=featureSimilarityThreshold,
        temporalIouThreshold=temporalIouThreshold,
        recoveredConfidence=recoveredConfidence,
        confidenceThreshold=confidenceThreshold,
        imageSizeInt=imageSizeInt,
    )

    if videoName:
        videoNames = [videoName]
    else:
        videoNames = [path.name for path in frameDir.iterdir() if path.is_dir()]

    if not videoNames:
        raise FileNotFoundError(f"No video folders found in {frameDir}")

    similarityRows = []
    temporalRows = []
    fpsRows = []
    timingMap = {}
    processedFrameKeys = set()

    totalFrames = 0
    processedFrames = 0
    skippedFrames = 0
    removedUnstableCount = 0
    recoveredCount = 0

    print(f"[OK] Model loaded: {modelPath}")
    print(f"[OK] Found {len(videoNames)} video frame folders")

    for name in sorted(videoNames):
        result = runner.runOnVideo(name)
        summary = result["summary"]

        totalFrames += summary["totalFrames"]
        processedFrames += summary["processedFrames"]
        skippedFrames += summary["skippedFrames"]
        removedUnstableCount += summary["removedUnstableCount"]
        recoveredCount += summary["recoveredCount"]

        similarityRows.extend(result["similarityRows"])
        temporalRows.extend(
            [
                {
                    "video_name": name,
                    **row,
                }
                for row in result["temporalRows"]
            ]
        )
        fpsRows.extend(result["fpsRows"])

        for frameId, row in result["frameTimingMap"].items():
            timingMap[(name, frameId)] = row

        for frameId in result["processedFrameIds"]:
            processedFrameKeys.add((name, frameId))

        reductionPercent = (summary["skippedFrames"] / summary["totalFrames"] * 100.0) if summary["totalFrames"] else 0.0
        print(
            f"[OK] {name}: skipped {summary['skippedFrames']}/{summary['totalFrames']} frames, "
            f"inference reduction {reductionPercent:.2f}%"
        )

    similaritySummaryPath = resultDir / "similarity_summary.csv"
    with open(similaritySummaryPath, "w", encoding="utf-8", newline="") as fileHandle:
        writer = csv.writer(fileHandle)
        writer.writerow(
            [
                "video_name",
                "frame_id",
                "similarity_method",
                "similarity_score",
                "threshold",
                "was_skipped",
                "source_frame_id",
            ]
        )
        for row in similarityRows:
            writer.writerow(
                [
                    row["video_name"],
                    row["frame_id"],
                    row["similarity_method"],
                    f"{row['similarity_score']:.6f}",
                    f"{row['threshold']:.6f}",
                    str(row["was_skipped"]),
                    row["source_frame_id"],
                ]
            )

    temporalValidationPath = resultDir / "temporal_validation.csv"
    with open(temporalValidationPath, "w", encoding="utf-8", newline="") as fileHandle:
        writer = csv.writer(fileHandle)
        writer.writerow(
            [
                "video_name",
                "frame_id",
                "original_pred_count",
                "filtered_pred_count",
                "recovered_pred_count",
                "removed_unstable_count",
            ]
        )
        for row in temporalRows:
            writer.writerow(
                [
                    row["video_name"],
                    row["frame_id"],
                    row["original_pred_count"],
                    row["filtered_pred_count"],
                    row["recovered_pred_count"],
                    row["removed_unstable_count"],
                ]
            )

    temporalSummary = {
        "total_frames": totalFrames,
        "processed_frames": processedFrames,
        "skipped_frames": skippedFrames,
        "inference_reduction_percent": (skippedFrames / totalFrames * 100.0) if totalFrames else 0.0,
        "similarity_method": similarityMethod,
        "similarity_threshold": similarityThreshold,
        "removed_unstable_detections": removedUnstableCount,
        "recovered_detections": recoveredCount,
    }

    with open(resultDir / "temporal_summary.json", "w", encoding="utf-8") as fileHandle:
        json.dump(temporalSummary, fileHandle, indent=2, ensure_ascii=True)

    fpsSummary = _summarizeFpsRows(fpsRows, processedFrameKeys)
    with open(resultDir / "fps_summary.json", "w", encoding="utf-8") as fileHandle:
        json.dump(fpsSummary, fileHandle, indent=2, ensure_ascii=True)

    evaluator = DetectionEvaluator(iouThreshold=temporalIouThreshold)

    if videoName:
        videoEval = evaluator.evaluateVideo(videoName, groundTruthLabelDir, labelDir)
        frameRows = videoEval["frameRows"]
        videoMetrics = [videoEval["metrics"]]
        overall = {
            "totalFrames": videoEval["metrics"]["totalFrames"],
            "gtBoxes": videoEval["metrics"]["gtBoxes"],
            "predBoxes": videoEval["metrics"]["predBoxes"],
            "tp": videoEval["metrics"]["tp"],
            "fp": videoEval["metrics"]["fp"],
            "fn": videoEval["metrics"]["fn"],
            "precision": videoEval["metrics"]["precision"],
            "recall": videoEval["metrics"]["recall"],
            "f1": videoEval["metrics"]["f1"],
            "map50": videoEval["metrics"]["map50"],
            "map5095": videoEval["metrics"]["map5095"],
            "averageIou": videoEval["metrics"]["averageIou"],
        }
    else:
        evaluation = evaluator.evaluateDataset(groundTruthLabelDir, labelDir)
        frameRows = evaluation["frameRows"]
        videoMetrics = evaluation["videoMetrics"]
        overall = evaluation["overall"]

    frameCsvPath = resultDir / "evaluation_per_frame.csv"
    with open(frameCsvPath, "w", encoding="utf-8", newline="") as fileHandle:
        writer = csv.writer(fileHandle)
        writer.writerow(
            [
                "video_name",
                "frame_id",
                "gt_count",
                "pred_count",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "average_iou",
                "inference_time_ms",
                "total_time_ms",
                "fps",
            ]
        )
        for row in frameRows:
            timing = timingMap.get((row["videoName"], row["frameId"]))
            inferenceTimeMs = timing.inferenceTimeMs if timing else 0.0
            totalTimeMs = timing.totalTimeMs if timing else 0.0
            fpsValue = timing.fps if timing else 0.0

            writer.writerow(
                [
                    row["videoName"],
                    row["frameId"],
                    row["gtCount"],
                    row["predCount"],
                    row["tp"],
                    row["fp"],
                    row["fn"],
                    f"{row['precision']:.6f}",
                    f"{row['recall']:.6f}",
                    f"{row['f1']:.6f}",
                    f"{row['averageIou']:.6f}",
                    f"{inferenceTimeMs:.3f}",
                    f"{totalTimeMs:.3f}",
                    f"{fpsValue:.3f}",
                ]
            )

    videoCsvPath = resultDir / "evaluation_per_video.csv"
    fpsByVideo = _summarizeFpsByVideo(fpsRows)

    with open(videoCsvPath, "w", encoding="utf-8", newline="") as fileHandle:
        writer = csv.writer(fileHandle)
        writer.writerow(
            [
                "video_name",
                "total_frames",
                "gt_boxes",
                "pred_boxes",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "map50",
                "map5095",
                "average_iou",
                "average_fps",
                "average_latency_ms",
            ]
        )

        for metric in videoMetrics:
            fpsRow = fpsByVideo.get(metric["videoName"], {})
            writer.writerow(
                [
                    metric["videoName"],
                    metric["totalFrames"],
                    metric["gtBoxes"],
                    metric["predBoxes"],
                    metric["tp"],
                    metric["fp"],
                    metric["fn"],
                    f"{metric['precision']:.6f}",
                    f"{metric['recall']:.6f}",
                    f"{metric['f1']:.6f}",
                    f"{metric['map50']:.6f}",
                    f"{metric['map5095']:.6f}",
                    f"{metric['averageIou']:.6f}",
                    f"{fpsRow.get('averageFps', 0.0):.3f}",
                    f"{fpsRow.get('averageLatencyMs', 0.0):.3f}",
                ]
            )

    evaluationSummary = {
        "model_path": str(modelPath),
        "dataset_frame_dir": str(frameDir),
        "ground_truth_label_dir": str(groundTruthLabelDir),
        "prediction_label_dir": str(labelDir),
        "iou_threshold": temporalIouThreshold,
        "confidence_threshold": confidenceThreshold,
        "total_frames": overall["totalFrames"],
        "total_ground_truth_boxes": overall["gtBoxes"],
        "total_predicted_boxes": overall["predBoxes"],
        "true_positives": overall["tp"],
        "false_positives": overall["fp"],
        "false_negatives": overall["fn"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1_score": overall["f1"],
        "map50": overall["map50"],
        "map5095": overall["map5095"],
        "average_iou": overall["averageIou"],
        "average_fps": fpsSummary["average_effective_pipeline_fps_all_frames"],
        "average_latency_ms": fpsSummary["average_effective_latency_ms_all_frames"],
    }

    with open(resultDir / "evaluation_summary.json", "w", encoding="utf-8") as fileHandle:
        json.dump(evaluationSummary, fileHandle, indent=2, ensure_ascii=True)

    comparisonPath = resultDir / "comparison_with_baseline.csv"
    reporter = ComparisonReporter(
        baseResultDir=baseOutputDir / "result",
        improvedResultDir=resultDir,
    )
    reporter.createComparison(comparisonPath)

    if visualize:
        print("[OK] Generating improved visualization videos...")
        visualizer = ImprovedPredictionVisualizer(
            frameDir=frameDir,
            groundTruthLabelDir=groundTruthLabelDir,
            predictionLabelDir=labelDir,
            outputDir=outputDir,
            similaritySummaryPath=similaritySummaryPath,
            recoveredConfidence=recoveredConfidence,
            iouThreshold=temporalIouThreshold,
        )
        for name in sorted(videoNames):
            visualizer.visualizePredictionVideo(name, fpsRows)
            visualizer.visualizeComparisonVideo(name, fpsRows)

        baseLabelDir = baseOutputDir / "label"
        if baseLabelDir.exists():
            comparationVisualizer = PredictionVisualizer(
                frameDir=frameDir,
                groundTruthLabelDir=groundTruthLabelDir,
                predictionLabelDir=labelDir,
                outputDir=outputDir,
                iouThreshold=temporalIouThreshold,
            )
            comparationVisualizer.visualizeComparationVideo(
                baselineLabelDir=baseLabelDir,
                currentLabelDir=labelDir,
                outputDir=visualizationDir,
                outputFileName="comparation.mp4",
                selectedVideoNamesList=sorted(videoNames),
                fpsRowsList=fpsRows,
            )
        else:
            print(
                "[WARN] Comparation video skipped because baseline labels are missing: "
                f"{baseLabelDir}"
            )

    print("[OK] Improved evaluation complete")
    print(f"[RESULT] Precision: {overall['precision']:.4f}")
    print(f"[RESULT] Recall: {overall['recall']:.4f}")
    print(f"[RESULT] F1-score: {overall['f1']:.4f}")
    print(f"[RESULT] mAP@50: {overall['map50']:.4f}")
    print(f"[RESULT] mAP@50:95: {overall['map5095']:.4f}")
    print(
        f"[RESULT] Effective FPS: {fpsSummary['average_effective_pipeline_fps_all_frames']:.2f}"
    )
    print(f"[OK] Results saved to {resultDir}")

    return evaluationSummary


def _summarizeFpsRows(fpsRows, processedFrameKeys):
    if not fpsRows:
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
            "average_model_fps_processed_frames": 0.0,
            "average_effective_pipeline_fps_all_frames": 0.0,
            "average_latency_ms_processed_frames": 0.0,
            "average_effective_latency_ms_all_frames": 0.0,
        }

    fpsValues = sorted(row.fps for row in fpsRows)
    latencyValues = sorted(row.totalTimeMs for row in fpsRows)

    totalFrames = len(fpsRows)
    averageFps = sum(fpsValues) / totalFrames
    averageLatency = sum(latencyValues) / totalFrames
    medianFps = _median(fpsValues)
    medianLatency = _median(latencyValues)

    processedRows = [
        row
        for row in fpsRows
        if (row.videoName, row.frameId) in processedFrameKeys and row.inferenceTimeMs > 0
    ]

    modelFpsValues = [1000.0 / row.inferenceTimeMs for row in processedRows if row.inferenceTimeMs > 0]
    modelLatencyValues = [row.inferenceTimeMs for row in processedRows if row.inferenceTimeMs > 0]

    averageModelFps = sum(modelFpsValues) / len(modelFpsValues) if modelFpsValues else 0.0
    averageModelLatency = (
        sum(modelLatencyValues) / len(modelLatencyValues) if modelLatencyValues else 0.0
    )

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
        "average_model_fps_processed_frames": averageModelFps,
        "average_effective_pipeline_fps_all_frames": averageFps,
        "average_latency_ms_processed_frames": averageModelLatency,
        "average_effective_latency_ms_all_frames": averageLatency,
    }


def _summarizeFpsByVideo(rows):
    summary = {}
    if not rows:
        return summary

    grouped = {}
    for row in rows:
        grouped.setdefault(row.videoName, []).append(row)

    for videoName, group in grouped.items():
        totalFrames = len(group)
        avgFps = sum(item.fps for item in group) / totalFrames
        avgLatency = sum(item.totalTimeMs for item in group) / totalFrames
        summary[videoName] = {
            "averageFps": avgFps,
            "averageLatencyMs": avgLatency,
        }

    return summary


def _median(values):
    count = len(values)
    if count == 0:
        return 0.0
    midpoint = count // 2
    if count % 2 == 1:
        return values[midpoint]
    return (values[midpoint - 1] + values[midpoint]) / 2.0


def main():
    args = parseArgs()
    runImprovedEvaluation(
        modelPath=args.modelPath,
        frameDir=args.frameDir,
        groundTruthLabelDir=args.groundTruthLabelDir,
        baseOutputDir=args.baseOutputDir,
        outputDir=args.outputDir,
        similarityMethod=args.similarityMethod,
        similarityThreshold=args.similarityThreshold,
        pixelDifferenceThreshold=args.pixelDifferenceThreshold,
        featureSimilarityThreshold=args.featureSimilarityThreshold,
        temporalIouThreshold=args.temporalIouThreshold,
        recoveredConfidence=args.recoveredConfidence,
        confidenceThreshold=args.confidenceThreshold,
        imageSizeInt=args.imageSize,
        videoName=args.videoName,
        visualize=args.visualize,
    )


if __name__ == "__main__":
    main()
