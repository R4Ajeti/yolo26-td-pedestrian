import argparse
import csv
import json
import time
from pathlib import Path

from detection_evaluator import DetectionEvaluator
from fps_statistic import FpsStatistic
from prediction_visualizer import PredictionVisualizer
from yolo26_inference_runner import Yolo26InferenceRunner


def parseArgs():
    parser = argparse.ArgumentParser(description="Run YOLO26 inference and evaluation")
    parser.add_argument(
        "--modelPath",
        default="weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt",
    )
    parser.add_argument("--frameDir", default="output/ch3_train/frame")
    parser.add_argument("--groundTruthLabelDir", default="output/ch3_train/label")
    parser.add_argument("--outputDir", default="output/yolo26n")
    parser.add_argument("--confidenceThreshold", type=float, default=0.25)
    parser.add_argument("--iouThreshold", type=float, default=0.50)
    parser.add_argument("--imageSize", type=int, default=640)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--videoName", type=str, default=None)
    return parser.parse_args()


def runEvaluation(
    modelPath,
    frameDir,
    groundTruthLabelDir,
    outputDir,
    confidenceThreshold=0.25,
    iouThreshold=0.50,
    imageSizeInt=640,
    videoName=None,
    visualize=False,
):
    modelPath = Path(modelPath)
    frameDir = Path(frameDir)
    groundTruthLabelDir = Path(groundTruthLabelDir)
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
        "output_dir": str(outputDir),
        "confidence_threshold": confidenceThreshold,
        "iou_threshold": iouThreshold,
        "image_size": imageSizeInt,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(metadataDir / "inference_config.json", "w", encoding="utf-8") as fileHandle:
        json.dump(config, fileHandle, indent=2, ensure_ascii=True)

    runner = Yolo26InferenceRunner(modelPath, confidenceThreshold, imageSizeInt)
    fpsStat = FpsStatistic()

    if videoName:
        videoNames = [videoName]
    else:
        videoNames = [path.name for path in frameDir.iterdir() if path.is_dir()]

    if not videoNames:
        raise FileNotFoundError(f"No video folders found in {frameDir}")

    print(f"[OK] Model loaded: {modelPath}")
    print(f"[OK] Found {len(videoNames)} video frame folders")
    print("[OK] Running inference...")

    timingMap = {}

    for name in sorted(videoNames):
        frameFolder = frameDir / name
        if not frameFolder.exists():
            print(f"[WARN] Missing frame folder: {frameFolder}")
            continue

        outputVideoLabelDir = labelDir / name
        results = runner.runOnVideoFrames(frameFolder, outputLabelDir=outputVideoLabelDir)
        timingMap[name] = {}

        for result in results:
            frameId = result["frameId"]
            timing = result["timing"]
            fpsStat.addFrameTiming(name, frameId, timing.inferenceTimeMs, timing.totalTimeMs)
            timingMap[name][frameId] = timing

        print(f"[OK] Saved predicted labels for {name}")

    print(f"[OK] Saved predicted labels to {labelDir}")

    evaluator = DetectionEvaluator(iouThreshold=iouThreshold)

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

    fpsSummary = fpsStat.saveSummary(resultDir / "fps_summary.json")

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
            timing = timingMap.get(row["videoName"], {}).get(row["frameId"])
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
    fpsByVideo = _summarizeFpsByVideo(fpsStat.getRows())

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
        "iou_threshold": iouThreshold,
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
        "average_fps": fpsSummary["average_fps"],
        "average_latency_ms": fpsSummary["average_latency_ms"],
    }

    with open(resultDir / "evaluation_summary.json", "w", encoding="utf-8") as fileHandle:
        json.dump(evaluationSummary, fileHandle, indent=2, ensure_ascii=True)

    confusionSummary = {
        "class_id": 0,
        "class_name": "text",
        "true_positives": overall["tp"],
        "false_positives": overall["fp"],
        "false_negatives": overall["fn"],
        "per_video": [
            {
                "video_name": metric["videoName"],
                "true_positives": metric["tp"],
                "false_positives": metric["fp"],
                "false_negatives": metric["fn"],
            }
            for metric in videoMetrics
        ],
    }

    with open(resultDir / "confusion_summary.json", "w", encoding="utf-8") as fileHandle:
        json.dump(confusionSummary, fileHandle, indent=2, ensure_ascii=True)

    if visualize:
        print("[OK] Generating visualization videos...")
        visualizer = PredictionVisualizer(
            frameDir,
            groundTruthLabelDir,
            labelDir,
            outputDir,
            iouThreshold=iouThreshold,
        )
        fpsRows = fpsStat.getRows()
        for name in sorted(videoNames):
            visualizer.visualizePredictionVideo(name, fpsRows)
            visualizer.visualizeComparisonVideo(name, frameRows, fpsRows)

    print("[OK] Evaluation complete")
    print(f"[RESULT] Precision: {overall['precision']:.4f}")
    print(f"[RESULT] Recall: {overall['recall']:.4f}")
    print(f"[RESULT] F1-score: {overall['f1']:.4f}")
    print(f"[RESULT] mAP@50: {overall['map50']:.4f}")
    print(f"[RESULT] mAP@50:95: {overall['map5095']:.4f}")
    print(f"[RESULT] Average FPS: {fpsSummary['average_fps']:.2f}")
    print(f"[OK] Results saved to {resultDir}")

    return evaluationSummary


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


def main():
    args = parseArgs()
    runEvaluation(
        modelPath=args.modelPath,
        frameDir=args.frameDir,
        groundTruthLabelDir=args.groundTruthLabelDir,
        outputDir=args.outputDir,
        confidenceThreshold=args.confidenceThreshold,
        iouThreshold=args.iouThreshold,
        imageSizeInt=args.imageSize,
        videoName=args.videoName,
        visualize=args.visualize,
    )


if __name__ == "__main__":
    main()
