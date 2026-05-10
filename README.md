# ICDAR/RRC CH3 Dataset Preparation

This folder contains a reusable pipeline to parse ICDAR/RRC CH3 video text annotations, convert them to YOLO-style labels, and generate labeled videos.

## Structure

- code
- notebook
- dataset
- output

## Run the pipeline

python code/run_prepare_dataset.py \
  --datasetDir dataset/ch3_train \
  --outputDir output/ch3_train \
  --visualize

## Visualize only

python code/video_label_visualizer.py \
  --datasetDir dataset/ch3_train \
  --outputDir output/ch3_train \
  --all

## YOLO26 Inference and Evaluation

Model path:

weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt

Expected inputs:

- Frames: output/ch3_train/frame
- Ground-truth labels: output/ch3_train/label

Run inference and evaluation:

python code/run_yolo26_evaluation.py \
  --modelPath weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt \
  --frameDir output/ch3_train/frame \
  --groundTruthLabelDir output/ch3_train/label \
  --outputDir output/yolo26n \
  --confidenceThreshold 0.25 \
  --iouThreshold 0.50

Run with visualization:

python code/run_yolo26_evaluation.py \
  --modelPath weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt \
  --frameDir output/ch3_train/frame \
  --groundTruthLabelDir output/ch3_train/label \
  --outputDir output/yolo26n \
  --confidenceThreshold 0.25 \
  --iouThreshold 0.50 \
  --visualize

Run one video only:

python code/run_yolo26_evaluation.py \
  --modelPath weight/yolo26n-cocotext-v20-epoch-90-bs-15-size-640-weight_v7.pt \
  --frameDir output/ch3_train/frame \
  --groundTruthLabelDir output/ch3_train/label \
  --outputDir output/yolo26n \
  --videoName Video_10_1_1 \
  --visualize

Metrics and interpretation:

- Precision, recall, and F1-score summarize detection quality.
- mAP@50 and mAP@50:95 measure average precision at IoU thresholds.
- FPS and latency summarize runtime performance.
- Accuracy is not a preferred object detection metric because it ignores localization and class-wise matching.
