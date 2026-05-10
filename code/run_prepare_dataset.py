import argparse

from annotation_parser import AnnotationParser
from dataset_summary import DatasetSummary
from video_label_visualizer import VideoLabelVisualizer
from yolo_label_converter import YoloLabelConverter


def parseArgs():
    parser = argparse.ArgumentParser(description="Prepare ICDAR/RRC CH3 dataset")
    parser.add_argument("--datasetDir", default="dataset/ch3_train")
    parser.add_argument("--outputDir", default="output/ch3_train")
    parser.add_argument("--visualize", action="store_true", help="Generate videos")
    return parser.parse_args()


def runPipeline(datasetDir, outputDir, visualize=False):
    annotationParser = AnnotationParser(datasetDir, outputDir)
    parsedAnnotationDict = annotationParser.parseDataset()

    labelConverter = YoloLabelConverter(datasetDir, outputDir)
    annotationJson = labelConverter.convertDataset(parsedAnnotationDict)

    datasetSummary = DatasetSummary(datasetDir, outputDir)
    summary = datasetSummary.generateSummary(parsedAnnotationDict)

    if visualize:
        visualizer = VideoLabelVisualizer(datasetDir, outputDir)
        visualizer.visualizeAllVideos()

    return {
        "parsedAnnotations": parsedAnnotationDict,
        "annotationJson": annotationJson,
        "summary": summary,
    }


def main():
    args = parseArgs()
    runPipeline(args.datasetDir, args.outputDir, visualize=args.visualize)


if __name__ == "__main__":
    main()
