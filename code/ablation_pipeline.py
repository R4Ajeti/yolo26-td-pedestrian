from pathlib import Path

from ablation_experiment_runner import AblationExperimentRunner
from ablation_reporter import AblationReporter
from ablation_visualizer import AblationVisualizer


class AblationPipeline:
    def __init__(
        self,
        modelPath,
        frameDir,
        groundTruthLabelDir,
        baselineOutputDir,
        similarityOutputDir,
        iouOutputDir,
        comparisonOutputDir,
        confidenceThreshold=0.25,
        iouThreshold=0.50,
        imageSizeInt=640,
        similarityMethod="ssim",
        similarityThreshold=0.95,
        pixelDifferenceThreshold=0.05,
        featureSimilarityThreshold=0.90,
        temporalIouThreshold=0.30,
        adaptiveIouMinThreshold=0.12,
        localMotionEnabled=True,
        localMotionRadiusMultiplier=8.0,
        localMotionMinNeighbors=1,
        localMotionBlend=0.50,
        recoveredConfidence=0.50,
        recoveryConfidencePenalty=0.30,
        unstableRemovalConfidenceThreshold=0.20,
        enableTemporalRecovery=True,
        enableUnstableRemoval=True,
        contextWindowInt=1,
        maxVideosInt=5,
        visualizeBool=False,
        forceRerunBool=True,
    ):
        self.comparisonOutputDir = Path(comparisonOutputDir)
        self.runner = AblationExperimentRunner(
            modelPath=modelPath,
            frameDir=frameDir,
            groundTruthLabelDir=groundTruthLabelDir,
            baselineOutputDir=baselineOutputDir,
            similarityOutputDir=similarityOutputDir,
            iouOutputDir=iouOutputDir,
            confidenceThreshold=confidenceThreshold,
            iouThreshold=iouThreshold,
            imageSizeInt=imageSizeInt,
            similarityMethod=similarityMethod,
            similarityThreshold=similarityThreshold,
            pixelDifferenceThreshold=pixelDifferenceThreshold,
            featureSimilarityThreshold=featureSimilarityThreshold,
            temporalIouThreshold=temporalIouThreshold,
            adaptiveIouMinThreshold=adaptiveIouMinThreshold,
            localMotionEnabled=localMotionEnabled,
            localMotionRadiusMultiplier=localMotionRadiusMultiplier,
            localMotionMinNeighbors=localMotionMinNeighbors,
            localMotionBlend=localMotionBlend,
            recoveredConfidence=recoveredConfidence,
            recoveryConfidencePenalty=recoveryConfidencePenalty,
            unstableRemovalConfidenceThreshold=unstableRemovalConfidenceThreshold,
            enableTemporalRecovery=enableTemporalRecovery,
            enableUnstableRemoval=enableUnstableRemoval,
            contextWindowInt=contextWindowInt,
            maxVideosInt=maxVideosInt,
            visualizeBool=visualizeBool,
            forceRerunBool=forceRerunBool,
        )
        self.reporter = AblationReporter(
            baselineOutputDir=baselineOutputDir,
            similarityOutputDir=similarityOutputDir,
            iouOutputDir=iouOutputDir,
            comparisonOutputDir=comparisonOutputDir,
        )
        self.visualizer = AblationVisualizer(comparisonOutputDir=comparisonOutputDir)

    def prepare(self):
        self.runner.validateInputs()
        selectedVideosList = self.runner.selectVideos()
        self.runner.resetOutputFolders(self.comparisonOutputDir)
        self._createComparisonFolders()
        return selectedVideosList

    def runBaseline(self):
        return self.runner.runBaselineExperiment()

    def runSimilarityOnly(self):
        return self.runner.runSimilarityExperiment()

    def runTemporalIouOnly(self):
        return self.runner.runTemporalIouExperiment()

    def buildReports(self):
        summaryComparisonDf = self.reporter.buildUnifiedComparisonTable()
        perVideoComparisonDf = self.reporter.buildPerVideoComparisonTable()
        self.visualizer.createAllPlots()
        self.runner.visualizeComparationVideo(self.comparisonOutputDir)
        summaryTextStr = self.reporter.generatePaperReadySummary()
        return {
            "summaryComparisonDf": summaryComparisonDf,
            "perVideoComparisonDf": perVideoComparisonDf,
            "summaryText": summaryTextStr,
        }

    def getConfigurationRows(self):
        return self.runner.getConfigurationRows(self.comparisonOutputDir)

    def getSelectedVideos(self):
        return list(self.runner.selectedVideoNamesList)

    def _createComparisonFolders(self):
        for folderNameStr in ["table", "plot", "summary"]:
            (self.comparisonOutputDir / folderNameStr).mkdir(parents=True, exist_ok=True)
