from pathlib import Path
import re
import xml.etree.ElementTree as ET


class AnnotationParser:
    def __init__(self, datasetDir, outputDir):
        self.datasetDir = Path(datasetDir)
        self.outputDir = Path(outputDir)

    def parseDataset(self):
        if not self.datasetDir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.datasetDir}")

        videoPaths = sorted(self.datasetDir.glob("*.mp4"))
        if not videoPaths:
            raise FileNotFoundError(f"No .mp4 videos found in {self.datasetDir}")

        parsedAnnotationDict = {}
        for videoPath in videoPaths:
            videoName = videoPath.stem
            parsedAnnotationDict[videoName] = self.parseVideo(videoPath)

        return parsedAnnotationDict

    def parseVideo(self, videoPath):
        videoPath = Path(videoPath)
        videoName = videoPath.stem

        xmlPath = self.datasetDir / f"{videoName}_GT.xml"
        vocPath = self.datasetDir / f"{videoName}_GT_voc.txt"
        txtPath = self.datasetDir / f"{videoName}_GT.txt"

        vocMapping = {}
        if vocPath.exists():
            vocMapping = self._loadVocMapping(vocPath)

        frames = {}
        annotationSource = None

        if xmlPath.exists():
            frames = self._parseXmlAnnotation(xmlPath, vocMapping)
            if self._hasAnnotations(frames):
                annotationSource = "xml"
            else:
                print(f"[AnnotationParser] XML found but empty for {videoName}")

        if annotationSource is None and vocPath.exists():
            frames = self._parseTxtAnnotation(vocPath, "voc")
            if self._hasAnnotations(frames):
                annotationSource = "voc"

        if annotationSource is None and txtPath.exists():
            frames = self._parseTxtAnnotation(txtPath, "txt")
            if self._hasAnnotations(frames):
                annotationSource = "txt"

        if annotationSource is None:
            if xmlPath.exists():
                annotationSource = "xml"
            elif vocPath.exists():
                annotationSource = "voc"
            elif txtPath.exists():
                annotationSource = "txt"
            else:
                annotationSource = "none"

        print(f"[AnnotationParser] {videoName} -> {annotationSource}")
        return {
            "annotationSource": annotationSource,
            "frames": frames,
        }

    def _parseXmlAnnotation(self, xmlPath, vocMapping):
        frames = {}
        try:
            tree = ET.parse(xmlPath)
            root = tree.getroot()
        except ET.ParseError as exc:
            print(f"[AnnotationParser] Failed to parse XML {xmlPath.name}: {exc}")
            return frames

        for frameElem in root.findall(".//frame"):
            frameIdRaw = frameElem.get("ID")
            if frameIdRaw is None:
                continue

            try:
                frameId = int(frameIdRaw)
            except ValueError:
                continue

            frameIdStr = f"{frameId:06d}"
            objects = []
            for objElem in frameElem.findall(".//object"):
                points = []
                for pointElem in objElem.findall(".//Point"):
                    xRaw = pointElem.get("x")
                    yRaw = pointElem.get("y")
                    if xRaw is None or yRaw is None:
                        continue
                    try:
                        xVal = float(xRaw)
                        yVal = float(yRaw)
                    except ValueError:
                        continue
                    points.append((xVal, yVal))

                if len(points) < 2:
                    continue

                x1Val = min(point[0] for point in points)
                y1Val = min(point[1] for point in points)
                x2Val = max(point[0] for point in points)
                y2Val = max(point[1] for point in points)

                transcription = objElem.get("Transcription")
                if transcription is not None:
                    transcription = transcription.strip()
                if transcription in [None, "", "##DONT#CARE##"]:
                    objId = objElem.get("ID")
                    if objId and objId in vocMapping:
                        transcription = vocMapping[objId]
                    else:
                        transcription = None

                objects.append(
                    {
                        "bboxXYXY": [x1Val, y1Val, x2Val, y2Val],
                        "transcription": transcription,
                        "source": "xml",
                    }
                )

            if objects:
                frames[frameIdStr] = objects

        return frames

    def _parseTxtAnnotation(self, txtPath, sourceLabel):
        frames = {}
        with open(txtPath, "r", encoding="utf-8", errors="ignore") as fileHandle:
            for line in fileHandle:
                line = line.strip().replace("\ufeff", "")
                if not line:
                    continue

                numberTokens = re.findall(r"-?\d+(?:\.\d+)?", line)
                if len(numberTokens) < 5:
                    continue

                try:
                    frameId = int(float(numberTokens[0]))
                except ValueError:
                    continue

                coordNumbers = [float(n) for n in numberTokens[1:]]
                evenCount = len(coordNumbers) - (len(coordNumbers) % 2)
                if evenCount < 4:
                    continue

                pointValues = coordNumbers[:evenCount]
                points = []
                for idx in range(0, len(pointValues), 2):
                    points.append((pointValues[idx], pointValues[idx + 1]))

                x1Val = min(point[0] for point in points)
                y1Val = min(point[1] for point in points)
                x2Val = max(point[0] for point in points)
                y2Val = max(point[1] for point in points)

                transcription = self._extractTranscription(line)
                if transcription in [None, "", "##DONT#CARE##"]:
                    transcription = None

                frameIdStr = f"{frameId:06d}"
                frames.setdefault(frameIdStr, []).append(
                    {
                        "bboxXYXY": [x1Val, y1Val, x2Val, y2Val],
                        "transcription": transcription,
                        "source": sourceLabel,
                    }
                )

        if not frames:
            print(f"[AnnotationParser] No box annotations found in {txtPath.name}")

        return frames

    def _extractTranscription(self, line):
        quoted = re.findall(r'"(.*?)"', line)
        if quoted:
            value = quoted[-1].strip()
            return value if value else None

        parts = [part.strip() for part in re.split(r"[,\t]", line) if part.strip()]
        for part in reversed(parts):
            if re.search(r"[A-Za-z]", part):
                return part

        return None

    def _loadVocMapping(self, vocPath):
        mapping = {}
        with open(vocPath, "r", encoding="utf-8", errors="ignore") as fileHandle:
            for line in fileHandle:
                line = line.strip().replace("\ufeff", "")
                if not line:
                    continue

                quoted = re.findall(r'"(.*?)"', line)
                if len(quoted) >= 2:
                    mapping[quoted[0]] = quoted[1]
                    continue

                parts = [part.strip() for part in line.split(",") if part.strip()]
                if len(parts) >= 2:
                    mapping[parts[0].strip('"')] = parts[1].strip('"')

        return mapping

    def _hasAnnotations(self, frames):
        if not frames:
            return False

        for frameObjects in frames.values():
            if frameObjects:
                return True

        return False
