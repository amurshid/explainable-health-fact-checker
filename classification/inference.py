# Standalone FP32 inference module for PUBHEALTH veracity classification (Step 6.1)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


# Official class order and champion model defaults
officialLabelsOrder = ("false", "mixture", "true", "unproven")
defaultBackboneName = "microsoft/deberta-v3-base"
defaultChampionExpName = "ablationC_headTail_keep_maxLen512_regDrop03Ls005"
defaultMlpHiddenDim = 512
defaultDropoutProb = 0.3
defaultMaxLength = 512
defaultSocialMode = "keep"
defaultOptimalTemperature = 1.087172
defaultBatchSize = 32
maskFillValueFp32 = -1e9


# Resolve repository root so shared/ imports and relative paths work from any cwd
def resolveRepoRoot():
    moduleFile = Path(__file__).resolve()
    candidateRoot = moduleFile.parents[1]
    if (candidateRoot / "shared").exists():
        return candidateRoot
    cwdPath = Path.cwd().resolve()
    for pathCandidate in [cwdPath, *cwdPath.parents]:
        if (pathCandidate / "shared").exists():
            return pathCandidate
    return candidateRoot


# Resolve default best_model directory for the champion experiment
def resolveDefaultModelDir(repoRoot=None):
    baseRoot = Path(repoRoot) if repoRoot is not None else resolveRepoRoot()
    return (
        baseRoot
        / "classification"
        / "artifacts"
        / "checkpoints"
        / defaultChampionExpName
        / "best_model"
    )


# Select best available compute device following retrieval/evaluate.py priority
def getDevice(requestedDevice=None):
    if requestedDevice is not None:
        deviceStr = str(requestedDevice).strip().lower()
        if deviceStr not in ("cuda", "mps", "cpu"):
            raise ValueError(
                f"Unsupported device '{requestedDevice}'. Choose from: cuda, mps, cpu."
            )
        if deviceStr == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested 'cuda' device, but CUDA is not available.")
        if deviceStr == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested 'mps' device, but MPS is not available.")
        return torch.device(deviceStr)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Resolve frozen optimal temperature T* from saved calibration artifacts or fallback default
def resolveOptimalTemperature(explicitTemperature=None, repoRoot=None):
    if explicitTemperature is not None:
        tempValue = float(explicitTemperature)
        if tempValue <= 0.0 or not np.isfinite(tempValue):
            raise ValueError(
                f"temperature must be a finite positive float, got {explicitTemperature}."
            )
        return tempValue

    baseRoot = Path(repoRoot) if repoRoot is not None else resolveRepoRoot()
    testGoldDir = baseRoot / "classification" / "artifacts" / "results" / "test_gold"
    candidateFiles = [
        testGoldDir / "calibration_summary.json",
        testGoldDir / "temperature_scaling.json",
        testGoldDir / "error_analysis" / "error_analysis_summary.json",
    ]
    candidateKeys = (
        "optimalTemperature",
        "optimal_temperature",
        "temperature",
        "tStar",
    )

    for jsonPath in candidateFiles:
        if not jsonPath.exists():
            continue
        with open(jsonPath, "r", encoding="utf-8") as fileObj:
            payload = json.load(fileObj)
        for keyName in candidateKeys:
            if keyName in payload and payload[keyName] is not None:
                tempValue = float(payload[keyName])
                if tempValue > 0.0 and np.isfinite(tempValue):
                    return tempValue
        metadataBlock = payload.get("metadata")
        if isinstance(metadataBlock, dict):
            for keyName in candidateKeys:
                if keyName in metadataBlock and metadataBlock[keyName] is not None:
                    tempValue = float(metadataBlock[keyName])
                    if tempValue > 0.0 and np.isfinite(tempValue):
                        return tempValue

    return float(defaultOptimalTemperature)


# Custom FP32 Cross-Encoder classifier: DeBERTa-v3 + Masked Mean/Max Pooling + 2-Layer MLP
class debertaVeracityClassifier(nn.Module):
    def __init__(
        self,
        pretrainedModelName=None,
        numClasses=4,
        mlpHiddenDim=defaultMlpHiddenDim,
        dropoutProb=defaultDropoutProb,
    ):
        super().__init__()
        resolvedModelName = (
            pretrainedModelName if pretrainedModelName is not None else defaultBackboneName
        )
        if not (0.0 <= float(dropoutProb) < 1.0):
            raise ValueError(f"dropoutProb must be in [0.0, 1.0), got {dropoutProb}.")

        self.pretrainedModelName = resolvedModelName
        self.numClasses = int(numClasses)
        self.mlpHiddenDim = int(mlpHiddenDim)
        self.dropoutProb = float(dropoutProb)

        self.backboneConfig = AutoConfig.from_pretrained(resolvedModelName)
        self.backbone = AutoModel.from_pretrained(
            resolvedModelName,
            config=self.backboneConfig,
        )

        hiddenSize = int(self.backboneConfig.hidden_size)
        pooledDim = hiddenSize * 2

        # Two-layer MLP head outputting raw unnormalized logits for 4 veracity classes
        self.classifierHead = nn.Sequential(
            nn.Linear(pooledDim, self.mlpHiddenDim),
            nn.LayerNorm(self.mlpHiddenDim),
            nn.GELU(),
            nn.Dropout(self.dropoutProb),
            nn.Linear(self.mlpHiddenDim, self.numClasses),
        )

        self._initClassifierHeadWeights()
        self.to(dtype=torch.float32)

    # Initialize MLP linear layers with Xavier uniform and zero biases
    def _initClassifierHeadWeights(self):
        for moduleObj in self.classifierHead.modules():
            if isinstance(moduleObj, nn.Linear):
                nn.init.xavier_uniform_(moduleObj.weight)
                if moduleObj.bias is not None:
                    nn.init.zeros_(moduleObj.bias)

    # Compute attention-masked Mean Pooling and Max Pooling over token representations
    def computeMaskedMeanMaxPool(self, lastHiddenState, attentionMask):
        maskFloat = attentionMask.unsqueeze(-1).to(dtype=lastHiddenState.dtype)

        # Masked Mean Pooling across non-padding tokens
        summedEmbeddings = torch.sum(lastHiddenState * maskFloat, dim=1)
        tokenCounts = torch.clamp(maskFloat.sum(dim=1), min=1e-9)
        meanPooled = summedEmbeddings / tokenCounts

        # Masked Max Pooling ignoring padding positions
        isPaddingMask = attentionMask.unsqueeze(-1) == 0
        maskedForMax = lastHiddenState.masked_fill(isPaddingMask, maskFillValueFp32)
        maxPooled = torch.max(maskedForMax, dim=1).values

        return torch.cat([meanPooled, maxPooled], dim=-1)

    def forward(self, inputIds, attentionMask, tokenTypeIds=None):
        backboneInputs = {
            "input_ids": inputIds,
            "attention_mask": attentionMask,
        }
        if tokenTypeIds is not None:
            backboneInputs["token_type_ids"] = tokenTypeIds

        encoderOutputs = self.backbone(**backboneInputs)
        lastHiddenState = encoderOutputs.last_hidden_state
        pooledFeatures = self.computeMaskedMeanMaxPool(lastHiddenState, attentionMask)
        logits = self.classifierHead(pooledFeatures)
        return logits


# Normalize evidence input accepting either a concatenated string or a list of sentences
def prepareEvidenceText(evidenceInput):
    if isinstance(evidenceInput, str):
        cleanedText = " ".join(evidenceInput.split()).strip()
        if not cleanedText:
            raise ValueError("evidence string cannot be empty.")
        return cleanedText

    if isinstance(evidenceInput, (list, tuple)):
        validSentences = []
        for item in evidenceInput:
            if not isinstance(item, str):
                raise TypeError(
                    f"All elements in evidence list must be str, got {type(item).__name__}."
                )
            strippedItem = " ".join(item.split()).strip()
            if strippedItem:
                validSentences.append(strippedItem)
        if not validSentences:
            raise ValueError("evidence sentence list cannot be empty.")
        return " ".join(validSentences)

    raise TypeError(
        f"evidence must be str or list[str], got {type(evidenceInput).__name__}."
    )


# Normalize claim input and apply shared social preprocessing jointly to [claim, evidence]
def applySocialPair(claimText, evidenceInput, socialMode=defaultSocialMode):
    if not isinstance(claimText, str):
        raise TypeError(f"claim must be str, got {type(claimText).__name__}.")
    cleanedClaim = " ".join(claimText.split()).strip()
    if not cleanedClaim:
        raise ValueError("claim string cannot be empty.")

    cleanedEvidence = prepareEvidenceText(evidenceInput)

    repoRoot = resolveRepoRoot()
    if str(repoRoot) not in sys.path:
        sys.path.insert(0, str(repoRoot))

    from shared.social import apply_social_many

    processedPair = apply_social_many([cleanedClaim, cleanedEvidence], socialMode)
    return processedPair[0], processedPair[1]


# Load model config, tokenizer, FP32 weights, and calibrated temperature into one bundle
def loadVeracityArtifacts(
    modelDir=None,
    temperature=None,
    device=None,
):
    repoRoot = resolveRepoRoot()
    resolvedModelDir = (
        Path(modelDir).resolve() if modelDir is not None else resolveDefaultModelDir(repoRoot)
    )
    if not resolvedModelDir.exists():
        raise FileNotFoundError(f"Model directory not found: {resolvedModelDir}")

    configPath = resolvedModelDir / "config.json"
    weightsPath = resolvedModelDir / "model_state.pt"
    if not configPath.exists():
        raise FileNotFoundError(f"Missing config.json in {resolvedModelDir}")
    if not weightsPath.exists():
        raise FileNotFoundError(f"Missing model_state.pt in {resolvedModelDir}")

    with open(configPath, "r", encoding="utf-8") as fileObj:
        modelConfig = json.load(fileObj)

    trainConfig = modelConfig.get("trainConfig", {})
    backboneName = str(modelConfig.get("backboneName", defaultBackboneName))
    numClasses = int(modelConfig.get("numClasses", len(officialLabelsOrder)))
    mlpHiddenDim = int(modelConfig.get("mlpHiddenDim", defaultMlpHiddenDim))
    dropoutProb = float(modelConfig.get("dropoutProb", defaultDropoutProb))
    maxLength = int(trainConfig.get("maxLength", defaultMaxLength))
    socialMode = str(trainConfig.get("socialMode", defaultSocialMode))

    if numClasses != len(officialLabelsOrder):
        raise ValueError(
            f"Expected {len(officialLabelsOrder)} classes, got {numClasses} in config.json."
        )

    resolvedDevice = getDevice(device)
    resolvedTemperature = resolveOptimalTemperature(temperature, repoRoot=repoRoot)

    tokenizer = AutoTokenizer.from_pretrained(backboneName)
    model = debertaVeracityClassifier(
        pretrainedModelName=backboneName,
        numClasses=numClasses,
        mlpHiddenDim=mlpHiddenDim,
        dropoutProb=dropoutProb,
    )

    try:
        rawCheckpoint = torch.load(weightsPath, map_location="cpu", weights_only=True)
    except TypeError:
        rawCheckpoint = torch.load(weightsPath, map_location="cpu")

    if isinstance(rawCheckpoint, dict) and "model_state_dict" in rawCheckpoint:
        stateDict = rawCheckpoint["model_state_dict"]
    elif isinstance(rawCheckpoint, dict) and "state_dict" in rawCheckpoint:
        stateDict = rawCheckpoint["state_dict"]
    else:
        stateDict = rawCheckpoint

    model.load_state_dict(stateDict, strict=True)
    model.to(device=resolvedDevice, dtype=torch.float32)
    model.eval()

    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": resolvedDevice,
        "modelDir": str(resolvedModelDir),
        "backboneName": backboneName,
        "maxLength": maxLength,
        "socialMode": socialMode,
        "temperature": resolvedTemperature,
        "labelsOrder": list(officialLabelsOrder),
        "modelConfig": modelConfig,
    }


# Compute calibrated FP32 probabilities from raw logits via Temperature Scaling
def computeCalibratedProbabilities(rawLogitsArray, temperatureValue):
    logitsFp32 = np.asarray(rawLogitsArray, dtype=np.float32)
    scaledLogits = logitsFp32 / np.float32(temperatureValue)
    shiftedLogits = scaledLogits - np.max(scaledLogits, axis=-1, keepdims=True)
    expValues = np.exp(shiftedLogits)
    return expValues / np.sum(expValues, axis=-1, keepdims=True)


# Run batched FP32 Cross-Encoder inference with Dynamic Padding and Temperature Scaling
def predictVeracityBatch(
    claims,
    evidences,
    artifacts=None,
    modelDir=None,
    temperature=None,
    batchSize=defaultBatchSize,
    device=None,
):
    if not isinstance(claims, (list, tuple)) or not isinstance(evidences, (list, tuple)):
        raise TypeError("claims and evidences must be lists or tuples.")
    if len(claims) == 0:
        raise ValueError("claims list cannot be empty.")
    if len(claims) != len(evidences):
        raise ValueError(
            f"claims and evidences must have the same length ({len(claims)} vs {len(evidences)})."
        )
    if int(batchSize) <= 0:
        raise ValueError(f"batchSize must be positive, got {batchSize}.")

    loadedArtifacts = (
        artifacts
        if artifacts is not None
        else loadVeracityArtifacts(modelDir=modelDir, temperature=temperature, device=device)
    )

    model = loadedArtifacts["model"]
    tokenizer = loadedArtifacts["tokenizer"]
    resolvedDevice = loadedArtifacts["device"]
    maxLength = int(loadedArtifacts["maxLength"])
    socialMode = str(loadedArtifacts["socialMode"])
    labelsOrder = loadedArtifacts["labelsOrder"]
    resolvedTemp = (
        resolveOptimalTemperature(temperature)
        if temperature is not None
        else float(loadedArtifacts["temperature"])
    )

    processedClaims = []
    processedEvidences = []
    for claimItem, evidenceItem in zip(claims, evidences):
        cleanClaim, cleanEvidence = applySocialPair(claimItem, evidenceItem, socialMode)
        processedClaims.append(cleanClaim)
        processedEvidences.append(cleanEvidence)

    allLogitsList = []
    stepSize = int(batchSize)

    with torch.inference_mode():
        for startIdx in range(0, len(processedClaims), stepSize):
            endIdx = startIdx + stepSize
            batchClaims = processedClaims[startIdx:endIdx]
            batchEvidences = processedEvidences[startIdx:endIdx]

            encodedBatch = tokenizer(
                batchClaims,
                batchEvidences,
                padding=True,
                truncation=True,
                max_length=maxLength,
                return_tensors="pt",
            )
            inputIds = encodedBatch["input_ids"].to(resolvedDevice)
            attentionMask = encodedBatch["attention_mask"].to(resolvedDevice)
            tokenTypeIds = encodedBatch.get("token_type_ids")
            if tokenTypeIds is not None:
                tokenTypeIds = tokenTypeIds.to(resolvedDevice)

            batchLogits = model(
                inputIds=inputIds,
                attentionMask=attentionMask,
                tokenTypeIds=tokenTypeIds,
            )
            allLogitsList.append(batchLogits.detach().to(dtype=torch.float32).cpu().numpy())

    logitsMatrix = np.concatenate(allLogitsList, axis=0)
    calibratedProbsMatrix = computeCalibratedProbabilities(logitsMatrix, resolvedTemp)

    resultsList = []
    for rowIdx in range(len(processedClaims)):
        rowLogits = logitsMatrix[rowIdx]
        rowProbs = calibratedProbsMatrix[rowIdx]
        predIdx = int(np.argmax(rowProbs))
        predLabel = labelsOrder[predIdx]

        probsDict = {
            labelName: round(float(rowProbs[colIdx]), 6)
            for colIdx, labelName in enumerate(labelsOrder)
        }
        logitsDict = {
            labelName: round(float(rowLogits[colIdx]), 6)
            for colIdx, labelName in enumerate(labelsOrder)
        }

        resultsList.append({
            "label": predLabel,
            "labelIndex": predIdx,
            "confidence": round(float(rowProbs[predIdx]), 6),
            "probabilities": probsDict,
            "rawLogits": logitsDict,
            "temperature": round(float(resolvedTemp), 6),
            "socialMode": socialMode,
            "maxLength": maxLength,
        })

    return resultsList


# Run single-claim veracity prediction accepting evidence as str or list[str]
def predictVeracity(
    claim,
    evidence,
    artifacts=None,
    modelDir=None,
    temperature=None,
    device=None,
):
    batchOutput = predictVeracityBatch(
        claims=[claim],
        evidences=[evidence],
        artifacts=artifacts,
        modelDir=modelDir,
        temperature=temperature,
        batchSize=1,
        device=device,
    )
    return batchOutput[0]


# Print formatted summary table for batch predictions (both fresh runs and cached loads)
def printBatchSummary(recordsList, executionMode, outputPath=None, elapsedSec=None):
    totalCount = len(recordsList)
    confidences = np.array([float(r["confidence"]) for r in recordsList], dtype=np.float64)
    labelCounts = {labelName: 0 for labelName in officialLabelsOrder}
    for record in recordsList:
        labelName = str(record["label"])
        if labelName in labelCounts:
            labelCounts[labelName] += 1

    print("=" * 90)
    print("VERACITY CLASSIFICATION INFERENCE SUMMARY (FP32 + TEMPERATURE SCALING)")
    print("=" * 90)
    print(f"Execution Mode    : {executionMode}")
    print(f"Total Predictions : {totalCount}")
    if outputPath is not None:
        print(f"Output File       : {outputPath}")
    if elapsedSec is not None:
        print(f"Inference Time    : {elapsedSec:.2f}s")
    print(
        f"Calibrated Conf   : mean={float(np.mean(confidences)):.4f} | "
        f"median={float(np.median(confidences)):.4f} | "
        f"min={float(np.min(confidences)):.4f} | max={float(np.max(confidences)):.4f}"
    )
    print("-" * 90)
    print(f"{'Predicted Class':<18} {'Count':>10} {'Share (%)':>12}")
    print("-" * 90)
    for labelName in officialLabelsOrder:
        countVal = labelCounts[labelName]
        sharePct = (countVal / totalCount) * 100.0 if totalCount > 0 else 0.0
        print(f"{labelName:<18} {countVal:>10d} {sharePct:>11.1f}%")
    print("=" * 90)


# CLI entrypoint supporting single-claim prediction and cached JSONL batch inference
def main():
    parser = argparse.ArgumentParser(
        description="FP32 DeBERTa-v3 veracity classification inference with Temperature Scaling."
    )
    parser.add_argument("--modelDir", default=None, help="Path to best_model directory.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override calibration temperature T* (default: auto-loaded or 1.087172).",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=("cuda", "mps", "cpu"),
        help="Compute device override.",
    )
    parser.add_argument(
        "--batchSize",
        type=int,
        default=defaultBatchSize,
        help="Batch size for JSONL inference.",
    )
    parser.add_argument("--claim", default=None, help="Single health claim text.")
    parser.add_argument(
        "--evidence",
        default=None,
        help="Single concatenated evidence text.",
    )
    parser.add_argument(
        "--sentences",
        nargs="+",
        default=None,
        help="List of evidence sentences (e.g., 3 retrieved sentences).",
    )
    parser.add_argument(
        "--inputJsonl",
        default=None,
        help="Input JSONL with claim/sentences (or claim_id + sentences).",
    )
    parser.add_argument(
        "--outputJsonl",
        default=None,
        help="Output JSONL path for batch predictions (supports cache reuse).",
    )
    parser.add_argument(
        "--splitForClaimLookup",
        default="test",
        choices=("train", "val", "test"),
        help="PUBHEALTH split used to resolve claim text when input JSONL only has claim_id.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if outputJsonl already exists.",
    )
    args = parser.parse_args()

    if args.inputJsonl is not None:
        outputPath = Path(args.outputJsonl) if args.outputJsonl is not None else None
        if outputPath is not None and outputPath.exists() and not args.force:
            cachedRecords = []
            with open(outputPath, "r", encoding="utf-8") as fileObj:
                for lineText in fileObj:
                    strippedLine = lineText.strip()
                    if strippedLine:
                        cachedRecords.append(json.loads(strippedLine))
            printBatchSummary(
                cachedRecords,
                executionMode="LOADED FROM CACHE",
                outputPath=outputPath,
            )
            return

        inputPath = Path(args.inputJsonl)
        if not inputPath.exists():
            raise FileNotFoundError(f"Input JSONL not found: {inputPath}")

        rawRows = []
        with open(inputPath, "r", encoding="utf-8") as fileObj:
            for lineText in fileObj:
                strippedLine = lineText.strip()
                if strippedLine:
                    rawRows.append(json.loads(strippedLine))

        if not rawRows:
            raise ValueError(f"Input JSONL is empty: {inputPath}")

        needsClaimLookup = any("claim" not in rowObj for rowObj in rawRows)
        claimLookupMap = {}
        if needsClaimLookup:
            repoRoot = resolveRepoRoot()
            if str(repoRoot) not in sys.path:
                sys.path.insert(0, str(repoRoot))
            from shared.pubhealth import load_split

            splitRecords = load_split(args.splitForClaimLookup)
            claimLookupMap = {
                str(item["claim_id"]).strip(): str(item["claim"])
                for item in splitRecords
            }

        claimsList = []
        evidencesList = []
        for rowIdx, rowObj in enumerate(rawRows):
            if "claim" in rowObj:
                claimStr = str(rowObj["claim"])
            elif "claim_id" in rowObj:
                cidKey = str(rowObj["claim_id"]).strip()
                if cidKey not in claimLookupMap:
                    raise KeyError(
                        f"claim_id '{cidKey}' not found in split '{args.splitForClaimLookup}'."
                    )
                claimStr = claimLookupMap[cidKey]
            else:
                raise KeyError(f"Row {rowIdx} must contain 'claim' or 'claim_id'.")

            if "sentences" in rowObj:
                evidenceVal = rowObj["sentences"]
            elif "evidence" in rowObj:
                evidenceVal = rowObj["evidence"]
            else:
                raise KeyError(f"Row {rowIdx} must contain 'sentences' or 'evidence'.")

            claimsList.append(claimStr)
            evidencesList.append(evidenceVal)

        startTime = time.perf_counter()
        artifacts = loadVeracityArtifacts(
            modelDir=args.modelDir,
            temperature=args.temperature,
            device=args.device,
        )
        predictionsList = predictVeracityBatch(
            claims=claimsList,
            evidences=evidencesList,
            artifacts=artifacts,
            batchSize=args.batchSize,
        )
        elapsedSec = time.perf_counter() - startTime

        mergedRecords = []
        for rowObj, predObj in zip(rawRows, predictionsList):
            mergedEntry = {}
            if "claim_id" in rowObj:
                mergedEntry["claim_id"] = str(rowObj["claim_id"])
            if "article_id" in rowObj:
                mergedEntry["article_id"] = str(rowObj["article_id"])
            mergedEntry.update(predObj)
            mergedRecords.append(mergedEntry)

        if outputPath is not None:
            outputPath.parent.mkdir(parents=True, exist_ok=True)
            with open(outputPath, "w", encoding="utf-8") as fileObj:
                for entryObj in mergedRecords:
                    fileObj.write(json.dumps(entryObj) + "\n")

        printBatchSummary(
            mergedRecords,
            executionMode="FRESH INFERENCE",
            outputPath=outputPath,
            elapsedSec=elapsedSec,
        )
        return

    if args.claim is None or (args.evidence is None and args.sentences is None):
        raise ValueError(
            "Provide either --inputJsonl for batch mode, or --claim with --evidence/--sentences."
        )

    evidenceInput = args.sentences if args.sentences is not None else args.evidence
    singleResult = predictVeracity(
        claim=args.claim,
        evidence=evidenceInput,
        modelDir=args.modelDir,
        temperature=args.temperature,
        device=args.device,
    )
    print(json.dumps(singleResult, indent=2))


if __name__ == "__main__":
    main()