import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
import os
import numpy as np
from .config import ART, REPORT, LABELS


class Classic:
    def __init__(self, pipeline, name):
        self.name, self.pipeline = name, pipeline
        if list(pipeline.classes_) != LABELS:
            raise ValueError("Unexpected category order")
        self.margin = hasattr(pipeline, "decision_function")

    def scores(self, texts):
        if self.margin:
            return self.pipeline.decision_function(texts)
        return self.pipeline.predict_proba(texts)


class Bert:
    def __init__(self, directory, reports=REPORT):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.report_directory = reports
        self.torch = torch
        self.net = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        if [self.net.config.id2label[i] for i in range(len(LABELS))] != LABELS:
            raise ValueError("Unexpected category order in BERT artifact")
        self.architecture = self.net.config.model_type
        self.name = {"bert": "BERT", "distilbert": "DistilBERT"}.get(self.architecture, self.architecture)
        self.margin = False

    def scores(self, texts):
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 16):
                inputs = self.tokenizer(
                    texts[start:start + 16], return_tensors="pt",
                    padding=True, truncation=True, max_length=128
                )
                batches.append(self.net(**inputs).logits.softmax(-1).numpy())
        return np.concatenate(batches)


def released_model():
    """Cache the project's fine-tuned weights and their matching evaluation reports."""
    folder = ART / "benchmark-2"
    if folder.is_dir():
        return folder

    url = ("https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/"
           "releases/download/benchmark-2/service-desk-models.zip")
    digest = "23c2266873aa492c8691c18e729210bae3395b53a1d67ba701006665b6f8c76a"
    print("Downloading the fine-tuned BERT model for the first run (24 MB)...", flush=True)
    ART.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ART) as temp:
        archive = Path(temp) / "models.zip"
        with urlopen(url, timeout=120) as response:
            archive.write_bytes(response.read())
        if sha256(archive.read_bytes()).hexdigest() != digest:
            raise ValueError("The BERT download did not match the published checksum. Run again.")
        bundle = Path(temp) / "bundle"
        with ZipFile(archive) as saved:
            for name in saved.namelist():
                if name.startswith(("artifacts/bert/", "reports/")):
                    saved.extract(name, bundle)
        # Publish only a complete download. Two launches can share the same cache.
        try:
            bundle.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
    return folder


def active():
    directory = os.environ.get("DESK_TRANSFORMER")
    if directory:
        return Bert(Path(directory))
    # A packaged or locally trained copy can run offline.
    local = ART / "bert"
    config = local / "config.json"
    required = [config, local / "model.safetensors", local / "tokenizer.json",
                REPORT / "bert.json", REPORT / "benchmark.json",
                REPORT / "dataset.json", REPORT / "splits.csv.gz"]
    if all(path.is_file() for path in required):
        if json.loads(config.read_text()).get("model_type") == "bert":
            return Bert(local)
    bundle = released_model()
    return Bert(bundle / "artifacts/bert", bundle / "reports")
