import json
import os
import joblib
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
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.net = AutoModelForSequenceClassification.from_pretrained(directory,local_files_only=True).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(directory,local_files_only=True)
        if [self.net.config.id2label[i] for i in range(len(LABELS))] != LABELS:
            raise ValueError("Unexpected category order in BERT artifact")
        self.name, self.margin = self.net.config.model_type, False

    def scores(self,texts):
        batches=[]
        with self.torch.inference_mode():
            for i in range(0,len(texts),16):
                t=self.tokenizer(texts[i:i+16],return_tensors="pt",padding=True,truncation=True,max_length=128)
                batches.append(self.net(**t).logits.softmax(-1).numpy())
        return np.concatenate(batches)


def active():
    if os.environ.get("DESK_TRANSFORMER"):
        return Bert(os.environ["DESK_TRANSFORMER"])
    report=json.loads((REPORT/"benchmark.json").read_text())
    name=report["selected"]
    return Classic(joblib.load(ART/report["models"][name]["file"]), name)
