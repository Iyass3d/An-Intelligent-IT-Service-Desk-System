"""Fine-tune a BERT-family classifier on the same tickets as the baselines."""
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from desk.config import ART, LABELS, REPORT, SEED
from desk.data import normalized
from desk.train import metrics


def aligned(path, reports=REPORT):
    """Match the source tickets to the split that was saved during baseline training."""
    dataset = json.loads((reports / "dataset.json").read_text())
    if sha256(path.read_bytes()).hexdigest() != dataset["sha256"]:
        raise ValueError("The CSV checksum differs from the original split")

    tickets = pd.read_csv(path).dropna(subset=["Document", "Topic_group"]).copy()
    tickets["id"] = tickets["Document"].map(
        lambda text: sha256(normalized(text).encode()).hexdigest()
    )
    splits = pd.read_csv(reports / "splits.csv.gz")
    tickets = splits.merge(tickets.drop_duplicates("id"), on="id", validate="one_to_one")
    if (
        len(tickets) != len(splits)
        or not tickets["label"].eq(tickets["Topic_group"].str.strip()).all()
    ):
        raise ValueError("Missing or inconsistent labels in the split manifest")
    return tickets


def train(args):
    # Import the optional deep-learning packages only when training BERT.
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"

    tickets = aligned(args.csv)
    category_ids = {category: index for index, category in enumerate(LABELS)}
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=category_ids,
    ).to(device)

    def prepare_batch(rows):
        texts, categories = zip(*rows)
        inputs = tokenizer(
            list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        targets = torch.tensor([category_ids[name] for name in categories], device=device)
        return inputs.to(device), targets

    def make_loader(split):
        subset = tickets[tickets["split"] == split]
        rows = list(zip(subset["Document"], subset["label"]))
        return DataLoader(
            rows, batch_size=args.batch_size, shuffle=(split == "train"), collate_fn=prepare_batch
        )

    def predict_split(classifier, loader):
        actual, predicted = [], []
        classifier.eval()
        with torch.inference_mode():
            for inputs, targets in loader:
                predicted_ids = classifier(**inputs).logits.argmax(dim=1)
                actual.extend(LABELS[index] for index in targets.tolist())
                predicted.extend(LABELS[index] for index in predicted_ids.tolist())
        return actual, predicted

    train_loader = make_loader("train")
    validation_loader = make_loader("validation")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_score = -1
    history = []
    model_directory = ART / "bert"
    start = perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = model(**inputs, labels=targets).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        actual, predicted = predict_split(model, validation_loader)
        score = f1_score(actual, predicted, average="macro")
        history.append({"epoch": epoch, "macro_f1": score})
        print(f"Epoch {epoch}: validation macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            model.save_pretrained(model_directory, safe_serialization=True)
            tokenizer.save_pretrained(model_directory)

    training_seconds = perf_counter() - start
    best_model = AutoModelForSequenceClassification.from_pretrained(model_directory).to(device)
    actual, predicted = predict_split(best_model, make_loader("test"))
    result = {
        "validation_macro_f1": best_score,
        "setting": f"epoch {best_epoch}",
        "history": history,
        "test": metrics(actual, predicted),
        "training_seconds": training_seconds,
        "checkpoint": args.checkpoint,
        "learning_rate": 2e-5,
        "batch_size": args.batch_size,
        "max_length": 128,
        "seed": SEED,
        "device": device,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    report = {
        "name": f"{best_model.config.model_type} · {args.checkpoint}",
        "result": result,
        "source_sha256": sha256(args.csv.read_bytes()).hexdigest(),
        "split_sha256": sha256((REPORT / "splits.csv.gz").read_bytes()).hexdigest(),
    }
    (REPORT / "bert.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--checkpoint", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--batch-size", type=int, choices=range(1, 129), default=16)
    train(parser.parse_args())
