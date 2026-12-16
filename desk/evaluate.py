"""Measure the model, routing rules and explanations on held-out tickets."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from desk.app import create_app
from desk.config import ART, LABELS, REPORT, ROUTES, SEED
from desk.db import connect
from desk.model import Classic, active
from desk.finetune import aligned
from desk.train import metrics

# Expected teams from the prototype policy. Check the live router against them.
EXPECTED_TEAMS = {
    "Hardware": "Workplace Hardware",
    "HR Support": "HR Systems",
    "Access": "Identity & Access",
    "Miscellaneous": "Service Desk Triage",
    "Storage": "Storage Operations",
    "Purchase": "IT Procurement",
    "Internal Project": "Project Services",
    "Administrative rights": "Endpoint Administration",
}


def summarize(samples, column):
    values = [row[column] for row in samples if row[column] is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "min": min(values),
        "max": max(values),
    }


def run(csv, family=None):
    reports = REPORT
    model_file = None
    if family:
        baselines = json.loads((reports / "benchmark.json").read_text())["models"]
        record = baselines[family]
        model = Classic(joblib.load(ART / record["file"]), family)
        model_file = Path(record["file"]).stem
    else:
        model = active()
        family = model.name
        reports = model.report_directory
        directory = os.environ.get("DESK_TRANSFORMER")
        project_checkpoint = not directory or Path(directory).resolve() == (ART / "bert").resolve()
        if project_checkpoint and (reports / "bert.json").is_file():
            # The saved comparison uses a longer display name than the loaded network.
            trained = json.loads((reports / "bert.json").read_text())
            split_id = sha256((reports / "splits.csv.gz").read_bytes()).hexdigest()
            if (
                trained.get("split_sha256") == split_id
                and trained["name"].split(" · ", 1)[0] == model.architecture
            ):
                family = trained["name"]
                model_file = "bert"

    data = aligned(csv, reports)
    test = data[data["split"] == "test"].copy()
    predictions = []
    texts = test["Document"].tolist()
    for start in range(0, len(texts), 64):
        scores = model.scores(texts[start : start + 64])
        predictions.extend(LABELS[i] for i in scores.argmax(axis=1))
    test["prediction"] = predictions
    test["correct"] = test["prediction"] == test["label"]

    # Use up to five correct and five wrong predictions from each true category.
    samples = []
    skipped = 0
    with TemporaryDirectory() as directory:
        database = Path(directory) / "evaluation.sqlite"
        client = create_app(database, model).test_client()
        for _, group in test.groupby(["label", "correct"]):
            chosen = group.sample(n=min(5, len(group)), random_state=SEED)
            for ticket in chosen.itertuples():
                title, _, description = ticket.Document.strip().partition(" ")
                if not description or len(title) > 150 or len(description) > 3000:
                    skipped += 1
                    continue
                key = uuid4().hex
                start = perf_counter()
                response = client.post(
                    "/new",
                    data={
                        "key": key,
                        "title": title,
                        "description": description,
                    },
                    follow_redirects=True,
                )
                total_ms = 1000 * (perf_counter() - start)
                if response.status_code != 200:
                    raise RuntimeError(f"Ticket {ticket.id} returned HTTP {response.status_code}")
                with connect(database) as db:
                    saved = db.execute(
                        """
                        SELECT p.category, p.ms AS prediction_ms, e.payload, e.ms, e.error
                        FROM ticket t JOIN prediction p ON p.id = t.primary_prediction
                        JOIN explanation e ON e.prediction_id = p.id WHERE t.request_key = ?
                    """,
                        (key,),
                    ).fetchone()
                explanation = json.loads(saved["payload"]) if saved["payload"] else {}
                samples.append(
                    {
                        "id": ticket.id,
                        "actual": ticket.label,
                        "predicted": saved["category"],
                        "r2": explanation.get("fidelity"),
                        "mae": explanation.get("mae"),
                        "classification_ms": saved["prediction_ms"],
                        "explanation_ms": saved["ms"],
                        "total_ms": total_ms,
                        "explanation_error": saved["error"],
                    }
                )

    # Compare the expected team for the recorded label to the automatically assigned team.
    assigned = test["prediction"].map(ROUTES)
    expected = test["label"].map(EXPECTED_TEAMS)
    report = {
        "model": family,
        "method": "LIME text explainer",
        "split_sha256": sha256((reports / "splits.csv.gz").read_bytes()).hexdigest(),
        "sample_size": len(samples),
        "skipped": skipped,
        "rules_passed": sum(ROUTES[c] == team for c, team in EXPECTED_TEAMS.items()),
        "mapping_agreement": float((assigned == expected).mean()),
        "explanation_failures": sum(row["explanation_error"] is not None for row in samples),
        "metrics": {},
        "samples": samples,
    }
    for key in ["r2", "mae", "classification_ms", "explanation_ms", "total_ms"]:
        report["metrics"][key] = summarize(samples, key)
    payload = json.dumps(report, indent=2)
    # Retain the historical filename for scripts which read the most recent run.
    (reports / "operations.json").write_text(payload)
    if model_file:
        (reports / f"operations-{model_file}.json").write_text(payload)

    figure, axes = plt.subplots(figsize=(10, 7))
    matrix = metrics(test["label"], test["prediction"])["confusion"]
    sns.heatmap(
        matrix, xticklabels=LABELS, yticklabels=LABELS, cmap="BuGn", annot=True, fmt="d", ax=axes
    )
    axes.set(
        xlabel="Predicted category", ylabel="Recorded category", title=f"{family} · Held-out test"
    )
    plt.xticks(rotation=35, ha="right")
    figure.tight_layout()
    figure.savefig(reports / "confusion.png", dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", choices=["Linear SVM", "Naive Bayes"])
    arguments = parser.parse_args()
    run(arguments.csv, arguments.model)
