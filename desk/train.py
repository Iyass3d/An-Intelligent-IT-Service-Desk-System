"""Train two TF–IDF classifiers and compare them on the same tickets."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from desk.config import ART, LABELS, REPORT, SEED
from desk.data import prepare


def metrics(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro"),
        "weighted_f1": f1_score(actual, predicted, average="weighted"),
        "confusion": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
        "per_class": classification_report(
            actual, predicted, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def train(path):
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    tickets, audit = prepare(path)
    tickets[["id", "label", "group", "split"]].to_csv(
        REPORT / "splits.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    (REPORT / "dataset.json").write_text(json.dumps(audit, indent=2))

    training = tickets[tickets["split"] == "train"]
    validation = tickets[tickets["split"] == "validation"]
    testing = tickets[tickets["split"] == "test"]

    # Learn words and two-word phrases from the training tickets only.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=45000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_features = vectorizer.fit_transform(training["text"])
    validation_features = vectorizer.transform(validation["text"])

    candidates = {
        "Linear SVM": [LinearSVC(C=c, random_state=SEED) for c in (0.5, 1.5)],
        "Naive Bayes": [MultinomialNB(alpha=a) for a in (0.1, 0.5, 1.0)],
    }
    filenames = {"Linear SVM": "svm.joblib", "Naive Bayes": "nb.joblib"}
    results = {}

    for name, settings in candidates.items():
        start = perf_counter()
        history = []
        best_score = -1
        for classifier in settings:
            classifier.fit(train_features, training["label"])
            predictions = classifier.predict(validation_features)
            score = f1_score(validation["label"], predictions, average="macro")
            history.append({"setting": str(classifier), "macro_f1": score})
            if score > best_score:
                best_score = score
                best_classifier = classifier

        pipeline = make_pipeline(vectorizer, best_classifier)
        joblib.dump(pipeline, ART / filenames[name], compress=3)
        results[name] = {
            "file": filenames[name],
            "setting": str(best_classifier),
            "validation_macro_f1": best_score,
            "history": history,
            "training_seconds": perf_counter() - start,
        }

    # Choose the best classical baseline before opening the test set.
    selected = max(results, key=lambda name: results[name]["validation_macro_f1"])
    for result in results.values():
        pipeline = joblib.load(ART / result["file"])
        predictions = pipeline.predict(testing["text"])
        result["test"] = metrics(testing["label"], predictions)

    benchmark = {
        "selected": selected,
        "models": results,
        "labels": LABELS,
        "platform": platform.platform(),
        "seed": SEED,
    }
    (REPORT / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
    print("Best classical baseline:", selected, "by validation macro-F1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    train(parser.parse_args().csv)
