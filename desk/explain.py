"""Explain the predicted category with LIME, then check it on fresh examples."""
import numpy as np
from lime.lime_text import LimeTextExplainer
from sklearn.metrics import r2_score

from .config import LABELS, SEED


def explanation_scores(model, texts):
    scores = model.scores(texts)
    if model.margin:
        # LIME expects one non-negative score per class, adding up to one.
        # Softmax keeps the SVM ranking. These are not calibrated probabilities.
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        scores = scores / scores.sum(axis=1, keepdims=True)
    return scores


def check_fidelity(result, label_index, predict, seed, sample_count=60):
    """Compare LIME with the classifier on a fresh set of word removals."""
    words = result.domain_mapper.indexed_string
    weights = dict(result.as_map()[label_index])
    rng = np.random.default_rng(seed)
    texts = []
    estimates = []

    for _ in range(sample_count):
        count = rng.integers(0, words.num_words() + 1)
        removed = rng.choice(words.num_words(), size=count, replace=False)
        texts.append(words.inverse_removing(removed))
        estimate = result.intercept[label_index]
        for word_id, weight in weights.items():
            if word_id not in removed:
                estimate += weight
        estimates.append(estimate)

    actual = predict(texts)[:, label_index]
    fidelity = None
    if np.ptp(actual) > 1e-10:
        fidelity = float(r2_score(actual, estimates))
    mean_error = float(np.mean(np.abs(actual - estimates)))
    return fidelity, mean_error


def explain(model, text, label, seed=SEED, n=180):
    def predict(texts):
        return explanation_scores(model, texts)

    explainer = LimeTextExplainer(class_names=LABELS, random_state=seed)
    result = explainer.explain_instance(
        text, predict, labels=[label], num_features=8, num_samples=n
    )
    fidelity, error = check_fidelity(result, label, predict, seed + 1)
    terms = [
        {"word": word, "weight": float(weight)} for word, weight in result.as_list(label=label)
    ]
    scale = "normalized SVM score" if model.margin else "model probability"
    return {"terms": terms, "fidelity": fidelity, "mae": error, "scoring": scale}
