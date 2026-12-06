import unittest
import numpy as np

from desk.config import LABELS
from desk.explain import explain, explanation_scores


class ExampleSVM:
    margin = True

    def scores(self, texts):
        values = np.zeros((len(texts), len(LABELS)))
        hardware = LABELS.index("Hardware")
        for i, text in enumerate(texts):
            values[i, hardware] = 6 if "printer" in text.split() else 0
        return values


class ExplanationTests(unittest.TestCase):
    def test_normalized_svm_scores_keep_class_order(self):
        model = ExampleSVM()
        texts = ["printer offline", "ordinary request"]
        scaled = explanation_scores(model, texts)
        np.testing.assert_allclose(scaled.sum(axis=1), [1, 1])
        np.testing.assert_array_equal(scaled.argmax(axis=1), model.scores(texts).argmax(axis=1))

    def test_printer_supports_hardware_and_fidelity_is_measured(self):
        result = explain(ExampleSVM(), "printer offline today", LABELS.index("Hardware"))
        weights = {row["word"]: row["weight"] for row in result["terms"]}
        self.assertGreater(weights["printer"], 0)
        self.assertGreater(result["fidelity"], 0.5)
        self.assertLess(result["mae"], 0.2)

    def test_constant_score_has_undefined_fidelity(self):
        result = explain(ExampleSVM(), "ordinary request", LABELS.index("Access"))
        self.assertIsNone(result["fidelity"])
        self.assertAlmostEqual(result["mae"], 0.0)
