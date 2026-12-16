"""Tests for ticket submission, corrections, explanations and evaluation."""
import json
import os
import sqlite3
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from desk.app import create_app
from desk.config import LABELS
from desk.data import neighbours
from desk.db import connect
from desk.explain import explain, explanation_scores


class FixedModel:
    name="Acceptance fixture"
    margin=True
    def scores(self,texts):
        scores=np.zeros((len(texts),len(LABELS)))
        scores[:,LABELS.index("Access")]=[1+0.2*("install" in t) for t in texts]
        return scores


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"desk.sqlite"
        self.client=create_app(self.path,FixedModel()).test_client()
        self.ticket=dict(key="retry-key",title="Administrator approval",description="I can sign in but cannot install software.")
    def submit(self):
        return self.client.post("/new",data=self.ticket,follow_redirects=True)
    def test_correction_survives_reopen(self):
        self.assertEqual(self.submit().status_code,200)
        self.submit()
        data=dict(revision=0,category="Administrative rights",agent="Reviewer",reason="Requires installation privileges")
        self.assertEqual(self.client.post("/tickets/1/review",data=data).status_code,303)
        self.assertEqual(self.client.post("/tickets/1/review",data=data).status_code,409)
        with connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM ticket").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT category FROM prediction").fetchone()[0],"Access")
            self.assertEqual(db.execute("SELECT team FROM ticket").fetchone()[0],"Endpoint Administration")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM override").fetchone()[0],1)
        reopened=create_app(self.path,FixedModel()).test_client()
        for word in [b"Reviewer",b"Requires installation privileges",b"Identity &amp; Access",b"Endpoint Administration"]:
            self.assertIn(word,reopened.get("/tickets/1").data)
    def test_open_reader_sees_new_dashboard_ticket(self):
        # DB Browser can keep this read-only connection open while Flask handles the form.
        self.assertEqual(self.client.application.config["DATABASE"], self.path.resolve())
        reader = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        self.addCleanup(reader.close)
        self.assertEqual(reader.execute("SELECT count(*) FROM ticket").fetchone()[0], 0)
        response = self.client.post("/new", data=self.ticket)
        self.assertEqual(response.status_code, 303)
        row = reader.execute("SELECT title, description FROM ticket").fetchone()
        self.assertEqual(row, (self.ticket["title"], self.ticket["description"]))

    def test_failed_explainer(self):
        with patch("desk.app.explain",side_effect=RuntimeError("simulated")):
            self.assertIn(b"Explanation unavailable",self.submit().data)
        self.assertIn(b"Original model decision",self.client.get("/tickets/1").data)
    def test_evaluation_renders_operational_results(self):
        reports=Path(self.tmp.name)
        metric=dict(n=1,median=.9,p95=.95)
        benchmark={"models":{"Fixture":{"validation_macro_f1":1,"test":{
            "macro_f1":1,"accuracy":1,"weighted_f1":1,"confusion":[[1]*8 for _ in LABELS],
            "per_class":{c:{"precision":1,"recall":1,"f1-score":1,"support":1} for c in LABELS}}}}}
        (reports/"benchmark.json").write_text(json.dumps(benchmark))
        (reports/"operations.json").write_text(json.dumps(dict(model="Fixture",rules_passed=8,
            mapping_agreement=1,sample_size=1,metrics={k:metric for k in ["r2","classification_ms","explanation_ms","total_ms"]})))
        with patch("desk.app.REPORT",reports):
            response=self.client.get("/evaluation")
        self.assertEqual(response.status_code,200)
        self.assertIn(b"8 of 8 category rules",response.data)

    def test_pages_and_styles_load_from_the_package(self):
        for path in ("/", "/new", "/static/desk.css"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                response.close()

    def test_empty_input(self):
        self.assertEqual(self.client.post("/new",data={"title":" ","description":" "}).status_code,400)
    def test_grouping_numeric_templates(self):
        a,b,c=neighbours(["replace disk on host 75 today","replace disk on host 98 today","create purchase order"])
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)


@unittest.skipUnless(os.environ.get("DESK_TEST_RELEASE"), "requires published BERT weights")
class ReleasedBertTests(unittest.TestCase):
    def test_new_tickets_use_bert_with_existing_sqlite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tickets.sqlite"
            old_model = FixedModel()
            old_model.name = "Linear SVM"
            old = create_app(path, old_model).test_client()
            old.post("/new", data={"title": "Old ticket", "description": "Printer offline."})

            client = create_app(path).test_client()
            self.assertIn(b"Active model", client.get("/new").data)
            self.assertIn(b"BERT", client.get("/new").data)
            self.assertIn(b"Linear SVM", client.get("/tickets/1").data)
            comparison = client.get("/evaluation")
            self.assertIn(b"Per-category results", comparison.data)
            self.assertIn(b"bert_uncased_L-2_H-128_A-2", comparison.data)
            title = "Purchase request for a new monitor"
            description = ("Please order a new 27-inch monitor for our office. My manager "
                           "has approved the purchase. Could you send me a price quote?")
            result = client.post("/new", data={"title": title, "description": description},
                                 follow_redirects=True)
            self.assertEqual(result.status_code, 200)
            with connect(path) as db:
                row = db.execute("""
                    SELECT p.model, p.category, p.score_type, e.payload, e.error
                    FROM prediction p JOIN explanation e ON e.prediction_id=p.id
                    WHERE p.ticket_id=2
                """).fetchone()
            self.assertEqual(row["model"], "BERT")
            self.assertEqual(row["score_type"], "probability")
            self.assertIsNone(row["error"])
            explanation = json.loads(row["payload"])
            self.assertEqual(explanation["scoring"], "model probability")
            self.assertTrue(explanation["terms"])
            print("Published BERT / monitor ticket:", row["category"], flush=True)
            with patch("desk.model.urlopen", side_effect=AssertionError("unnecessary download")):
                self.assertIn(b"BERT", create_app(path).test_client().get("/tickets/2").data)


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


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reports = Path(self.directory.name)
        self.client = create_app(self.reports / "test.sqlite", SimpleNamespace(name="Test model")).test_client()
        patcher = patch("desk.app.REPORT", self.reports)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.save("benchmark.json", {"selected": "Linear SVM", "models": {
            "Linear SVM": {"file": "svm.joblib"}, "Naive Bayes": {"file": "nb.joblib"}
        }})
        self.save("dataset.json", {"sha256": "test-data"})
        (self.reports / "splits.csv.gz").write_bytes(b"test-split")

    def save(self, filename, payload):
        (self.reports / filename).write_text(json.dumps(payload))

    def test_bert_requires_the_same_source_and_split(self):
        report = {"name": "bert", "result": {}, "source_sha256": "test-data", "split_sha256": "wrong"}
        self.save("bert.json", report)
        self.assertEqual(self.client.get("/evaluation?family=bert").status_code, 404)
        report["split_sha256"] = sha256(b"test-split").hexdigest()
        self.save("bert.json", report)
        with patch("desk.app.render_template", return_value="ok"):
            self.assertEqual(self.client.get("/evaluation?family=bert").status_code, 200)

    def test_operations_belong_to_the_requested_model_and_split(self):
        self.save("operations.json", {"model": "Linear SVM"})
        with patch("desk.app.render_template", return_value="ok") as render:
            self.client.get("/evaluation?family=Naive%20Bayes")
            self.assertIsNone(render.call_args.kwargs["ops"])
            report = {"model": "Naive Bayes", "split_sha256": "old"}
            self.save("operations-nb.json", report)
            self.client.get("/evaluation?family=Naive%20Bayes")
            self.assertIsNone(render.call_args.kwargs["ops"])
            report["split_sha256"] = sha256(b"test-split").hexdigest()
            self.save("operations-nb.json", report)
            self.client.get("/evaluation?family=Naive%20Bayes")
            self.assertEqual(render.call_args.kwargs["ops"], report)


if __name__ == "__main__":
    unittest.main()
