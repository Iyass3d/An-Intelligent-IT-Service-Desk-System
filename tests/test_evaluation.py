import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from app import create_app
from types import SimpleNamespace


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reports = Path(self.directory.name)
        self.client = create_app(self.reports / "test.sqlite", SimpleNamespace(name="Test model")).test_client()
        patcher = patch("app.REPORT", self.reports)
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
        with patch("app.render_template", return_value="ok"):
            self.assertEqual(self.client.get("/evaluation?family=bert").status_code, 200)

    def test_operations_belong_to_the_requested_model_and_split(self):
        self.save("operations.json", {"model": "Linear SVM"})
        with patch("app.render_template", return_value="ok") as render:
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
