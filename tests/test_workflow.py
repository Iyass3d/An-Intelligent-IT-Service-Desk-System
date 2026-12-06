import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app import create_app
from desk.config import LABELS
from desk.db import connect
from desk.data import neighbours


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
    def test_failed_explainer(self):
        with patch("app.explain",side_effect=RuntimeError("simulated")):
            self.assertIn(b"Explanation unavailable",self.submit().data)
        self.assertIn(b"Original model decision",self.client.get("/tickets/1").data)
    def test_evaluation_renders_operational_results(self):
        import json
        reports=Path(self.tmp.name)
        metric=dict(n=1,median=.9,p95=.95)
        benchmark={"models":{"Fixture":{"validation_macro_f1":1,"test":{
            "macro_f1":1,"accuracy":1,"weighted_f1":1,"confusion":[[1]*8 for _ in LABELS],
            "per_class":{c:{"precision":1,"recall":1,"f1-score":1,"support":1} for c in LABELS}}}}}
        (reports/"benchmark.json").write_text(json.dumps(benchmark))
        (reports/"operations.json").write_text(json.dumps(dict(model="Fixture",rules_passed=8,
            mapping_agreement=1,sample_size=1,metrics={k:metric for k in ["r2","classification_ms","explanation_ms","total_ms"]})))
        with patch("app.REPORT",reports):
            response=self.client.get("/evaluation")
        self.assertEqual(response.status_code,200)
        self.assertIn(b"8 of 8 category rules",response.data)

    def test_empty_input(self):
        self.assertEqual(self.client.post("/new",data={"title":" ","description":" "}).status_code,400)
    def test_grouping_numeric_templates(self):
        a,b,c=neighbours(["replace disk on host 75 today","replace disk on host 98 today","create purchase order"])
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)

if __name__=="__main__":
    unittest.main()
