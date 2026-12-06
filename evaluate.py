"""Evaluate the routing policy and local explanations on sampled test tickets."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from app import create_app
from desk.config import LABELS,REPORT,ROUTES,SEED
from desk.db import connect
from desk.model import active
from finetune import aligned
from train import metrics


def run(csv):
    model=active()
    df=aligned(csv)
    test=df[df.split=="test"].copy()
    predicted=[]
    texts=test.Document.tolist()
    for start in range(0,len(texts),64):
        predicted.extend(LABELS[i] for i in model.scores(texts[start:start+64]).argmax(axis=1))
    test["pred"]=predicted
    reference={"Hardware":"Workplace Hardware","HR Support":"HR Systems","Access":"Identity & Access",
               "Miscellaneous":"Service Desk Triage","Storage":"Storage Operations","Purchase":"IT Procurement",
               "Internal Project":"Project Services","Administrative rights":"Endpoint Administration"}
    parts=[]
    for cat in LABELS:
        for correct in (True,False):
            group=test[(test.label==cat)&((test.pred==test.label)==correct)]
            parts.append(group.sample(min(5,len(group)),random_state=SEED))
    samples=[]
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"bench.sqlite"
        client=create_app(path,model).test_client()
        for r in pd.concat(parts).itertuples():
            title,_,desc=r.Document.strip().partition(" ")
            start=perf_counter()
            # The intake form limits user text. Retain long test texts for classification;
            # record the UI eligibility separately for the latency sample.
            if not desc or len(title)>150 or len(desc)>3000:
                continue
            resp=client.post("/new",data=dict(key=uuid4().hex,title=title,description=desc),follow_redirects=True)
            assert resp.status_code==200
            total=1000*(perf_counter()-start)
            with connect(path) as db:
                x=db.execute("SELECT p.ms AS prediction_ms,e.* FROM prediction p JOIN explanation e ON e.prediction_id=p.id ORDER BY p.id DESC LIMIT 1").fetchone()
            e=json.loads(x["payload"])
            samples.append(dict(id=r.id,actual=r.label,predicted=r.pred,r2=e["fidelity"],mae=e["mae"],classification_ms=x["prediction_ms"],explanation_ms=x["ms"],total_ms=total))
    def summary(k):
        v=[s[k] for s in samples if s[k] is not None]
        return dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),min=min(v),max=max(v)) if v else {"n":0}
    out=dict(model=model.name,sample_size=len(samples),rules_passed=sum(ROUTES[c]==t for c,t in reference.items()),
             mapping_agreement=float((test.label.map(reference)==test.pred.map(ROUTES)).mean()),
             metrics={k:summary(k) for k in ("r2","mae","classification_ms","explanation_ms","total_ms")},samples=samples)
    (REPORT/"operations.json").write_text(json.dumps(out,indent=2))
    fig,ax=plt.subplots(figsize=(10,7))
    sns.heatmap(metrics(test.label,test.pred)["confusion"],xticklabels=LABELS,yticklabels=LABELS,cmap="BuGn",annot=True,fmt="d",ax=ax)
    ax.set(xlabel="Predicted category",ylabel="Recorded category",title=f"{model.name} · Held-out test")
    plt.xticks(rotation=35,ha="right")
    fig.tight_layout()
    fig.savefig(REPORT/"confusion.png",dpi=140)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    run(p.parse_args().csv)
