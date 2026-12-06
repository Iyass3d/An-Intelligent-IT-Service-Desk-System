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
from desk.config import ART, REPORT, SEED, LABELS
from desk.data import prepare


def metrics(actual, pred):
    return dict(accuracy=accuracy_score(actual, pred), macro_f1=f1_score(actual, pred, average="macro"),
                weighted_f1=f1_score(actual, pred, average="weighted"), confusion=confusion_matrix(actual,pred,labels=LABELS).tolist(),
                per_class=classification_report(actual,pred,labels=LABELS,output_dict=True,zero_division=0))


def train(path):
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    df,audit = prepare(path)
    df[["id","label","group","split"]].to_csv(REPORT/"splits.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (REPORT/"dataset.json").write_text(json.dumps(audit,indent=2))
    tr, va, te = [df[df.split==s] for s in ("train","validation","test")]
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=45000,sublinear_tf=True,dtype=np.float32)
    xtr=vec.fit_transform(tr.text)
    xva=vec.transform(va.text)
    results={}
    candidates={"Linear SVM":[LinearSVC(C=c,random_state=SEED) for c in (.5,1.5)],
                "Naive Bayes":[MultinomialNB(alpha=a) for a in (.1,.5,1)]}
    for name,family in candidates.items():
        start=perf_counter()
        history=[]
        winner=None
        best=-1
        for est in family:
            est.fit(xtr,tr.label)
            score=f1_score(va.label,est.predict(xva),average="macro")
            setting=str(est)
            history.append(dict(setting=setting,macro_f1=score))
            if score>best:
                best, winner, selected=score, est, setting
        filename="svm.joblib" if name=="Linear SVM" else "nb.joblib"
        joblib.dump(make_pipeline(vec,winner),ART/filename,compress=3)
        results[name]=dict(file=filename,validation_macro_f1=best,setting=selected,history=history,
                           training_seconds=perf_counter()-start)
    selected=max(results,key=lambda n:results[n]["validation_macro_f1"])
    for rec in results.values():
        rec["test"]=metrics(te.label,joblib.load(ART/rec["file"]).predict(te.text))
    out=dict(selected=selected,models=results,labels=LABELS,platform=platform.platform(),seed=SEED)
    (REPORT/"benchmark.json").write_text(json.dumps(out,indent=2))
    print("Selected",selected,"by validation macro-F1")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    train(p.parse_args().csv)
