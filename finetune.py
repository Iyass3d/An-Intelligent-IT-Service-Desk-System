"""Fine-tune BERT or DistilBERT on exactly the classical benchmark's split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from desk.config import ART, REPORT, LABELS, SEED
from desk.data import normalized
from train import metrics


def aligned(path):
    audit=json.loads((REPORT/"dataset.json").read_text())
    if sha256(path.read_bytes()).hexdigest()!=audit["sha256"]:
        raise ValueError("The CSV checksum differs from the original split")
    df=pd.read_csv(path).dropna(subset=["Document","Topic_group"]).copy()
    df["id"]=df.Document.map(lambda x:sha256(normalized(x).encode()).hexdigest())
    splits=pd.read_csv(REPORT/"splits.csv.gz")
    df=splits.merge(df.drop_duplicates("id"),on="id",validate="one_to_one")
    if len(df)!=len(splits) or not df.label.eq(df.Topic_group.str.strip()).all():
        raise ValueError("Missing or inconsistent labels in the split manifest")
    return df


def train(args):
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    df=aligned(args.csv)
    idx={c:i for i,c in enumerate(LABELS)}
    tok=AutoTokenizer.from_pretrained(args.checkpoint)
    net=AutoModelForSequenceClassification.from_pretrained(args.checkpoint,num_labels=len(LABELS),
                            id2label=dict(enumerate(LABELS)),label2id=idx).to(device)
    def collate(rows):
        docs,names=zip(*rows)
        tokens=tok(list(docs),truncation=True,padding=True,max_length=128,return_tensors="pt").to(device)
        return tokens,torch.tensor([idx[n] for n in names],device=device)
    def loader(which):
        part=df[df.split==which]
        return DataLoader(list(zip(part.Document,part.label)),shuffle=which=="train",batch_size=args.batch_size,collate_fn=collate)
    def evaluate(which):
        actual,pred=[],[]
        net.eval()
        with torch.inference_mode():
            for tokens,y in loader(which):
                actual.extend(LABELS[i] for i in y.tolist())
                pred.extend(LABELS[i] for i in net(**tokens).logits.argmax(-1).tolist())
        return actual,pred
    opt=torch.optim.AdamW(net.parameters(),lr=2e-5)
    best=-1
    history=[]
    folder=ART/"bert"
    start=perf_counter()
    for epoch in range(1,args.epochs+1):
        net.train()
        for tokens,y in loader("train"):
            opt.zero_grad(set_to_none=True)
            net(**tokens,labels=y).loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        macro=f1_score(*evaluate("validation"),average="macro")
        print(f"Epoch {epoch}: validation macro-F1 {macro:.4f}",flush=True)
        history.append(dict(epoch=epoch,macro_f1=macro))
        if macro>best:
            best=macro
            best_epoch=epoch
            net.save_pretrained(folder,safe_serialization=True)
            tok.save_pretrained(folder)
    duration=perf_counter()-start
    net=AutoModelForSequenceClassification.from_pretrained(folder).to(device)
    result=dict(validation_macro_f1=best,setting=f"epoch {best_epoch}",history=history,test=metrics(*evaluate("test")),
                training_seconds=duration,checkpoint=args.checkpoint,learning_rate=2e-5,batch_size=args.batch_size,
                max_length=128,seed=SEED,device=str(device),torch=str(torch.__version__),transformers=transformers.__version__)
    name=net.config.model_type+" · "+args.checkpoint
    (REPORT/"bert.json").write_text(json.dumps(dict(name=name,result=result,source_sha256=sha256(args.csv.read_bytes()).hexdigest(),
                         split_sha256=sha256((REPORT/"splits.csv.gz").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    p.add_argument("--checkpoint",default="distilbert/distilbert-base-uncased")
    p.add_argument("--epochs",type=int,choices=range(1,21),default=3)
    p.add_argument("--batch-size",type=int,choices=range(1,129),default=16)
    train(p.parse_args())
