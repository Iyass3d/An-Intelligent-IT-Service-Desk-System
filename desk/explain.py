"""LIME text perturbations, cosine kernel and locally weighted ridge surrogate."""
import re
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def explain(model,text,label,seed=42,n=180):
    parts=re.split(r"(\w+)",text)
    words=list(dict.fromkeys(s.lower() for s in parts[1::2]))
    if not words:
        raise ValueError("Input contains no words")
    lookup={w:i for i,w in enumerate(words)}
    ids=[lookup[w.lower()] for w in parts[1::2]]
    rng=np.random.default_rng(seed)
    def sample(size):
        mask=np.ones((size,len(words)))
        for row in mask:
            row[rng.choice(len(words),rng.integers(1,len(words)+1),replace=False)]=0
        mask[0]=1
        batch=[]
        for row in mask:
            kept=parts.copy()
            kept[1::2]=[w if row[i] else "" for w,i in zip(parts[1::2],ids)]
            batch.append("".join(kept))
        weight=np.exp(-.5*((1-np.sqrt(mask.mean(axis=1)))/.25)**2)
        return mask,model.scores(batch)[:,label],weight
    x,y,w=sample(n)
    surrogate=Ridge(alpha=.15).fit(x,y,sample_weight=w)
    x,y,w=sample(max(60,n//3))
    fitted=surrogate.predict(x)
    return dict(terms=[dict(word=words[i],weight=float(surrogate.coef_[i])) for i in np.argsort(-abs(surrogate.coef_))[:8]],
                fidelity=float(r2_score(y,fitted,sample_weight=w)) if np.ptp(y)>1e-10 else None,
                mae=float(np.average(abs(fitted-y),weights=w)))
