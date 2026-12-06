"""Keep connected components of near-duplicate tickets in a single fold."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import re

import numpy as np
import pandas as pd
from .config import LABELS, SEED


def normalized(text):
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def neighbours(texts):
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    vocab, docs, freq = {}, [], Counter()
    for text in texts:
        words = re.sub(r"\d+", " NUMBER ", text).split()
        grams = set(zip(words, words[1:], words[2:])) or {tuple(words)}
        doc = {vocab.setdefault(g, len(vocab)) for g in grams}
        docs.append(doc)
        freq.update(doc)
    index = defaultdict(list)
    for i, doc in enumerate(docs):
        size = len(doc)
        prefix = sorted(doc, key=lambda s: (freq[s], s))[:size - math.ceil(.85 * size) + 1]
        for j in {j for s in prefix for j in index[s]}:
            other = docs[j]
            if min(size, len(other)) < .85 * max(size, len(other)):
                continue
            overlap = len(doc & other)
            if overlap >= .85 * (size + len(other) - overlap):
                parent[root(j)] = root(i)
        for s in prefix:
            index[s].append(i)
    return [root(i) for i in range(len(docs))]


def prepare(path):
    df = pd.read_csv(path, usecols=["Document", "Topic_group"]).rename(columns={"Document": "text", "Topic_group": "label"})
    raw = len(df)
    counts = df.label.value_counts().to_dict()
    df = df.dropna().copy()
    df["key"] = df.text.map(normalized)
    df.label = df.label.str.strip()
    df = df.loc[df.key.ne("") & df.label.ne("")].copy()
    valid = len(df)
    conflict = df.groupby("key").label.transform("nunique").gt(1)
    df = df.loc[~conflict].drop_duplicates("key").reset_index(drop=True)
    if set(df.label) != set(LABELS):
        raise ValueError("Expected the eight categories listed in desk/config.py")
    df["group"] = neighbours(df.key)
    groups = pd.crosstab(df.group, df.label).reindex(columns=LABELS)
    v = groups.to_numpy()
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(v)), -v.max(axis=1), -v.sum(axis=1)))
    target = np.array([.7, .15, .15])[:, None] * v.sum(axis=0)
    assigned = np.zeros_like(target)
    splits = {}
    for i in order:
        change = ((2 * (assigned - target) * v[i] + v[i] ** 2) / target).sum(axis=1)
        k = int(np.argmin(change))
        assigned[k] += v[i]
        splits[groups.index[i]] = ("train", "validation", "test")[k]
    df["split"] = df.group.map(splits)
    df["id"] = df.key.map(lambda x: sha256(x.encode()).hexdigest())
    audit = dict(rows=raw, raw_counts=counts, usable=len(df), missing_or_empty=raw-valid,
                 conflicting_rows_excluded=int(conflict.sum()), duplicate_rows_removed=valid-int(conflict.sum())-len(df),
                 groups=len(groups), largest_group=int(df.group.value_counts().max()),
                 split_counts=pd.crosstab(df.label, df.split).to_dict(), sha256=sha256(path.read_bytes()).hexdigest(),
                 source=path.name, seed=SEED)
    return df, audit
