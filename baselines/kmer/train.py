#!/usr/bin/env python3
"""Non-deep-learning baseline: 5-mer frequency + L2 logistic regression.

Trains on the identical 200-bp sequences and the identical 60/20/20 per-TF
split used for the deep baselines and for CBR-KAN-MTL (seed 42).

Output: per-TF ROC-AUC and PR-AUC on the held-out test split.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_DATA_ROOT = os.environ.get("BASELINES_DATA_ROOT", os.path.join(ROOT, "data", "fasta"))
DEFAULT_TF_INFO = os.environ.get("BASELINES_TF_INFO", os.path.join(ROOT, "data", "tf_info.csv"))
DEFAULT_TARGETS = os.path.join(ROOT, "data", "targets.txt")


def read_fasta(fp, limit=15000):
    seqs = []
    with open(fp) as f:
        for line in f:
            if line.startswith(">"):
                continue
            s = line.strip().upper()
            if s:
                seqs.append(s)
                if limit and len(seqs) >= limit:
                    break
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=None, help="comma-separated TF names")
    ap.add_argument("--targets-file", default=DEFAULT_TARGETS)
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--tf-info", default=DEFAULT_TF_INFO)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "kmer", "nonDL_results.csv"))
    args = ap.parse_args()

    info = pd.read_csv(args.tf_info).set_index("TF_Name")
    targets_str = args.targets if args.targets else open(args.targets_file).read().strip()
    targets = [t for t in targets_str.split(",") if t in info.index]

    rows = []
    for tf in targets:
        gsm = info.loc[tf, "GSM_ID"]
        pos = read_fasta(os.path.join(args.data_root, f"{gsm}.pos.fasta"))
        neg = read_fasta(os.path.join(args.data_root, f"{gsm}.neg.fasta"))
        seqs = pos + neg
        y = np.array([1] * len(pos) + [0] * len(neg))
        idx = np.arange(len(seqs))
        tr, tmp = train_test_split(idx, test_size=0.4, random_state=42, stratify=y)
        va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])

        vec = CountVectorizer(analyzer="char", ngram_range=(5, 5), lowercase=False)
        Xtr = vec.fit_transform([seqs[i] for i in tr])
        Xte = vec.transform([seqs[i] for i in te])
        clf = LogisticRegression(max_iter=1000, C=1.0, solver="liblinear")
        clf.fit(Xtr, y[tr])
        p = clf.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(y[te], p)
        ap_score = average_precision_score(y[te], p)
        rows.append(
            dict(
                TF_Name=tf,
                n_train=len(tr),
                n_test=len(te),
                nonDL_5merSVM_ROC_AUC=auc,
                nonDL_5merSVM_PR_AUC=ap_score,
            )
        )
        print(f"{tf:10s} AUC={auc:.4f} PR={ap_score:.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
