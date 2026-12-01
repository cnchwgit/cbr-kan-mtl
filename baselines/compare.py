#!/usr/bin/env python3
"""Merge regenerated baseline outputs and compare them with the released table.

The comparison is per TF and uses ROC-AUC.  A difference larger than
--tolerance (default 0.0005) is reported and makes the script exit non-zero.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE


def load_deep(path):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    if d.empty:
        return None
    p = d.pivot_table(index="TF_Name", columns="method", values="test_roc_auc")
    p = p.rename(columns={"deepbind": "DeepBind", "deepsea": "DeepSEA", "danq": "DanQ"})
    return p.reset_index()


def load_csv(path):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    return d if not d.empty else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", default=os.path.join(ROOT, "expected", "per_tf.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "per_tf.csv"))
    ap.add_argument("--tolerance", type=float, default=0.0005)
    args = ap.parse_args()

    exp = pd.read_csv(args.expected)
    merged = exp.copy()
    regen = set()

    deep = load_deep(os.path.join(args.results, "deep", "e1_results.csv"))
    if deep is not None:
        merged = merged.drop(columns=[c for c in ["DeepBind", "DeepSEA", "DanQ"] if c in merged], errors="ignore")
        merged = merged.merge(deep, on="TF_Name", how="left")
        regen.update(["DeepBind", "DeepSEA", "DanQ"])

    kmer = load_csv(os.path.join(args.results, "kmer", "nonDL_results.csv"))
    if kmer is not None:
        kmer = kmer[["TF_Name", "nonDL_5merSVM_ROC_AUC", "nonDL_5merSVM_PR_AUC"]]
        merged = merged.drop(columns=[c for c in ["nonDL_5merSVM_ROC_AUC", "nonDL_5merSVM_PR_AUC"] if c in merged], errors="ignore")
        merged = merged.merge(kmer, on="TF_Name", how="left")
        regen.add("nonDL_5merSVM_ROC_AUC")

    chip = load_csv(os.path.join(args.results, "chipmunk", "chipmunk_results.csv"))
    if chip is not None:
        chip = chip[["TF_Name", "chipmunk_ROC_AUC", "chipmunk_PR_AUC"]]
        merged = merged.drop(columns=[c for c in ["chipmunk_ROC_AUC", "chipmunk_PR_AUC"] if c in merged], errors="ignore")
        merged = merged.merge(chip, on="TF_Name", how="left")
        regen.add("chipmunk_ROC_AUC")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    merged.to_csv(args.out, index=False)

    check_cols = [
        "DanQ", "DeepBind", "DeepSEA",
        "nonDL_5merSVM_ROC_AUC", "chipmunk_ROC_AUC",
    ]
    check_cols = [c for c in check_cols if c in merged.columns and c in regen]
    print(f"wrote {args.out} ({len(merged)} rows)")
    if not check_cols:
        print("no regenerated baseline columns found; nothing to compare")
        return 0

    failed = False
    for c in check_cols:
        if c not in exp.columns:
            continue
        d = (merged[c] - exp[c]).abs()
        d = d.dropna()
        if d.empty:
            print(f"{c:24s} no overlapping values")
            continue
        n_bad = int((d > args.tolerance).sum())
        print(f"{c:24s} max|Δ|={d.max():.6f}  n>tol={n_bad}")
        if n_bad:
            failed = True
            bad = merged.loc[d.index[d > args.tolerance], ["TF_Name", c]]
            print(bad.to_string(index=False))

    if failed:
        print("FAIL: at least one per-TF ROC-AUC differs by more than the tolerance")
        return 1
    print("OK: all regenerated values are within tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
