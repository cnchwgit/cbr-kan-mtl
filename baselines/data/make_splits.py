#!/usr/bin/env python3
"""Regenerate and verify the fixed 48-TF 60/20/20 split.

The split is the one used for all baselines and for CBR-KAN-MTL:
`train_test_split(..., test_size=0.4, random_state=42, stratify=y)` followed by
`train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])`.
The JSON file stores the SHA256 of the integer index arrays, so the split can be
checked without storing millions of indices.

Usage:
    python make_splits.py --data-root data/fasta
    python make_splits.py --data-root data/fasta --write-indices splits_indices.json
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))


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


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.join(HERE, "fasta"))
    ap.add_argument("--tf-info", default=os.path.join(HERE, "tf_info.csv"))
    ap.add_argument("--targets", default=os.path.join(HERE, "targets.txt"))
    ap.add_argument("--reference", default=os.path.join(HERE, "splits_48tf_seed42.json"))
    ap.add_argument("--write-indices", default=None)
    args = ap.parse_args()

    ref = json.load(open(args.reference))
    info = pd.read_csv(args.tf_info).set_index("TF_Name")
    targets = open(args.targets).read().strip().split(",")

    out = {"seed": 42, "split": ref["split"], "tfs": {}}
    bad = []
    for tf in targets:
        gsm = info.loc[tf, "GSM_ID"]
        pos = read_fasta(os.path.join(args.data_root, f"{gsm}.pos.fasta"))
        neg = read_fasta(os.path.join(args.data_root, f"{gsm}.neg.fasta"))
        y = np.array([1] * len(pos) + [0] * len(neg))
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.4, random_state=42, stratify=y)
        va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])
        rec = {
            "GSM_ID": gsm,
            "n_pos": len(pos), "n_neg": len(neg),
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "train_sha256": digest(tr), "val_sha256": digest(va), "test_sha256": digest(te),
        }
        out["tfs"][tf] = rec
        for k in ("n_pos", "n_neg", "n_train", "n_val", "n_test",
                  "train_sha256", "val_sha256", "test_sha256"):
            if ref["tfs"].get(tf, {}).get(k) != rec[k]:
                bad.append((tf, k))
        if args.write_indices:
            out["tfs"][tf]["train"] = tr.tolist()
            out["tfs"][tf]["val"] = va.tolist()
            out["tfs"][tf]["test"] = te.tolist()

    if bad:
        print("MISMATCH:")
        for tf, k in bad[:20]:
            print(f"  {tf:10s} {k}")
        raise SystemExit(1)
    print(f"OK: {len(targets)} TFs match {args.reference}")
    if args.write_indices:
        with open(args.write_indices, "w") as f:
            json.dump(out, f)
        print(f"wrote {args.write_indices}")


if __name__ == "__main__":
    main()
