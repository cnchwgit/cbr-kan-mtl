#!/usr/bin/env python3
"""E14 / R3.1: ChIPMunk motif-discovery baseline.

Protocol (mirrors E12 exactly):
  * identical 200-bp positive/negative FASTA sets
  * identical 60/20/20 per-TF split (train_test_split, random_state=42,
    stratify=y) as used for CBR-KAN-MTL / E12
  * ChIPMunk V8 (bioconda `chipmunk` 8, ru.autosome.ChIPMunk) is run on the
    first N_TRAIN training positives (peak order) in `oops` mode,
    motif lengths 6..12
  * every PWM reported by ChIPMunk (PWMA/PWMC/PWMG/PWMT, log-odds vs a uniform
    background, BACK|0.25) is used to score the held-out test sequences
  * per-sequence score = max log-odds over all motifs, both strands
  * ROC-AUC / PR-AUC on the test split

This is a run of the published ChIPMunk tool, not a re-implementation.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_ROOT = os.environ.get("BASELINES_DATA_ROOT", os.path.join(ROOT, "data", "fasta"))
OUT = os.path.join(ROOT, "results", "chipmunk")
JAR = os.path.join(HERE, "chipmunk.jar")
TF_INFO = os.environ.get("BASELINES_TF_INFO", os.path.join(ROOT, "data", "tf_info.csv"))
TARGETS = os.path.join(ROOT, "data", "targets.txt")
N_TRAIN = 1000
LMIN, LMAX = 6, 10
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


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


def parse_pwms(text):
    """Extract every PWM block from ChIPMunk output -> list of (L,4) arrays."""
    blocks = []
    cur = {}
    for line in text.splitlines():
        m = re.match(r"^(PWMA|PWMC|PWMG|PWMT)\|(.*)$", line)
        if m:
            base = m.group(1)[-1]
            cur[base] = np.fromstring(m.group(2), sep=" ")
        elif line.startswith("LENG|") and cur:
            if len(cur) == 4:
                blocks.append(np.vstack([cur["A"], cur["C"], cur["G"], cur["T"]]).T)
            cur = {}
    if len(cur) == 4:
        blocks.append(np.vstack([cur["A"], cur["C"], cur["G"], cur["T"]]).T)
    return blocks


def encode(seqs):
    L = len(seqs[0])
    arr = np.full((len(seqs), L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        arr[i] = [CODE.get(c, -1) for c in s]
    return arr


def max_pwm_score(pwm, enc):
    """Max PWM log-odds score per sequence (both strands)."""
    L = pwm.shape[0]
    comp = pwm[::-1][:, [3, 2, 1, 0]]  # revcomp (reverse positions, complement bases)
    best = np.full(enc.shape[0], -np.inf, dtype=np.float32)
    n = enc.shape[1] - L + 1
    valid = enc >= 0
    for mat in (pwm, comp):
        # accumulate score for all windows
        sc = np.zeros((enc.shape[0], n), dtype=np.float32)
        for j in range(L):
            win = enc[:, j:j + n]
            ok = (win >= 0) & valid[:, j:j + n]
            col = mat[j, :]
            add = np.where(ok, col[np.clip(win, 0, 3)], 0.0)
            sc += add
        best = np.maximum(best, sc.max(axis=1))
    return best


def run_one(tf):
    info = pd.read_csv(TF_INFO).set_index("TF_Name")
    gsm = info.loc[tf, "GSM_ID"]
    pos = read_fasta(os.path.join(DATA_ROOT, f"{gsm}.pos.fasta"))
    neg = read_fasta(os.path.join(DATA_ROOT, f"{gsm}.neg.fasta"))
    seqs = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg))
    idx = np.arange(len(seqs))
    tr, tmp = train_test_split(idx, test_size=0.4, random_state=42, stratify=y)
    va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=y[tmp])

    train_pos = [seqs[i] for i in tr if y[i] == 1][:N_TRAIN]
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as f:
        for i, s in enumerate(train_pos):
            f.write(f">p{i}\n{s}\n")
        fa = f.name
    try:
        p = subprocess.run(
            ["java", "-Xmx2G", "-cp", JAR, "ru.autosome.ChIPMunk",
             str(LMIN), str(LMAX), "no", "oops", f"s:{fa}"],
            capture_output=True, text=True, timeout=7200)
    finally:
        os.unlink(fa)
    if p.returncode != 0:
        raise RuntimeError(f"{tf}: chipmunk failed: {p.stderr[-500:]}")
    pwms = parse_pwms(p.stdout)
    if not pwms:
        raise RuntimeError(f"{tf}: no PWM parsed")

    enc = encode([seqs[i] for i in te])
    scores = np.max(np.vstack([max_pwm_score(m, enc) for m in pwms]), axis=0)
    yte = y[te]
    auc = roc_auc_score(yte, scores)
    ap = average_precision_score(yte, scores)
    return dict(TF_Name=tf, n_train=N_TRAIN, n_test=int(len(te)),
                n_motifs=len(pwms),
                motif_lengths=";".join(str(m.shape[0]) for m in pwms),
                chipmunk_ROC_AUC=auc, chipmunk_PR_AUC=ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(OUT, "chipmunk_results.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or OUT, exist_ok=True)
    targets = open(TARGETS).read().strip().split(",")
    if a.tfs:
        targets = [t for t in a.tfs.split(",") if t]

    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
        done = {r["TF_Name"] for r in rows}
        targets = [t for t in targets if t not in done]
        print(f"resuming, {len(done)} done, {len(targets)} to go", flush=True)

    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_one, tf): tf for tf in targets}
        for fu in as_completed(futs):
            tf = futs[fu]
            try:
                r = fu.result()
                rows.append(r)
                print(f"{tf:10s} AUC={r['chipmunk_ROC_AUC']:.4f} "
                      f"PR={r['chipmunk_PR_AUC']:.4f} motifs={r['n_motifs']}", flush=True)
            except Exception as e:
                print(f"{tf:10s} FAILED {e}", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)

    df = pd.DataFrame(rows)
    if "chipmunk_ROC_AUC" in df:
        print("\nmean ChIPMunk ROC-AUC =", round(df["chipmunk_ROC_AUC"].mean(), 4))


if __name__ == "__main__":
    main()
