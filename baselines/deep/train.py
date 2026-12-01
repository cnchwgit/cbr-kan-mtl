#!/usr/bin/env python3
"""E1: external baselines (DeepBind / DeepSEA / DanQ) on identical data & splits.

Reviewers 1.2 / 2.8 / 3.1: compare CBR-KAN-MTL against established methods on the
same 200-bp sequences and the same 60/20/20 per-TF split used for CBR-KAN-MTL.

Baselines are implemented from their canonical architectures and take one-hot
DNA (4 x 200) as input. Results are per-TF test ROC-AUC / PR-AUC.
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_ROOT = os.environ.get("BASELINES_DATA_ROOT", os.path.join(ROOT, "data", "fasta"))
TF_INFO = os.environ.get("BASELINES_TF_INFO", os.path.join(ROOT, "data", "tf_info.csv"))
PAD = 200
BASES = {"A": 0, "C": 1, "G": 2, "T": 3}


def read_fasta(fp, limit):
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


def one_hot(seq):
    m = np.zeros((4, PAD), dtype=np.float32)
    for i, ch in enumerate(seq[:PAD]):
        j = BASES.get(ch)
        if j is not None:
            m[j, i] = 1.0
    return m


class OHDataset(Dataset):
    def __init__(self, seqs, labels):
        self.x = [one_hot(s) for s in seqs]
        self.y = labels

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.tensor(self.y[i], dtype=torch.long)


# ---------------- baseline architectures ----------------
class DeepBind(nn.Module):
    def __init__(self, n_filters=256, k=24):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, k)
        self.fc = nn.Linear(n_filters, 2)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        h = torch.relu(self.conv(x))          # [B, F, L']
        h = torch.amax(h, dim=2)              # global max pool
        return self.fc(self.drop(h))


class DeepSEA(nn.Module):
    def __init__(self):
        super().__init__()
        # canonical 3-conv stack; adaptive pooling keeps it length-agnostic for 200-bp input
        self.net = nn.Sequential(
            nn.Conv1d(4, 320, 8), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(320, 480, 8), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(480, 960, 8), nn.ReLU(), nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(960, 925), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(925, 2),
        )

    def forward(self, x):
        return self.net(x)


class DanQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 320, 8), nn.ReLU(), nn.MaxPool1d(4), nn.Dropout(0.2))
        self.lstm = nn.LSTM(320, 320, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(640, 925),
                                nn.ReLU(), nn.Linear(925, 2))

    def forward(self, x):
        h = self.conv(x).permute(0, 2, 1)
        h, _ = self.lstm(h)
        h = h[:, -1, :]
        return self.fc(h)


ARCH = {"deepbind": DeepBind, "deepsea": DeepSEA, "danq": DanQ}


def make_loader(seqs, labels, bs, shuffle):
    return DataLoader(OHDataset(seqs, labels), batch_size=bs, shuffle=shuffle, num_workers=2)


def evaluate(model, loader, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            p = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            P.extend(p); Y.extend(y.numpy())
    return roc_auc_score(Y, P), average_precision_score(Y, P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=None)
    ap.add_argument("--targets-file", default=os.path.join(ROOT, "data", "targets.txt"))
    ap.add_argument("--methods", default="deepbind,deepsea,danq")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-class", type=int, default=15000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "deep"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    info = pd.read_csv(TF_INFO).set_index("TF_Name")
    targets_str = args.targets if args.targets else open(args.targets_file).read().strip()
    targets = [t for t in targets_str.split(",") if t in info.index]
    methods = args.methods.split(",")

    csv_path = os.path.join(args.out_dir, "e1_results.csv")
    rows = []
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        done = {(r["TF_Name"], r["method"]) for r in rows}

    for tf in targets:
        gsm = info.loc[tf, "GSM_ID"]
        pos = read_fasta(os.path.join(DATA_ROOT, f"{gsm}.pos.fasta"), args.max_per_class)
        neg = read_fasta(os.path.join(DATA_ROOT, f"{gsm}.neg.fasta"), args.max_per_class)
        if not pos or not neg:
            print(f"[skip] {tf}: no data"); continue
        seqs = pos + neg
        labels = [1] * len(pos) + [0] * len(neg)
        idx = np.arange(len(seqs))
        tr, tmp = train_test_split(idx, test_size=0.4, random_state=args.seed, stratify=labels)
        va, te = train_test_split(tmp, test_size=0.5, random_state=args.seed,
                                  stratify=np.array(labels)[tmp])
        te_seqs = [seqs[i] for i in te]; te_lab = [labels[i] for i in te]
        va_seqs = [seqs[i] for i in va]; va_lab = [labels[i] for i in va]
        tr_seqs = [seqs[i] for i in tr]; tr_lab = [labels[i] for i in tr]
        ld_tr = make_loader(tr_seqs, tr_lab, args.batch_size, True)
        ld_va = make_loader(va_seqs, va_lab, 512, False)
        ld_te = make_loader(te_seqs, te_lab, 512, False)
        print(f"\n### {tf} ({gsm}) train={len(tr)} test={len(te)}")

        for m in methods:
            if (tf, m) in done:
                continue
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            model = ARCH[m]().to(device)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
            crit = nn.CrossEntropyLoss()
            best, bad, t0 = -1, 0, time.time()
            for ep in range(args.epochs):
                model.train()
                for x, y in ld_tr:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad(); loss = crit(model(x), y); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                auc, _ = evaluate(model, ld_va, device)
                sched.step(-auc)
                if auc > best:
                    best, bad = auc, 0
                    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            model.load_state_dict(state)
            auc, prauc = evaluate(model, ld_te, device)
            rows.append(dict(TF_Name=tf, method=m, test_roc_auc=auc, test_pr_auc=prauc,
                             n_train=len(tr), n_test=len(te), secs=round(time.time() - t0, 1)))
            done.add((tf, m))
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"  {m:8s}: ROC={auc:.4f} PR={prauc:.4f}  ({time.time()-t0:.0f}s)")
    print("\nwrote", csv_path, f"({len(rows)} rows)")


if __name__ == "__main__":
    main()
