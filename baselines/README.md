# External baseline comparison

This directory reproduces the external comparison in the CBR-KAN-MTL paper on
the same 48 TFs, the same 200-bp sequences and the same 60/20/20 splits.

Five comparators are included:

| Method | Type | Implementation |
|---|---|---|
| DeepBind | CNN | Architecture-level re-implementation in PyTorch |
| DeepSEA | 3-conv CNN | Architecture-level re-implementation in PyTorch |
| DanQ | CNN + BiLSTM | Architecture-level re-implementation in PyTorch |
| ChIPMunk V8 | PWM / motif discovery | Published jar, run as distributed |
| 5-mer LR | k-mer + logistic regression | scikit-learn, L2, C = 1.0 |

DeepBind, DeepSEA and DanQ are **re-implementations from the published
architectures**, not the authors' original code. The original distributions are
environment-locked (DeepBind: CUDA/Theano binary with fixed 101-bp input;
DeepSEA: Torch7/Lua with 1,000-bp input; DanQ: Keras 1.x on Python 2 with
1,000-bp input), so a common-protocol re-implementation is the only way to put
all methods on identical sequences and splits. The two adaptations are:

1. DeepBind's fixed 101-bp input is removed; the convolution operates on 200-bp
   windows.
2. DeepSEA and DanQ are trained as per-TF binary classifiers: the original
   multi-task output layer is replaced by a single binary output (two logits
   with softmax), with the penultimate layer retained.

No other architectural change is made. No model uses pretrained weights, and no
per-TF hyperparameter search is performed.

## Directory layout

```
baselines/
├── deep/train.py            # DeepBind / DeepSEA / DanQ
├── kmer/train.py            # 5-mer frequency + L2 logistic regression
├── chipmunk/
│   ├── run.py               # runs ChIPMunk V8
│   ├── chipmunk.jar         # published ChIPMunk 8 jar
│   └── LICENSE
├── common/                  # reserved for shared helpers
├── data/
│   ├── targets.txt          # 48 TF names, in the order used for the split
│   ├── tf_info.csv          # TF -> GSM mapping (and metadata)
│   ├── 48tf_200bp.tar.gz.part-00/01
│   ├── SHA256SUMS
│   ├── splits_48tf_seed42.json
│   ├── make_splits.py       # regenerate / verify the split
│   └── README.md
├── expected/
│   ├── per_tf.csv           # released per-TF ROC-AUC / PR-AUC
│   ├── summary.csv          # means of the columns in per_tf.csv
│   └── README.md
├── results/                 # regenerated outputs (gitignored)
├── smoke_test/run_smoke.sh
├── compare.py               # merge + tolerance check
├── environment.yml
├── requirements.txt
├── run_all.sh
├── run_deep.sh
├── run_kmer.sh
├── run_chipmunk.sh
└── REPRODUCE.md
```

## Data

The archive contains 96 FASTA files (48 TFs × positive/negative), 200 bp each,
up to 15,000 positives and 15,000 negatives per TF. It is split into two parts
below GitHub's 100 MB file limit. See `data/README.md` for extraction and
checksum commands.

## Environment

```bash
conda env create -f environment.yml
conda activate cbrkan-baselines
```

`environment.yml` pins Python 3.12, PyTorch 2.5.1, CUDA 12.1, NumPy 2.4.3,
pandas 3.0.1, scikit-learn 1.8.0 and OpenJDK 8. A CPU-only environment can omit
`pytorch-cuda` and run with `--device cpu`; ChIPMunk still needs Java 8.

## Run

```bash
# all five comparators, then compare with expected/per_tf.csv
bash run_all.sh

# or individually
bash run_deep.sh                 # DeepBind, DeepSEA, DanQ
bash run_kmer.sh                 # 5-mer logistic regression
bash run_chipmunk.sh             # ChIPMunk V8

# merge and check
python compare.py
```

`run_all.sh` writes:

- `results/deep/e1_results.csv` — one row per TF and method
- `results/kmer/nonDL_results.csv` — per-TF 5-mer ROC-AUC / PR-AUC
- `results/chipmunk/chipmunk_results.csv` — per-TF ChIPMunk ROC-AUC / PR-AUC
- `results/per_tf.csv` — merged table
- `results/comparison` check is printed by `compare.py`

## Protocol details

**Split.** For each TF, positives and negatives are concatenated, then split
60/20/20 with `train_test_split(..., test_size=0.4, random_state=42,
stratify=y)` followed by `train_test_split(tmp, test_size=0.5, random_state=42,
stratify=y[tmp])`. The exact split is described by
`data/splits_48tf_seed42.json` (SHA256 of the index arrays); verify it with:

```bash
python data/make_splits.py --data-root data/fasta
```

**Deep baselines.** Adam (β1 = 0.9, β2 = 0.999), learning rate 1 × 10⁻³, batch
size 64, weight decay 1 × 10⁻⁴, cross-entropy, up to 30 epochs, early stopping
with patience 10, seed 42, at most 15,000 sequences per class. Validation ROC-AUC
is used for early stopping and model selection; the test split is scored once.

Architectures:

- **DeepBind**: Conv1d(4 → 256, k = 24) → ReLU → global max pool → dropout 0.5
  → linear(256 → 2).
- **DeepSEA**: Conv1d(4 → 320, k = 8) → ReLU → max pool 4 → Conv1d(320 → 480,
  k = 8) → ReLU → max pool 4 → Conv1d(480 → 960, k = 8) → ReLU → adaptive max
  pool 1 → dropout 0.2 → linear(960 → 925) → ReLU → dropout 0.5 → linear(925 → 2).
- **DanQ**: Conv1d(4 → 320, k = 8) → ReLU → max pool 4 → dropout 0.2 →
  BiLSTM(320 → 320 per direction) → last timestep → dropout 0.5 →
  linear(640 → 925) → ReLU → linear(925 → 2).

**ChIPMunk V8.** Run on the first 1,000 training positives in peak order, `oops`
mode, motif lengths 6–10, one occurrence per sequence, both strands. Every PWM
returned by ChIPMunk is used to score held-out sequences; the per-sequence score
is the maximum log-odds over all motifs and both strands. This is a run of the
published tool, not a re-implementation.

**5-mer LR.** Counts of all 5-mers (4⁵ = 1,024 features), L2-regularized
logistic regression (C = 1.0, liblinear), fitted on the training split only.

**No per-TF tuning.** All models use one fixed configuration across the 48 TFs.
The architecture-specific values (filter counts, kernel sizes, pooling) come from
the original publications and are listed above.

## Expected values

`expected/per_tf.csv` contains the released per-TF values. Means:

| Method | Mean ROC-AUC |
|---|---:|
| CBR-KAN-MTL | 0.9552 |
| DeepBind | 0.9488 |
| CBR-KAN (single-task) | 0.9465 |
| DeepSEA | 0.9329 |
| DanQ | 0.9276 |
| 5-mer LR | 0.9171 |
| ChIPMunk V8 | 0.7412 |

`compare.py` fails if a regenerated per-TF ROC-AUC differs from
`expected/per_tf.csv` by more than 0.0005.

## Notes

- The 48-TF archive is the exact subset used in the paper; the full 1,043-TF
  benchmark is not included.
- ChIPMunk is GPL-licensed; see `chipmunk/LICENSE`. The jar is redistributed
  unchanged.
- The deep baselines are architecture-level reproductions, not bit-identical
  copies of the authors' code. They are intended as protocol-matched reference
  points, not as a ranking or as a claim about the best achievable performance
  of any method.

## References

- Alipanahi et al. *Nat Biotechnol* 2015 (DeepBind)
- Zhou & Troyanskaya. *Nat Methods* 2015 (DeepSEA)
- Quang & Xie. *Nucleic Acids Res* 2016 (DanQ)
- Kulakovskiy et al. *J Bioinform Comput Biol* 2013 (ChIPMunk)
