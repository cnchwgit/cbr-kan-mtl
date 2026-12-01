# Reproducing the baseline table

This file maps each output to one command. Run everything from this directory
(`baselines/`).

## 1. Prepare data

```bash
cd data
cat 48tf_200bp.tar.gz.part-* > 48tf_200bp.tar.gz
sha256sum -c SHA256SUMS
mkdir -p fasta
tar -xzf 48tf_200bp.tar.gz -C fasta
cd ..
```

Verify the fixed split:

```bash
python data/make_splits.py --data-root data/fasta
# expected: OK: 48 TFs match .../splits_48tf_seed42.json
```

## 2. Environment

```bash
conda env create -f environment.yml
conda activate cbrkan-baselines
```

CPU-only: omit `pytorch-cuda` from `environment.yml` and pass `--device cpu`
to `deep/train.py`. ChIPMunk still requires Java 8.

## 3. Quick check

```bash
bash smoke_test/run_smoke.sh
```

This runs one deep baseline for one epoch on 200 sequences/class on CPU and the
5-mer pipeline on one TF. It verifies imports and data paths; it is not a
performance measurement.

## 4. Full comparison

```bash
bash run_all.sh
```

Equivalently, step by step:

```bash
# DeepBind / DeepSEA / DanQ
python deep/train.py \
  --methods deepbind,deepsea,danq \
  --epochs 30 --patience 10 --device cuda:0 \
  --out-dir results/deep

# 5-mer logistic regression
python kmer/train.py --out results/kmer/nonDL_results.csv

# ChIPMunk V8
python chipmunk/run.py --jobs 8 --out results/chipmunk/chipmunk_results.csv

# Merge and tolerance check
python compare.py
```

## 5. Outputs

| Output | Command | Content |
|---|---|---|
| `results/deep/e1_results.csv` | `python deep/train.py ...` | per-TF, per-method deep baseline ROC-AUC / PR-AUC |
| `results/kmer/nonDL_results.csv` | `python kmer/train.py ...` | per-TF 5-mer ROC-AUC / PR-AUC |
| `results/chipmunk/chipmunk_results.csv` | `python chipmunk/run.py ...` | per-TF ChIPMunk ROC-AUC / PR-AUC |
| `results/per_tf.csv` | `python compare.py` | merged per-TF table |
| `results/per_tf.csv` vs `expected/per_tf.csv` | `python compare.py` | max per-TF difference; fails above 0.0005 |

## 6. What is fixed and what is not

Fixed:

- 48 TF names (`data/targets.txt`)
- 200-bp sequences (`data/48tf_200bp.tar.gz.part-*`)
- 60/20/20 split, seed 42 (`data/splits_48tf_seed42.json`)
- architectures and hyperparameters (this directory)
- test-set scoring: once, after model selection on validation ROC-AUC

Not fixed / not claimed:

- bit-identical reproduction of the authors' original code (the deep baselines
  are architecture-level re-implementations)
- per-TF hyperparameter tuning (none is performed)
- best achievable performance of any comparator

## 7. Troubleshooting

- **`FileNotFoundError: ...pos.fasta`** — the archive has not been extracted, or
  `BASELINES_DATA_ROOT` points to the wrong directory. The default is
  `baselines/data/fasta`.
- **`java: command not found`** — install OpenJDK 8 (`conda install -c
  conda-forge openjdk=8`).
- **CUDA out of memory** — reduce `--batch-size` or use `--device cpu`; the
  released results use batch size 64 on a 24 GB GPU.
- **ChIPMunk is slow** — it is run per TF with Java; use `--jobs` to set the
  number of parallel workers.
