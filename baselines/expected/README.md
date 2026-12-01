# Expected per-TF values

`per_tf.csv` contains the released per-TF values for the 48-TF comparison.

Columns:

| Column | Meaning |
|---|---|
| `TF_Name` | TF symbol |
| `DanQ` | DanQ re-implementation, test ROC-AUC |
| `DeepBind` | DeepBind re-implementation, test ROC-AUC |
| `DeepSEA` | DeepSEA re-implementation, test ROC-AUC |
| `CBR-KAN (single-task)` | architecture-matched single-task CBR-KAN, test ROC-AUC |
| `CBR-KAN-MTL` | CBR-KAN-MTL, test ROC-AUC |
| `Delta_ROC_AUC` | `CBR-KAN-MTL` − `CBR-KAN (single-task)` |
| `nonDL_5merSVM_ROC_AUC` | 5-mer + L2 logistic regression, test ROC-AUC |
| `chipmunk_ROC_AUC` | ChIPMunk V8, test ROC-AUC |
| `chipmunk_PR_AUC` | ChIPMunk V8, test PR-AUC |
| `n_motifs` | number of PWMs returned by ChIPMunk |
| `delta_chipmunk` | `CBR-KAN-MTL` − `chipmunk_ROC_AUC` |
| `delta_5mer` | `CBR-KAN-MTL` − `nonDL_5merSVM_ROC_AUC` |

`summary.csv` gives the mean of each numeric column.

`compare.py` merges regenerated outputs into this table and fails if any
regenerated per-TF ROC-AUC differs from the expected value by more than 0.0005.
The tolerance accounts for GPU non-determinism; it is not a licence to tune.
