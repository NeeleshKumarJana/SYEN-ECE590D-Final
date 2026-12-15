# Reproducibility and interpretation

The following protocol describes the original experiment. The public files contain the prediction tables only. Rebuilding requires the separately held arrays.

The input arrays in strokes.npz contain 312 normalized 48 × 6 motion traces (D), their 128-dimensional embeddings (H) and zero-based labels (y). Four consecutive groups of 78 represent recording sessions. Each session contains three examples per capital. The archive includes processed signals and features, not the original raw streams.

For each held-out session, study.py fits the classifier using 234 strokes. It excludes the held-out session from the template bank and excludes each training stroke's distance to itself. It takes the average of the two lowest costs for each class, applies a negative logarithm and standardizes across classes. The CNN branch uses training-set normalization. The Joint classifier receives both feature sets. The same script also reproduces the comparison outputs in folds.csv.

| Held-out session | Joint correct | Test strokes |
| --- | ---: | ---: |
| 1 | 66 | 78 |
| 2 | 59 | 78 |
| 3 | 61 | 78 |
| 4 | 70 | 78 |
| Total | 256 | 312 |

This is retrospective single-writer evaluation. The sessions influenced development. It does not establish unseen-writer accuracy or a production error rate. Session replay ends by fitting all 312 examples and writing a separate Bank.h in the results directory. It leaves the deployed header unchanged.

extra.npz contains the additional 50 normalized strokes, labels and processing times from the live session. These recordings cover ten targeted letters and enter only the Studio bank. The timing field sums board feature extraction and classification. The kernel uses exp(−DTW/60) and ridge coefficient 0.1. The 0.10 board bonus is additive and is not a probability. Gesture and Qwen quality are outside the letter evaluation.
