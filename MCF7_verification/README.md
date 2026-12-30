# MCF-7 verification package

This directory contains the read-only verification files for the MCF-7 paired reevaluation described in the response to reviewers.

The files check the recorded gene splits, precision--recall points, common-threshold classification metrics, and paired bootstrap summary. No model retraining, GPU, or external download is required.

Run from this directory with Python 3.10 or later and NumPy:

```bash
python check_results.py
```

The script should finish with `All checks passed.`

| File | Contents |
| --- | --- |
| `data/reconstructed_split42.tsv`, `reconstructed_split45.tsv`, `reconstructed_split128.tsv` | MCF-7 gene splits for the three recorded runs. A `validation_fold` of `-1` denotes the held-out test set. |
| `data/paired_scores.tsv` | Gene identifiers, labels, and continuous ensemble scores for the 485 split-45 test genes. |
| `data/CG-GADT_PR.tsv`, `CGMega_PR.tsv` | Precision--recall points calculated from continuous ensemble scores. |
| `data/metrics.tsv` | Ranking metrics and common probability-threshold classification counts. |
| `data/paired_bootstrap.tsv` | Stratified paired bootstrap results using 50,000 resamples. |

The script checks the supplied files only. It does not reconstruct the original training cache or claim to reproduce the historical training process byte for byte.
