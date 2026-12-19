# MCF-7 inputs

The code archive contains this file and excludes local data. The companion run bundle contains the trusted dual-graph cache, gene names and labels. Never load pickle files from an untrusted source.

## Cached graph

Run `python main.py -cv -l -g 1` from the project root. The cache must be placed at `data/Breast_Cancer_Matrix/MCF7_dataset_dual.pkl`. The cache contains both graph structures, processed edge weights, training masks, validation masks and a shared test mask. The MCF-7 bundle references the archived split 42.

| Check | Value |
| --- | --- |
| Genes | 16,165 |
| Multi-omics dimensions per gene | 10 |
| Stored Hi-C / PPI edges, including both directions and any loops | 813,283 / 547,530 |
| Labeled genes | 1,939 |
| Test genes / positive test genes | 485 / 90 |
| SHA-256 of MCF7_dataset_dual.pkl | `d1be18949917fa4babd50e429ca3260b050846008cb9c440b5e779a65d2db490` |
| Test index and label SHA-256 | `eb5907f9ee39a9ddbfe3463c63ce66d98b595b0132620612983aef4d7b1d92f1` |

The test fingerprint uses ascending zero-based node indices. Each line contains the index, a tab, the 0/1 label and a newline in UTF-8. There is no header.

## Rebuild from processed matrices

The following files are needed for the MCF-7 matrix route. The large matrices are excluded from the portable bundles.

```text
data/
  Gene-Name.txt
  Breast_Cancer_Matrix/
    MCF7-Label.txt
    MCF7-Normalized-Nodefeature-Matrix.csv
    MCF7_Hi-C_Ice
  CPDB/
    CPDB_matrix.csv
```

The matrix route reads a gene-level contact matrix. Upstream sequencing and bin-to-gene conversion are outside this package. Run it in a separate copy of the project. The original preprocessing function writes MCF7_dataset_dual.pkl under the configured data directory and can replace an existing cache. The repository license applies to code. Review the source-data terms separately before redistributing any inputs.
