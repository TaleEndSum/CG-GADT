# CG-GADT

For Table 4 and the source values for Figures 3 and 4, see the [explanation guide](explainability/README.md). The default explanation checkpoint represents one fold. The benchmark averages ten folds.

CG-GADT ranks candidate cancer driver genes by combining a chromatin contact graph and a protein interaction graph. This repository contains the main MCF-7 training experiment and single-gene interpretation. The source archive can be checked using synthetic inputs. The local run bundle adds a processed MCF-7 cache and explanation weights. K562, ablations and benchmark models are separate experiments.

## Model

Each gene has ten multi-omics features. The Hi-C branch uses target-node queries, edge-derived keys and source-node values. Its two neighborhood attention distributions are combined with a learned edge-dependent coefficient. The second branch applies a graph Transformer to PPI edges. Bidirectional attention operates across four feature subspaces within each gene. A learned feature-wise gate fuses the two representations. The classifier returns one logit per center gene.

| File | Entry points |
| --- | --- |
| `model.py` | `CGGADT`, `GraphDifferentialTransformerConv`, `GADT`, `GraphTransformer`, `SubspaceCrossAttention` |
| `CBFL.py` | Class-balanced focal loss with mini-batch class counts, gamma 1.5 and beta 0.999 |
| `data_preprocess_cv.py` | Gene-level matrix processing, graph construction and stratified label splits |
| `main.py` | Training, fold-level validation and held-out evaluation |
| `config.yaml`, `config_load.py`, `utils.py` | Original defaults, configuration parsing and gene utilities |
| `check.py` | CPU forward/backward check and optional split verification |

## Environment and quick check

Run all commands from the project root. Use an existing PyTorch Geometric environment or a fresh Python 3.10–3.12 environment. Install PyTorch and the matching extension wheels for your hardware first. The following is a CUDA 12.1 example for the tested PyTorch release.

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter torch-sparse --only-binary=:all: -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
python -m pip install -r requirements.txt
python check.py
```

The check uses synthetic graphs and exercises both network branches and the training loss. With the default configuration the model has 377,835 trainable parameters.

## MCF-7 training

See [input layout and cache identity](data/README.md). Only load trusted local pickle files. Choose an available GPU index in place of 1.

**Run with the archived split 42.** The local bundle includes the required cache. The first command verifies alignment and all ten split masks. The second starts training.

```bash
python check.py --cache
python main.py -cv -l -g 1
```

**Rebuild with the split 45 settings recorded in the historical log.** This route requires the full input matrices listed in the data guide. Use a separate project copy because preprocessing writes a new cache at the same path.

```bash
python main.py -cv -g 1 --config configs/mcf7-split45.yaml
```

The source command line uses `-l` to read an existing dataset, overriding the YAML load flag. A cached split stays fixed even if the seed in YAML changes. The default configuration retains seed 42 and weight decay 0.01. The additional configuration uses seed 45 and weight decay 0.02. The dual-graph path disables Hi-C SVD even though the shared configuration contains an SVD setting. Both branches use the original attention dropout of 0.2.

## Reading the original results

Logs accumulate in `log/MCF7_CPDB.txt`. Checkpoints are written under `outs/MCF7_CPDB/`. Use separate working copies for independent runs.

- The outer split holds out 25% of labeled genes. Ten stratified folds use the remaining labels. Training and test genes can be adjacent in this transductive graph.
- The `10-folds` line uses the mean of ten logits per held-out gene. The `Avg` line summarizes validation metrics. AUPRC is computed as average precision.
- This cleaned copy retains the original experiment's decision rule of mean logit greater than 0.5, equivalent to a sigmoid score above approximately 0.62246. This matters for threshold-dependent metrics.
- The original training loop tracks validation AP and stores a reference to model state until it writes the checkpoint at the end of the fold. The saved weights may differ from those at the recorded best validation epoch. The split seed also does not control every source of training randomness. These details limit exact numerical replay.
- Source cleanup retains the original model, loss and scoring operations. The CLI now accepts an explicit configuration path, creates checkpoint directories as needed and keeps prediction masks on the output device. Optional experiment tracking is imported only when enabled.

## Attribution

This project builds on [CGMega](https://github.com/NBStarry/CGMega). The present package contains the CG-GADT architecture and its dual-graph training workflow. See [LICENSE](LICENSE) for the included GPL v3 license. Data provenance and distribution terms are separate from the software license.
