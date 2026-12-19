"""Run from the project root with python -m explainability.explain_pyg."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric
from torch_geometric.loader import NeighborLoader

import config_load
from data_preprocess_cv import get_data
from model import CGGADT
from .explainer import FEATURES, GeneExplanation

HERE = Path(__file__).resolve().parent


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-g", "--gpu", default="cpu", help="GPU index or cpu")
    p.add_argument("-m", "--model", type=Path, default=Path("checkpoints/explanation.pt"))
    p.add_argument("--config", default="config.yaml")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--genes", nargs="+")
    group.add_argument(
        "-n", "--node-list", type=Path, help="One symbol per line or TSV with gene column"
    )
    p.add_argument("--ig", action="store_true", help="Also compute signed PPI feature IG")
    p.add_argument(
        "--hic", action="store_true", help="Also export directed Hi-C attention for both layers"
    )
    p.add_argument(
        "--mask", action="store_true", help="Also optimize an undirected PPI explanation mask"
    )
    p.add_argument("--steps", type=int, default=50, help="IG quadrature points")
    p.add_argument("--epochs", type=int, default=500, help="PPI mask optimization steps")
    p.add_argument("--repeats", type=int, default=5, help="Independent PPI mask starts")
    p.add_argument(
        "--block", type=int, default=512, help="Target nodes per chunk, 0 for a full layer"
    )
    p.add_argument("--seed", type=int, default=42, help="Explanation random seed")
    p.add_argument("-o", "--output", type=Path)
    args = p.parse_args()
    if min(args.steps, args.epochs, args.repeats) < 1 or args.block < 0:
        p.error("Use positive counts and nonnegative block width.")
    return args


def symbols(args):
    if args.genes:
        names = args.genes
    else:
        path = args.node_list or HERE / "genes.txt"
        if path.suffix == ".tsv":
            names = pd.read_csv(path, sep="\t", keep_default_na=False)["gene"].tolist()
        else:
            names = [
                s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()
            ]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty list of unique gene symbols.")
    return names


def load(cfg, weights, device):
    if cfg["model"] != "CGGADT" or cfg["graph"] != "dual" or cfg["joint"]:
        raise ValueError("Use the main MCF-7 dual graph configuration.")
    cfg.update(load_data=True, device=str(device))
    dataset = get_data(cfg, stable=cfg["stable"])
    graphs = [dataset[k][0] for k in ("hic", "ppi")]
    names = np.array(Path("data/Gene-Name.txt").read_text(encoding="utf-8-sig").splitlines()[1:])
    if any(
        g.num_nodes != len(names) or not torch.equal(g.pos.flatten(), torch.arange(len(names)))
        for g in graphs
    ) or len(set(names)) != len(names):
        raise ValueError("Verify MCF-7 node order and gene list.")
    if not all(torch.equal(graphs[0][key], graphs[1][key]) for key in ("x", "y", "pos")):
        raise ValueError("Dual graph alignment failed.")
    labels = (graphs[0].y[:, 1] - graphs[0].y[:, 0]).numpy()
    meta = pd.read_csv(Path(cfg["data_dir"]) / "MCF7-Label.txt", sep="\t", keep_default_na=False)
    if not np.array_equal(meta.gene_name, names) or not np.array_equal(meta.label, labels):
        raise ValueError("Gene names or labels do not agree with the graph cache.")
    model = CGGADT(
        10,
        cfg["hidden_channels"],
        cfg["heads"],
        cfg["drop_rate"],
        cfg["ppi_attn_drop"],
        cfg["ppi_attn_drop"],
        1,
        True,
        device,
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model.eval().requires_grad_(False), graphs, names, labels


def one_gene(graphs, idx, device):
    for g in graphs:
        batch = next(
            iter(
                NeighborLoader(
                    g,
                    input_nodes=torch.tensor([idx]),
                    batch_size=1,
                    num_neighbors=[-1, -1],
                    subgraph_type="induced",
                    shuffle=False,
                )
            )
        )
        if batch.n_id[0].item() != idx:
            raise ValueError("Wrong center ID")
        yield batch.to(device)


def write(df, path):
    df.to_csv(path, sep="\t", index=False, lineterminator="\n")


def main():
    args = arguments()
    if not args.model.is_file():
        raise FileNotFoundError(
            "Specify a trusted CG-GADT checkpoint with -m. See explainability/README.md."
        )
    device = torch.device("cpu" if args.gpu == "cpu" else f"cuda:{int(args.gpu)}")
    cfg = config_load.get(args.config)
    model, graphs, names, labels = load(cfg, args.model, device)
    requested = symbols(args)
    mapping = {s: i for i, s in enumerate(names)}
    missing = set(requested) - mapping.keys()
    if missing:
        raise ValueError(f"Unknown symbols: {sorted(missing)}")
    out = args.output or Path("runs") / datetime.now().strftime("explain-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    cache = Path(cfg["data_dir"]) / "MCF7_dataset_dual.pkl"
    manifest = dict(
        args=vars(args),
        config=cfg,
        genes=requested,
        python=sys.version,
        torch=torch.__version__,
        pyg=torch_geometric.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        graph_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        mask_target="unmasked logit > 0.5",
        ig_target="center logit on PPI feature path",
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, default=str, indent=2), encoding="utf-8"
    )
    modalities, features, diagnostics, top_pairs = [], [], [], []
    for gene in requested:
        idx = mapping[gene]
        torch.manual_seed(args.seed + idx)
        hic, ppi = one_gene(graphs, idx, device)
        exp = GeneExplanation(model, hic, ppi, args.block)
        row = dict(
            gene=gene, group=int(labels[idx]), cache_label=int(labels[idx]), **exp.modality()
        )
        modalities.append(row)
        write(pd.DataFrame(modalities), out / "modality.tsv")
        print(f"{gene}: full={row['prob_full']:.6f} | gate={exp.gate:.6f}", flush=True)
        if args.hic:
            edges = hic.n_id[hic.edge_index].cpu().numpy()
            write(
                pd.DataFrame(
                    dict(
                        gene1=names[edges[0]],
                        gene2=names[edges[1]],
                        diff_attn_layer1=exp.attention[0],
                        diff_attn_layer2=exp.attention[1],
                    )
                ),
                out / f"{idx}_hic.tsv.gz",
            )
        if args.ig:
            signed, delta = exp.integrated_gradients(args.steps)
            if not np.isfinite(signed).all() or not np.isfinite(delta):
                raise ValueError("Non-finite IG result")
            features.append(dict(gene=gene, group=int(labels[idx]), **dict(zip(FEATURES, signed))))
            diagnostics.append(dict(gene=gene, total_ig_residual=delta))
            write(pd.DataFrame(features), out / "signed_ig.tsv")
            write(pd.DataFrame(diagnostics), out / "ig_diagnostics.tsv")
        if args.mask:
            pairs, scores = exp.edge_mask(args.epochs, args.repeats)
            frame = pd.DataFrame(
                dict(gene1=names[pairs[:, 0]], gene2=names[pairs[:, 1]], importance=scores)
            )
            ranked = frame.sort_values("importance", ascending=False, kind="stable")
            write(ranked, out / f"{idx}_ppi.tsv.gz")
            top_pairs.append(ranked.head(20).assign(gene=gene))
            write(pd.concat(top_pairs, ignore_index=True), out / "ppi_top20.tsv")
        del exp, hic, ppi
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
