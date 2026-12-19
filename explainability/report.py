"""Create the numeric source tables for Figure 3, Figure 4B and Table 4."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VALUES = [
    "prob_full",
    "prob_no_ppi",
    "prob_no_hic",
    "ppi_contrib",
    "hic_contrib",
    "gate_ppi_weight",
]


def load(path):
    df = pd.read_csv(path, sep="\t", keep_default_na=False, float_precision="round_trip")
    if not df.gene.is_unique:
        raise ValueError(f"Duplicate genes in {path}")
    return df.set_index("gene")


def save(df, path):
    df.to_csv(path, sep="\t", lineterminator="\n")


def patterns(d):
    """Reconstructed 0.05 rule, verified against the archived assignments."""
    p, h = d.ppi_contrib, d.hic_contrib
    return pd.Series(
        np.select(
            [(p < 0) & (h < 0), p < 0, h < 0, p - h > 0.05, h - p > 0.05],
            [
                "both_suppressive",
                "PPI_suppressive",
                "HiC_suppressive",
                "PPI_dominant",
                "HiC_dominant",
            ],
            default="balanced",
        ),
        index=d.index,
        name="dominant_modality",
    )


def summarize(data, ig, group, path):
    path.mkdir()
    rows = []
    for label, chunk in data.groupby(group):
        for key, count in chunk.dominant_modality.value_counts().items():
            rows.append([label, key, count, len(chunk), count / len(chunk)])
    patterns_table = pd.DataFrame(
        rows, columns=["label", "pattern", "count", "n_genes", "fraction"]
    )
    save(patterns_table.set_index(["label", "pattern"]), path / "fig3A.tsv")
    if ig is not None:
        groups = data[group].rename("label")
        save(ig.abs().groupby(groups).mean(), path / "fig3B_mean_abs_ig.tsv")
        save(ig.groupby(groups).mean(), path / "fig3C_mean_signed_ig.tsv")
        save((ig > 0).groupby(groups).mean(), path / "positive_rate.tsv")
        save((ig < 0).groupby(groups).mean(), path / "negative_rate.tsv")


def report(folder, out, compare=None):
    d = load(folder / "modality.tsv")
    if not np.isfinite(d[VALUES].values).all():
        raise ValueError("Non-finite score.")
    for branch in ("ppi", "hic"):
        if not np.allclose(d.prob_full - d["prob_no_" + branch], d[branch + "_contrib"], atol=1e-7):
            raise ValueError(f"Inconsistent {branch} delta.")
    d["dominant_modality"] = patterns(d)
    if (folder / "patterns.tsv").exists():
        saved = load(folder / "patterns.tsv")
        if not d.dominant_modality.equals(saved.dominant_modality.reindex(d.index)):
            raise ValueError("Reconstructed patterns disagree with the historical assignments.")
    ig = None
    if (folder / "signed_ig.tsv").exists():
        ig = load(folder / "signed_ig.tsv").reindex(d.index)
        if (
            not ig.pop("group").equals(d.group)
            or not np.isfinite(ig.values).all()
            or ig.shape[1] != 10
        ):
            raise ValueError("Verify IG rows, features and labels.")
    out.mkdir(parents=True, exist_ok=False)
    save(d, out / "gene_scores.tsv")
    conflict = d[d.group != d.cache_label]
    save(conflict, out / "label_conflicts.tsv")
    if len(conflict):
        print("Different archive and cache labels:", ", ".join(conflict.index))
    summarize(d, ig, "group", out / "input_groups")
    if len(conflict):
        summarize(d, ig, "cache_label", out / "cache_groups")
    genes = (HERE / "genes.txt").read_text(encoding="utf-8").splitlines()
    if set(genes).issubset(d.index):
        table = d.loc[genes, VALUES]
        save(table, out / "table4.tsv")
        save(table[["ppi_contrib", "hic_contrib"]], out / "fig4B.tsv")
        if compare is not None:
            ref = load(compare / "modality.tsv").loc[genes, VALUES]
            diffs = []
            for gene in genes:
                for col in VALUES:
                    old, new = ref.loc[gene, col], table.loc[gene, col]
                    diffs.append([gene, col, old, new, new - old, f"{old:.4f}" == f"{new:.4f}"])
            diff = pd.DataFrame(
                diffs,
                columns=[
                    "gene",
                    "metric",
                    "archive",
                    "computed",
                    "computed_minus_archive",
                    "equal_4dp",
                ],
            )
            save(diff.set_index(["gene", "metric"]), out / "table4_comparison.tsv")
            print(f"Equal at four decimals: {diff.equal_4dp.sum()}/{len(diff)}")
    elif compare is not None:
        raise ValueError("Comparison requires all five Table 4 genes.")
    print(f"{len(d)} genes | group counts {d.group.value_counts().to_dict()} | output {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    opts = parser.parse_args()
    report(opts.folder, opts.output, opts.compare)
