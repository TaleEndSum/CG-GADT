"""Redraw panels from report tables. No model or training dependencies."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": "#182d43",
        "axes.labelcolor": "#182d43",
        "xtick.color": "#182d43",
        "ytick.color": "#182d43",
        "pdf.fonttype": 42,
    }
)
COLORS = ["#1b5488", "#199b91", "#a1b7c8", "#dc9051", "#b45555", "#674f77"]
PATTERNS = [
    "PPI_dominant",
    "HiC_dominant",
    "balanced",
    "PPI_suppressive",
    "HiC_suppressive",
    "both_suppressive",
]
LEGEND = [
    "PPI dominant",
    "Hi-C dominant",
    "Balanced",
    "PPI negative",
    "Hi-C negative",
    "Both negative",
]


def read(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def figure3(group_dir):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.4))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.13, top=0.93, hspace=0.65)
    frame = read(group_dir / "fig3A.tsv")
    order = [1, 0, -1]
    names = ["Driver", "Unannotated", "Non-driver"]
    if set(frame.label) != set(order):
        raise ValueError("The population panels require all three groups.")
    counts = (
        frame.pivot(index="label", columns="pattern", values="count")
        .reindex(index=order, columns=PATTERNS)
        .fillna(0)
    )
    labels = [f"{n}  (n={s:.0f})" for n, s in zip(names, counts.sum(axis=1))]
    ax = axes[0]
    ax.set_title(
        "A    Distribution of modality contributions", loc="left", fontweight="bold", pad=12
    )
    left = np.zeros(3)
    for values, color, label in zip(
        counts.div(counts.sum(axis=1), axis=0).values.T, COLORS, LEGEND
    ):
        ax.barh(range(3), values, left=left, color=color, height=0.72, label=label)
        for j, v in enumerate(values):
            if v >= 0.055:
                ax.text(
                    left[j] + v / 2,
                    j,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color="white" if color != COLORS[2] else "#182d43",
                    fontsize=9,
                )
        left += values
    ax.set_yticks(range(3), labels)
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=6,
        fontsize=8,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.1,
    )
    for ax, fn, title, signed in [
        (axes[1], "fig3B_mean_abs_ig.tsv", "B    Mean absolute integrated gradients", False),
        (axes[2], "fig3C_mean_signed_ig.tsv", "C    Mean signed integrated gradients", True),
    ]:
        v = read(group_dir / fn).set_index("label").loc[order]
        bound = max(0.001, np.abs(v.values).max())
        colors = ["#b04442", "#f9fafb", "#1b5488"] if signed else ["#f1f6f7", "#168984", "#103969"]
        ax.imshow(
            v,
            aspect="auto",
            cmap=LinearSegmentedColormap.from_list("scale", colors),
            vmin=-bound if signed else 0,
            vmax=bound,
        )
        ax.set_yticks(range(3), labels)
        ax.set_xticks(
            range(len(v.columns)),
            [x.replace("Means-", "") for x in v.columns],
            rotation=28,
            ha="right",
            fontsize=9,
        )
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        for (i, j), value in np.ndenumerate(v.values):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                va="center",
                ha="center",
                fontsize=9,
                color="white" if abs(value) > bound * 0.52 else "#182d43",
            )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    fig.text(
        0.19,
        0.02,
        "Group assignment: "
        + group_dir.name.replace("_", " ")
        + "    |    Integrated gradients use the PPI feature path and center-gene logit.",
        fontsize=9,
    )
    fig.savefig(group_dir / "fig3.pdf")
    plt.close(fig)


def figure4(root, edge_path, archive=True):
    df = read(root / "fig4B.tsv")
    if edge_path:
        edges = read(edge_path)
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(12, 5.3), width_ratios=[1.24, 1], layout="constrained"
        )
        left.set_title(
            "A   "
            + ("Archived" if archive else "Recomputed")
            + " PPI masks · five highest-ranked pairs",
            loc="left",
            fontweight="bold",
        )
        for i, gene in enumerate(df.gene):
            top = edges.loc[edges.gene.eq(gene)].nlargest(5, "importance")
            for j, r in enumerate(top.itertuples()):
                left.text(
                    0.04, i + (j - 2) * 0.165, f"{r.gene1} — {r.gene2}", va="center", fontsize=8.5
                )
                left.hlines(
                    i + (j - 2) * 0.165, 0.56, 0.56 + 0.38 * r.importance, lw=4, color="#49698c"
                )
                left.text(
                    0.97,
                    i + (j - 2) * 0.165,
                    f"{r.importance:.2f}",
                    va="center",
                    ha="right",
                    fontsize=8,
                )
        left.set_xlim(0, 1)
        left.set_xticks([])
        left.set_yticks(range(len(df)), df.gene)
        left.set_ylim(len(df) - 0.5, -0.5)
        left.spines[:].set_visible(False)
        left.tick_params(length=0)
    else:
        fig, right = plt.subplots(figsize=(6, 5), layout="constrained")
    right.set_title("B   Change in prediction score", loc="left", fontweight="bold")
    for j, (key, name) in enumerate([("ppi_contrib", "PPI"), ("hic_contrib", "Hi-C")]):
        right.barh(
            np.arange(len(df)) + (j - 0.5) * 0.29, df[key], height=0.25, color=COLORS[j], label=name
        )
    right.set_yticks(range(len(df)), df.gene)
    right.set_ylim(len(df) - 0.5, -0.5)
    right.axvline(0, color="#687789", lw=0.9)
    right.spines[:].set_visible(False)
    right.tick_params(length=0)
    right.set_xlabel("Full score − score after zeroing branch inputs")
    right.legend(frameon=False, loc="lower right")
    filename = "fig4_archive.pdf" if archive else "fig4_recomputed.pdf"
    fig.savefig(root / (filename if edge_path else "fig4B.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--historical-edges", type=Path)
    group.add_argument("--new-edges", type=Path)
    args = parser.parse_args()
    for fn in args.results.glob("*/fig3B_mean_abs_ig.tsv"):
        if len(read(fn)) == 3:
            figure3(fn.parent)
    if (args.results / "fig4B.tsv").exists():
        figure4(
            args.results,
            args.historical_edges or args.new_edges,
            archive=bool(args.historical_edges),
        )
