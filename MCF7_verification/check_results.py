"""Recheck the MCF-7 split, both PR curves and the paired results in replies 1.4 and 3.6.

Run python check_results.py in a Python 3.10+ environment with NumPy.
Files are read only. No external downloads or model training are involved.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "data"


def read(name):
    with (ROOT / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def keys(records):
    return [(int(row["gene_index"]), row["gene_name"], int(row["Label"])) for row in records]


def verify_splits():
    master = None
    for seed in (42, 45, 128):
        rows = read(f"reconstructed_split{seed}.tsv")
        ids = keys(rows)
        assert len(ids) == len({i for i, name, label in ids}) == 1939
        assert all(label in (0, 1) for i, name, label in ids)
        if master is None:
            master = sorted(ids)
        assert sorted(ids) == master
        folds = np.array([int(x["validation_fold"]) for x in rows])
        assert set(folds) == set(range(-1, 10))
        y = np.array([item[2] for item in ids])
        assert len(y[folds == -1]) == 485 and y[folds == -1].sum() == 90
        assert y.sum() == 358
        for fold in range(10):
            assert 145 <= (folds == fold).sum() <= 146
            assert 26 <= y[folds == fold].sum() <= 27
        if seed == 45:
            expected = sorted(item for item, f in zip(ids, folds) if f == -1)
    print("Split membership, fold sizes and class counts verified.")
    return expected


def ordered_groups(score):
    ix = np.argsort(-score, kind="stable")
    start = np.r_[0, 1 + np.flatnonzero(np.diff(score[ix]))]
    return ix, start


def weighted_metrics(y, order, w):
    """Count tied scores as one threshold. Rows of w are resampling counts."""
    ix, start = order
    pos = np.add.reduceat((w * y)[:, ix], start, axis=1)
    neg = np.add.reduceat((w * (1 - y))[:, ix], start, axis=1)
    tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
    ap = (pos * tp / np.maximum(1, tp + fp)).sum(axis=1) / tp[:, -1]
    roc = (neg * (tp - pos / 2)).sum(axis=1) / (tp[:, -1] * fp[:, -1])
    return np.column_stack((ap, roc))


def verify_model(name, score, y, threshold, stats):
    order = ordered_groups(score)
    ix, start = order
    pos = np.add.reduceat(y[ix], start)
    neg = np.add.reduceat(1 - y[ix], start)
    tp = np.cumsum(pos)
    fp = np.cumsum(neg)
    curve = read(name + "_PR.tsv")
    rec, prec, cut = [
        np.array([float(line[col]) for line in curve[:-1]])
        for col in ("recall", "precision", "threshold")
    ]
    np.testing.assert_allclose(rec, (tp / y.sum())[::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(prec, (tp / (tp + fp))[::-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(cut, score[ix[start]][::-1], atol=1e-12, rtol=0)
    assert float(curve[-1]["recall"]) == 0 and float(curve[-1]["precision"]) == 1
    ranking = weighted_metrics(y, order, np.ones((1, len(y)), dtype=int))[0]
    np.testing.assert_allclose(-np.diff(np.r_[rec, 0]) @ prec, ranking[0], atol=1e-12)
    pred = score >= threshold
    tp = int(y[pred].sum())
    fp = int((1 - y[pred]).sum())
    tn = int((1 - y[~pred]).sum())
    fn = int(y[~pred].sum())
    values = [*ranking, (tp + tn) / len(y), 2*tp / (2*tp + fp + fn),
              tp / (tp + fp), tp / (tp + fn), tp, fp, tn, fn]
    cols = ["AP", "AUROC", "ACC", "F1", "precision", "recall", "TP", "FP", "TN", "FN"]
    np.testing.assert_allclose(values, [float(stats[c]) for c in cols], atol=1e-12, rtol=0)
    print(name, len(cut), "PR thresholds verified.", dict(zip(cols, map(float, values))))
    return ranking, order


def verify_intervals(y, orders, points):
    # The random draw order, including chunk size, matches the archived run.
    boot = read("paired_bootstrap.tsv")
    count, seed = int(boot[0]["replicates"]), int(boot[0]["rng_seed"])
    assert (count, seed) == (50000, 20261219)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == k) for k in (1, 0)]
    samples = np.empty((count, 2, 2))
    for start in range(0, count, 400):
        n = min(400, count - start)
        drawn = np.hstack([rng.choice(g, (n, len(g)), replace=True) for g in groups])
        w = np.zeros((n, len(y)), dtype=np.int32)
        np.add.at(w, (np.arange(n)[:, None], drawn), 1)
        for i, order in enumerate(orders):
            samples[start:start+n, i] = weighted_metrics(y, order, w)
    for i, metric in enumerate(("AP", "AUROC")):
        ref = boot[i]
        assert ref["metric"] == metric
        delta = points[0, i] - points[1, i]
        dist = samples[:, 0, i] - samples[:, 1, i]
        lo, hi = np.quantile(dist, [0.025, 0.975])
        p = (1 + np.count_nonzero(np.abs(dist - delta) >= abs(delta))) / (count + 1)
        fields = ["delta_GADT_minus_Mega", "percentile_CI_low", "percentile_CI_high",
                  "approx_two_sided_p_centered"]
        np.testing.assert_allclose([delta, lo, hi, p], [float(ref[k]) for k in fields],
                                   atol=1e-12, rtol=0)
        intervals = np.quantile(samples[:, :, i], [.025, .975], axis=0).T
        print(metric, "CG-GADT and CGMega 95% intervals", intervals.round(5).tolist())
        print(f"{metric} difference {delta:+.5f} [{lo:.5f}, {hi:.5f}], centered p={p:.4f}")


def main():
    expected = verify_splits()
    rows = read("paired_scores.tsv")
    assert sorted(keys(rows)) == expected
    y = np.array([int(row["Label"]) for row in rows])
    stats = {row["model"]: row for row in read("metrics.tsv")}
    models = [("CG-GADT", "CG-GADT_mean_logit", 0.0),
              ("CGMega", "CGMega_mean_probability", 0.5)]
    rankings, orders = [], []
    for name, field, threshold in models:
        score = np.array([float(row[field]) for row in rows])
        point, order = verify_model(name, score, y, threshold, stats[name])
        rankings.append(point)
        orders.append(order)
    verify_intervals(y, orders, np.array(rankings))
    print("All checks passed.")


if __name__ == "__main__":
    main()
