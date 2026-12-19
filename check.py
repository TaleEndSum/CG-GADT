"""Check the main architecture on synthetic samples and optionally validate a trusted cache."""

import argparse

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch_geometric.data import Data

import config_load
from CBFL import ClassBalancedFocalLoss
from model import CGGADT


def check_model(cfg):
    torch.manual_seed(12)
    net = CGGADT(
        10,
        cfg["hidden_channels"],
        cfg["heads"],
        cfg["drop_rate"],
        cfg["ppi_attn_drop"],
        cfg["ppi_attn_drop"],
        1,
        True,
        "cpu",
    )
    x = torch.rand(48, 10)
    pair = tuple(
        Data(
            x=x, edge_index=torch.randint(0, 48, (2, n)), edge_attr=torch.rand(n, 1), batch_size=16
        )
        for n in (180, 128)
    )
    logits = net(pair).flatten()
    loss = ClassBalancedFocalLoss(gamma=1.5, beta=0.999)(logits, torch.arange(16) % 2)
    loss.backward()
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if (
        logits.shape != (16,)
        or not torch.isfinite(loss)
        or any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters())
    ):
        raise RuntimeError("Model check failed.")
    print(f"PASS | synthetic forward and backward | {count:,} trainable parameters")


def check_cache(cfg):
    from data_preprocess_cv import get_data

    cfg.update(load_data=True, device="cpu")
    dataset = get_data(cfg, stable=cfg["stable"])
    h, p = dataset["hic"][0], dataset["ppi"][0]
    for field in ("pos", "x", "y", "train_mask", "valid_mask", "test_mask"):
        if not torch.equal(h[field], p[field]):
            raise ValueError(f"Graph disagreement in {field}")
    labels = h.y.cpu().numpy()
    ids = np.flatnonzero(labels.any(axis=1))
    seed = cfg["random_seed"]
    pool, test = train_test_split(ids, test_size=0.25, stratify=labels[ids, 1], random_state=seed)
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    if not np.array_equal(np.sort(test), np.flatnonzero(h.test_mask.numpy())):
        raise ValueError("Cached test set differs from the requested split.")
    for i, (tr, val) in enumerate(cv.split(pool, labels[pool, 1])):
        for mask, subset in ((h.train_mask, tr), (h.valid_mask, val)):
            if not np.array_equal(np.sort(pool[subset]), np.flatnonzero(mask[:, i].numpy())):
                raise ValueError(f"Cached split mismatch at fold {i}")
    print(f"PASS | split {seed} | {len(test)} test genes | {cfg['cv_folds']} folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="Also read the local trusted pickle")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    settings = config_load.get(args.config)
    check_model(settings)
    if args.cache:
        check_cache(settings)
