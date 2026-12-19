"""No study data are needed for this numerical check."""

import torch
from torch_geometric.data import Data
from model import CGGADT
from .explainer import GeneExplanation


def main():
    torch.set_num_threads(2)
    torch.manual_seed(45)
    model = CGGADT(10, 128, 4, 0.6, 0.2, 0.2, 1, True, "cpu").eval().requires_grad_(False)

    def graph(n):
        edges = torch.randint(0, n - 2, (2, 45))
        return Data(
            x=torch.rand(n, 10),
            n_id=torch.arange(n),
            edge_index=torch.cat([edges, edges.flip(0)], dim=1),
            edge_attr=torch.rand(90, 1),
            batch_size=1,
        )

    hic, ppi = graph(20), graph(22)
    original = model([hic, ppi]).reshape(())
    ref_attention = [c._alpha.mean(1).clone() for c in model.hic_gadt.convs]
    exp = GeneExplanation(model, hic, ppi, 7)
    torch.testing.assert_close(exp.logit, original)
    for ref, part in zip(ref_attention, exp.attention):
        torch.testing.assert_close(ref, torch.from_numpy(part))
    scores = exp.modality()
    for i, key in enumerate(["prob_no_hic", "prob_no_ppi"]):
        pair = [hic.clone(), ppi.clone()]
        pair[i].x.zero_()
        pair[i].edge_attr.zero_()
        torch.testing.assert_close(model(pair).sigmoid().reshape(()), torch.tensor(scores[key]))
    point = ppi.x.clone().requires_grad_()
    test = ppi.clone()
    test.x = point
    direct = torch.autograd.grad(model([hic, test]).sum(), point)[0]
    chunked = torch.autograd.grad(exp.fuse(exp.h, exp.encode(1, point)), point)[0]
    torch.testing.assert_close(direct, chunked, atol=1e-5, rtol=1e-4)
    z = torch.zeros(ppi.num_edges, requires_grad=True)
    grad = torch.autograd.grad(exp.fuse(exp.h, exp.encode(1, ppi.x, mask=z)), z)[0]
    assert grad.abs().sum() > 0
    pairs, m = exp.edge_mask(epochs=2, repeats=1)
    assert len(set(map(tuple, pairs))) == len(m) and ((0 <= m) & (m <= 1)).all()
    assert all(not c.__explain__ and c.__edge_mask__ is None for c in model.ppi_transformer.convs)
    torch.testing.assert_close(model([hic, ppi]).reshape(()), original)
    print(
        "PASS | two branches, full vs blocked logits, input gradients, Hi-C attention, PPI masks and cleanup"
    )


if __name__ == "__main__":
    main()
