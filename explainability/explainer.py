"""Single-gene attribution. Every pair is ordered (Hi-C, PPI)."""

from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

FEATURES = [
    "ATAC",
    "CTCF-1",
    "CTCF-2",
    "CTCF-3",
    "H3K4me3-1",
    "H3K4me3-2",
    "H3K27ac-1",
    "H3K27ac-2",
    "Means-SNV",
    "Means-CNV",
]


def blocks(graph, width):
    """Partition by destination, keeping every incoming neighborhood intact."""
    dst = graph.edge_index[1]
    width = width or graph.num_nodes
    for start in range(0, graph.num_nodes, width):
        end = min(start + width, graph.num_nodes)
        ids = ((dst >= start) & (dst < end)).nonzero().flatten()
        yield start, end, ids


def _block(x, mask, *, conv, edges, weights, start, end, ppi):
    if ppi:
        conv.__explain__ = mask is not None
        conv.__edge_mask__ = mask
    try:
        return conv(x, edges, weights)[start:end]
    finally:
        if ppi:
            conv.__explain__ = False
            conv.__edge_mask__ = None


class GeneExplanation:
    """Reuse the frozen Hi-C representation during PPI-only attribution."""

    def __init__(self, model, hic, ppi, width=512):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze model parameters and use eval() first.")
        if hic.batch_size != 1 or ppi.batch_size != 1 or hic.n_id[0] != ppi.n_id[0]:
            raise ValueError("One aligned center gene is required.")
        self.model = model
        self.hic, self.ppi = hic, ppi
        self.blocks = [list(blocks(g, width)) for g in (hic, ppi)]
        self.attention = []
        self.lambdas = []
        with torch.no_grad():
            self.h = self.encode(0, hic.x, capture=True)
            p = self.encode(1, ppi.x)
            self.logit = self.fuse(self.h, p)
            self.gate = float(model.cross_attention._gate.mean())
            self.p = p

    def encode(self, branch, x, *, zero_edges=False, mask=None, capture=False):
        g = (self.hic, self.ppi)[branch]
        net = (self.model.hic_gadt, self.model.ppi_transformer)[branch]
        attrs = torch.zeros_like(g.edge_attr) if zero_edges else g.edge_attr
        for conv, norm in zip(net.convs, [net.ln1, net.ln2]):
            chunks = []
            if capture:
                attn = x.new_empty(g.num_edges)
                lam = x.new_empty(g.num_edges)
            for start, end, ids in self.blocks[branch]:
                fn = partial(
                    _block,
                    conv=conv,
                    edges=g.edge_index[:, ids],
                    weights=attrs[ids],
                    start=start,
                    end=end,
                    ppi=bool(branch),
                )
                selection = mask[ids] if mask is not None else None
                if torch.is_grad_enabled() and (x.requires_grad or mask is not None):
                    out = checkpoint(fn, x, selection, use_reentrant=False)
                else:
                    out = fn(x, selection)
                chunks.append(out)
                if capture:
                    attn[ids] = conv._alpha.mean(dim=1)
                    lam[ids] = conv._lambda.mean(dim=1)
            if capture:
                self.attention.append(attn.cpu().numpy())
                self.lambdas.append(float(lam.mean()) if lam.numel() else None)
            # Graph LayerNorm must see all nodes, including those with zero in-degree.
            x = norm(torch.cat(chunks))
            x = F.leaky_relu(x, negative_slope=0.2) if branch else F.elu(x)
        if branch:
            x = net.lins[0](x).relu()
        return x[:1]

    def fuse(self, h, p):
        return self.model.mlp(self.model.cross_attention(h, p)).reshape(())

    @torch.no_grad()
    def modality(self):
        no_ppi = self.encode(1, torch.zeros_like(self.ppi.x), zero_edges=True)
        no_hic = self.encode(0, torch.zeros_like(self.hic.x), zero_edges=True)
        full = float(self.logit.sigmoid())
        p = float(self.fuse(self.h, no_ppi).sigmoid())
        h = float(self.fuse(no_hic, self.p).sigmoid())
        return dict(
            prob_full=full,
            prob_no_ppi=p,
            prob_no_hic=h,
            ppi_contrib=full - p,
            hic_contrib=full - h,
            gate_ppi_weight=self.gate,
            lambda_layer1=self.lambdas[0],
            lambda_layer2=self.lambdas[1],
        )

    def integrated_gradients(self, steps=50):
        """Gauss-Legendre integral from zero PPI features to all observed PPI features."""
        x = self.ppi.x.detach()
        nodes, weights = np.polynomial.legendre.leggauss(steps)
        integral = torch.zeros_like(x, dtype=torch.float64)
        for alpha, weight in zip((nodes + 1) / 2, weights / 2):
            point = (x * float(alpha)).requires_grad_()
            score = self.fuse(self.h, self.encode(1, point))
            (grad,) = torch.autograd.grad(score, point)
            integral.add_(grad, alpha=float(weight))
        attr = integral * x
        with torch.no_grad():
            baseline = self.fuse(self.h, self.encode(1, torch.zeros_like(x)))
        residual = float(attr.sum() - (self.logit - baseline))
        return attr[0].cpu().numpy(), residual

    def edge_mask(self, epochs=500, repeats=5, lr=0.01, cutoff=0.5):
        """Learn PPI masks for the class selected from the unmasked center logit."""
        x = self.ppi.x.detach()
        src, dst = self.ppi.edge_index
        if not src.numel():
            return np.empty((0, 2), dtype=int), np.empty(0)
        a, b = self.ppi.n_id[src], self.ppi.n_id[dst]
        pairs, inv = torch.unique(
            torch.stack([torch.minimum(a, b), torch.maximum(a, b)], 1), dim=0, return_inverse=True
        )
        target = (self.logit > cutoff).to(x.dtype)
        avg = x.new_zeros(len(pairs))
        for _ in range(repeats):
            feature = torch.nn.Parameter(0.1 * torch.randn_like(x[:1]))
            edge = torch.nn.Parameter(torch.randn_like(avg) * (2 / len(x)) ** 0.5)
            optimizer = torch.optim.Adam([feature, edge], lr=lr)
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                directed = edge[inv]
                masked = self.encode(1, x * feature.sigmoid(), mask=directed)
                logit = self.fuse(self.h, masked)
                loss = F.binary_cross_entropy_with_logits(logit, target)
                loss = loss + 0.005 * directed.sigmoid().sum() + entropy(directed)
                loss = loss + feature.sigmoid().mean() + 0.1 * entropy(feature)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite edge-mask loss.")
                loss.backward()
                optimizer.step()
            avg += edge.detach().sigmoid() / repeats
        return pairs.cpu().numpy(), avg.cpu().numpy()


def entropy(z):
    return (F.softplus(z) - z * z.sigmoid()).mean()
