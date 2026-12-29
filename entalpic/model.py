"""Gated crystal graph convolutions with two shared-encoder regression tasks."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .graph import Batch


class CrystalConv(nn.Module):
    """CGCNN Eq. 5 with a smooth cutoff and batch-normalized neighbor sums."""

    def __init__(self, width: int, n_rbf: int):
        super().__init__()
        self.message = nn.Linear(2 * width + n_rbf, 2 * width)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, h: Tensor, graph: Batch, radial: Tensor, envelope: Tensor) -> Tensor:
        pairs = torch.cat((h[graph.dst], h[graph.src], radial), dim=1)
        gate, value = self.message(pairs).chunk(2, dim=1)
        messages = torch.sigmoid(gate) * F.softplus(value) * envelope
        incoming = torch.zeros_like(h).index_add_(0, graph.dst, messages)
        return F.softplus(h + self.norm(incoming))


class ElasticNet(nn.Module):
    """Mean-pooled crystal embedding with separate bulk and shear heads."""

    def __init__(
        self,
        cutoff: float,
        width: int = 64,
        depth: int = 3,
        n_rbf: int = 32,
        composition_only: bool = False,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.embedding = nn.Embedding(119, width)
        self.composition_only = composition_only
        if composition_only:
            # Atomwise residual networks cannot see positions or neighbors.
            self.layers = nn.ModuleList(
                nn.Sequential(
                    nn.Linear(width, 2 * width),
                    nn.SiLU(),
                    nn.Linear(2 * width, width),
                    nn.BatchNorm1d(width),
                )
                for _ in range(depth)
            )
        else:
            self.register_buffer("centers", torch.linspace(0, cutoff, n_rbf))
            self.spacing = cutoff / (n_rbf - 1)
            self.layers = nn.ModuleList(CrystalConv(width, n_rbf) for _ in range(depth))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)) for _ in range(2)
        )

    def forward(self, graph: Batch) -> Tensor:
        h = self.embedding(graph.numbers)
        if self.composition_only:
            for layer in self.layers:
                h = F.softplus(h + layer(h))
        else:
            d = graph.distance[:, None]
            radial = torch.exp(-((d - self.centers) / self.spacing).square())
            envelope = 0.5 * (torch.cos(torch.pi * d / self.cutoff) + 1)
            for layer in self.layers:
                h = layer(h, graph, radial, envelope)
        pooled = h.new_zeros((len(graph.counts), h.shape[1]))
        pooled.index_add_(0, graph.membership, h)
        pooled = pooled / graph.counts
        return torch.cat([head(pooled) for head in self.heads], dim=1)
