"""Decode graph shards once, then gather shuffled, disjoint batches on device."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .model import Graph, Prediction


def decode(path, test_only=False):
    with np.load(path) as a:
        if float(a["cutoff"]) != 4.5:
            raise ValueError(f"Incorrect neighbor cutoff in {path}")
        data = {key: a[key] for key in a.files if key not in {"material", "frame", "cutoff"}}
    if test_only:
        frame = data["split"] == 2
        atoms = np.repeat(frame, data["sizes"])
        edges = np.repeat(frame, data["pairs"])
        for key in data:
            if key in {"numbers", "pos", "force", "mag"}:
                data[key] = data[key][atoms]
            elif key in {"i", "j", "shift"}:
                data[key] = data[key][edges]
            else:
                data[key] = data[key][frame]
    return data


def starts(lengths):
    return lengths.cumsum(0) - lengths


def expand(counts, offsets, total):
    """Expand a list of slices into packed row indices, avoiding GPU synchronization."""
    owner = torch.repeat_interleave(counts, output_size=total)
    row = torch.arange(total, device=counts.device) + (offsets - starts(counts))[owner]
    return owner, row


class Dataset:
    def __init__(self, directory: Path, device: str, limit=None, test_only=False):
        self.device = device
        paths = sorted(directory.glob("*.npz"))[:limit]
        if not paths:
            raise ValueError("No shards found")
        chunks = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            # Keep the host memory bounded even if transfers are slower than decompression.
            for start in range(0, len(paths), 10):
                for record in pool.map(
                    partial(decode, test_only=test_only), paths[start : start + 10]
                ):
                    d = {k: torch.from_numpy(v).to(device) for k, v in record.items()}
                    sizes, pairs = d["sizes"].long(), d["pairs"].long()
                    offsets = starts(sizes)
                    owner = torch.repeat_interleave(pairs, output_size=len(d["i"]))
                    i, j = d["i"].long(), d["j"].long()
                    pos = d["pos"]
                    shift = d["shift"].float()
                    offset = offsets[owner]
                    # Reconstruct image distances just once. Avoid reduced-precision GEMM here.
                    delta = pos[offset + j] - pos[offset + i]
                    delta += (shift[:, :, None] * d["cell"][owner]).sum(1)
                    d["delta"] = delta
                    d["volume"] = torch.linalg.det(d["cell"]).abs()
                    for key in ("pos", "shift", "cell"):
                        del d[key]
                    chunks.append(d)
        self.d = {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
        d = self.d
        self.sizes = d["sizes"].cpu().numpy()
        self.pairs = d["pairs"].cpu().numpy()
        self.node_start = starts(d["sizes"].long())
        self.edge_start = starts(d["pairs"].long())
        self.splits = [np.flatnonzero(d["split"].cpu().numpy() == k) for k in range(3)]

    def batch(self, indices):
        d = self.d
        ids = torch.from_numpy(indices).to(self.device)
        n, e = d["sizes"][ids].long(), d["pairs"][ids].long()
        owner, atoms = expand(n, self.node_start[ids], int(self.sizes[indices].sum()))
        pairs, edges = expand(e, self.edge_start[ids], int(self.pairs[indices].sum()))
        base = starts(n)[pairs]
        graph = Graph(
            d["numbers"][atoms].long(),
            owner,
            n,
            d["volume"][ids],
            base + d["i"][edges],
            base + d["j"][edges],
            d["delta"][edges],
        )
        target = Prediction(d["energy"][ids], d["force"][atoms], d["stress"][ids], d["mag"][atoms])
        return graph, target

    def references(self):
        """Least squares fit to per-atom energies from training compositions only."""
        device = self.device
        gram = torch.zeros(119, 119, dtype=torch.float64, device=device)
        rhs = torch.zeros(119, dtype=torch.float64, device=device)
        d = self.d
        for indices in np.array_split(self.splits[0], max(1, len(self.splits[0]) // 16384)):
            ids = torch.from_numpy(indices).to(device)
            n = d["sizes"][ids].long()
            owner, atoms = expand(n, self.node_start[ids], int(self.sizes[indices].sum()))
            X = torch.zeros((len(ids), 119), device=device, dtype=torch.float64)
            X.view(-1).index_add_(
                0, owner * 119 + d["numbers"][atoms], torch.ones_like(atoms, dtype=X.dtype)
            )
            X /= n[:, None]
            gram += X.T @ X
            rhs += X.T @ d["energy"][ids].double()
        weights = torch.linalg.solve(gram.cpu() + 1e-6 * torch.eye(119), rhs.cpu())
        return weights.float().to(device), torch.where(gram.diag() > 0)[0].tolist()
