"""Train a noise-conditioned, equivariant crystal coordinate denoiser on MPtrj."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .calculator import graph_from_atoms
from .denoise import Denoiser, center
from .model import Graph
from .relaxation import candidates

BATCH = 192
MARGIN = 2.0
SEED = 2317


def batch(graphs, ids, device, rng, cutoff, validation=False):
    items = [graphs[i] for i in ids]
    n = torch.cat([g.size for g in items])
    starts = n.cumsum(0) - n
    owner = torch.repeat_interleave(n)
    offsets = torch.repeat_interleave(starts, torch.tensor([len(g.i) for g in items]))
    z, _, _, volume, i, j, d = map(torch.cat, zip(*items))
    g = Graph(z, owner, n, volume, i + offsets, j + offsets, d)
    scale = (
        torch.full((len(n),), 0.08)
        if validation
        else torch.rand(len(n), generator=rng) * 0.125 + 0.025
    )
    noise = torch.randn((len(z), 3), generator=rng) * scale[owner, None]
    # The extra neighbor shell must cover all pairs that can enter the cutoff.
    if noise.norm(dim=1).max() > MARGIN / 2:
        raise ValueError("Increase the neighbor search margin")
    noise = center(noise, g)
    d = d + noise[g.j] - noise[g.i]
    keep = d.square().sum(1) < cutoff**2
    noisy = g._replace(i=g.i[keep], j=g.j[keep], displacement=d[keep])
    target = -noise / scale[owner, None]
    return Graph(*(t.to(device) for t in noisy)), scale.to(device), target.to(device)


def train(shards, out, epochs, device):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Denoiser().to(device)

    def load(split):
        refs = candidates(shards, split)
        return [
            graph_from_atoms(refs[key][-1], net.cutoff + MARGIN, torch.float32)
            for key in sorted(refs)
        ]

    train_graphs = load(0)
    val_graphs = load(1)

    def batches(graphs, order, generator, validation=False):
        for start in range(0, len(order), BATCH):
            yield batch(
                graphs, order[start : start + BATCH], device, generator, net.cutoff, validation
            )

    validation = list(
        batches(val_graphs, np.arange(len(val_graphs)), torch.Generator().manual_seed(7), True)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    elements = torch.cat([g.z for g in train_graphs]).unique().tolist()
    settings = {
        "config": net.config,
        "elements": elements,
        "train": len(train_graphs),
        "validation": len(val_graphs),
        "device": device,
        "epochs": epochs,
        "seed": SEED,
        "parameters": sum(p.numel() for p in net.parameters()),
        "batch_size": BATCH,
    }
    print(settings, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    history = []
    best = float("inf")
    t = time.monotonic()
    for epoch in range(1, epochs + 1):
        net.train()
        train_sum = torch.zeros((), device=device)
        count = 0
        for g, sigma, target in batches(train_graphs, rng.permutation(len(train_graphs)), gen):
            opt.zero_grad(set_to_none=True)
            loss = (net(g, sigma) - target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            train_sum += loss.detach() * len(g.z)
            count += len(g.z)
        sched.step()
        net.eval()
        with torch.no_grad():
            errors = [(net(g, s) - y) * s[g.owner, None] for g, s, y in validation]
            val = float(torch.cat(errors).square().sum(1).mean().sqrt())
        if not np.isfinite(val):
            raise RuntimeError("Denoising diverged")
        if val < best:
            best = val
            torch.save({**settings, "epoch": epoch, "state": net.state_dict()}, out / "best.pt")
        history.append(
            {
                "epoch": epoch,
                "mse": float(train_sum / count),
                "validation_rms_A": val,
                "seconds": round(time.monotonic() - t, 2),
            }
        )
        (out / "history.json").write_text(json.dumps({**settings, "history": history}, indent=2))
        print(history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--out", type=Path, default=Path("runs/denoiser"))
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.device)
