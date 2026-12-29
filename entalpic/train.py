"""Train a multitask GNN or its composition-only control."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import CUTOFF, load, split
from .graph import batch_graphs
from .model import ElasticNet


def fit(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.set_num_threads(5)
    rng = np.random.default_rng(args.seed)
    graphs, targets, formulas = load(args.data)
    train, val, test = split(formulas, args.split_seed)
    device = args.device
    args.out.mkdir(exist_ok=True, parents=True)
    config = {"cutoff": CUTOFF, "composition_only": args.composition_only}
    model = ElasticNet(**config).to(device)
    mean = torch.tensor(targets[train].mean(axis=0), device=device)
    std = torch.tensor(targets[train].std(axis=0), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.03
    )
    settings = {
        "config": config,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "device": device,
        "torch_version": str(torch.__version__),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sizes": {"train": len(train), "validation": len(val), "test": len(test)},
    }
    print(settings, flush=True)

    def batches(order):
        for start in range(0, len(order), args.batch_size):
            ids = order[start : start + args.batch_size]
            yield (
                batch_graphs([graphs[i] for i in ids], device),
                torch.from_numpy(targets[ids]).to(device),
            )

    validation = list(batches(val))
    elements = sorted({int(z) for i in train for z in graphs[i].numbers})
    best = float("inf")
    history = []
    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_error = torch.zeros(2, device=device)
        for batch, y in batches(rng.permutation(train)):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss = F.smooth_l1_loss(out, (y - mean) / std, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_error += (out.detach() * std + mean - y).abs().sum(dim=0)
        model.eval()
        with torch.no_grad():
            errors = [(model(batch) * std + mean - y).abs() for batch, y in validation]
            val_mae = torch.cat(errors).mean(dim=0).tolist()
        score = sum(val_mae) / 2
        if not np.isfinite(score):
            raise RuntimeError("Nonfinite validation error")
        elapsed = time.perf_counter() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_mae": (train_error / len(train)).tolist(),
                "val_mae": val_mae,
                "lr": scheduler.get_last_lr()[0],
                "seconds": elapsed,
            }
        )
        if score < best:
            best = score
            settings["best_epoch"] = epoch
            torch.save(
                dict(**settings, state=model.state_dict(), mean=mean, std=std, elements=elements),
                args.out / "best.pt",
            )
        print(
            f"epoch {epoch:3} | validation K {val_mae[0]:.4f} G {val_mae[1]:.4f}"
            f" | best {settings['best_epoch']:3} | {elapsed:.1f}s",
            flush=True,
        )
        (args.out / "history.json").write_text(
            json.dumps(dict(**settings, history=history), indent=2)
        )
        scheduler.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--composition-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    fit(parser.parse_args())
