"""Fit a differentiable energy surface to MPtrj energies, forces, stresses and moments."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import Dataset
from .model import PairPotential, Potential, Prediction, scatter

SEED = 2026
BATCH = 256
WEIGHTS = (1.0, 1.0, 0.06, 0.1)
NAMES = ("energy_eV_per_atom", "force_eV_per_A", "stress_GPa", "moment_muB")


def loss_terms(pred, y):
    valid = torch.isfinite(y.mag)
    m = F.smooth_l1_loss(pred.mag, y.mag.nan_to_num(), beta=0.1, reduction="none")
    return torch.stack(
        [F.smooth_l1_loss(a, b, beta=beta) for a, b, beta in zip(pred[:3], y[:3], (0.05, 0.1, 1.0))]
        + [(m * valid).sum() / valid.sum().clamp_min(1)]
    )


def sums(pred, y):
    mask = torch.isfinite(y.mag)
    error = [(a - b).abs().sum() for a, b in zip(pred[:3], y[:3])]
    error.append(((pred.mag - y.mag.nan_to_num()).abs() * mask).sum())
    return torch.stack(error)


def evaluate(model, data, indices, save=None):
    """Global component MAE. Final evaluation also writes per-frame diagnostics."""
    model.eval()
    total = torch.zeros(4, device=data.device, dtype=torch.float64)
    control = torch.zeros_like(total)
    count = torch.zeros_like(total)
    rows = []
    for start in range(0, len(indices), BATCH):
        g, y = data.batch(indices[start : start + BATCH])
        pred = model(g, derivatives=False)
        total += sums(pred, y)
        count[:3] += count.new_tensor([v.numel() for v in y[:3]])
        count[3] += torch.isfinite(y.mag).sum()
        if save is not None:
            base = scatter(model.reference[g.z], g.owner, len(g.size)) / g.size
            control += sums(Prediction(base, *(torch.zeros_like(x) for x in y[1:])), y)
            ferr = scatter((pred.force - y.force).abs().sum(1), g.owner, len(g.size)) / (3 * g.size)
            fref = scatter(y.force.abs().sum(1), g.owner, len(g.size)) / (3 * g.size)
            serr = (pred.stress - y.stress).abs().mean((1, 2))
            rows.append(torch.stack([y.energy, pred.energy, base, ferr, fref, serr], 1))
    report = {"mae": dict(zip(NAMES, (total / count).tolist()))}
    if save is not None:
        report["baseline_mae"] = dict(zip(NAMES, (control / count).tolist()))
        report["label_counts"] = dict(zip(NAMES, map(int, count.tolist())))
        y, pred, base, ferr, fref, serr = torch.cat(rows).cpu().numpy().T
        active = fref > 0.1
        report["active_frames"] = {
            "count": int(active.sum()),
            "frame_mean_force_mae": float(ferr[active].mean()),
            "zero_mae": float(fref[active].mean()),
        }
        np.savez_compressed(
            save / "test.npz",
            index=indices,
            energy=y,
            prediction=pred,
            linear=base,
            force_mae=ferr,
            zero_force_mae=fref,
            stress_mae=serr,
        )
    return report


def train(
    shards: Path,
    out: Path,
    epochs: int,
    device: str,
    smoke=False,
    commit=lambda: None,
    pair_only=False,
):
    start_time = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(SEED)
    out.mkdir(exist_ok=True, parents=True)
    data = Dataset(shards, device, limit=1 if smoke else None)
    train_ids, val_ids, test_ids = data.splits
    if not smoke and len(data.sizes) != 1580395:
        raise ValueError("Full training requires the entire MPtrj release")
    model = (PairPotential() if pair_only else Potential()).to(device)
    reference, elements = data.references()
    model.reference.copy_(reference)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5, fused=device == "cuda")
    weights = torch.tensor(WEIGHTS, device=device)
    steps = math.ceil(len(train_ids) / BATCH)
    info = {
        "config": model.config,
        "seed": SEED,
        "batch": BATCH,
        "elements": elements,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__),
        "frames": [len(ids) for ids in data.splits],
        "atoms": [int(data.sizes[ids].sum()) for ids in data.splits],
        "edges": [2 * int(data.pairs[ids].sum()) for ids in data.splits],
        "load_seconds": time.monotonic() - start_time,
        "epochs": epochs,
        "smoke": smoke,
    }
    print(json.dumps(info), flush=True)
    best = math.inf
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(train_ids)
        model.train()
        train_loss = torch.zeros(4, device=device)
        epoch_start = time.monotonic()
        for start in range(0, len(order), BATCH):
            step += 1
            g, y = data.batch(order[start : start + BATCH])
            warmup = min(800, max(1, steps // 3))
            progress = max(0, (step - warmup) / (epochs * steps - warmup + 1))
            lr = (
                0.001
                * min(step / warmup, 1)
                * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * progress)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            terms = loss_terms(model(g), y)
            (terms @ weights).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), max(0.01, 2 / (step + 1))
                )
                train_loss += terms.detach()
            if step in (1, 25, 100) or step % 500 == 0:
                current = (train_loss / (start // BATCH + 1)).tolist()
                if not all(map(math.isfinite, current)):
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                print(
                    f"Step {step}, loss {[round(v, 5) for v in current]}, "
                    f"elapsed {time.monotonic() - start_time:.1f}s",
                    flush=True,
                )
        validation = evaluate(ema, data, val_ids)["mae"]
        score = sum(w * v for w, v in zip(WEIGHTS, validation.values()))
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation result")
        if score < best:
            best = score
            info["best_epoch"] = epoch
            torch.save(
                {
                    "config": model.config,
                    "elements": elements,
                    "epoch": epoch,
                    "state": ema.state_dict(),
                },
                out / "best.pt",
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": (train_loss / steps).tolist(),
                "validation": validation,
                "score": score,
                "seconds": time.monotonic() - epoch_start,
                "lr": lr,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        (out / "history.json").write_text(json.dumps({**info, "history": history}, indent=2))
        commit()
        # Leave time for final scoring and output before the bounded Modal timeout.
        if device == "cuda" and time.monotonic() - start_time + history[-1]["seconds"] > 3250:
            break
    state = torch.load(out / "best.pt", map_location=device, weights_only=True)
    ema.load_state_dict(state["state"])
    metrics = evaluate(ema, data, test_ids, save=out)
    metrics.update({"epoch": state["epoch"], "elapsed_seconds": time.monotonic() - start_time})
    if device == "cuda":
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(json.dumps(metrics), flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--out", type=Path, default=Path("runs/potential"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pair-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.device, args.smoke, pair_only=args.pair_only)
