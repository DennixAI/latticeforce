"""Paired geometry recovery benchmark and energy-surface diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .calculator import DEFAULT, CrystalCalculator, graph_from_atoms
from .denoise import DENOISER, SiteRecovery, recover
from .relaxation import candidates, rmsd

ORIGINAL = DEFAULT.parent / "relaxation.csv"


def minimum_curvature(model, atoms):
    """Lowest unweighted Cartesian Hessian eigenvalue (eV/Å²) at fixed cell."""
    g = graph_from_atoms(atoms, model.cutoff)

    def energy(x):
        delta = g.displacement + x[g.j] - x[g.i]
        return model.atomic(g, delta)[0].sum()

    h = torch.autograd.functional.hessian(
        energy, g.displacement.new_zeros((len(atoms), 3)), vectorize=True
    )
    return torch.linalg.eigvalsh(h.reshape(len(atoms) * 3, -1))[0].item()


def fresh_cases(shards):
    # Exclude every formula used to diagnose the original failure, including successes.
    with ORIGINAL.open() as stream:
        used = {row["formula"] for row in csv.DictReader(stream)}
    refs = candidates(shards)
    if not used.issubset(refs):
        raise ValueError("Unexpected MPtrj test partition")
    rng = np.random.default_rng(2027)
    for formula in sorted(refs.keys() - used):
        _, material, frame, ref = refs[formula]
        noisy = ref.copy()
        noise = rng.normal(0, 0.08, ref.positions.shape)
        noisy.positions += noise - noise.mean(axis=0)
        yield formula, material, frame, ref, noisy


def summarize(rows):
    initial = np.array([r["initial_A"] for r in rows])
    fire = np.array([r["fire_A"] for r in rows])
    final = np.array([r["recovery_A"] for r in rows])
    negative = np.array([r["min_curvature_eV_A2"] < -0.1 for r in rows])
    report = {
        "count": len(rows),
        "fallback": sum(r["selected"] == "denoiser" for r in rows),
        "converged": sum(r["fire_converged"] for r in rows),
    }
    for mask, label in [(negative, "below_minus_0.1"), (~negative, "other")]:
        report[label] = {
            "count": int(mask.sum()),
            "fire_worse": int((mask & (fire > initial)).sum()),
            "recovery_worse": int((mask & (final > initial)).sum()),
        }
    for key in ["initial", "fire", "reject_to_input", "denoiser", "recovery"]:
        err = np.array([r[key + "_A"] for r in rows])
        report[key] = {
            "mean_A": float(err.mean()),
            "median_A": float(np.median(err)),
            "p95_A": float(np.quantile(err, 0.95)),
            "max_A": float(err.max()),
            "improved": int((err < initial).sum()),
            "worse": int((err > initial).sum()),
        }
    rng = np.random.default_rng(2027)
    indices = rng.integers(len(rows), size=(2000, len(rows)))
    report["paired_mean_drop_A"] = {}
    for name in ("denoiser", "recovery"):
        delta = fire - np.array([row[name + "_A"] for row in rows])
        estimates = delta[indices].mean(1)
        report["paired_mean_drop_A"][name] = {
            "estimate": float(delta.mean()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }
    return report


def benchmark(shards, out, checkpoint):
    calc = CrystalCalculator()
    denoiser = SiteRecovery(checkpoint)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for idx, (formula, material, frame, ref, noisy) in enumerate(fresh_cases(shards)):
        result = recover(noisy, calc, denoiser)
        initial = rmsd(ref, noisy)
        fire = rmsd(ref, result.fire)
        rows.append(
            {
                "formula": formula,
                "material": material,
                "frame": frame,
                "initial_A": initial,
                "fire_A": fire,
                "denoiser_A": rmsd(ref, result.denoised),
                "recovery_A": rmsd(ref, result.selected),
                "reject_to_input_A": fire if result.decision["selected"] == "fire" else initial,
                **result.decision,
                "min_curvature_eV_A2": minimum_curvature(calc.model, ref),
            }
        )
        if (idx + 1) % 100 == 0:
            print(f"{idx + 1} completed", flush=True)
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(summarize(rows), indent=2, allow_nan=False)
    (out / "metrics.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--out", type=Path, default=Path("runs/recovery"))
    parser.add_argument("--checkpoint", type=Path, default=DENOISER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    benchmark(args.shards, args.out, args.checkpoint)
