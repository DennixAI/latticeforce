"""Score frozen checkpoints on held-out compositions and save row-level predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import CUTOFF, load, split
from .predict import Predictor

PROPERTIES = ("bulk", "shear")


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    err = np.abs(prediction - y)
    delta_gpa = np.abs(10**prediction - 10**y)
    return {
        "mae_log10": float(err.mean()),
        "mae_gpa": float(delta_gpa.mean()),
        "median_absolute_percent_error": float(np.median(100 * delta_gpa / 10**y)),
        "r2_log10": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


def paired_improvement(y, gnn, composition, formulas):
    """Resample formulas, keeping all structures of each sampled formula together."""
    _, group = np.unique(formulas, return_inverse=True)
    counts = np.bincount(group)
    diff = np.abs(composition - y) - np.abs(gnn - y)
    sums = np.bincount(group, weights=diff)
    indices = np.random.default_rng(42).integers(len(counts), size=(2000, len(counts)))
    boot = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "mae_drop_log10": float(diff.mean()),
        "relative_drop_percent": float(100 * diff.mean() / np.abs(composition - y).mean()),
        "mae_drop_log10_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def evaluate(data: Path, results: Path):
    torch.set_num_threads(5)
    graphs, targets, formulas = load(data)
    models = {key: Predictor(results / key / "best.pt") for key in ("gnn", "composition")}
    seed = models["gnn"].split_seed
    train, val, test = split(formulas, seed)
    y = targets[test].astype(float)
    pred = {"median": np.broadcast_to(np.median(targets[train], axis=0), y.shape)}
    for key, predictor in models.items():
        if predictor.split_seed != seed or predictor.model.cutoff != CUTOFF:
            raise ValueError("Checkpoints must share a split and match the graph cutoff.")
        if predictor.model.composition_only != (key == "composition"):
            raise ValueError(f"Wrong model type for {key}")
        pred[key] = np.concatenate(
            [
                predictor.log_moduli([graphs[i] for i in test[start : start + 128]])
                for start in range(0, len(test), 128)
            ]
        ).astype(float)
    report = {
        "split_seed": seed,
        "test_crystals": len(test),
        "test_formulas": len(np.unique(formulas[test])),
        "epochs_selected": {key: model.epoch for key, model in models.items()},
    }
    for j, prop in enumerate(PROPERTIES):
        scores = {key: metrics(y[:, j], p[:, j]) for key, p in pred.items()}
        scores["gnn_vs_composition"] = paired_improvement(
            y[:, j], pred["gnn"][:, j], pred["composition"][:, j], formulas[test]
        )
        report[prop] = scores
    serialized = json.dumps(report, indent=2, allow_nan=False)
    (results / "metrics.json").write_text(serialized + "\n")
    print(serialized)
    with (results / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        series = {"dft": y, **pred}
        writer.writerow(
            ["row", "reduced_formula"] + [f"{key}_{p}_gpa" for key in series for p in PROPERTIES]
        )
        for pos, i in enumerate(test):
            writer.writerow(
                [i, formulas[i]]
                + [f"{10**v:.6f}" for values in series.values() for v in values[pos]]
            )
    with (results / "split.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "reduced_formula", "partition"])
        for name, ids in (("train", train), ("validation", val), ("test", test)):
            writer.writerows((i, formulas[i], name) for i in ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.data, args.results)
