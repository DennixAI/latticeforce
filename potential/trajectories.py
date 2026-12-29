"""Reconstruct held-out DFT relaxation endpoints and compare within-task energy changes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def endpoints(frames):
    """MPtrj calculation 1 precedes calculation 0, ionic steps count upward."""
    tasks = defaultdict(list)
    for idx, frame in enumerate(frames):
        task, calc, step = frame.rsplit("-", 2)
        tasks[task].append((-int(calc), int(step), idx))
    return [(min(items)[-1], max(items)[-1]) for items in tasks.values() if len(items) > 1]


def analyze(shards, results):
    material = []
    frames = []
    indices = []
    offset = 0
    for path in sorted(shards.glob("*.npz")):
        with np.load(path) as a:
            ids = np.flatnonzero(a["split"] == 2)
            indices.extend(ids + offset)
            material.extend(a["material"][ids].tolist())
            frames.extend(a["frame"][ids].tolist())
            offset += len(a["split"])
    first, last = np.asarray(endpoints(frames)).T
    with np.load(results / "test.npz") as gnn, np.load(results / "pair/test.npz") as pair:
        np.testing.assert_array_equal(indices, gnn["index"])
        np.testing.assert_array_equal(indices, pair["index"])
        np.testing.assert_array_equal(gnn["energy"], pair["energy"])
        values = {"dft": gnn["energy"], "gnn": gnn["prediction"], "pair": pair["prediction"]}
    change = {name: (v[last] - v[first]) * 1000 for name, v in values.items()}
    with (results / "trajectories.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "material",
                "first_frame",
                "last_frame",
                "dft_meV_atom",
                "gnn_meV_atom",
                "pair_meV_atom",
            ]
        )
        for idx, (i, j) in enumerate(zip(first, last)):
            if material[i] != material[j]:
                raise ValueError(f"Task spans multiple materials at {i}")
            writer.writerow(
                [material[i], frames[i], frames[j]]
                + [round(float(v[idx]), 5) for v in change.values()]
            )
    report = {}
    for name, pick in (
        ("all", np.ones(len(first), dtype=bool)),
        ("at_least_10_meV_atom", np.abs(change["dft"]) >= 10),
    ):
        y = change["dft"][pick]
        report[name] = {"tasks": len(y), "constant_mae": float(np.abs(y).mean())}
        for key in ("gnn", "pair"):
            err = np.abs(y - change[key][pick])
            report[name][key] = {
                "mae": float(err.mean()),
                "median_ae": float(np.median(err)),
                "p90_ae": float(np.quantile(err, 0.9)),
            }
    (results / "trajectories.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--results", type=Path, default=Path("results/potential"))
    args = parser.parse_args()
    analyze(args.shards, args.results)
