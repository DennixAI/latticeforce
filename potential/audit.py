"""Audit every reduced composition and material assignment without loading edges."""

import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import partition


def audit(shards):
    rows = np.zeros((3, 5), dtype=np.int64)
    materials = {}
    formulas = {}
    elements = [set(), set(), set()]
    for path in sorted(shards.glob("*.npz")):
        with np.load(path) as a:
            z = a["numbers"]
            sizes = a["sizes"]
            start = sizes.cumsum() - sizes
            splits = a["split"]
            labels = np.isfinite(a["mag"])
            all_ids = a["material"]
            # Exact count vectors allow checking the formula of every trajectory frame.
            counts = np.zeros((len(sizes), 119), dtype=np.uint16)
            np.add.at(counts, (np.repeat(np.arange(len(sizes)), sizes), z), 1)
            counts //= np.gcd.reduce(counts, axis=1)[:, None]
            keys = np.ascontiguousarray(counts).view("V238").ravel()
            changes = np.r_[
                True,
                (keys[1:] != keys[:-1])
                | (all_ids[1:] != all_ids[:-1])
                | (splits[1:] != splits[:-1]),
            ]
            for i in np.flatnonzero(changes):
                k = splits[i]
                mid = str(all_ids[i])
                key = keys[i].tobytes()
                numbers = z[start[i] : start[i] + sizes[i]]
                if (
                    materials.setdefault(mid, k) != k
                    or formulas.setdefault(key, k) != k
                    or partition(numbers) != k
                ):
                    raise ValueError(f"Group leakage in {mid} at {path}:{i}")
                elements[k].update(numbers.tolist())
            stats = np.stack(
                (
                    np.ones_like(sizes),
                    sizes,
                    a["pairs"] * 2,
                    np.add.reduceat(labels, start),
                    a["pairs"] == 0,
                ),
                axis=1,
            )
            np.add.at(rows, splits, stats)
    report = {}
    for k, name in enumerate(("train", "validation", "test")):
        report[name] = {
            "materials": sum(int(v == k) for v in materials.values()),
            "reduced_formulas": sum(int(v == k) for v in formulas.values()),
            "elements": len(elements[k]),
            "unseen_elements": sorted(elements[k] - elements[0]),
            **dict(
                zip(
                    ("frames", "atoms", "directed_edges", "moments", "edgeless_frames"),
                    rows[k].tolist(),
                )
            ),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    args = parser.parse_args()
    print(json.dumps(audit(args.shards), indent=2))
