"""Plot test predictions and training progress from saved evaluation files."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure


def plot(results: Path) -> None:
    with (results / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    histories = {
        key: json.loads((results / key / "history.json").read_text())
        for key in ("gnn", "composition")
    }
    mpl.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#1b3444",
            "axes.labelcolor": "#415565",
            "xtick.color": "#415565",
            "ytick.color": "#415565",
            "axes.edgecolor": "#c2ccd1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6eced",
            "axes.axisbelow": True,
        }
    )
    colors = {"gnn": "#027b76", "composition": "#c66428"}
    fig = Figure(figsize=(10.5, 6.8), layout="constrained")
    axes = fig.subplots(2, 2, height_ratios=(2, 1))
    for j, prop in enumerate(("bulk", "shear")):
        ax, curve = axes[:, j]
        dft, gnn = [
            np.array([float(r[f"{series}_{prop}_gpa"]) for r in rows]) for series in ("dft", "gnn")
        ]
        lo = min(dft.min(), gnn.min()) * 0.8
        hi = max(dft.max(), gnn.max()) * 1.15
        ax.set(
            xscale="log",
            yscale="log",
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="DFT reference (GPa)",
            ylabel="GNN prediction (GPa)",
        )
        ax.plot([lo, hi], [lo, hi], "--", lw=1.2, color="#395468")
        ax.scatter(dft, gnn, s=12, color=colors["gnn"], alpha=0.45, linewidths=0)
        ax.set_title(
            f"{prop.capitalize()} modulus", loc="left", fontsize=14, fontweight="bold", pad=10
        )
        for key, label in (("composition", "Composition only"), ("gnn", "Crystal GNN")):
            history = histories[key]["history"]
            curve.plot(
                [r["epoch"] for r in history],
                [r["val_mae"][j] for r in history],
                lw=1.6,
                color=colors[key],
                label=label,
            )
        curve.set(xlabel="Epoch", ylabel="Validation MAE (dex)")
        curve.legend(frameon=False, loc="upper right", fontsize=9)
    fig.savefig(results / "performance.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    plot(parser.parse_args().results)
