"""Replot validation curves, held-out energy changes and geometry recovery from saved outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def plot(root):
    histories = {
        key: json.loads((folder / "history.json").read_text())["history"]
        for key, folder in (("Pair potential", root / "pair"), ("Many-body GNN", root))
    }
    with (root / "trajectories.csv").open() as stream:
        tasks = list(csv.DictReader(stream))
    with (root / "relaxation.csv").open() as stream:
        geometry = list(csv.DictReader(stream))
    colors = {"Pair potential": "#c4642e", "Many-body GNN": "#087d77", "Constant energy": "#8090a1"}
    mpl.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#3f5664",
            "text.color": "#203946",
            "axes.edgecolor": "#cad6de",
            "xtick.color": "#4d606d",
            "ytick.color": "#4d606d",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e7edef",
        }
    )
    fig = Figure(figsize=(11, 7.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.15)
    axes = fig.subplots(2, 2)
    for ax, task, title, unit, scale in (
        (
            axes[0, 0],
            "energy_eV_per_atom",
            "Energy on unseen validation formulas",
            "MAE (meV/atom)",
            1000,
        ),
        (axes[0, 1], "force_eV_per_A", "Force components on validation frames", "MAE (eV/Å)", 1),
    ):
        for name, history in histories.items():
            ax.plot(
                [row["epoch"] for row in history],
                [row["validation"][task] * scale for row in history],
                lw=2.2,
                marker="o",
                ms=4,
                color=colors[name],
                label=name,
            )
        ax.set_title(title, loc="left")
        ax.set(xlabel="Epoch", ylabel=unit)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="center right", frameon=False, fontsize=9)
    ax = axes[1, 0]
    target = column(tasks, "dft_meV_atom")
    for name, pred in (
        ("Constant energy", np.zeros_like(target)),
        ("Pair potential", column(tasks, "pair_meV_atom")),
        ("Many-body GNN", column(tasks, "gnn_meV_atom")),
    ):
        err = np.sort(abs(target - pred))
        ax.plot(
            np.maximum(err, 0.01),
            np.arange(1, len(err) + 1) / len(err),
            color=colors[name],
            lw=2.2,
            label=name,
        )
    ax.set_title("Energy changes along test trajectories", loc="left")
    ax.set(
        xscale="log",
        xlabel="Absolute error in energy change (meV/atom)",
        ylabel="Fraction within error",
        ylim=(0, 1.03),
        xlim=(0.01, 1000),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax = axes[1, 1]
    initial = column(geometry, "initial_rmsd_A")
    final = column(geometry, "final_rmsd_A")
    order = np.argsort(initial)
    x = np.arange(1, len(order) + 1)
    ax.set_title("Recovery of perturbed test crystals", loc="left")
    ax.plot(x, initial[order], lw=2, color="#778d9e", label="Initial")
    for mask, color, label in (
        (final < initial, colors["Many-body GNN"], "Closer to DFT"),
        (final >= initial, colors["Pair potential"], "No improvement"),
    ):
        selected = mask[order]
        ax.scatter(x[selected], final[order][selected], s=20, color=color, label=label)
    ax.set(xlabel="Crystal ordered by initial displacement", ylabel="RMS displacement (Å)")
    ax.set_yscale("log")
    ax.set_ylim(0.0008, max(final.max(), initial.max()) * 3.4)
    ax.legend(
        loc="upper center",
        ncol=3,
        handletextpad=0.4,
        columnspacing=0.9,
        frameon=False,
        fontsize=8.5,
    )
    fig.savefig(root / "performance.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/potential"))
    plot(parser.parse_args().results)
