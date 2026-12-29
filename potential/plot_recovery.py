"""Plot matched MPtrj geometry recovery outcomes from the archived CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, ScalarFormatter


def plot(folder):
    with (folder / "paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    def values(field):
        return np.array([float(row[field]) for row in rows])

    fig = Figure(figsize=(11, 4.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.12)
    left, right = fig.subplots(1, 2)
    teal, orange, slate = "#047969", "#c25720", "#546c88"
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bac8d1")
        ax.tick_params(colors="#536475")
        ax.set_axisbelow(True)
        ax.grid(color="#e5ecef")
    for key, label, color in [
        ("initial_A", "Perturbed input", slate),
        ("fire_A", "FIRE", orange),
        ("denoiser_A", "Denoiser", "#8462a7"),
        ("recovery_A", "Recovery", teal),
    ]:
        x = np.sort(values(key))
        left.step(
            x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=2, label=label
        )
    left.set(
        xscale="log",
        xlabel="RMS displacement from DFT (Å)",
        ylabel="Share of crystals within tolerance",
        ylim=(0, 1.03),
        xlim=(0.001, 2),
    )
    left.set_xticks([0.001, 0.01, 0.1, 1])
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(loc="lower right", frameon=False, fontsize=9)
    left.set_title("Coordinate error across the test set", loc="left", weight="bold", pad=12)
    fire = values("fire_A")
    recovered = values("recovery_A")
    fallback = np.array([r["selected"] == "denoiser" for r in rows])
    bounds = (min(fire.min(), recovered.min()) * 0.8, max(fire.max(), recovered.max()) * 1.3)
    right.plot(bounds, bounds, color=slate, ls="--", lw=1)
    for mask, title, color in [(~fallback, "Kept FIRE", slate), (fallback, "Used denoiser", teal)]:
        right.scatter(
            fire[mask],
            recovered[mask],
            color=color,
            s=12,
            alpha=0.6,
            lw=0,
            label=f"{title} ({mask.sum():,})",
        )
    right.set(
        xscale="log",
        yscale="log",
        xlim=bounds,
        ylim=bounds,
        xlabel="FIRE error (Å)",
        ylabel="Recovery error (Å)",
    )
    right.legend(loc="upper left", frameon=False, fontsize=9)
    right.set_title("Below the line means closer to DFT", loc="left", weight="bold", pad=12)
    fig.savefig(folder / "performance.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/recovery"))
    plot(parser.parse_args().results)
