"""Estimate the clamped-ion stiffness tensor from finite differences of GNN stress."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_strain

from .calculator import DEFAULT, CrystalCalculator
from .model import EV_A3_TO_GPA


def stiffness(atoms, calculator, step=0.003):
    """C_ij = d stress_i/d strain_j at the input cell, engineering shear convention."""
    columns = []
    for strain in np.eye(6) * step:
        stress = []
        for direction in (1, -1):
            displaced = atoms.copy()
            displaced.set_cell(
                atoms.cell.array @ voigt_6_to_full_3x3_strain(direction * strain), scale_atoms=True
            )
            displaced.calc = calculator
            stress.append(displaced.get_stress() * EV_A3_TO_GPA)
        columns.append((stress[0] - stress[1]) / (2 * step))
    matrix = np.stack(columns, axis=1)
    return (matrix + matrix.T) / 2


def hill(matrix):
    """Voigt–Reuss–Hill averages. An unstable stiffness has no physical estimate here."""
    if np.linalg.eigvalsh(matrix).min() <= 0:
        return None, None

    def sums(x):
        diagonal = np.trace(x[:3, :3])
        off = np.triu(x[:3, :3], k=1).sum()
        return diagonal, off, np.trace(x[3:, 3:])

    a, b, c = sums(matrix)
    d, e, f = sums(np.linalg.inv(matrix))
    bulk = ((a + 2 * b) / 9 + 1 / (d + 2 * e)) / 2
    shear = ((a - b + 3 * c) / 15 + 15 / (4 * d - 4 * e + 3 * f)) / 2
    return float(bulk), float(shear)


def elastic_report(atoms, calculator):
    probe = atoms.copy()
    probe.calc = calculator
    matrix = stiffness(probe, calculator)
    k, g = hill(matrix)
    return {
        "stiffness_GPa": matrix.tolist(),
        "bulk_GPa": k,
        "shear_GPa": g,
        "min_eigenvalue_GPa": float(np.linalg.eigvalsh(matrix).min()),
        "pressure_GPa": float(-probe.get_stress()[:3].mean() * EV_A3_TO_GPA),
    }


def benchmark(data, calculator, out):
    """All held-out formula buckets with two-site, primitive rock-salt Matbench entries."""
    from entalpic.data import source, to_atoms

    from .prepare import partition

    bulk, shear = (source(data, prop)["data"] for prop in ("k", "g"))
    rows = []
    for i, ((structure, k), (other, g)) in enumerate(zip(bulk, shear, strict=True)):
        if structure != other:
            raise ValueError(f"Mismatched structures at {i}")
        if len(structure["sites"]) != 2:
            continue
        atoms = to_atoms(structure)
        if atoms.numbers[0] == atoms.numbers[1] or partition(atoms.numbers) != 2:
            continue
        params = atoms.cell.cellpar()
        a, b = atoms.get_scaled_positions()
        if (
            np.max(abs(params[3:] - 60)) >= 0.2
            or params[:3].std() >= 0.01
            or np.max(abs((a - b) % 1 - 0.5)) >= 1e-3
        ):
            continue
        report = elastic_report(atoms, calculator)
        report.pop("stiffness_GPa")
        rows.append(
            {
                "row": i,
                "formula": atoms.get_chemical_formula(),
                "DFT_bulk_GPa": round(10**k, 4),
                "DFT_shear_GPa": round(10**g, 4),
                **report,
            }
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evaluated {len(rows)} structures. Results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--structure", type=Path)
    mode.add_argument("--benchmark", type=Path, metavar="OUTPUT.csv")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    calc = CrystalCalculator(args.checkpoint)
    if args.structure:
        print(json.dumps(elastic_report(read(args.structure, index=0), calc), indent=2))
    else:
        benchmark(args.data, calc, args.benchmark)
