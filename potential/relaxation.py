"""Measure geometry recovery after perturbing test crystals, using a fixed DFT cell."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.geometry import find_mic
from ase.io import write
from ase.optimize import FIRE

from .calculator import DEFAULT, CrystalCalculator


def candidates(directory, split_id=2):
    """Keep the lowest-force frame per composition in a partition under fixed quality criteria."""
    best = {}
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as a:
            size, split = a["sizes"], a["split"]
            start = size.cumsum() - size
            norm = np.linalg.norm(a["force"], axis=1)
            fmax = np.maximum.reduceat(norm, start)
            smax = np.max(np.abs(a["stress"]), axis=(1, 2))
            eligible = np.flatnonzero(
                (split == split_id) & (size >= 4) & (size <= 24) & (fmax < 0.02) & (smax < 1)
            )
            if not len(eligible):
                continue
            material, frame = a["material"], a["frame"]
            z, positions, cells = a["numbers"], a["pos"], a["cell"]
            for i in eligible:
                sites = slice(start[i], start[i] + size[i])
                atoms = Atoms(numbers=z[sites], positions=positions[sites], cell=cells[i], pbc=True)
                formula = atoms.get_chemical_formula(mode="hill", empirical=True)
                if formula not in best or fmax[i] < best[formula][0]:
                    best[formula] = (float(fmax[i]), str(material[i]), str(frame[i]), atoms)
    return best


def rmsd(reference, atoms):
    """Site-matched minimum-image displacement with rigid translation removed."""
    delta, _ = find_mic(atoms.positions - reference.positions, reference.cell, pbc=True)
    return float(np.sqrt(np.mean(np.sum((delta - delta.mean(axis=0)) ** 2, axis=1))))


def experiment(directory, out, calculator, count=100):
    rng = np.random.default_rng(2026)
    best = candidates(directory)
    out.mkdir(exist_ok=True, parents=True)
    selected = rng.choice(sorted(best), count, replace=False)
    rows = []
    for idx, formula in enumerate(selected):
        force, material, frame, reference = best[formula]
        crystal = reference.copy()
        noise = rng.normal(0, 0.08, crystal.positions.shape)
        crystal.positions += noise - noise.mean(0)
        if idx < 2:
            example = out / material
            example.mkdir(exist_ok=True)
            write(example / "reference.cif", reference)
            write(example / "distorted.cif", crystal)
        crystal.calc = calculator
        initial = rmsd(reference, crystal)
        initial_energy = crystal.get_potential_energy()
        opt = FIRE(crystal, logfile=None, maxstep=0.08)
        converged = opt.run(fmax=0.03, steps=150)
        if idx < 2:
            write(example / "recovered.cif", crystal)
        rows.append(
            {
                "material": material,
                "frame": frame,
                "formula": formula,
                "atoms": len(crystal),
                "reference_fmax_eV_A": force,
                "initial_rmsd_A": initial,
                "final_rmsd_A": rmsd(reference, crystal),
                "change_eV_atom": (crystal.get_potential_energy() - initial_energy) / len(crystal),
                "final_fmax_eV_A": float(np.linalg.norm(crystal.get_forces(), axis=1).max()),
                "converged": bool(converged),
                "steps": opt.nsteps,
            }
        )
    with (out / "relaxation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    before = np.array([r["initial_rmsd_A"] for r in rows])
    after = np.array([r["final_rmsd_A"] for r in rows])
    summary = {
        "eligible_formulas": len(best),
        "sample": count,
        "improved": int((after < before).sum()),
        "converged": sum(r["converged"] for r in rows),
        "median_initial_A": float(np.median(before)),
        "median_final_A": float(np.median(after)),
        "worst_final_A": float(after.max()),
    }
    print(json.dumps(summary, indent=2))
    (out / "relaxation.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--out", type=Path, default=Path("runs/relaxation"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    experiment(args.shards, args.out, CrystalCalculator(args.checkpoint), args.count)
