"""Evaluate, relax or recover the coordinates of a periodic crystal."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write
from ase.optimize import FIRE

from .calculator import DEFAULT, CrystalCalculator
from .denoise import DENOISER, SiteRecovery, recover
from .model import EV_A3_TO_GPA


def describe(atoms):
    forces = atoms.get_forces()
    return {
        "energy_eV": atoms.get_potential_energy(),
        "energy_eV_per_atom": atoms.get_potential_energy() / len(atoms),
        "max_force_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
        "forces_eV_per_A": forces.tolist(),
        "stress_GPa": (atoms.get_stress(voigt=False) * EV_A3_TO_GPA).tolist(),
        "absolute_moments_muB": atoms.calc.get_property("moment_magnitudes", atoms).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--relax",
        type=Path,
        metavar="OUTPUT.cif",
        help="Relax the atomic positions and write the final structure",
    )
    mode.add_argument(
        "--denoise",
        type=Path,
        metavar="OUTPUT.cif",
        help="Correct site coordinates in one GNN pass without minimizing energy",
    )
    mode.add_argument(
        "--recover",
        type=Path,
        metavar="OUTPUT.cif",
        help="Recover a lightly perturbed structure using FIRE and a denoising GNN",
    )
    parser.add_argument(
        "--sigma", type=float, help="Per-axis noise in Å for --denoise or --recover (default 0.08)"
    )
    parser.add_argument("--denoiser", type=Path, help="Optional recovery checkpoint")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--fmax", type=float, default=0.03)
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.relax or args.recover or args.denoise
    if output and output.resolve() == args.structure.resolve():
        parser.error("Choose a separate output path")
    if not (args.recover or args.denoise) and (args.sigma is not None or args.denoiser):
        parser.error("--sigma and --denoiser require --recover or --denoise")
    if args.sigma is not None and not 0.025 <= args.sigma <= 0.15:
        parser.error("--sigma must be between 0.025 and 0.15 Å")
    if args.steps < 1 or not np.isfinite(args.fmax) or args.fmax <= 0:
        parser.error("--steps and --fmax must be positive")
    atoms = read(args.structure, index=0)
    if args.denoise:
        sigma = args.sigma or 0.08
        corrected = SiteRecovery(args.denoiser or DENOISER).correct(atoms, sigma)
        displacement = corrected.positions - atoms.positions
        output.parent.mkdir(exist_ok=True, parents=True)
        write(output, corrected)
        print(
            json.dumps(
                {
                    "formula": atoms.get_chemical_formula(),
                    "sigma_A": sigma,
                    "rms_correction_A": float(np.sqrt(np.mean(np.sum(displacement**2, axis=1)))),
                    "output": str(output),
                },
                indent=2,
                allow_nan=False,
            )
        )
        return
    atoms.calc = CrystalCalculator(args.checkpoint)
    report = {"formula": atoms.get_chemical_formula(), "initial": describe(atoms)}
    if args.relax:
        opt = FIRE(atoms, logfile=None, maxstep=0.08)
        report["converged"] = bool(opt.run(fmax=args.fmax, steps=args.steps))
        report["steps"] = opt.nsteps
    elif args.recover:
        recovered = recover(
            atoms,
            atoms.calc,
            SiteRecovery(args.denoiser or DENOISER),
            args.sigma or 0.08,
            args.steps,
            args.fmax,
        )
        report["recovery"] = recovered.decision
        recovered.selected.calc = atoms.calc
        atoms = recovered.selected
    if output:
        report["final"] = describe(atoms)
        if args.recover:
            report["recovery"]["returned_below_fmax"] = (
                report["final"]["max_force_eV_per_A"] < args.fmax
            )
        output.parent.mkdir(exist_ok=True, parents=True)
        write(output, atoms)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
