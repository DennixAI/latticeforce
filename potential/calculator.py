"""ASE interface to a trained many-body GNN potential."""

from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.data import chemical_symbols
from ase.stress import full_3x3_to_voigt_6_stress

from .geometry import periodic_pairs
from .model import EV_A3_TO_GPA, Graph, PairPotential, Potential

DEFAULT = Path(__file__).resolve().parents[1] / "results/potential/best.pt"


def graph_from_atoms(atoms, cutoff: float, dtype=torch.float64) -> Graph:
    if (
        not len(atoms)
        or not atoms.pbc.all()
        or not np.isfinite(atoms.cell).all()
        or atoms.cell.rank != 3
        or atoms.get_volume() <= 1e-8
        or not np.isfinite(atoms.positions).all()
    ):
        raise ValueError("A finite, nonempty 3D periodic crystal is required")
    if any(
        len(site) != 1 or next(iter(site.values())) != 1
        for site in atoms.info.get("occupancy", {}).values()
    ):
        raise ValueError("Partial occupancy and disorder are unsupported")
    i, j, shift = periodic_pairs(atoms.positions, atoms.cell.array, cutoff)
    delta = atoms.positions[j] - atoms.positions[i] + shift @ atoms.cell.array
    if np.any(np.linalg.norm(delta, axis=1) < 1e-5):
        raise ValueError("Overlapping sites")
    return Graph(
        torch.tensor(atoms.numbers, dtype=torch.long),
        torch.zeros(len(atoms), dtype=torch.long),
        torch.tensor([len(atoms)]),
        torch.tensor([atoms.get_volume()], dtype=dtype),
        torch.tensor(i, dtype=torch.long),
        torch.tensor(j, dtype=torch.long),
        torch.tensor(delta, dtype=dtype),
    )


class CrystalCalculator(Calculator):
    """Energy in eV, forces in eV/Å, ASE Voigt stress in eV/Å³, unsigned moments in μB."""

    implemented_properties = ("energy", "free_energy", "forces", "stress", "moment_magnitudes")

    def __init__(self, checkpoint=DEFAULT, **kwargs):
        super().__init__(**kwargs)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = state["config"]
        model_type = PairPotential if config.pop("pair_only", False) else Potential
        self.model = model_type(**config)
        self.model.load_state_dict(state["state"])
        self.model.double().eval().requires_grad_(False)
        self.elements = set(state["elements"])

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        unknown = set(self.atoms.numbers) - self.elements
        if unknown:
            raise ValueError(
                "Elements absent from training: "
                + ", ".join(chemical_symbols[z] for z in sorted(unknown))
            )
        graph = graph_from_atoms(self.atoms, self.model.cutoff)
        out = self.model(graph, derivatives=False)
        energy = float(out.energy[0]) * len(self.atoms)
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": out.force.numpy(),
            "stress": full_3x3_to_voigt_6_stress(out.stress[0].numpy()) / EV_A3_TO_GPA,
            "moment_magnitudes": out.mag.numpy(),
        }
