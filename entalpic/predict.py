"""Predict VRH bulk and shear moduli in GPa for ordered periodic crystals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import read

from .graph import Graph, batch_graphs, crystal_graph
from .model import ElasticNet


class Predictor:
    def __init__(self, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = ElasticNet(**checkpoint["config"])
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()
        self.mean = checkpoint["mean"]
        self.std = checkpoint["std"]
        self.elements = set(checkpoint["elements"])
        self.split_seed = checkpoint["split_seed"]
        self.epoch = checkpoint["best_epoch"]

    @torch.inference_mode()
    def log_moduli(self, graphs: list[Graph]) -> np.ndarray:
        unknown = set(np.concatenate([g.numbers for g in graphs])) - self.elements
        if unknown:
            symbols = ", ".join(chemical_symbols[z] for z in sorted(unknown))
            raise ValueError(f"Elements absent from training: {symbols}")
        return (self.model(batch_graphs(graphs)) * self.std + self.mean).numpy()

    def predict(self, atoms: Atoms) -> np.ndarray:
        """Return [K, G] in GPa for an ASE crystal."""
        for site in atoms.info.get("occupancy", {}).values():
            if len(site) != 1 or next(iter(site.values())) != 1:
                raise ValueError("Crystal has disorder or partial occupancy.")
        graph = crystal_graph(atoms, self.model.cutoff)
        return 10 ** self.log_moduli([graph])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/gnn/best.pt"))
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint)
    for path in args.structures:
        try:
            atoms = read(path, index=0)
            k, g = predictor.predict(atoms)
        except (ValueError, OSError) as exc:
            parser.error(f"{path}: {exc}")
        print(f"{path}   bulk {k:.2f} GPa   shear {g:.2f} GPa")
