"""Periodic multigraphs and disjoint-union batching."""

from typing import NamedTuple

import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from torch import Tensor


class Graph(NamedTuple):
    numbers: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    distance: np.ndarray


def crystal_graph(atoms: Atoms, cutoff: float) -> Graph:
    if not len(atoms) or not atoms.pbc.all() or atoms.cell.rank != 3 or atoms.get_volume() <= 0:
        raise ValueError("Provide a nonempty 3D periodic crystal with a valid lattice.")
    if not np.isfinite(atoms.positions).all() or (atoms.numbers < 1).any():
        raise ValueError("Invalid positions or atomic numbers.")
    # ASE returns both directions. Exclude only the central self, preserving distinct
    # images of the same atom, which are essential in single-site primitive cells.
    dst, src, distances = neighbor_list("ijd", atoms, cutoff, self_interaction=False)
    if np.any(distances < 1e-5):
        raise ValueError("Overlapping sites. Use a fully ordered, occupied crystal.")
    if len(np.unique(dst)) < len(atoms):
        raise ValueError(f"Atom without neighbors inside {cutoff} Å.")
    return Graph(atoms.numbers.copy(), src, dst, distances.astype(np.float32))


class Batch(NamedTuple):
    numbers: Tensor
    src: Tensor
    dst: Tensor
    distance: Tensor
    membership: Tensor
    counts: Tensor


def batch_graphs(graphs: list[Graph], device: str = "cpu") -> Batch:
    """Offset local atom indices so no edges cross between crystals."""
    sizes = np.array([len(g.numbers) for g in graphs])
    starts = np.cumsum(sizes) - sizes
    offsets = np.repeat(starts, [len(g.src) for g in graphs])
    numbers, src, dst, distance = map(np.concatenate, zip(*graphs))
    arrays = (
        numbers,
        src + offsets,
        dst + offsets,
        distance,
        np.repeat(np.arange(len(sizes)), sizes),
        sizes.astype(np.float32)[:, None],
    )
    return Batch(*(torch.from_numpy(a).to(device) for a in arrays))
