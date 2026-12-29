"""Download matched Matbench VRH labels and build the periodic graphs once."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from ase import Atoms

from .graph import Graph, crystal_graph

CUTOFF = 6.0
HASHES = {
    "k": "44b113ddb7e23aa18731a62c74afa7e5aa654199e0db5f951c8248a00955c9cd",
    "g": "098af941f4c663270f1fe21abf20ffad6fb85ecbfcba5786ceac03983ac29da7",
}


def source(directory: Path, prop: str) -> dict:
    path = directory / f"matbench_log_{prop}vrh.json.gz"
    if not path.exists():
        url = f"https://ml.materialsproject.org/projects/{path.name}"
        request = Request(url, headers={"User-Agent": "Entalpic/0.1 (Matbench materials research)"})
        with urlopen(request, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != HASHES[prop]:
            raise ValueError(f"Checksum failed for {url}")
        path.write_bytes(payload)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[prop]:
            raise ValueError(f"Checksum failed. Remove {path} and retry.")
    with gzip.open(path) as f:
        dataset = json.load(f)
    if dataset["columns"] != ["structure", f"log10({prop.upper()}_VRH)"]:
        raise ValueError("Unexpected Matbench columns")
    return dataset


def to_atoms(structure: dict) -> Atoms:
    sites = structure["sites"]
    if any(len(s["species"]) != 1 or s["species"][0]["occu"] != 1 for s in sites):
        raise ValueError("Disordered or partially occupied sites are unsupported.")
    return Atoms(
        [s["species"][0]["element"] for s in sites],
        scaled_positions=[s["abc"] for s in sites],
        cell=structure["lattice"]["matrix"],
        pbc=True,
    )


def prepare(directory: Path) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    bulk, shear = (source(directory, p) for p in HASHES)
    if bulk["index"] != shear["index"]:
        raise ValueError("Mismatched dataset indices")
    graphs, targets, formulas = [], [], []
    for i, ((a, k), (b, g)) in enumerate(zip(bulk["data"], shear["data"], strict=True)):
        if a != b:
            raise ValueError(f"Different structures in row {i}")
        atoms = to_atoms(a)
        graphs.append(crystal_graph(atoms, CUTOFF))
        targets.append((k, g))
        formulas.append(atoms.get_chemical_formula(mode="hill", empirical=True))
        if (i + 1) % 2000 == 0:
            print(f"Built {i + 1:,} graphs", flush=True)
    numbers, src, dst, distance = map(np.concatenate, zip(*graphs))
    np.savez(
        directory / "graphs.npz",
        numbers=numbers,
        src=src,
        dst=dst,
        distance=distance,
        sizes=[len(g.numbers) for g in graphs],
        edges=[len(g.src) for g in graphs],
        targets=np.array(targets, dtype=np.float32),
        formulas=formulas,
        cutoff=CUTOFF,
    )
    print(
        f"{len(graphs):,} crystals, {len(set(formulas)):,} reduced formulas, "
        f"{len(numbers):,} atoms, {len(src):,} directed edges"
    )


def load(directory: Path) -> tuple[list[Graph], np.ndarray, np.ndarray]:
    with np.load(directory / "graphs.npz") as data:
        if data["cutoff"] != CUTOFF:
            raise ValueError("Graph cutoff changed. Run python -m entalpic.data again.")
        atom_ends = data["sizes"].cumsum()[:-1]
        edge_ends = data["edges"].cumsum()[:-1]
        graphs = list(
            map(
                Graph,
                np.split(data["numbers"], atom_ends),
                *(np.split(data[k], edge_ends) for k in ("src", "dst", "distance")),
            )
        )
        return graphs, data["targets"], data["formulas"]


def split(formulas: np.ndarray, seed: int) -> tuple[np.ndarray, ...]:
    """Assign entire reduced compositions to 80/10/10 train/validation/test groups."""
    groups = np.random.default_rng(seed).permutation(np.unique(formulas))
    partitions = np.split(groups, [int(0.8 * len(groups)), int(0.9 * len(groups))])
    return tuple(np.flatnonzero(np.isin(formulas, part)) for part in partitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    prepare(parser.parse_args().data)
