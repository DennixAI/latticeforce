"""Stream the pinned MPtrj release into independent, compact periodic graph shards."""

import argparse
import hashlib
import itertools
import math
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import orjson
from ase.data import atomic_numbers

from .geometry import periodic_pairs

URL = "https://ndownloader.figshare.com/files/41619375"
MD5 = "50ead5f27f9a4f6beb7564c4188f1e9f"
SIZE = 12188168685
CHUNK = 64 * 1024**2
CUTOFF = 4.5
# The pinned file is one flat JSON mapping of material IDs to collections of frames.
BOUNDARY = re.compile(rb', "(?:mp|mvc)-[0-9]+": \{"[^"]+": \{"structure": ')


def partition(numbers):
    """Stable 90/5/5 split. Group all polymorphs and trajectory steps by reduced composition."""
    counts = np.bincount(numbers, minlength=119)
    # All Ne labels come from one elemental trajectory. Keep its embedding trainable.
    if counts[10] == len(numbers):
        return 0
    key = (counts // math.gcd(*counts)).astype("<u2").tobytes()
    bucket = zlib.crc32(key) % 100
    return 0 if bucket < 90 else (1 if bucket < 95 else 2)


def boundaries(file):
    ends = [1]
    with file.open("rb") as f:
        for pos in range(CHUNK, SIZE, CHUNK):
            f.seek(pos)
            match = BOUNDARY.search(f.read(12 * 1024**2))
            if match is None:
                raise ValueError(f"No trajectory boundary near {pos}")
            ends.append(pos + match.start() + 2)
    ends.append(SIZE + 1)
    return list(itertools.pairwise(ends))


def pack(file, out, index, begin, end):
    path = out / f"{index:04d}.npz"
    with file.open("rb") as f:
        f.seek(begin)
        raw = f.read(end - begin - 2)
    groups = orjson.loads(b"{" + raw + b"}")
    records, atoms, edges = [], [], []
    for material, frames in groups.items():
        group = None
        for frame, row in frames.items():
            s = row["structure"]
            sites = s["sites"]
            if any(len(p["species"]) != 1 or p["species"][0]["occu"] != 1 for p in sites):
                raise ValueError(f"Disordered site in {frame}")
            numbers = [atomic_numbers[p["species"][0]["element"]] for p in sites]
            if group is None:
                group = partition(numbers)
            n = len(numbers)
            positions = np.array([p["xyz"] for p in sites])
            cell = np.array(s["lattice"]["matrix"])
            i, j, shift = periodic_pairs(positions, cell, CUTOFF)
            if np.any(np.abs(shift) > 127) or n > 32767:
                raise ValueError(f"Neighbor list exceeds packed storage for {frame}")
            edges.append((i, j, shift))
            mag = row["magmom"]
            if mag is None:
                mag = [np.nan] * n
            atoms.append((numbers, positions, row["force"], mag))
            records.append(
                (
                    material,
                    frame,
                    group,
                    n,
                    len(edges[-1][0]),
                    cell,
                    row["energy_per_atom"],
                    row["stress"],
                )
            )
    material, frame, split, sizes, pairs, cells, energy, stress = zip(*records)
    numbers, positions, force, mag = map(np.concatenate, zip(*atoms))
    i, j, shift = map(np.concatenate, zip(*edges))
    if not (
        len(numbers) == len(force) == len(mag)
        and np.isfinite(energy).all()
        and np.isfinite(force).all()
        and np.isfinite(stress).all()
    ):
        raise ValueError(f"Missing labels in {path}")
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            material=material,
            frame=frame,
            split=np.asarray(split, "u1"),
            sizes=np.asarray(sizes, "i2"),
            pairs=np.asarray(pairs, "i4"),
            cell=np.asarray(cells, "f4"),
            energy=np.asarray(energy, "f4"),
            stress=-0.1 * np.asarray(stress, "f4"),
            numbers=numbers.astype("u1"),
            pos=positions.astype("f4"),
            force=force.astype("f4"),
            mag=np.abs(mag).astype("f4"),
            i=i.astype("i2"),
            j=j.astype("i2"),
            shift=shift.astype("i1"),
            cutoff=CUTOFF,
        )
    path.with_suffix(".tmp").replace(path)
    return np.array([len(groups), len(records), len(numbers), 2 * len(i), np.isfinite(mag).sum()])


def prepare(root: Path, workers: int):
    raw = root / "full.json"
    out = root / "shards"
    out.mkdir(exist_ok=True, parents=True)
    if not raw.exists():
        with urlopen(URL, timeout=180) as src, raw.with_suffix(".part").open("wb") as dst:
            while chunk := src.read(8 * 1024**2):
                dst.write(chunk)
        raw.with_suffix(".part").replace(raw)
    with raw.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError(f"Unexpected MPtrj checksum. Check {raw}.")
    stats = np.zeros(5, dtype=np.int64)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(pack, raw, out, k, a, b) for k, (a, b) in enumerate(boundaries(raw))]
        for k, task in enumerate(tasks):
            stats += task.result()
            if k % 10 == 0 or k == len(tasks) - 1:
                print(k + 1, stats.tolist(), round(time.monotonic() - start, 1), flush=True)
    if stats[1] != 1580395:
        raise ValueError(f"Incorrect number of frames: {stats[1]}")
    print("Materials, frames, atoms, directed edges, labeled moments:", stats.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mptrj"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    prepare(args.root, args.workers)
