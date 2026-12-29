"""Small synthetic fixtures for the MPtrj storage and evaluation pipeline."""

import json

import numpy as np
import pytest
import torch
from ase.build import bulk

from potential.audit import audit
from potential.calculator import graph_from_atoms
from potential.dataset import Dataset
from potential.elasticity import hill
from potential.model import PairPotential, Potential
from potential.prepare import pack
from potential.relaxation import rmsd
from potential.trajectories import endpoints


def frame(atoms, energy, mag):
    return {
        "structure": {
            "lattice": {"matrix": atoms.cell.tolist()},
            "sites": [
                {"species": [{"element": atom.symbol, "occu": 1}], "xyz": atom.position.tolist()}
                for atom in atoms
            ],
        },
        "energy_per_atom": energy,
        "magmom": mag,
        "force": np.zeros_like(atoms.positions).tolist(),
        "stress": (np.eye(3) * 10).tolist(),
    }


def test_shards_batch_and_training_only_reference(tmp_path):
    zrn = bulk("ZrN", "rocksalt", a=4.62)
    silicon = bulk("Si", "diamond", a=5.43)
    raw = {
        "mp-1": {"mp-1-0-1": frame(zrn, -8, None)},
        "mp-2": {"mp-2-1-0": frame(silicon, -5, [-1.0, 0.0])},
    }
    file = tmp_path / "fixture.json"
    file.write_text(json.dumps(raw))
    pack(file, tmp_path, 0, 1, file.stat().st_size + 1)
    report = audit(tmp_path)
    assert report["test"]["moments"] == 0 and report["train"]["moments"] == 2
    data = Dataset(tmp_path, "cpu")
    order = np.array([1, 0, 1])
    g, y = data.batch(order)
    assert y.energy.tolist() == [-5, -8, -5]
    assert y.mag[:2].tolist() == [1, 0] and torch.isnan(y.mag[2:4]).all()
    torch.testing.assert_close(y.stress[0], -torch.eye(3))
    assert torch.equal(g.owner[g.i], g.owner[g.j])
    ref, seen = data.references()
    assert seen == [14] and ref[14].item() == pytest.approx(-5, abs=1e-5)
    net = Potential(width=32, depth=1)
    pred = net(g, derivatives=False)
    for k, atoms in enumerate([silicon, zrn, silicon]):
        single = net(graph_from_atoms(atoms, 4.5, torch.float32), derivatives=False)
        torch.testing.assert_close(pred.energy[k], single.energy[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pred.stress[k], single.stress[0], atol=1e-5, rtol=1e-5)


def test_pair_baseline_symmetry():
    net = PairPotential().double()
    torch.nn.init.normal_(net.coefficients)
    atoms = bulk("ZrN", "rocksalt", a=4.62)
    atoms.positions[0, 0] += 0.02
    a, b = (net(graph_from_atoms(s, 4.5)) for s in [atoms, atoms[::-1]])
    torch.testing.assert_close(a.energy, b.energy)
    torch.testing.assert_close(a.force, b.force.flip(0))
    torch.testing.assert_close(a.stress, b.stress)


def test_rmsd_removes_rigid_shift_and_periodic_wrap():
    a = bulk("Si", "diamond", a=5.43)
    b = a.copy()
    b.translate([8.0, -0.1, 4.5])
    b.wrap()
    assert rmsd(a, b) < 1e-10
    b.positions[0, 1] += 0.1
    assert rmsd(a, b) == pytest.approx(0.05)


def test_hill_isotropic_tensor_and_instability():
    c = np.diag([160.0, 160.0, 160.0, 60.0, 60.0, 60.0])
    c[:3, :3] += 40 * (np.ones((3, 3)) - np.eye(3))
    assert hill(c) == pytest.approx((80.0, 60.0))
    c[3, 3] = -1
    assert hill(c) == (None, None)


def test_trajectory_order_is_not_input_order():
    frames = ["mp-2-0-1", "mp-3-0-0", "mp-2-1-4", "mp-2-1-0", "mp-2-0-10"]
    assert endpoints(frames) == [(3, 4)]
