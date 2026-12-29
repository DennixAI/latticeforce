"""Physics and graph checks run on CPU without the MPtrj archive."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list
from scipy.spatial.transform import Rotation

from potential.calculator import CrystalCalculator, graph_from_atoms
from potential.model import EV_A3_TO_GPA, Potential, Prediction
from potential.prepare import partition
from potential.train import loss_terms


@pytest.fixture
def model():
    torch.manual_seed(4)
    return Potential(width=32, depth=2).double()


@pytest.fixture
def crystal():
    atoms = bulk("GaAs", "zincblende", a=5.64)
    atoms.positions[1] += [0.19, -0.05, 0.07]
    return atoms


def predict(model, atoms):
    return model(graph_from_atoms(atoms, model.cutoff), derivatives=False)


def test_pair_images_and_signs(crystal):
    g = graph_from_atoms(crystal, 4.5)
    distances = neighbor_list("d", crystal, 4.5)
    packed = g.displacement.norm(dim=1).numpy()
    np.testing.assert_allclose(np.sort(distances), np.sort(np.tile(packed, 2)))
    assert (g.i == g.j).any()


def test_o3_covariance_and_total_force(model, crystal):
    out = predict(model, crystal)
    np.testing.assert_allclose(out.force.sum(0), 0, atol=1e-12)
    assert out.force.norm() > 1e-8
    for parity in (1, -1):
        rotation = parity * Rotation.from_rotvec([0.3, -1.7, 1.1]).as_matrix()
        other = crystal.copy()
        other.set_cell(crystal.cell.array @ rotation)
        other.positions = crystal.positions @ rotation + np.array([3, -9, 4])
        other.wrap()
        new = predict(model, other)
        torch.testing.assert_close(out.energy, new.energy)
        torch.testing.assert_close(out.mag, new.mag)
        np.testing.assert_allclose(new.force, out.force.numpy() @ rotation, atol=1e-10)
        np.testing.assert_allclose(
            new.stress[0], rotation.T @ out.stress[0].numpy() @ rotation, atol=1e-10
        )


def test_permutation_and_supercell(model, crystal):
    original = predict(model, crystal)
    perm = predict(model, crystal[::-1])
    torch.testing.assert_close(perm.force, original.force.flip(0))
    torch.testing.assert_close(perm.mag, original.mag.flip(0))
    repeated = predict(model, crystal.repeat((2, 2, 1)))
    torch.testing.assert_close(original.energy, repeated.energy)
    torch.testing.assert_close(original.stress, repeated.stress)
    torch.testing.assert_close(original.force.repeat(4, 1), repeated.force)


def test_force_and_virial_are_energy_derivatives(model, crystal):
    out = predict(model, crystal)

    def energy(a):
        return predict(model, a).energy.item() * len(a)

    eps = 1e-5
    plus, minus = crystal.copy(), crystal.copy()
    plus.positions[0, 2] += eps
    minus.positions[0, 2] -= eps
    numerical = -(energy(plus) - energy(minus)) / (2 * eps)
    assert numerical == pytest.approx(out.force[0, 2].item(), abs=1e-8)
    for i, j in [(0, 0), (1, 2)]:
        strain = np.zeros((3, 3))
        strain[i, j] = eps
        plus, minus = crystal.copy(), crystal.copy()
        plus.set_cell(crystal.cell.array @ (np.eye(3) + strain), scale_atoms=True)
        minus.set_cell(crystal.cell.array @ (np.eye(3) - strain), scale_atoms=True)
        numerical = (energy(plus) - energy(minus)) * EV_A3_TO_GPA / (2 * eps * crystal.get_volume())
        assert numerical == pytest.approx(out.stress[0, i, j].item(), abs=1e-8)


def test_angular_channels_see_equal_length_bonds(model):
    # Both leaves are outside each other's cutoff, so only bond angles differ.
    def energy(angle):
        a = Atoms(
            "OSi2",
            positions=[[0, 0, 0], [3, 0, 0], [3 * np.cos(angle), 3 * np.sin(angle), 0]],
            cell=[18] * 3,
            pbc=True,
        )
        g = graph_from_atoms(a, 4.5)
        assert len(g.i) == 2
        return model(g).energy.item()

    assert abs(energy(np.pi) - energy(2 * np.pi / 3)) > 1e-10


def test_force_and_stress_supervise_filters(model, crystal):
    pred = model(graph_from_atoms(crystal, 4.5))
    target = Prediction(
        pred.energy.detach(),
        torch.zeros_like(pred.force),
        torch.zeros_like(pred.stress),
        torch.full_like(pred.mag, float("nan")),
    )
    terms = loss_terms(pred, target)
    assert terms[3] == 0
    (terms[1] + terms[2]).backward()
    for block in model.layers:
        grad = block.filter.weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_calculator_conversions(tmp_path, model, crystal):
    path = tmp_path / "test.pt"
    torch.save({"config": model.config, "state": model.state_dict(), "elements": [31, 33]}, path)
    crystal.calc = CrystalCalculator(path)
    out = predict(model, crystal)
    assert crystal.get_potential_energy() == pytest.approx(out.energy.item() * len(crystal))
    np.testing.assert_allclose(crystal.get_forces(), out.force, atol=1e-8)
    np.testing.assert_allclose(
        crystal.get_stress(voigt=False) * EV_A3_TO_GPA, out.stress[0], atol=1e-8
    )
    crystal.numbers[0] = 1
    with pytest.raises(ValueError, match="absent"):
        crystal.get_forces()


def test_formula_assignment_and_edgeless_cell(model):
    assert partition([7, 40]) == partition([40, 40, 7, 7]) == 2
    atoms = Atoms("Ar", cell=[10] * 3, pbc=True)
    out = predict(model, atoms)
    assert torch.isfinite(out.energy).all()
    assert out.force.abs().sum() == out.stress.abs().sum() == 0


def test_trained_calculator_and_distorted_crystal():
    from ase.io import read

    from potential.calculator import DEFAULT

    atoms = read(DEFAULT.parent / "mp-561461/distorted.cif")
    atoms.calc = CrystalCalculator()
    assert atoms.get_potential_energy() / len(atoms) == pytest.approx(-5.2594417, abs=1e-5)
    forces = atoms.get_forces()
    np.testing.assert_allclose(forces.sum(0), 0, atol=1e-10)
    i, j = np.unravel_index(abs(forces).argmax(), forces.shape)
    eps = 1e-5
    atoms.positions[i, j] += eps
    plus = atoms.get_potential_energy()
    atoms.positions[i, j] -= 2 * eps
    minus = atoms.get_potential_energy()
    assert (minus - plus) / (2 * eps) == pytest.approx(forces[i, j], abs=1e-6)


def test_archived_metrics():
    import json

    from potential.calculator import DEFAULT

    for folder in (DEFAULT.parent, DEFAULT.parent / "pair"):
        report = json.loads((folder / "metrics.json").read_text())
        with np.load(folder / "test.npz") as results:
            assert len(np.unique(results["index"])) == report["label_counts"]["energy_eV_per_atom"]
            error = np.abs(results["prediction"] - results["energy"]).mean()
            assert error == pytest.approx(report["mae"]["energy_eV_per_atom"], abs=1e-6)
