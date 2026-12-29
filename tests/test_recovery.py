"""Coordinate denoising, periodicity and opt-in recovery behavior."""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.io import read
from scipy.spatial.transform import Rotation

from potential.calculator import DEFAULT, CrystalCalculator, graph_from_atoms
from potential.denoise import Denoiser, SiteRecovery, movement_limit, recover
from potential.recovery import minimum_curvature
from potential.relaxation import rmsd
from potential.train_denoiser import MARGIN, batch


def test_vector_denoising_symmetries():
    net = SiteRecovery()
    original = read(DEFAULT.parent / "mp-1521167/distorted.cif")

    def delta(atoms):
        return net.correct(atoms).positions - atoms.positions

    correction = delta(original)
    np.testing.assert_allclose(correction.sum(0), 0, atol=1e-10)
    r = -Rotation.from_rotvec([0.6, 1.3, -1.2]).as_matrix()
    changed = original[::-1]
    changed.set_cell(changed.cell.array @ r)
    changed.positions = changed.positions @ r + [3, -4, 9]
    changed.wrap()
    np.testing.assert_allclose(delta(changed), correction[::-1] @ r, atol=1e-9)
    np.testing.assert_allclose(
        delta(original.repeat((1, 2, 1))), np.tile(correction, (2, 1)), atol=1e-9
    )


def test_noisy_batch_matches_rebuilt_graph():
    # A cached extra shell lets displaced bonds cross the cutoff without leaking clean geometry.
    torch.manual_seed(42)
    model = Denoiser(width=32, channels=8, depth=2)
    crystals = [bulk("NaCl", "rocksalt", a=6.36), bulk("Si", "diamond", a=5.43)]
    cache = [graph_from_atoms(c, model.cutoff + MARGIN, torch.float32) for c in crystals]
    g, sigma, target = batch(cache, [0, 1], "cpu", torch.Generator().manual_seed(7), model.cutoff)
    assert torch.all(g.owner[g.i] == g.owner[g.j])
    assert (g.displacement.norm(dim=1) < model.cutoff).all()
    prediction = model(g, sigma)
    for k, c in enumerate(crystals):
        nodes = g.owner == k
        c.positions -= target[nodes].numpy() * sigma[k].item()
        rebuilt = graph_from_atoms(c, model.cutoff, torch.float32)
        assert len(rebuilt.i) == int((g.owner[g.i] == k).sum())
        torch.testing.assert_close(
            prediction[nodes], model(rebuilt, sigma[k : k + 1]), atol=1e-5, rtol=1e-4
        )
    (prediction - target).square().mean().backward()
    for block in model.layers:
        assert block.filter.weight.grad.norm() > 0


@pytest.mark.parametrize(
    ("material", "method"), [("mp-561461", "fire"), ("mp-1521167", "denoiser")]
)
def test_recovery_selection(material, method):
    folder = DEFAULT.parent / material
    atoms = read(folder / "distorted.cif")
    start = atoms.copy()
    calc = CrystalCalculator()
    result = recover(atoms, calc, SiteRecovery())
    assert result.decision["selected"] == method
    assert result.decision["fire_converged"]
    assert np.array_equal(start.positions, atoms.positions)
    assert rmsd(result.fire, read(folder / "recovered.cif")) < 1e-6
    reference = read(folder / "reference.cif")
    assert rmsd(result.selected, reference) < rmsd(atoms, reference)
    if method == "denoiser":
        assert minimum_curvature(calc.model, reference) < -0.1


def test_unconverged_fire_uses_denoiser():
    atoms = read(DEFAULT.parent / "mp-561461/distorted.cif")
    result = recover(atoms, CrystalCalculator(), SiteRecovery(), steps=1)
    assert not result.decision["fire_converged"]
    assert result.selected is result.denoised


def test_recovery_bounds():
    assert movement_limit(10, 0.08) == pytest.approx(0.17336748)
    with pytest.raises(ValueError):
        movement_limit(1, 0.08)
    with pytest.raises(ValueError):
        SiteRecovery().correct(bulk("Si", "diamond"), sigma=0)


def test_saved_comparison_is_paired_and_excludes_original_cases():
    import csv
    import json

    from potential.denoise import DENOISER
    from potential.recovery import ORIGINAL, summarize

    with ORIGINAL.open() as stream:
        excluded = {row["formula"] for row in csv.DictReader(stream)}
    with (DENOISER.parent / "paired.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len({r["formula"] for r in pairs}) == len(pairs) == 1232
    for row in pairs:
        assert row["formula"] not in excluded
        assert row["recovery_A"] == row[row["selected"] + "_A"]
        for key in (
            "initial_A",
            "fire_A",
            "denoiser_A",
            "recovery_A",
            "reject_to_input_A",
            "min_curvature_eV_A2",
        ):
            row[key] = float(row[key])
        row["fire_converged"] = row["fire_converged"] == "True"
    assert summarize(pairs) == json.loads((DENOISER.parent / "metrics.json").read_text())


def test_denoise_cli(monkeypatch, tmp_path):
    import sys

    from potential.__main__ import main

    example = DEFAULT.parent / "mp-1521167"
    original = example / "distorted.cif"
    output = tmp_path / "denoised.cif"
    monkeypatch.setattr(sys, "argv", ["potential", str(original), "--denoise", str(output)])
    main()
    assert rmsd(read(example / "reference.cif"), read(output)) < 0.03
    monkeypatch.setattr(sys, "argv", ["potential", str(original), "--denoise", str(original)])
    with pytest.raises(SystemExit):
        main()
