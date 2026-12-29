from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from entalpic.data import split
from entalpic.evaluate import metrics, paired_improvement
from entalpic.predict import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_group_split():
    formulas = np.repeat([f"X{i}" for i in range(50)], 3)
    parts = split(formulas, seed=10)
    assert [len(p) for p in parts] == [120, 15, 15]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(formulas)))
    assert sum(len(np.unique(formulas[p])) for p in parts) == len(np.unique(formulas))
    for a, b in zip(parts, split(formulas, seed=10), strict=True):
        np.testing.assert_array_equal(a, b)


def test_units_and_paired_comparison():
    y = np.array([1.0, 2.0, 2.0])
    prediction = y + 1
    scores = metrics(y, prediction)
    assert scores["mae_log10"] == 1
    assert scores["mae_gpa"] == pytest.approx(630)
    assert scores["median_absolute_percent_error"] == pytest.approx(900)
    comparison = paired_improvement(y, y, prediction, ["A", "B", "B"])
    assert comparison["relative_drop_percent"] == 100
    assert comparison["mae_drop_log10_ci95"] == [1, 1]


def test_checkpoint_and_cif():
    model = Predictor(ROOT / "results/gnn/best.pt")
    a, b = [read(path) for path in sorted((ROOT / "examples").glob("*.cif"))]
    pred = model.predict(a)
    assert np.isfinite(pred).all() and (pred > 0).all()
    assert not np.allclose(pred, model.predict(b))
    np.testing.assert_allclose(pred, model.predict(a.repeat((1, 2, 1))), rtol=2e-5)
    a.info["occupancy"] = {"0": {"Si": 0.8}}
    with pytest.raises(ValueError, match="occupancy"):
        model.predict(a)
    del a.info["occupancy"]
    a.numbers[0] = 118
    with pytest.raises(ValueError, match="absent"):
        model.predict(a)


def test_saved_predictions_match_examples_and_split():
    import csv

    with (ROOT / "results/split.csv").open() as f:
        rows = list(csv.DictReader(f))
    seen = {}
    for row in rows:
        partition = row["partition"]
        assert seen.setdefault(row["reduced_formula"], partition) == partition
    with (ROOT / "results/predictions.csv").open() as f:
        predictions = {row["row"]: row for row in csv.DictReader(f)}
    assert predictions.keys() == {r["row"] for r in rows if r["partition"] == "test"}
    model = Predictor(ROOT / "results/gnn/best.pt")
    for path in (ROOT / "examples").glob("*.cif"):
        row = predictions[path.stem.split("-")[-1]]
        expected = [float(row[f"gnn_{task}_gpa"]) for task in ("bulk", "shear")]
        np.testing.assert_allclose(model.predict(read(path)), expected, rtol=2e-5)
