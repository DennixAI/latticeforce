import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from entalpic.graph import Graph, batch_graphs, crystal_graph
from entalpic.model import ElasticNet


@pytest.fixture
def salt():
    return bulk("NaCl", "rocksalt", a=5.64)


def test_periodic_self_images():
    atom = Atoms("Fe", cell=[3, 3, 3], pbc=True)
    graph = crystal_graph(atom, 3.1)
    np.testing.assert_array_equal(graph.src, [0] * 6)
    np.testing.assert_array_equal(graph.dst, [0] * 6)
    np.testing.assert_allclose(graph.distance, [3] * 6)


def test_batch_offsets_and_isolation(salt):
    graphs = [crystal_graph(salt, 6), crystal_graph(bulk("Cu"), 6)]
    batch = batch_graphs(graphs)
    assert torch.equal(batch.membership[batch.src], batch.membership[batch.dst])
    model = ElasticNet(6).eval()
    alone = torch.cat([model(batch_graphs([graph])) for graph in graphs])
    torch.testing.assert_close(model(batch), alone)


def test_same_crystal_invariance(salt):
    rotated = salt.copy()
    rotated.rotate(37, [1, 2, 3], rotate_cell=True)
    rotated.translate([1.2, -2.7, 0.5])
    rotated.wrap()
    variants = [salt, salt[::-1], rotated, salt.repeat((2, 1, 2))]
    model = ElasticNet(6).eval()
    pred = model(batch_graphs([crystal_graph(atoms, 6) for atoms in variants]))
    torch.testing.assert_close(pred, pred[:1].expand_as(pred), atol=1e-5, rtol=1e-5)


def test_message_passing_depends_on_connectivity_and_distances():
    # Keep the elements, coordination numbers and distances fixed, change adjacency.
    torch.manual_seed(7)
    a = Graph(
        np.array([6, 6, 8, 8]),
        np.array([1, 0, 3, 2]),
        np.arange(4),
        np.full(4, 1.5, dtype=np.float32),
    )
    b = a._replace(src=np.array([2, 3, 0, 1]))
    c = a._replace(distance=a.distance + 0.5)
    batch = batch_graphs([a, b, c])
    model = ElasticNet(6).eval()
    preds = model(batch)
    assert not torch.allclose(preds[0], preds[1])
    assert not torch.allclose(preds[0], preds[2])
    preds.sum().backward()
    for layer in model.layers:
        grad = layer.message.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    control = ElasticNet(6, composition_only=True).eval()(batch)
    torch.testing.assert_close(control, control[:1].expand_as(control))


def test_invalid_crystals(salt):
    salt.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        crystal_graph(salt, 6)
    salt.pbc = True
    with pytest.raises(ValueError, match="without neighbors"):
        crystal_graph(salt, 1)
    salt.positions[0] = salt.positions[1]
    with pytest.raises(ValueError, match="Overlapping"):
        crystal_graph(salt, 6)
