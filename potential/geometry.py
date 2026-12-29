"""One orientation per bond of the infinite periodic graph."""

import numpy as np
from matscipy.neighbours import neighbour_list


def periodic_pairs(positions, cell, cutoff):
    i, j, shift = neighbour_list(
        "ijS", positions=positions, cell=cell, pbc=np.ones(3, bool), cutoff=cutoff
    )
    # A self-image is paired with its opposite lattice translation.
    x, y, z = shift.T
    positive = (x > 0) | ((x == 0) & ((y > 0) | ((y == 0) & (z > 0))))
    keep = (i < j) | ((i == j) & positive)
    if 2 * keep.sum() != len(i):
        raise ValueError("Periodic neighbors are missing reverse edges")
    return i[keep], j[keep], shift[keep]
