"""Many-body periodic GNN with conservative forces and cell derivatives."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EV_A3_TO_GPA = 160.21766208


class Graph(NamedTuple):
    z: Tensor  # atomic numbers
    owner: Tensor  # structure index per node
    size: Tensor  # atoms per structure
    volume: Tensor  # Angstrom cubed per structure
    i: Tensor  # first endpoint of each undirected periodic pair
    j: Tensor  # second endpoint
    displacement: Tensor  # r_j + image @ cell - r_i, in Angstrom


class Prediction(NamedTuple):
    energy: Tensor  # eV per atom
    force: Tensor  # eV / Angstrom
    stress: Tensor  # GPa, tensile positive
    mag: Tensor  # absolute local moment, Bohr magnetons


def scatter(values, index, length):
    return values.new_zeros((length, *values.shape[1:])).index_add_(0, index, values)


def quadrupole(unit: Tensor) -> Tensor:
    """Symmetric traceless u⊗u - I/3 with a norm-preserving six-component layout."""
    x, y, z = unit.unbind(1)
    return torch.stack(
        (
            x * x - 1 / 3,
            y * y - 1 / 3,
            z * z - 1 / 3,
            math.sqrt(2) * x * y,
            math.sqrt(2) * x * z,
            math.sqrt(2) * y * z,
        ),
        dim=1,
    )


class Interaction(nn.Module):
    """Factorized equivariant messages. Contract vector and rank-two moments at nodes."""

    def __init__(self, width: int, basis: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.sender = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 96))
        self.filter = nn.Linear(basis, 96, bias=False)
        self.update = nn.Sequential(
            nn.Linear(width + 96, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )
        self.vector_mix = nn.Linear(24, 24, bias=False)
        self.tensor_mix = nn.Linear(8, 8, bias=False)

    def forward(self, h, src, dst, radial, unit, quad):
        x = self.norm(h)
        # Each pair supplies two messages. Radial filters are even under reversal.
        weights = self.filter(radial).repeat(2, 1) * self.sender(x).index_select(0, src)
        s, v, t = weights.split((64, 24, 8), dim=1)
        vector = v[:, None, :] * unit[:, :, None]
        tensor = t[:, None, :] * quad[:, :, None]
        messages = torch.cat((s, vector.flatten(1), tensor.flatten(1)), dim=1)
        pooled = scatter(messages, dst, len(h)) * 0.5
        a, b, c = pooled.split((64, 72, 48), dim=1)
        b = b.reshape(-1, 3, 24)
        c = c.reshape(-1, 6, 8)
        # Cross-channel inner products encode triplets without enumerating them.
        invariants = torch.cat(
            (x, a, (b * self.vector_mix(b)).sum(1), (c * self.tensor_mix(c)).sum(1)), dim=1
        )
        return h + self.update(invariants)


class EnergyModel(nn.Module):
    """Common smooth radial basis and conservative derivatives for both models."""

    def __init__(self, basis, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("reference", torch.zeros(119))
        self.register_buffer("frequency", torch.arange(1, basis + 1) * math.pi / cutoff)

    def radial(self, r):
        # Smooth quintic envelope goes to zero together with its first two derivatives.
        x = (r / self.cutoff).clamp(max=1)
        envelope = (1 - x) ** 3 * (1 + 3 * x + 6 * x * x)
        return torch.sin(self.frequency * r) / r * envelope

    @torch.enable_grad()
    def forward(self, g: Graph, *, derivatives=True) -> Prediction:
        # A single derivative per undirected pair accounts for both message directions.
        # The edge fan-out below applies the chain rule for atomic motion and strain.
        delta = g.displacement.detach().requires_grad_(True)
        atomic, mag = self.atomic(g, delta)
        (grad,) = torch.autograd.grad(atomic.sum(), delta, create_graph=derivatives)
        forces = scatter(grad, g.i, len(g.z)) - scatter(grad, g.j, len(g.z))
        virial = delta[:, :, None] * grad[:, None, :]
        tensor = scatter(virial, g.owner[g.i], len(g.size))
        stress = (tensor + tensor.transpose(1, 2)) * (0.5 * EV_A3_TO_GPA / g.volume[:, None, None])
        prediction = Prediction(scatter(atomic, g.owner, len(g.size)) / g.size, forces, stress, mag)
        if not derivatives:
            return Prediction(*(x.detach() for x in prediction))
        return prediction


class PairPotential(EnergyModel):
    """Learn a radial interaction for each unordered element pair, with no angular terms."""

    def __init__(self, basis=16, cutoff=4.5):
        super().__init__(basis, cutoff)
        self.config = {"basis": basis, "cutoff": cutoff, "pair_only": True}
        self.coefficients = nn.Parameter(torch.zeros(119 * 120 // 2, basis))
        self.offset = nn.Parameter(torch.zeros(119))
        self.moment = nn.Parameter(torch.zeros(119))

    def atomic(self, g, delta):
        r = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(1e-7)
        a, b = g.z[g.i], g.z[g.j]
        high = torch.maximum(a, b)
        key = high * (high + 1) // 2 + torch.minimum(a, b)
        pair_energy = (self.coefficients.index_select(0, key) * self.radial(r)).sum(1)
        # Each pair contributes exactly once to total energy.
        energy = self.reference[g.z] + self.offset[g.z] + scatter(pair_energy, g.i, len(g.z))
        moment = self.moment[g.z]
        return energy, moment if self.training else moment.clamp_min(0)


class Potential(EnergyModel):
    def __init__(self, width=192, depth=3, basis=16, cutoff=4.5):
        super().__init__(basis, cutoff)
        self.config = {"width": width, "depth": depth, "basis": basis, "cutoff": cutoff}
        self.embedding = nn.Embedding(119, width)
        self.layers = nn.ModuleList(Interaction(width, basis) for _ in range(depth))
        self.readout = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.moment = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)
        )

    def atomic(self, g: Graph, delta: Tensor):
        r = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(1e-7)
        unit = delta / r
        quad = quadrupole(unit).repeat(2, 1)
        unit = torch.cat((unit, -unit))
        src = torch.cat((g.j, g.i))
        dst = torch.cat((g.i, g.j))
        radial = self.radial(r)
        h = self.embedding(g.z)
        for layer in self.layers:
            h = layer(h, src, dst, radial, unit, quad)
        residual = self.readout(h).squeeze(1)
        mag = F.softplus(self.moment(h).squeeze(1) - 2)
        return residual + self.reference[g.z], mag
