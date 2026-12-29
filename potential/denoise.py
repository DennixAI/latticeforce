"""Predict a one-step correction for small random displacements of periodic sites."""

from dataclasses import dataclass
from pathlib import Path

import torch
from ase import Atoms
from torch import nn

from .calculator import graph_from_atoms
from .model import Graph, scatter

DENOISER = Path(__file__).resolve().parents[1] / "results/recovery/best.pt"


def center(values, g):
    mean = scatter(values, g.owner, len(g.size)) / g.size[:, None]
    return values - mean[g.owner]


class VectorBlock(nn.Module):
    """PaiNN-style scalar, directional and transported vector messages."""

    def __init__(self, width, channels, basis):
        super().__init__()
        self.channels = channels
        self.sender = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4 * channels)
        )
        self.filter = nn.Linear(basis, 4 * channels, bias=False)
        self.mix = nn.Linear(channels, 2 * channels, bias=False)
        self.update = nn.Sequential(
            nn.Linear(width + 3 * channels, width), nn.SiLU(), nn.Linear(width, width + channels)
        )

    def forward(self, h, v, src, dst, radial, unit):
        c = self.channels
        weights = self.sender(h).index_select(0, src) * self.filter(radial).repeat(2, 1)
        scalar, direction, transport = weights.split((2 * c, c, c), dim=1)
        vector = (
            unit[:, :, None] * direction[:, None, :]
            + v.index_select(0, src) * transport[:, None, :]
        )
        msg = scatter(torch.cat((scalar, vector.flatten(1)), dim=1), dst, len(h)) * 0.5
        v = v + msg[:, 2 * c :].reshape(-1, 3, c)
        a, b = self.mix(v).chunk(2, dim=-1)
        inv = (a * b).sum(1)
        update = self.update(torch.cat((h, msg[:, : 2 * c], inv), dim=1))
        dh, gate = update.split((h.shape[1], c), dim=1)
        return h + dh, v + a * gate.tanh()[:, None, :]


class Denoiser(nn.Module):
    """The target is (clean - noisy) / sigma. No energy or force labels are inputs."""

    def __init__(self, width=96, channels=16, depth=4, basis=24, cutoff=4.5):
        super().__init__()
        self.config = {
            "width": width,
            "channels": channels,
            "depth": depth,
            "basis": basis,
            "cutoff": cutoff,
        }
        self.cutoff = cutoff
        self.embedding = nn.Embedding(119, width)
        self.noise = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("centers", torch.linspace(0.8, cutoff, basis))
        self.layers = nn.ModuleList(VectorBlock(width, channels, basis) for _ in range(depth))
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, channels)
        )

    def forward(self, g: Graph, sigma):
        r = g.displacement.norm(dim=1, keepdim=True).clamp_min(1e-7)
        direction = g.displacement / r
        unit = torch.cat((direction, -direction))
        x = (r / self.cutoff).clamp(max=1)
        taper = (1 - x) ** 2 * (1 + 2 * x)
        radial = torch.exp(-((r - self.centers) / 0.22).square()) * taper
        src = torch.cat((g.j, g.i))
        dst = torch.cat((g.i, g.j))
        h = self.embedding(g.z) + self.noise((sigma[:, None] / 0.08).log())[g.owner]
        v = h.new_zeros((len(h), 3, self.config["channels"]))
        for layer in self.layers:
            h, v = layer(h, v, src, dst, radial, unit)
        return center((v * self.head(h)[:, None, :]).sum(2), g)


class SiteRecovery:
    def __init__(self, path=DENOISER):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.model = Denoiser(**saved["config"])
        self.model.load_state_dict(saved["state"])
        self.model.double().eval()
        self.elements = set(saved["elements"])

    @torch.inference_mode()
    def correct(self, atoms, sigma=0.08):
        if not 0.025 <= sigma <= 0.15:
            raise ValueError("Noise scale must be between 0.025 and 0.15 Å")
        if not set(atoms.numbers).issubset(self.elements):
            raise ValueError("Element absent from denoiser training")
        g = graph_from_atoms(atoms, self.model.cutoff)
        if not len(g.i):
            raise ValueError("No neighbors within the denoiser cutoff")
        result = atoms.copy()
        delta = self.model(g, torch.tensor([sigma], dtype=g.displacement.dtype))
        result.positions += sigma * delta.numpy()
        return result


def movement_limit(n, sigma):
    """99th percentile RMS motion under centered isotropic Gaussian coordinate noise."""
    from math import sqrt

    from scipy.stats import chi2

    if n < 2 or not 0.025 <= sigma <= 0.15:
        raise ValueError("Recovery requires at least two atoms and 0.025 ≤ sigma ≤ 0.15 Å")
    return sigma * sqrt(chi2.ppf(0.99, 3 * (n - 1)) / n)


@dataclass
class Recovery:
    fire: Atoms
    denoised: Atoms
    decision: dict

    @property
    def selected(self):
        return self.fire if self.decision["selected"] == "fire" else self.denoised


def recover(atoms, calculator, denoiser, sigma=0.08, steps=150, fmax=0.03):
    """Accept a nearby FIRE solution or return the single-pass coordinate prediction.

    The decision uses only the noisy input, optimizer status and assumed noise level.
    No DFT reference or Hessian is available to this routine.
    """
    from ase.optimize import FIRE

    from .relaxation import rmsd

    limit = movement_limit(len(atoms), sigma)
    direct = denoiser.correct(atoms, sigma)
    relaxed = atoms.copy()
    relaxed.calc = calculator
    opt = FIRE(relaxed, logfile=None, maxstep=0.08)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    movement = rmsd(atoms, relaxed)
    accept = converged and movement <= limit
    decision = {
        "selected": "fire" if accept else "denoiser",
        "sigma_A": sigma,
        "fire_converged": converged,
        "fire_steps": opt.nsteps,
        "fire_movement_A": movement,
        "movement_limit_A": limit,
    }
    return Recovery(relaxed, direct, decision)
