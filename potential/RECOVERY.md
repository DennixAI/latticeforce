# Recovering noisy crystal coordinates

The original energy model sometimes moved atoms away from a known low-force DFT structure while lowering its own predicted energy. The new `--denoise` and `--recover` modes address a specific question. Given a fixed lattice, known atom identities and coordinates corrupted by a small amount of random noise, how close can we get to the original sites?

## Try the original failure case

From the repository root, run

```sh
uv run python -m potential results/potential/mp-1521167/distorted.cif \
  --denoise runs/restored.cif --sigma 0.08
uv run python -m potential results/potential/mp-1521167/distorted.cif \
  --recover runs/combined.cif --sigma 0.08
```

For this Sr₂NbSnO₆ example, the input has 0.139 Å site-matched RMS displacement from the DFT reference. FIRE ends at 0.270 Å. Direct denoising returns a structure 0.025 Å from the reference. The combined mode also selects that structure in this case.

The [saved output](../results/recovery/example.json) distinguishes the two convergence checks. FIRE converged, but the [returned coordinates](../results/recovery/Sr2NbSnO6.cif) still have a maximum predicted force of 0.379 eV/Å. Use `--relax` when you need to minimize the potential. For coordinate restoration, use `--denoise` to predict corrections in a single pass or `--recover` to keep nearby FIRE solutions. All three options preserve the input cell.

## Independent comparison

The [paired benchmark](recovery.py) excludes every formula in the original 100-case exploration. All 1,232 remaining eligible MPtrj test formulas were evaluated once. For each formula the methods received exactly the same noisy input, generated with seed 2027 and σ = 0.08 Å. The metric is site-matched RMS displacement from the DFT reference, after taking minimum images and removing translation. Each structure has equal weight.

| Method | Mean (Å) | Median (Å) | 95th percentile (Å) | Closer than input | Farther than input |
|---|---:|---:|---:|---:|---:|
| Perturbed input | 0.1246 | 0.1261 | 0.1619 | — | — |
| FIRE relaxation | 0.1341 | 0.0395 | 0.6282 | 924 | 308 |
| Reject large FIRE moves and keep the input | 0.0596 | 0.0400 | 0.1578 | 898 | 44 |
| FIRE with denoiser fallback | 0.0383 | **0.0263** | 0.1143 | 1,186 | 46 |
| Direct denoising | **0.0354** | 0.0267 | **0.0894** | **1,226** | **6** |

Direct denoising lowered mean error by 0.0988 Å relative to FIRE. A paired bootstrap with 2,000 resamples of the test formulas gave a 95% interval of 0.0854–0.1119 Å for this reduction. The combined method kept 942 FIRE solutions and selected the denoiser in 290 cases. The control that returns the original input in those 290 cases isolates the effect of rejecting a large move.

![Error distributions and paired recovery outcomes](../results/recovery/performance.png)

[Per-formula measurements](../results/recovery/paired.csv) · [Aggregate metrics and bootstrap intervals](../results/recovery/metrics.json)

The results apply to the stated synthetic perturbations. They do not measure recovery from real diffraction data, stability at temperature or accuracy on larger structural changes. In particular, closeness to the reference and force convergence answer different questions.

## Why the original method can fail

At each reference geometry I computed the lowest eigenvalue of the GNN energy Hessian with respect to the Cartesian positions, holding the unit cell fixed. The Hessian measures local curvature. A negative value means that the model's energy is locally concave along at least one direction. An optimizer following the model's forces can move away from a low-force DFT geometry in that direction.

In the original 100-case exploration, all 24 cases that moved farther away had minimum curvature below −0.1 eV/Å². So did 7 of the 76 that improved. In the independent comparison, FIRE made 295 of 451 structures with curvature below this threshold worse, versus 13 of 781 others. This diagnostic is evaluated at the reference geometry. It cannot be used to select the output at inference time, and it does not establish whether the true DFT structure is dynamically stable.

## How recovery works

1. **Run two models on the same input.** ASE FIRE follows the original interatomic potential at fixed cell. A separate [equivariant denoising GNN](denoise.py) predicts a correction to each atomic position in one pass. Neither method sees the clean positions.
2. **Check the FIRE displacement.** The expected coordinate noise has per-axis standard deviation σ. After removal of the rigid translation, the squared displacement divided by σ², summed over all coordinates, has a chi-square distribution with 3(N−1) degrees of freedom under the independent Gaussian noise assumption. Let q be its 99th percentile. The RMS threshold is σ × √(q/N). At N = 10 and σ = 0.08 Å the threshold is 0.173 Å.
3. **Choose a structure.** Keep FIRE if it converged and moved the atoms by at most this threshold. Otherwise return the denoised coordinates. This is a displacement heuristic. The 99th percentile describes the assumed noise distribution and gives no guarantee that the chosen structure is correct.

The noise scale defaults to 0.08 Å per Cartesian component, with a supported range of 0.025–0.15 Å. Large rearrangements, unknown chemical substitutions, variable cells and defects are outside this experiment. A real distortion can be physically meaningful. The denoiser may erase it.

## Model and training

- The [training code](train_denoiser.py) takes one low-force MPtrj frame per formula, using the [same quality filters](relaxation.py) as the original recovery experiment. There are 24,025 training and 1,341 validation compositions. The denoiser covers 86 elements.
- Each epoch draws a fresh σ uniformly from 0.025 to 0.15 Å for each crystal. Independent Gaussian site noise is centered per crystal. The loss is the mean squared error of the correction divided by σ before squaring. A 6.5 Å neighbor cache covers bonds that move into the 4.5 Å cutoff. Distances and edge membership are recomputed after perturbation.
- Four message-passing blocks propagate 96 scalar and 16 vector channels per atom. Bond directions and vectors from neighboring atoms supply equivariant messages. Learned contractions update the invariant features. A scalar gate combines vectors to produce each correction, and centering prevents rigid drift. The architecture draws on [PaiNN](https://arxiv.org/abs/2102.03150) and the periodic denoising task in [CDVAE](https://arxiv.org/abs/2110.06197).
- The 202,160-parameter model trained from scratch on the M2 Max GPU. AdamW used batches of 192, cosine decay from 0.002 to 0.00005 and seed 2317. Epoch 32 minimized the fixed-noise validation RMS error at 0.0565 Å. [Training history](../results/recovery/history.json) · [Checkpoint](../results/recovery/best.pt)

## Reproduction

The first command is only needed if the MPtrj shards are missing. The last three commands train a new denoiser, rerun the paired evaluation and draw the figure. The original force model remains frozen.

```sh
uv run python -m potential.prepare
uv run python -m potential.train_denoiser --out runs/recovery
uv run python -m potential.recovery --checkpoint runs/recovery/best.pt --out runs/recovery
uv run python -m potential.plot_recovery --results runs/recovery
```
