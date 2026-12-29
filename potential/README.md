# A many-body crystal potential trained on MPtrj

This model learns an energy surface for periodic inorganic crystals. It predicts the energy of a structure, the force on each atom, the stress on the unit cell and the magnitude of each atom's magnetic moment. Forces can move atoms toward a local energy minimum. Straining the lattice and measuring how stress changes gives an estimate of elastic stiffness.

The [original modulus regressor](../README.md#elastic-moduli-from-crystal-graphs) is a separate experiment. This potential starts from random weights and has **808,610 trainable parameters**. Neither its training loss nor checkpoint selection uses Matbench modulus labels.

For small, random coordinate perturbations, see the [follow-up denoising GNN and paired recovery benchmark](RECOVERY.md).

## Use the trained model

Run the following commands at the repository root. The [checkpoint](../results/potential/best.pt) and a real test case are included, so inference requires no dataset download, cloud account or GPU.

```sh
uv sync --locked --python 3.12
uv run python -m potential results/potential/mp-561461/distorted.cif
uv run python -m potential results/potential/mp-561461/distorted.cif --relax runs/relaxed.cif
uv run python -m potential.elasticity --structure examples/potential/ZrN.cif
```

The first command after setup returns JSON in eV, eV/Å, GPa and μB. The relaxation uses ASE FIRE with fixed lattice vectors. It reports whether the maximum force fell below 0.03 eV/Å within 150 steps. The stiffness command applies positive and negative strains to the input cell and reports a symmetric 6 × 6 tensor. Use a near-equilibrium geometry for that calculation.

The same [ASE calculator](calculator.py) can be used from Python.

```python
from ase.io import read
from potential.calculator import CrystalCalculator

atoms = read("results/potential/mp-561461/distorted.cif")
atoms.calc = CrystalCalculator()
energy = atoms.get_potential_energy()  # eV for the entire cell
forces = atoms.get_forces()  # eV/Å, one row per atom
stress = atoms.get_stress(voigt=False)  # ASE units of eV/Å³
moments = atoms.calc.get_property("moment_magnitudes", atoms)
```

Use ordered 3D periodic structures containing elements seen in training. The CLI reads the first structure per file. Magnetic outputs are unsigned magnitudes. Energies follow the Materials Project correction convention and include fitted elemental reference energies. Do not mix them with energies from a different reference scheme.

## Results

Both models ran for 12 epochs on Modal. The GNN used an H100 for 28 min 43 s and the radial pair model used an A100 for 6 min 56 s, including GPU data loading and scoring. Epoch 12 gave the lowest weighted validation MAE for each. The saved checkpoints were independently rescored on the M2 Max CPU over all 78,929 test frames. The [GNN replay](../results/potential/cpu_validation.json) and [pair replay](../results/potential/pair/cpu_validation.json) matched the GPU MAEs to within 0.00001 in their native units.

### Errors on 5,039 unseen compositions

Each cell below is a mean absolute error. The reference column uses a training-only fit of elemental energies and zero for the other three outputs. Zero is a useful control because many frames are close to equilibrium.

| Target | Reference | Learned pair potential | Many-body GNN |
|---|---:|---:|---:|
| Energy (meV/atom) | 523.2 | 191.7 | **28.8** |
| Force component (eV/Å) | 0.1623 | 0.1913 | **0.0741** |
| Stress component (GPa) | 0.7328 | 1.1018 | **0.3826** |
| Moment magnitude (μB) | 0.2342 | 0.1053 | **0.0267** |

The pair model improved energy estimates but did worse than the zero predictor on forces and stress. Among 21,356 frames where the mean absolute DFT force component exceeded 0.1 eV/Å, the GNN had a frame-averaged error of 0.112 eV/Å versus 0.397 for zero forces. The global table weights force components equally, while this subset weights frames equally.

[GNN metrics](../results/potential/metrics.json) · [Pair metrics](../results/potential/pair/metrics.json) · [Training history](../results/potential/history.json) · [Test predictions and per-frame errors](../results/potential/test.npz)

![Validation errors, held-out trajectory energy changes and recovery of 100 perturbed crystals](../results/potential/performance.png)

### Does the energy change correctly as atoms move?

Across 7,054 held-out calculation tasks with at least two recorded frames, the GNN predicted the energy difference between the earliest and latest available structures with **17.7 meV/atom MAE**. The pair model scored 89.5 and a constant per-composition energy scored 98.0. On the 4,119 tasks whose DFT energy changed by at least 10 meV/atom, the GNN error was 29.2 meV/atom. This evaluates changes along existing DFT trajectories. The model did not generate these trajectories.

[Endpoint pairs](../results/potential/trajectories.csv) · [Error distribution](../results/potential/trajectories.json)

### Can the forces recover a crystal structure?

The experiment starts with one low-force reference per eligible test formula. Each has 4–24 atoms, maximum DFT force below 0.02 eV/Å and maximum absolute stress component below 1 GPa. Seed 2026 selects 100 of the 1,332 eligible formulas, then applies Gaussian perturbations with 0.08 Å standard deviation per Cartesian coordinate and removes the translation. A fixed-cell FIRE optimization moves the atoms using only GNN forces.

**76 of 100 crystals moved closer to their DFT reference.** All met the optimizer's force criterion. Median site-matched RMS displacement dropped from 0.127 Å to 0.033 Å. Large failures raised the mean from 0.128 Å to 0.150 Å, with a worst final displacement of 1.073 Å. Displacements use the minimum image and subtract the mean translation. Structures can have multiple minima, so the distance to one reference is a recovery diagnostic.

The first two sampled cases are included. [Sr₂NbSnO₆](../results/potential/mp-1521167/distorted.cif) moved from 0.139 to 0.270 Å from its reference. [Cs₂KMnF₆](../results/potential/mp-561461/distorted.cif) moved from 0.161 to 0.078 Å. The example command uses the latter.

[All 100 outcomes](../results/potential/relaxation.csv) · [Summary](../results/potential/relaxation.json)

### Elastic response without fitting modulus labels

The [stiffness calculation](elasticity.py) differentiates predicted stress by central differences at ±0.3% strain in each Voigt component, keeping fractional positions fixed. It symmetrizes the matrix and calculates Voigt–Reuss–Hill averages only for positive-definite tensors. The comparator uses all two-site rock-salt primitive cells in the Matbench elasticity data that pass the test-formula rule and geometric tolerances in the script.

Across [10 such crystals](../results/potential/elasticity.csv), bulk and shear MAEs were 19.3 and 26.3 GPa. For [ZrN](../examples/potential/ZrN.cif), exported from Matbench row 3361, the predicted bulk modulus was 244 GPa versus 247 from DFT. Shear was 62.5 versus 142 GPa. This small, clamped-ion check exposes the sensitivity of second derivatives to model error and residual stress. The official Matbench leaderboard uses a different evaluation protocol.

## What the network computes

[The model](model.py) uses a periodic multigraph with a 4.5 Å cutoff. Distinct lattice images remain distinct neighbors, including images of the central atom. The storage format saves one orientation of each pair. The GNN evaluates both directions.

For a pair with displacement **d** = **r**ⱼ + **S** **A** − **r**ᵢ, **S** is the integer image shift and **A** is the lattice matrix. The radial filters use 16 sine functions divided by distance, multiplied by a quintic envelope that goes smoothly to zero at the cutoff. The atom states start as 192-dimensional embeddings of atomic number.

Each of three residual message-passing layers learns distance-dependent weights from its radial filter and the sender's current state. Each receiver sums three types of messages.

| Channels | Geometric factor | Information carried |
|---|---|---|
| 64 scalar | 1 | Chemical coordination |
| 24 vector | Unit direction **u** | Directional imbalance |
| 8 rank-two | **u** ⊗ **u** − **I**/3 | Angular anisotropy |

The vector and tensor sums transform with the crystal. Learned channel mixing and inner products turn them into rotation-invariant inputs to the atom update. For example, squaring a sum of weighted bond directions includes terms proportional to cos(θ) for pairs of neighbors. The tensor contraction captures cos²(θ) − 1/3. These operations represent three-body information without explicitly listing every triplet. Repeating the updates propagates information beyond one neighbor shell.

A scalar readout contributes an energy per site. The total is the sum of those energies, including the elemental references. PyTorch differentiates that sum once with respect to the stored displacement vectors. The chain rule gives the two mechanical outputs.

- **Forces** use equal and opposite endpoint contributions from each displacement gradient. This construction conserves total force and makes forces consistent with the energy.
- **Stress** uses the symmetrized sum of displacement–gradient outer products divided by cell volume. It includes periodic self-images, which contribute to stress even when their net atomic force vanishes.

Training through forces and stress differentiates through that first derivative. A separate atomwise head estimates absolute magnetic moments. Unlabeled magnetic sites contribute zero weight to the loss.

## Data and experiment design

The source is [Materials Project Trajectory v2](https://doi.org/10.6084/m9.figshare.23713842.v2), the 2022.9 release used for CHGNet. The 12.19 GB archive contains static calculations and sampled relaxation frames from GGA and GGA+U calculations. The [preprocessor](prepare.py) verifies the upstream checksum and builds 182 graph shards. It reads corrected energy per atom, atomic forces, raw VASP stress multiplied by −0.1 to convert kbar to tensile-positive GPa, and absolute moments. Relaxed endpoint labels, band gaps and material IDs never enter the GNN.

| Partition | Materials | Reduced formulas | Frames | Atomic sites | Directed edges |
|---|---:|---:|---:|---:|---:|
| Training | 131,534 | 90,379 | 1,423,568 | 44,545,980 | 1,138,347,106 |
| Validation | 7,149 | 4,909 | 77,898 | 2,388,618 | 61,510,068 |
| Test | 7,240 | 5,039 | 78,929 | 2,361,062 | 60,675,396 |
| **Total** | **145,923** | **100,327** | **1,580,395** | **49,295,660** | **1,260,532,570** |

The split hashes reduced stoichiometry into 90/5/5 buckets. The sole elemental neon trajectory stays in training to cover all 89 elements. The [audit](../results/potential/audit.json) checks every frame for overlap in both material ID and reduced formula. All steps and polymorphs of a composition share a partition. Frames within a trajectory remain correlated. The 846 frames without edges inside the cutoff are retained. For these the model can only learn isolated-site energies and moments, with zero forces and stress.

Training fits a linear composition reference on the training partition, then optimizes residuals with AdamW. Both the GNN and the pair potential use seed 2026, batches of 256 frames, a peak learning rate of 0.001, 800 warmup updates, cosine decay, gradient clipping at norm 2 and exponential moving averages. Validation selects the epoch with the lowest weighted sum of MAEs. The shared smooth L1 objectives have the following settings.

| Target | Loss weight | Transition scale | Averaging |
|---|---:|---:|---|
| Energy | 1 | 0.05 eV/atom | Per frame |
| Force | 1 | 0.1 eV/Å | Per Cartesian component |
| Stress | 0.06 | 1 GPa | All nine tensor entries |
| Moment magnitude | 0.1 | 0.1 μB | Labeled sites only |

The [pair baseline](../results/potential/pair/best.pt) learns a 16-coefficient radial potential for each unordered element pair and per-element offsets and moments. It uses the same periodic graph, cutoff, reference fit and derivative identities. Its total energy has no environment-dependent messages or angular terms. This is a comparison of complete models with differing capacities.

## Reproduce the run

The default archive and shards live under the ignored `data/mptrj/` folder. Allow roughly 14 GB of disk space. The complete GPU run caches all graphs in memory. A single-shard smoke test is available for a CPU.

```sh
uv run python -m potential.prepare
uv run python -m potential.audit
uv run python -m potential.train --smoke --device cpu --epochs 1 --out runs/smoke
uv run python -m potential.evaluate
uv run pytest -q
```

The evaluation command replays all test frames locally against the included weights. The smoke run exercises the code on one shard and has no benchmark significance. Full training with a local CUDA GPU uses the following commands.

```sh
uv run python -m potential.train --device cuda --out runs/full
uv run python -m potential.train --device cuda --pair-only --out runs/full/pair
```

The optional [Modal runner](cloud.py) requires a configured Modal account and incurs cloud charges. It sends the public graph shards and Python source to the selected workspace. Use a fresh volume name for an independent run. The two jobs write distinct checkpoints and return the artifacts locally.

```sh
export MPTRJ_VOLUME=entalpic-mptrj-reproduction
uv run --with modal==1.7.1 modal run -m potential.cloud --upload --output runs/full
uv run --with modal==1.7.1 modal run -m potential.cloud --pair-only --output runs/full/pair
```

After training, the following commands reproduce the downstream experiments. The elastic benchmark also downloads the two small Matbench archives if missing.

```sh
uv run python -m potential.trajectories --results runs/full
uv run python -m potential.relaxation --checkpoint runs/full/best.pt --out runs/full
uv run python -m potential.elasticity --checkpoint runs/full/best.pt --benchmark runs/full/elasticity.csv
uv run python -m potential.plot --results runs/full
```

GPU training used PyTorch 2.8 with CUDA 12.8 and TF32 matrix multiplication. The ASE calculator uses double precision on CPU. Device-specific reductions and arithmetic can produce small differences. The archived runs report actual elapsed times and peak GPU allocations in their metrics files.

## Research basis

- [Schütt, Unke & Gastegger, PaiNN (2021)](https://arxiv.org/abs/2102.03150), equations 7–10. Continuous radial filters, directional messages and invariant vector contractions inspired the interaction block. Here only scalar atom states persist between layers.
- [Batatia et al., MACE (2022)](https://arxiv.org/abs/2206.07697). Products of neighbor sums supply many-body features. This implementation uses Cartesian vectors and symmetric traceless tensors up to rank two, with direct contractions in place of a general tensor-product library.
- [Deng et al., CHGNet (2023)](https://doi.org/10.1038/s42256-023-00716-3), equations 6–8. Multitask supervision, elemental references, energy derivatives and magnetic labels informed the training procedure. No CHGNet weights are used.
- [Dunn et al., Matbench (2020)](https://doi.org/10.1038/s41524-020-00406-3) and [de Jong et al., elastic properties (2015)](https://doi.org/10.1038/sdata.2015.9). Sources for the downstream stiffness comparison.

## Limits

The potential has no explicit long-range electrostatics, dispersion, charge state, spin orientation or short-range repulsive prior. Far from the training geometries it can predict spurious minima or unphysical forces. A converged optimization only indicates a small model force. The labels are computed, and no experimental measurements were used for validation. Check proposed materials and structures with independent calculations before relying on them.
