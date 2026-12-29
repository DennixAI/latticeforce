<img src="assets/icon.svg" width="64" height="64" alt="">

# LatticeForce · Crystal graph neural networks

## Many-body interatomic potential

**[Start with the interactive walkthrough](second-run.html)**. On GitHub, choose **Download raw file** and open the saved HTML in a browser. You can move an atom, replay two crystals and inspect all 100 recovery tests offline.

The [larger experiment](potential/README.md) learns a differentiable energy surface from **1,580,395 DFT frames** across 89 elements. It predicts energies, atomic forces, stress tensors and local magnetic moment magnitudes. Its ASE calculator can relax structures and estimate stiffness from stress derivatives.

```sh
uv sync --locked --python 3.12
uv run python -m potential results/potential/mp-561461/distorted.cif --relax runs/relaxed.cif
```

[Architecture, results and reproduction](potential/README.md) · [GNN implementation](potential/model.py) · [Trained weights](results/potential/best.pt) · [Test metrics](results/potential/metrics.json)

### Recover noisy coordinates

For small random coordinate errors at fixed composition and lattice, use the [denoising GNN](potential/RECOVERY.md). In a test on 1,232 held-out crystals it moved 1,226 closer to the DFT reference. The following example restores a distorted crystal in one pass.

```sh
uv run python -m potential results/potential/mp-1521167/distorted.cif --denoise runs/restored.cif --sigma 0.08
```

Use `--relax` for energy minimization or `--recover` to combine FIRE with the denoiser. The scale σ is the expected noise per coordinate in Å.

## Elastic moduli from crystal graphs

The original experiment below predicts two properties directly using its own model, weights and data split.

Given a periodic crystal, predict two scalar stiffnesses in gigapascals (GPa). **Bulk modulus** measures resistance to uniform compression. **Shear modulus** measures resistance to a change in shape. The targets are Voigt–Reuss–Hill averages computed from density functional theory (DFT) elastic tensors.

This proof of concept includes trained PyTorch weights, two held-out crystals and a reproducible training pipeline. The laptop GPU is optional. Inference runs on CPU without downloading the training set.

## Try two forms of silica

From this directory with [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv sync --locked --python 3.12
uv run python -m entalpic.predict examples/*.cif
```

These are the most open and most compact structures by volume per atom among the 14 held-out SiO₂ entries. Both have the same chemical formula, so the composition-only model returns 83.37 GPa bulk and 54.48 GPa shear for both.

| Matbench row | Volume/atom (Å³) | GNN bulk (GPa) | DFT bulk (GPa) | GNN shear (GPa) | DFT shear (GPa) |
|---|---:|---:|---:|---:|---:|
| [7979](examples/silica-7979.cif) | 17.30 | 57.12 | 134 | 33.12 | 54 |
| [9403](examples/silica-9403.cif) | 11.89 | 53.76 | 103 | 46.78 | 59 |

The GNN distinguishes the two structures but underestimates both bulk moduli substantially. These examples show why aggregate accuracy alone cannot establish reliability for a particular material.

Replace the example paths with your own **ordered, fully occupied, 3D periodic** CIF or POSCAR files. The CLI reads the first structure per file through ASE. Use relaxed structures comparable to the training data. The program rejects unknown training elements, isolated sites and partial occupancies reported by ASE.

```python
from pathlib import Path
from ase.io import read
from entalpic.predict import Predictor

model = Predictor(Path("results/gnn/best.pt"))
bulk_gpa, shear_gpa = model.predict(read("examples/silica-9403.cif"))
```

## Held-out results

On 1,078 crystals from 973 unseen reduced formulas, the GNN lowered mean absolute error (MAE) in log₁₀ space by **18.2% for bulk** and **15.1% for shear** relative to the composition-only model.

| Model | Bulk MAE (dex) | Shear MAE (dex) | Bulk MAE (GPa) | Shear MAE (GPa) |
|---|---:|---:|---:|---:|
| Training median | 0.2872 | 0.2876 | 53.36 | 25.95 |
| Composition only | 0.0881 | 0.1132 | 14.42 | 10.13 |
| **Crystal GNN** | **0.0721** | **0.0961** | **11.34** | **8.29** |

A dex is one unit of base-10 logarithm. GPa errors are calculated separately after converting each prediction and reference back to GPa. Median absolute percentage errors were 8.1% for bulk and 14.4% for shear.

The estimated MAE reductions have paired 95% bootstrap intervals of 0.0094–0.0227 dex for bulk and 0.0099–0.0244 dex for shear. Each of 2,000 replicates resamples test formulas with replacement, keeping their structures together. These intervals describe test sampling variation for these fixed models. They exclude training variation.

![GNN predictions against DFT and validation error by epoch](results/performance.png)

The dashed lines show exact agreement on logarithmic axes. Each point is a test structure. The lower plots show validation errors across training.

**Scope.** This is one custom composition-grouped split. The official Matbench leaderboard uses a different cross-validation protocol. Related chemistries can occur in multiple partitions. Targets are computed values, and the model has no experimental validation. Distance-based messages have no explicit bond angles. Use the predictions for exploration and verify important candidates independently.

[Metrics](results/metrics.json) · [Test predictions in GPa](results/predictions.csv) · [Split membership](results/split.csv) · [GNN training history](results/gnn/history.json) · [Composition training history](results/composition/history.json)

## How the graph works

1. **Periodic neighbors.** Each site becomes a node with a learned 64-dimensional atomic-number embedding. For each center, ASE finds all neighbors inside 6 Å, including periodic copies. Each neighbor image contributes a directed edge. A one-atom simple cubic cell therefore still has six first-neighbor messages. A 6 Å radius covers the widest first-neighbor separation in this dataset (about 5.47 Å).
2. **Distance encoding.** Each edge gets 32 Gaussian features with centers uniformly spaced from 0 to 6 Å. The Gaussian width parameter equals the spacing. A cosine envelope smoothly reduces the message to zero at the cutoff.
3. **Three graph convolutions.** At each layer, concatenate the receiver state, sender state and radial features. Split one learned linear projection into a sigmoid gate and a softplus value. Multiply them elementwise, scale by the envelope and sum incoming messages with PyTorch `index_add_`. Batch-normalize this sum, add the old atom state and apply softplus. Each layer has independent weights.
4. **Crystal readout.** Mean pooling gives an intensive representation that is unchanged by repeating a cell. Two independent MLPs predict standardized log₁₀(K/GPa) and log₁₀(G/GPa). Inference reverses the training-set normalization and exponentiates base 10.

[Graph construction](entalpic/graph.py) and [message passing](entalpic/model.py) use plain ASE and PyTorch. The composition control replaces the graph layers with three residual atomwise MLPs while retaining the same embedding size, pooling and heads. It has 66,178 parameters versus 78,274 for the GNN.

## Reproduce the experiment

```sh
uv run python -m entalpic.data
uv run python -m entalpic.train --out runs/gnn
uv run python -m entalpic.train --composition-only --device cpu --out runs/composition
uv run python -m entalpic.evaluate --results runs
uv run python -m entalpic.plot --results runs
uv run python -m pytest -q
```

The first command downloads the two Matbench v0.1 archives and verifies their SHA-256 hashes against [matminer metadata](https://github.com/hackingmaterials/matminer/blob/main/src/matminer/datasets/dataset_metadata.json). It checks every structure and index for equality across tasks before caching 94,777 atom sites and 5,417,274 directed edges under `data/`. Labels come from [matbench_log_kvrh](https://ml.materialsproject.org/projects/matbench_log_kvrh.json.gz) and [matbench_log_gvrh](https://ml.materialsproject.org/projects/matbench_log_gvrh.json.gz).

Split seed 42 shuffles 9,723 unique reduced formulas in Hill order and partitions them approximately 80/10/10. The resulting 8,789 training, 1,120 validation and 1,078 test structures share no reduced formulas between partitions. All 84 elements appear in training. Each checkpoint minimizes the mean of the two validation log MAEs across 80 epochs. Training uses seed 42, AdamW with initial learning rate 0.003, cosine decay, batches of 128 and equal-weight smooth L1 loss on standardized targets (β = 0.25). The default device is Apple MPS when available, otherwise CPU. Use `--device cpu` to override. Floating-point reductions can vary across runs and hardware.

On the M2 Max the GNN trained in 198 seconds on MPS and selected epoch 75. The CPU control trained in 29 seconds and selected epoch 80. The timings exclude data preparation. The commands above save new weights under `runs/` so the supplied [GNN](results/gnn/best.pt) and [control](results/composition/best.pt) remain available. Pass `--checkpoint runs/gnn/best.pt` to the prediction command to use your own run.

## Research sources

- [Xie & Grossman, 2018, CGCNN](https://doi.org/10.1103/PhysRevLett.120.145301) — periodic multigraphs, gated residual messages from Equation 5 and normalized pooling.
- [Schütt et al., 2017, SchNet](https://arxiv.org/abs/1706.08566) — Gaussian expansion of interatomic distances for rotation-invariant edge inputs.
- [Sanyal et al., 2018, MT-CGCNN](https://arxiv.org/abs/1811.05660) — a shared graph encoder with property-specific heads. This implementation changes the targets and loss and adds a smooth distance cutoff.
- [Dunn et al., 2020, Matbench](https://doi.org/10.1038/s41524-020-00406-3) and [de Jong et al., 2015, Materials Project elasticity data](https://doi.org/10.1038/sdata.2015.9) — dataset curation and DFT elastic properties. The example CIFs are ASE exports of the indicated zero-based Matbench rows.
