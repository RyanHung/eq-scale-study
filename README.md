# QM9 equivariance and compute scaling

This repository extends the original E(n) Equivariant Graph Neural Networks
implementation with QM9 rotation experiments, matched-step and matched-FLOP
sweeps, and additional model comparisons. For the original implementation,
experiments, and usage examples, see the [upstream EGNN README](https://github.com/vgsatorras/egnn/blob/main/README.md).

## Installation

Run these commands from the repository root. Use Python 3.10 or newer for the
environment below. **GotenNet 1.1.2 requires Python 3.10 or newer.**

| Workflow or model | Python packages |
|---|---|
| QM9 training and checkpoint evaluation | `torch`, `numpy` |
| Sweep aggregation and plots | `matplotlib` |
| EGNN, raw GNN, raw transformer, PaiNN, and Uni-EGNN | Base packages above |
| GATr | Upstream `gatr`, `einops`, `opt_einsum` |
| GotenNet | `gotennet==1.1.2`, `omegaconf`, `pytorch-lightning`, `scipy`, and matching `torch-cluster`, `torch-scatter`, and `torch-sparse` wheels. Pip installs `torch-geometric`, `e3nn`, and `ase` through GotenNet. |

The default rotation sweep includes GATr. The explicit four-model sweep
(`--arms egnn painn gotennet uni-egnn`) needs the base packages and GotenNet
dependencies.

### Base environment

The commands use PyTorch 2.8.0 as an example with matching GotenNet extension
wheels for Linux x86-64. Set `TORCH_BUILD=cu128` for CUDA 12.8 or
`TORCH_BUILD=cpu` for a CPU-only environment. For other PyTorch builds, check
the [PyTorch install matrix](https://pytorch.org/get-started/previous-versions/)
and the [PyG wheel index](https://data.pyg.org/whl/) before installing.

```bash
python3.10 -m venv .venv-qm9
source .venv-qm9/bin/activate
python -m pip install --upgrade pip
python -m pip install 'typing-extensions>=4.10' numpy matplotlib

TORCH_BUILD=cu128
python -m pip install --index-url "https://download.pytorch.org/whl/${TORCH_BUILD}" \
  "torch==2.8.0+${TORCH_BUILD}"
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

### GATr

Install the upstream package with `--no-deps` to preserve the environment's
PyTorch and NumPy versions. The QM9 wrapper uses PyTorch attention with a
tensor mask and supplies the xFormers names needed at import time. Test
through the wrapper so its compatibility handling runs.

```bash
python -m pip install einops opt_einsum
python -m pip install --no-deps \
  'git+https://github.com/Qualcomm-AI-research/geometric-algebra-transformer'
python -c "from qm9.transformers import GATrQM9; GATrQM9(15, 0, 32, n_layers=1, n_heads=4); print('GATr OK')"
```

### GotenNet

Use the same `TORCH_BUILD` value as in the base setup. The three compiled
extensions must match both the PyTorch release and the CPU or CUDA build.
GotenNet 1.1.2 imports OmegaConf and PyTorch Lightning even when using only
its standalone backbone. [GotenNet package requirements](https://pypi.org/project/gotennet/1.1.2/)

```bash
python -m pip install --no-index --only-binary=:all: --no-deps \
  --find-links "https://data.pyg.org/whl/torch-2.8.0+${TORCH_BUILD}.html" \
  "torch-cluster==1.6.3+pt28${TORCH_BUILD}" \
  "torch-scatter==2.1.2+pt28${TORCH_BUILD}" \
  "torch-sparse==0.6.18+pt28${TORCH_BUILD}"
python -m pip install scipy gotennet==1.1.2 omegaconf 'pytorch-lightning>=2.5,<3'
python -X faulthandler -c 'import torch_cluster, torch_scatter, torch_sparse; from qm9.gotennet import GotenNetQM9; GotenNetQM9(16, 2)'
```

If matching wheels are unavailable and the cluster has a compatible build
toolchain, build the extensions against the installed PyTorch with
`python -m pip install --no-build-isolation torch-cluster torch-scatter torch-sparse`.

The constructor check above runs on CPU. For GPU runs, repeat it with
`GotenNetQM9(16, 2, device="cuda")` from a terminal with GPU access. For CPU sweeps, pass
`--no-cuda` when generating the manifest.

## QM9 rotation augmentation

The default rotation-augmentation sweep compares six arms. PaiNN, GotenNet,
and Uni-EGNN are available as additional benchmark arms.

| Arm | Model | Symmetry |
|---|---|---|
| `egnn` | `--model egnn` | Invariant by construction (distances only) |
| `raw` | `--model raw` | None: centered Cartesian coordinates and relative vectors |
| `aug` | `--model raw --rotation-aug` | Learned from rotated training data |
| `transformer` | `--model transformer` | None: tokens are atom features plus centered xyz |
| `transformer_aug` | `--model transformer --rotation-aug` | Learned from rotated training data |
| `gatr` | `--model gatr` | E(3)-equivariant Geometric Algebra Transformer |

Augmented arms draw a fresh proper rotation for each molecule at each training
presentation. Validation uses the centered stored orientations. Cached splits
default to `qm9/temp/qm9/{train,valid,test}.npz`. Pass `--data-dir` to use a
different parent directory for `qm9`.

The transformers share the GNNs' width (`--nf`), depth (`--n_layers`) and
masked-sum readout. `--n_heads` (default 8) sets their attention heads, and
`--nf` must be a multiple of it. The raw transformer uses pre-norm blocks with a
4× feed-forward width. GATr embeds each centered atom position as a projective
point in one multivector channel, with `--nf / 8` hidden multivector channels
and `--nf` scalar channels. Padded atoms are masked out of attention in both.

The default target is `alpha`. All six arms also accept `mu`, `r2`, `homo`,
`lumo`, `gap`, `zpve`, `U0`, `U`, `H`, `G`, `Cv`, `A`, `B`, and `C`
through `--property`.

Run the CPU smoke tests and evaluate their final checkpoints:

```bash
common=(--property alpha --train-size 16 --batch_size 8 --nf 8 --n_layers 1
        --max-steps 3 --eval-steps 1 2 --no-cuda --outf /tmp/qm9-rotation-check)
python -u main_qm9.py "${common[@]}" --exp_name egnn
python -u main_qm9.py "${common[@]}" --exp_name raw --model raw
python -u main_qm9.py "${common[@]}" --exp_name augmented --model raw --rotation-aug
python -u main_qm9.py "${common[@]}" --exp_name transformer --model transformer
python -u main_qm9.py "${common[@]}" --exp_name transformer_aug --model transformer --rotation-aug
python -u main_qm9.py "${common[@]}" --exp_name gatr --model gatr
python -u evaluate_qm9.py --no-cuda --batch-size 8 --test-size 32 \
  /tmp/qm9-rotation-check/{egnn,raw,augmented,transformer,transformer_aug,gatr}/step_3.pt
```

### Matched-step α sweep

Run from the repository root with the Python environment for QM9 active.
Manifest generation expects the three prepared QM9 split files. The manifest
records their SHA-256 fingerprints, and each run checks them before using
the data. Pass `--data-dir` to the generator if the splits live outside the
default directory.

Generate and inspect the six-job pilot. The pilot uses 5,000 molecules,
seed 1, and validation every 1,000 steps by default. Run it in
`train-only` mode and review validation MAE versus steps and training time
before settling on the full sweep budgets.

```bash
python sweep_qm9.py generate sweeps/pilot.jsonl --pilot --output sweeps/pilot-runs --dry-run
head -n 1 sweeps/pilot.jsonl

manifest=sweeps/pilot.jsonl
for ((row=0; row<$(wc -l < "$manifest"); row++)); do
  python sweep_qm9.py run "$manifest" --row "$row" --mode train-only || break
done

MPLBACKEND=Agg python aggregate_qm9.py sweeps/pilot.jsonl \
  --output sweeps/pilot-summary --validation-only
```

The defaults for the full sweep are 1,000, 5,000, 20,000, and 100,000 molecules,
seeds 1–3, and 2,000- and 10,000-step checkpoints, for all six arms. 100,000 is
the whole training split, so its three seeds share the same molecules and differ
only in initialization, batch order, and augmentation. Each of the 72 jobs
trains once with the same cosine schedule horizon and evaluates both exact
checkpoints, for 144 evaluations. Set `--sizes`, `--seeds`, `--steps`, or
`--arms` on the generator to override the matrix. For example, `--arms egnn
raw aug` gives the 36-job GNN sweep. The largest checkpoint step sets the
schedule horizon. Use a separate manifest and output root for changed budgets.
The examples run manifest rows in order and stop the loop on the first failed row.

```bash
python sweep_qm9.py generate sweeps/full.jsonl --output sweeps/full-runs --dry-run
manifest=sweeps/full.jsonl
for ((row=0; row<$(wc -l < "$manifest"); row++)); do
  python sweep_qm9.py run "$manifest" --row "$row" || break
done
```

Rerun a failed row by passing its zero-based index. A rerun reuses
complete training artifacts and evaluates any missing diagnostics. If budget
checkpoints are missing, it restarts training from step zero. Existing
checkpoints from the manifest can also be evaluated with `eval-only`. A
configuration mismatch reports an error and calls for a separate output root.

```bash
python sweep_qm9.py run sweeps/full.jsonl --row 7

python sweep_qm9.py run sweeps/full.jsonl --row 7 --mode eval-only

MPLBACKEND=Agg python aggregate_qm9.py sweeps/full.jsonl --output sweeps/full-summary
```

`results.csv` has one row per planned checkpoint and a status for missing,
incomplete, or incompatible results. `paired_differences.csv` and
`paired_means.csv` use only shared seeds at each size and step. Positive
raw-minus-augmented MAE means augmentation helped. Positive
augmented-minus-EGNN MAE is the remaining gap. The transformer family has the
matching raw-minus-augmented and augmented-minus-GATr comparisons. The PNGs show individual seeds
and means for primary stored-orientation MAE, companion rotated MAE, paired
differences, and separate log-scale drift and sensitivity views. Aggregation
requires Matplotlib. Keep the earlier 100-epoch, full-data runs in their
original directories and use the sweep manifest for these summaries.

`run.json` records the configuration, original training split row indices,
normalization statistics, and trainable parameter count. `metrics.json` records
validation MAE, optimizer steps, examples processed, and training time including
dataset and batch loading and augmentation. Timing excludes validation,
checkpoint writing, and diagnostics. The sweep evaluates `step_<N>.pt`; the
trainer also maintains `best.pt` by validation MAE. The evaluator writes
`diagnostics.jsonl` per sweep job through the runner. It uses the
full fixed test split by default and shares the same seeded proper rotations
across checkpoints. It reads the target from each checkpoint and reports stored
and rotated MAE and prediction drift in that target's units. It reports the RMS
angle derivative across molecules and Cartesian axes in those units per radian.

### PaiNN comparison

Select `--arms egnn painn` for a matched-step comparison on the same seeded
QM9 subsets. PaiNN uses learned atomic-number embeddings, a 5 Å cutoff, 20
radial basis functions, and the same scalar atom-sum readout structure as EGNN.
`--nf` and `--n-layers` set its channel width and interaction count. The
implementation uses PyTorch and the existing QM9 dependencies. The original
sweep arms remain the default.

```bash
python sweep_qm9.py generate sweeps/painn-pilot.jsonl --pilot --arms egnn painn \
  --output sweeps/painn-pilot-runs --dry-run
```

Run a manifest row with `python sweep_qm9.py run sweeps/painn-pilot.jsonl --row 0`.
Aggregation reports PaiNN-minus-EGNN MAE for paired seeds. Pass `--flops`
with budget thresholds to compare PaiNN and EGNN at matched estimated FLOPs.

### GotenNet comparison

The adapter trains the backbone from scratch with the sweep optimizer and
scalar atom-sum readout. It uses a 5 Å cutoff, 64 radial basis functions,
degree 2, and eight attention heads. `--nf` must be divisible by eight.
The `gotennet` arm supports `--steps` and `--flops`. Aggregation reports
GotenNet-minus-EGNN MAE for paired seeds.

```bash
python sweep_qm9.py generate sweeps/gotennet-pilot.jsonl --pilot --arms egnn gotennet \
  --output sweeps/gotennet-pilot-runs --dry-run
```

### Uni-EGNN comparison

The `uni-egnn` arm adapts the [upstream local Uni-EGNN variant](https://github.com/GLAD-RUC/Uni-EGNN/blob/59f8b09c5a6b40b78101abf19a5f984bf1b71aff/models/egnn_cpl_local.py)
for static QM9 molecules. It uses EGNN's atom features, four virtual nodes per
atom, complete directed graphs within each molecule, and a scalar readout of
the final atom features. The adaptation removes velocity-only inputs and
normalizes geometry within each molecule so a prediction is independent of
the other molecules in its batch. The scalar-conditioned vector products are
implemented in PyTorch, so this arm needs no extra packages.

```bash
python sweep_qm9.py generate sweeps/uni-egnn-pilot.jsonl --pilot --arms egnn uni-egnn \
  --output sweeps/uni-egnn-pilot-runs --dry-run
```

Use `--flops` to select estimated compute budgets. Aggregation reports paired
Uni-EGNN-minus-EGNN MAE.

For a new Uni-EGNN sweep, pass `--uni-egnn-stable-coords` to bound each learned
coordinate update to a norm of 1 Å. This addresses coordinate growth observed
at the default depth and learning rate. The option changes the Uni-EGNN model
and is recorded in its manifest rows and checkpoints. Use it for every
Uni-EGNN row you intend to compare, and generate a fresh manifest and output
directory. The trainer stops on a non-finite loss or validation MAE.

### Four-model FLOP sweep

Activate the environment from the [GotenNet setup](#gotennet) and put the prepared
`qm9/{train,valid,test}.npz` splits under a data directory. Run from the
repository root. The example below generates one job per model for a pilot
with 5,000 training molecules and seed 1. Replace the example FLOP thresholds
with the budgets for your experiment.

```bash
QM9_DATA=/path/to/parent-of-qm9
python sweep_qm9.py generate sweeps/four-model-pilot.jsonl --pilot \
  --arms egnn painn gotennet uni-egnn --data-dir "$QM9_DATA" \
  --output sweeps/four-model-pilot-runs --flops 100000000000000 500000000000000
manifest=sweeps/four-model-pilot.jsonl
for ((row=0; row<$(wc -l < "$manifest"); row++)); do
  python sweep_qm9.py run "$manifest" --row "$row" || break
done
```

After the jobs finish, aggregate the checkpoint evaluations and the paired
differences against EGNN.

```bash
MPLBACKEND=Agg python aggregate_qm9.py sweeps/four-model-pilot.jsonl \
  --output sweeps/four-model-pilot-summary
```

For the full matrix, omit `--pilot`, specify `--sizes` and `--seeds` as
needed, and use a new manifest and output directory. Reduce `--batch-size`
for the entire matrix if a model exceeds GPU memory. Each run records actual
FLOPs and any overshoot from the final update at each requested threshold.

### Estimated FLOP budgets

The usual step and epoch runs also log `training_flops` at validation. Use the
step-based pilot's `validation.csv` to see the accumulated estimate at the
existing step budgets before choosing FLOP thresholds. The estimate counts two
FLOPs per multiply-add in linear projection products for the forward pass and
backward pass. It uses the instantiated layer widths and each batch's padded
node and dense edge counts. Its scope excludes biases, activations, geometry,
reductions, loss, Adam updates, augmentation, and data loading. The two raw
arms count the same model FLOPs on the same batches. For the raw transformer
it also counts attention's score and value products, 12 × atoms² × width per
layer. GATr's equivariant layers are not plain linear layers, so its FLOPs are
measured once per padded batch shape with `torch.utils.flop_counter` on a
forward and backward pass. That counter follows the same convention: it agrees
exactly with the formulas on EGNN, the raw GNN, and the raw transformer. At
`--nf 128 --n_layers 7`, a transformer step on 29-atom batches costs about 7×
less than an EGNN step, and a GATr step costs about the same as an EGNN step.

PaiNN uses the same
linear-product convention with real atoms and directed edges inside its 5 Å
cutoff. Its estimate includes projections of the three Cartesian vector
components and excludes embedding lookups and the elementwise vector updates.
GotenNet and Uni-EGNN use PyTorch's FLOP counter on each actual training
forward and backward pass. It counts supported matrix products, including
Uni-EGNN's learned vector mixing. GotenNet's elementwise attention scores,
softmax, and tensor reductions and Uni-EGNN's elementwise geometry and
reductions are outside that estimate. Recorded training time includes
profiling overhead for both models.

Pass `--flops` instead of `--steps` when generating the manifest. Substitute
thresholds based on the pilot for the illustrative values below, and use a
separate output root from the step sweep.

```bash
python sweep_qm9.py generate sweeps/flops.jsonl --output sweeps/flop-runs \
  --flops 100000000000000 500000000000000 --dry-run
manifest=sweeps/flops.jsonl
for ((row=0; row<$(wc -l < "$manifest"); row++)); do
  python sweep_qm9.py run "$manifest" --row "$row" || break
done
MPLBACKEND=Agg python aggregate_qm9.py sweeps/flops.jsonl --output sweeps/flop-summary
```

For a single run use `--max-flops` and `--eval-flops`. The trainer updates
Adam's cosine learning rate using cumulative FLOPs and saves
`flops_<threshold>.pt` after the first update that reaches each threshold.
Multiple thresholds reached by one update share that model state.
`results.csv` includes the requested and actual FLOPs, overshoot, and actual
optimizer steps. Panels and paired differences use the requested threshold.
