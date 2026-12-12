# E(n) Equivariant Graph Neural Networks

Official implementation (Pytorch 1.7.1) of:  

**E(n) Equivariant Graph Neural Networks**  
Victor Garcia Satorras, Emiel Hogeboom, Max Welling  
https://arxiv.org/abs/2102.09844

<img src="models/egnn.png" width="400">




**Abstract**: This paper introduces a new model to learn graph neural networks equivariant to rotations, translations, reflections and permutations called E(n)-Equivariant Graph Neural Networks (EGNNs). In contrast with existing methods, our work does not require computationally expensive higher-order representations in intermediate layers while it still achieves competitive or better performance. In addition, whereas existing methods are limited to equivariance on 3 dimensional spaces, our model is easily scaled to higher-dimensional spaces. We demonstrate the effectiveness of our method on dynamical systems modelling, representation learning in graph autoencoders and predicting molecular properties.


### Example code
For a simple example of a EGNN implementation [click here](https://github.com/vgsatorras/egnn/blob/3c079e7267dad0aa6443813ac1a12425c3717558/models/egnn_clean/egnn_clean.py#L106). Or copy the file `models/egnn_clean/egnn_clean.py` into your working directory and run:

```python
import egnn_clean as eg
import torch

# Dummy parameters
batch_size = 8
n_nodes = 4
n_feat = 1
x_dim = 3

# Dummy variables h, x and fully connected edges
h = torch.ones(batch_size * n_nodes, n_feat)
x = torch.ones(batch_size * n_nodes, x_dim)
edges, edge_attr = eg.get_edges_batch(n_nodes, batch_size)

# Initialize EGNN
egnn = eg.EGNN(in_node_nf=n_feat, hidden_nf=32, out_node_nf=1, in_edge_nf=1)

# Run EGNN
h, x = egnn(h, x, edges, edge_attr)
```

If you are using the EGNN in a new application we recommend checking the EGNN [attributes description](https://github.com/vgsatorras/egnn/blob/3c079e7267dad0aa6443813ac1a12425c3717558/models/egnn_clean/egnn_clean.py#L119) that contains some upgrades not included in the paper.


### N-body system experiment

#### Create N-body dataset
```
cd n_body_system/dataset
python -u generate_dataset.py --num-train 10000 --seed 43 --sufix small
```

#### Run experiments

*EGNN model*  
```
python -u main_nbody.py --exp_name exp_1_egnn_vel --model egnn_vel --max_training_samples 3000 --lr 5e-4
```
  

*GNN model*  
```
python -u main_nbody.py --exp_name exp_1_gnn --model gnn --max_training_samples 3000 --lr 1e-3
```
  
  
*Radial Field*  
```
python -u main_nbody.py --exp_name exp_1_gnn --model rf_vel --n_layers 4 --max_training_samples 3000 --lr 2e-4 
```
  
  
*Tensor Field Networks*
```
python -u main_nbody.py --exp_name exp_1_tfn --model tfn --max_training_samples 3000 --lr 1e-3 --degree 2 --nf 32
``` 
  
  
*SE3 Transformer*  
```
python -u main_nbody.py --exp_name exp_1_se3 --model se3_transformer --max_training_samples 3000 --div 1 --degree 3 --nf 64 --lr 5e-3
```    

#### N-body system sweep experiment
For the experiment where we sweep over different amounts of training samples you should create a larger training dataset
```
cd n_body_system/dataset
python -u generate_dataset.py  --num-train 50000 --sample-freq 500 
```
Then you can train on in this new partition by adding `--dataset nbody` to the above training commands. You can choose the number of training samples by modifying the argument `--max_training_samples <number of training samples>` 

E.g. for the EGNN for 10.000 samples
```
python -u main_nbody.py --exp_name exp_debug --model egnn_vel --max_training_samples 10000 --lr 5e-4 --dataset nbody
```

 




### Graph Autoencoder experiment

*GNN Erdos & Renyi*  
```  
python -u main_ae.py --exp_name exp1_gnn_erdosrenyi --model ae --dataset erdosrenyinodes_0.25_none --K 8 --emb_nf 8 --noise_dim 0
```  

*GNN Community*  
```  
python -u main_ae.py --exp_name exp1_gnn_community --model ae --dataset community_ours --K 8 --emb_nf 8 --noise_dim 0
```  

*Noise-GNN Erdos&Renyi*  
```  
python -u main_ae.py --exp_name exp1_gnn_noise_erdosrenyi --model ae --dataset erdosrenyinodes_0.25_none --K 8 --emb_nf 8 --noise_dim 1
```  
  
*Noise GNN Community*  
``` 
python -u main_ae.py --exp_name exp1_noise_gnn_community --model ae --dataset community_ours --K 8 --emb_nf 8 --noise_dim 1
``` 
  
*Radial Field Erdos&Renyi*  
``` 
python -u main_ae.py --exp_name exp1_rf_erdosrenyi --model ae_rf --dataset erdosrenyinodes_0.25_none --K 8 --emb_nf 8
``` 

*Radial Field Community*  
``` 
python -u main_ae.py --exp_name exp1_rf_community --model ae_rf --dataset community_ours --K 8 --emb_nf 8
``` 
  
*EGNN Erdos&Renyi*  
```
python -u main_ae.py --exp_name exp1_egnn_erdosrenyi --model ae_egnn --dataset erdosrenyinodes_0.25_none --K 8 --emb_nf 8
```

*EGNN Community*  
```
python -u main_ae.py --exp_name exp1_egnn_community --model ae_egnn --dataset community_ours --K 8 --emb_nf 8
```

----------------------------------------------------
The following overfit eperiments are for (p=0.2). p can be modified by replacing the 0.2 value from the dataset name (e.g. erdosrenyinodes_0.2_overfit) to other values.  

*GNN Erdos&Renyi overfit*
```
python -u main_ae.py --model ae --dataset erdosrenyinodes_0.2_overfit --epochs 10001 --test_interval 200 --K 16 --emb_nf 16 2>&1 | tee outputs_ae/$EXP.log &
```
*Noise-GNN Erdos&Renyi overfit*  
```
python -u main_ae.py --model ae --dataset erdosrenyinodes_0.2_overfit --epochs 10001 --test_interval 200 --noise_dim 1 --K 16 --emb_nf 16 2>&1 | tee outputs_ae/$EXP.log &
```
*EGNN Erdos&Renyi overfit*
```
python -u main_ae.py --model ae_egnn --dataset erdosrenyinodes_0.2_overfit --epochs 10001 --test_interval 200 --K 16 --emb_nf 16 2>&1 | tee outputs_ae/$EXP.log &
```


### QM9 experiment
properties --> [alpha | gap | homo | lumo | mu | Cv | G | H | r2 | U | U0 | zpve]  
learning rate --> 1e-3 for [gap, homo lumo], 5r-4 for the rest
```
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property alpha --exp_name exp_1_alpha
python -u main_qm9.py --num_workers 2 --lr 1e-3 --property gap --exp_name exp_1_gap
python -u main_qm9.py --num_workers 2 --lr 1e-3 --property homo --exp_name exp_1_homo
python -u main_qm9.py --num_workers 2 --lr 1e-3 --property lumo --exp_name exp_1_lumo
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property mu --exp_name exp_1_mu
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property Cv --exp_name exp_1_Cv
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property G --exp_name exp_1_G
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property H --exp_name exp_1_H
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property r2 --exp_name exp_1_r2
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property U --exp_name exp_1_U
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property U0 --exp_name exp_1_U0
python -u main_qm9.py --num_workers 2 --lr 5e-4 --property zpve --exp_name exp_1_zpve
```

#### QM9 rotation augmentation

The experiment compares six arms in two model families:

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

GATr needs its package, which is not on PyPI. Install it without its pinned
dependencies (`numpy<1.25`, a git commit of `opt_einsum`, and `xformers`):

```bash
pip install einops opt_einsum
pip install --no-deps "git+https://github.com/Qualcomm-AI-research/geometric-algebra-transformer"
python -c "from qm9.transformers import GATrQM9; GATrQM9(15, 0, 32, n_layers=1, n_heads=4); print('GATr ok')"
```

xformers is optional. GATr imports two xformers names when it loads but calls
xformers only for xformers mask objects. `GATrQM9` passes a torch mask, so
attention runs through PyTorch. When xformers is missing, or a newer release
does not export those names, `GATrQM9` supplies placeholders before importing
GATr. Check GATr through `qm9.transformers` as above: a bare `import gatr` can
still fail with a newer xformers installed.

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

##### Matched-step α sweep on Slurm

Run from the repository root with the Python environment for QM9 active.
Manifest generation expects the three prepared QM9 split files to be on a
shared filesystem. The manifest records their SHA-256 fingerprints, and each
job checks them before using the data. Pass `--data-dir` to the generator if
the splits live outside the default directory. The array uses `python` on
`PATH`. Set `QM9_PYTHON` to an absolute interpreter path if needed. Set
`QM9_REPO_DIR` when submitting from outside the repository.

Generate and inspect the six-job pilot. The pilot uses 5,000 molecules,
seed 1, and validation every 1,000 steps by default. Submit it in
`train-only` mode and review validation MAE versus steps and training time
before settling on the full sweep budgets.

```bash
python sweep_qm9.py generate sweeps/pilot.jsonl --pilot --output sweeps/pilot-runs --dry-run
head -n 1 sweeps/pilot.jsonl

sbatch --array=0-5 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
  slurm/qm9_sweep.sbatch sweeps/pilot.jsonl train-only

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
raw aug` gives the 36-job GNN sweep. The generator prints the array
range to submit. The largest checkpoint step sets the schedule horizon.
Use a separate manifest and output root for changed budgets. Adjust the
`sbatch` resource flags and add your cluster's partition or account flags as
needed.

```bash
python sweep_qm9.py generate sweeps/full.jsonl --output sweeps/full-runs --dry-run
sbatch --array=0-71 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
  slurm/qm9_sweep.sbatch sweeps/full.jsonl
```

Rerun a failed row by submitting just its array index. A rerun reuses
complete training artifacts and evaluates any missing diagnostics. If budget
checkpoints are missing, it restarts training from step zero. Existing
checkpoints from the manifest can also be evaluated with `eval-only`. A
configuration mismatch reports an error and calls for a separate output root.

```bash
sbatch --array=7 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
  slurm/qm9_sweep.sbatch sweeps/full.jsonl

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

##### PaiNN comparison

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

Use the array range printed by the generator with `slurm/qm9_sweep.sbatch`.
Aggregation reports PaiNN-minus-EGNN MAE for paired seeds. Pass `--flops`
with budget thresholds to compare PaiNN and EGNN at matched estimated FLOPs.

##### GotenNet comparison

Install the optional GotenNet backbone in the same virtual environment that
the Slurm jobs will use. In a fresh environment, first install a CUDA-enabled
PyTorch build supported by the cluster, then install the base QM9 packages
with `python -m pip install numpy matplotlib`. PaiNN and Uni-EGNN use this
base environment. For GotenNet, inspect the installed Torch and CUDA versions
and select their wheel page from the [PyG wheel index](https://data.pyg.org/whl/).
The tags below are an example for PyTorch 2.8.x with CUDA 12.8. Use the tags
from the wheel index that match your environment.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
TORCH_TAG=2.8.0
CUDA_TAG=cu128
python -m pip install --no-index --only-binary=:all: --no-deps \
  --find-links "https://data.pyg.org/whl/torch-${TORCH_TAG}+${CUDA_TAG}.html" \
  torch-cluster torch-scatter torch-sparse
python -m pip install gotennet==1.1.2 omegaconf 'pytorch-lightning>=2.5,<3'
python -m pip check
python -c 'from qm9.gotennet import GotenNetQM9; GotenNetQM9(16, 2)'
python sweep_qm9.py generate sweeps/gotennet-pilot.jsonl --pilot --arms egnn gotennet \
  --output sweeps/gotennet-pilot-runs --dry-run
```

If matching PyG wheels are unavailable and the cluster has a suitable build
toolchain, build the three extensions with `python -m pip install
--no-build-isolation torch-cluster torch-scatter torch-sparse` after installing
PyTorch. GotenNet 1.1.2 imports OmegaConf and PyTorch Lightning even when using
the standalone backbone. The explicit install above supplies both. Point
`QM9_PYTHON` at the environment's Python and run the sweep from a compute node
with the same environment. On a GPU allocation, check the model with
`python -c 'from qm9.gotennet import GotenNetQM9; GotenNetQM9(16, 2, device="cuda")'`.

The adapter trains the backbone from scratch with the sweep optimizer and
scalar atom-sum readout. It uses a 5 Å cutoff, 64 radial basis functions,
degree 2, and eight attention heads. `--nf` must be divisible by eight.
The `gotennet` arm supports `--steps` and `--flops`. Aggregation reports
GotenNet-minus-EGNN MAE for paired seeds.

##### Uni-EGNN comparison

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

##### Four-model Slurm sweep

Activate the environment from the GotenNet setup above and put the prepared
`qm9/{train,valid,test}.npz` splits under a shared data directory. Run from the
repository root. The example below generates one job per model for a pilot
with 5,000 training molecules and seed 1. Replace the example FLOP thresholds
with the budgets for your experiment, and choose an array range from the
generator's output. Add partition and account options as required by Slurm.

```bash
export QM9_PYTHON="$VIRTUAL_ENV/bin/python"
QM9_DATA=/path/to/parent-of-qm9
python sweep_qm9.py generate sweeps/four-model-pilot.jsonl --pilot \
  --arms egnn painn gotennet uni-egnn --data-dir "$QM9_DATA" \
  --output sweeps/four-model-pilot-runs --flops 100000000000000 500000000000000
sbatch --array=0-3 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
  slurm/qm9_sweep.sbatch sweeps/four-model-pilot.jsonl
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

##### Estimated FLOP budgets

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
sbatch --array=0-71 --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 \
  slurm/qm9_sweep.sbatch sweeps/flops.jsonl
MPLBACKEND=Agg python aggregate_qm9.py sweeps/flops.jsonl --output sweeps/flop-summary
```

For a single run use `--max-flops` and `--eval-flops`. The trainer updates
Adam's cosine learning rate using cumulative FLOPs and saves
`flops_<threshold>.pt` after the first update that reaches each threshold.
Multiple thresholds reached by one update share that model state.
`results.csv` includes the requested and actual FLOPs, overshoot, and actual
optimizer steps. Panels and paired differences use the requested threshold.

#### Acknowledgements
The Robert Bosch GmbH is acknowledged for financial support.

