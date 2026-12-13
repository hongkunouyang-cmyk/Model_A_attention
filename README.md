[README.md](https://github.com/user-attachments/files/36286883/README.md)
# Model A Attention

Model A is a physics-informed neural surrogate for transient electromagnetic fields on an unstructured conductor mesh with an ideal copper–aluminum contact. It uses NVIDIA PhysicsNeMo’s Transolver to predict the magnetic vector potential components `Ax`, `Ay`, and `Az` and the electric scalar potential `phi` at conductor nodes.

At each time step, the model takes the mesh coordinates, the previous field, and the applied excitation `I`. Training uses reference fields, finite-element residuals, and boundary constraints. During evaluation, the model rolls forward with frozen weights and uses each prediction as the state for the next step.

## Installation

Use a Python 3.11 environment and install PyTorch for your CPU or CUDA device. The project also uses NumPy, SciPy, and Matplotlib. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
git clone https://github.com/hongkunouyang-cmyk/Model_A_attention.git
cd Model_A_attention
git clone https://github.com/NVIDIA/physicsnemo.git physicsnemo-main
git -C physicsnemo-main checkout 9e5d1e171a883940ba3cd512cabbf3abf559bac1
python -m pip install -e ./physicsnemo-main
python -m pip install numpy scipy matplotlib
```

Keep the checkout at `physicsnemo-main/` in the project root. The backbone checks that it loads `Transolver` from that directory. [Pinned PhysicsNeMo source](https://github.com/NVIDIA/physicsnemo/tree/9e5d1e171a883940ba3cd512cabbf3abf559bac1)

## Run the CPU demo

```sh
python -X utf8 modela_train.py --demo
```

The demo trains on three synthetic time steps, then prints errors for a three-step frozen rollout. It generates its own inputs. The `-X utf8` flag also gives consistent text encoding on Windows.

## Run on conductor data

### Prepare the MATLAB exports

Place the files below in `data/` to use the example commands. The data and finite-element matrices must describe the same mesh. Use a fixed positive time increment and consistent one-based global node IDs.

| Files | Contents |
| --- | --- |
| `X_node_xyz.mat` | Global mesh coordinates in `node_xyz` with columns `x`, `y`, and `z`. |
| `1dt.mat` through `200dt.mat` | One snapshot per time step. Each file contains `data` with columns `Ax`, `Ay`, `Az`, `phi`, and `I` in that order, plus `columns`, `phi_valid`, `step_index`, and `time_s`. |
| `material_global_node_ids.mat`, `ideal_contact_node_pairs.mat` | Copper and aluminum node sets and the paired nodes at the contact interface. |
| `outer_magnetic_vector_potential_nodes.mat`, `ground_nodes.mat`, `electrical_insulation_nodes.mat`, `J_input_face_nodes.mat` | Boundary node tables for the magnetic potential, ground, insulation, and current input face. |
| `info_initial.mat`, `info_A_M_volumn.mat` | Finite-element node and degree-of-freedom metadata, matrices, and boundary information. Pass their directory with `--fem-source`. |

Split the applied excitation and reference fields into separate files. The generator writes `data/modela_split_data/` with `coordinates.mat`, `inputs/`, and `targets/`.

```sh
python -X utf8 modela_generate_data.py --source ./data --steps 200
```

### Train and evaluate

This baseline trains on steps 1–185 and evaluates the frozen model on steps 186–200. Choose a new output directory for each run.

```sh
python -X utf8 modela_run.py --source ./data --fem-source ./data --output ./runs/baseline --device cuda:0 --pair-rollout-updates 0
```

| Option | Use |
| --- | --- |
| `--train-steps`, `--total-steps` | Set the training cutoff and final evaluation step. For a train-and-evaluate run, use `0 < train_steps < total_steps <= 200`. |
| `--step1-only` | Train and save the first physical time step. |
| `--resume PATH` | Resume with a checkpoint and matching data and model settings. |
| `--test-only` | Evaluate a checkpoint supplied with `--resume` that was accepted at the training cutoff. |
| `--pair-rollout-updates` | Set the update budget for paired-window refinement. A value of `0` selects the sequential baseline. |

The interface training workflow uses a supplied operator to reconstruct signed current density from the predicted fields. The all-step strategy requires CUDA, soft boundary constraints, staged first-step learning rates, an interface operator and weight, and a joint-readout JSON configuration. It reads the finite-element matrices from `--source`.

```sh
python -X utf8 modela_run.py --help
```

## Run outputs

| Path under the run directory | Contents |
| --- | --- |
| `config.json` | Run settings, model dimensions, and normalization scales. |
| `train/train_history.csv`, `train/train_step_summary.csv`, `train/events.jsonl` | Training losses, acceptance summaries, and events. |
| `train/latest_accepted.pt`, `train/model_final.pt` | Most recent accepted checkpoint and the final model used for the frozen rollout. |
| `train/predictions/`, `test/predictions/` | Per-step MATLAB exports with four predicted fields, global node IDs, column names, and time metadata. |
| `test/test_metrics.csv`, `test/test_summary.json` | Per-step errors and a summary of evaluation results against the configured thresholds. |

## Key files

| File | Role |
| --- | --- |
| `modela_run.py` | Entry point for training, checkpointing, and frozen evaluation on conductor data. |
| `modela_generate_data.py` | MATLAB data preparation, data loading, and normalization. |
| `modela_backbone.py` | Builds the Transolver from the local PhysicsNeMo checkout. |
| `modela_train.py` | Per-step training, acceptance checks, recursive rollout, and the CPU demo. |
| `modela_physics.py` | Finite-element residuals and conductor boundary constraints. |
| `modela_interface.py`, `modela_transient_interface.py` | First-step and transient interface current-density calculations. |
| `modela_global.py`, `modela_outputs.py` | Paired-window refinement and run logging and exports, respectively. |
