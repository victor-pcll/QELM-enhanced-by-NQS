# QELM-enhanced-by-NQS

Neural quantum states (NetKet 3) for a quantum extreme learning machine (QELM): short-time variational dynamics of a spin reservoir, measured and read out linearly. The project started as quantum reservoir computing (QRC); it moved to QELM because the TDVP dynamics is much more robust over short times. The library is `QELM.NQS`, managed with [uv](https://docs.astral.sh/uv/). Requires Python 3.12 or newer.

Longer notes are in [`documentation/`](documentation/README.md): setup, Hydra and `.env`, the project layout, checkpoints, and code quality.

## Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Other install options are in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

## Set up

```bash
uv sync
```

## Layout

| Path | Role |
| --- | --- |
| `conf/` | Hydra YAML: `config.yaml` plus groups `sim_type`, `nqs`, `training`, `evaluation` |
| `data/` | Local time series and training datasets (gitignored) |
| `src/QELM/NQS/models/` | Hamiltonians (Ising via NetKet, Kitaev scaffold) and time evolution |
| `src/QELM/NQS/variational/` | NetKet 3 systems, RBM ansatz, variational states, `build_nqs(cfg)` |
| `src/QELM/NQS/measurements/` | All-to-all reservoir Hamiltonian and observables |
| `src/QELM/NQS/dynamics/` | Exact evolution, TDVP, TDVP-vs-ED baseline, time-dependent Neural Galerkin (t-NQG) |
| `src/QELM/NQS/embedding/` | Ground-state preparation by VMC |
| `src/QELM/NQS/qelm/` | QELM feature map (TDVP or ED), feedback reservoir for time series (ED reference) and ridge readout |
| `src/QELM/NQS/utils/makeplots.py` | All figures; written to the run's `plots/` folder |
| `src/QELM/NQS/training/` | Training algorithms (Readout, Ridge scaffolds) |
| `src/QELM/NQS/evaluation/` | Metrics and plot scaffolds |
| `notebooks/results/` | Notebooks of physical results and experiments |
| `notebooks/results/00_outputs_starter.ipynb` | Load the latest run of an experiment from `outputs/` |
| `notebooks/results/01_tdvp_vs_ed_baseline.ipynb` | TDVP (RBM) vs exact dynamics: baseline, all observables, accumulated error vs h for N=4, 6, 8 |
| `notebooks/benchmarks/` | Performance and computational benchmarks |
| `notebooks/benchmarks/01_tdvp_wall_time.ipynb` | TDVP wall time against N and h |
| `notebooks/02_quench_initialization.ipynb` | Quench initialization from the ground state of a pure field (issue #26) |
| `notebooks/benchmarks/benchmark_neural_galerkin_2026.ipynb` | Fig. 2 of the time-dependent Neural Galerkin paper: t-NQG vs TDVP vs ED (issue #24) |
| `notebooks/scratch/` | Local sandbox for throwaway notebooks and scripts (gitignored, only `.gitkeep` is tracked) |
| `benchmarks/compare_ed_mps_nqs.py` | ED vs MPS (quimb) vs NQS on the feedback reservoir: trajectory, Monte Carlo samples, scaling |
| `main.py` | Entrypoint. Routes sim type → model → training → evaluation → NetKet setup |
| `outputs/` | Hydra runs, `outputs/<experiment_name>/<timestamp>/{exp,logs,plots}` (gitignored) |

## Run the pipeline

Scientific parameters live in `conf/` and can be overridden from the command line. Secrets and machine-local paths (for example `WANDB_API_KEY`) belong in `.env`, not in YAML. Copy `.env.example` to `.env` for local secrets.

```bash
cp .env.example .env
uv run python main.py sim_type=ising ising.N=12 test.dt=0.05
```

`sim_type=ising` selects `conf/sim_type/ising.yaml` and the Ising model. `training=ridge` (default) or `training=readout` selects the trainer. `N`, `J`, `learning_rate`, and `dt` stay in YAML or CLI overrides.

## Notebook

From the repository root:

```bash
uv sync
```

Then open a notebook under `notebooks/results/` (physical results) or `notebooks/benchmarks/` (performance). `uv sync` installs `ipykernel` and Matplotlib from the dev group, so the kernel can use `.venv`. The notebooks find the repository root on their own and write to the root `outputs/` folder, which is gitignored.

## Data and checkpoints

Code is committed. Large data is not. `.gitignore` excludes `data/`, `outputs/`, and `wandb/`, plus payload formats such as `*.h5`, `*.csv`, and `*.npy`. Create `data/` locally for datasets; that folder is not committed.

Each run saves a checkpoint at the end of training. `uv run python main.py experiment_name=<name>` writes every run to `outputs/<name>/<YYYY-MM-DD_HH-MM-SS>/`, with raw data in `exp/` (`checkpoint.npz`, `nqs_variables.msgpack`), the log in `logs/` and figures in `plots/`. Without a Hydra job, the file is `<checkpoint.fallback_root>/<uuid>/checkpoint.npz` (`outputs/<uuid>/checkpoint.npz` by default). Set `checkpoint.dir` to choose the directory, and `checkpoint.use_uuid=true` to nest a UUID under it.

DVC can be added later if large HDF5 or CSV files need strict versioning.

## Run tests

```bash
uv run pytest
```

## Format, lint, and types

```bash
uv run ruff format
uv run ruff check
uv run ruff format --check
uv run mypy
```

Ruff formats and lints. Mypy typechecks the package and `main.py`. At startup, `main.py` seeds NumPy from `seed` in `conf/config.yaml` (default `42`). Override it with `seed=0`.

## Develop

Package code lives in `src/QELM/NQS`. Import it as `QELM.NQS`. Add a dependency with `uv add`.
