# AlphaSlab

GPU-native reinforcement learning environment and PPO training pipeline for reinforced concrete flat-slab column layout optimisation.

## Setup

```bash
uv sync --all-extras
```

## Training

Configured via Hydra ([configs/train.yaml](configs/train.yaml)) and validated with Pydantic (`TrainConfig`).

```bash
# Default run (online slab generation from configs/datagen.yaml)
uv run alphaslab-train

# Smoke test
uv run alphaslab-train total_timesteps=2048 env.num_envs=8 logging.log_interval=1

# CLI overrides (quote list values in zsh)
uv run alphaslab-train \
  device=mps \
  env.min_column_spacing=1.5 \
  'env.canvas_size=[64,64]' \
  model.base_channels=16 \
  model.share_backbone=true \
  algo.learning_rate=1e-4

# Train from a pre-generated SpecStore on disk
uv run alphaslab-train data.dataset_path=path/to/store.jsonl

# RunPod / Weights & Biases (set WANDB_API_KEY in env / RunPod secrets)
export WANDB_API_KEY=<your-key>
uv run alphaslab-train logging.wandb.mode=online device=cuda

# Module invocation
uv run python -m alphaslab.training.train
```

## Architecture

```text
configs/
├── datagen.yaml          # Synthetic slab geometry, layout, loading, and section sampling
└── train.yaml            # Env, model, PPO, and logging hyperparameters

src/alphaslab/
├── assets/               # Slab, Column, SlabParams, Concrete, Reinforcement, ColumnSection
├── datagen/              # Spec sampler, builder, SpecStore, FeasibilityChecker, DataLoaders
├── physics/              # BaseEngine (GPU Voronoi EDT) & VoronoiEngine (shear, moment, deflection)
├── design_codes/         # BaseDesignCode & Eurocode2 (EN 1992-1-1 punching, bending, deflection)
├── env/                  # VectorisedSlabEnv (GPU masking/auto-reset) & Orchestrator (budgets/rewards)
├── models/               # BaseActorCritic & UNetActorCritic (FiLM + asymmetric privileged critic)
├── training/             # TrainConfig, RolloutBuffer, PPOTrainer, Hydra CLI entrypoint
└── viz/                  # Matplotlib slab/field plotting (requires `viz` extra)
```

## Core Conventions

- **Observations (`EnvObs`)**: `geometry (B, 5, H, W)` one-hot `CellType`, `loading (B, H, W)` ULS load `[kN/m²]`, `params (B, 9)` indexed by `ParamIdx`, `action_mask (B, H, W)` bool, `budget_remaining (B,)`, `util_maps (B, 3, H, W)` `log1p`-compressed `[shear, bending, deflection]` utilisations, optional `critic_priv` scalars.
- **Actions**: flat spatial index `y * W + x` in `[0, H * W)`.
- **Units**: geometry/spacing `[m]`, loads `[kN/m²]` / `[kN]`, shear `[kN/m]`, moment `[kN·m/m]`, deflection `[mm]`, stresses `[MPa]`, flexural rigidity `[N·m]`.

## Extension Points

- **Design codes**: subclass `BaseDesignCode` and register via `alphaslab.design_codes.register_design_code(name, cls)`.
- **Physics engines**: subclass `BaseEngine` and register in `alphaslab.physics`.
- **Models**: subclass `BaseActorCritic` and register via `alphaslab.models.register_model(name, cls)`.
