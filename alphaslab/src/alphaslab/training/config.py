"""Pydantic schemas for validating Hydra training configs."""

from typing import Literal

import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnvConfig(_StrictModel):
    """Parameters forwarded to VectorisedSlabEnv."""

    physics_engine: str = "voronoi"
    design_code: str = "ec2"
    canvas_size: tuple[PositiveInt, PositiveInt] = (48, 48)
    num_envs: PositiveInt = 16
    max_columns: PositiveInt = 20
    budget_factor: float = Field(default=2.0, ge=1.0)
    min_column_spacing: float = Field(default=3.0, ge=0.0)
    edge_dist_px: int = Field(default=2, ge=0)
    auto_reset: bool = True
    validate_actions: bool = False


class DataConfig(_StrictModel):
    """Slab dataset / datagen configuration."""

    datagen_config: str = "configs/datagen.yaml"
    dataset_path: str | None = None
    pool_size: PositiveInt = 50_000
    pool_path: str | None = None
    num_workers: int = Field(default=0, ge=0)
    pin_memory: bool = True
    prefetch_factor: PositiveInt = 4


class ModelConfig(_StrictModel):
    """Actor-critic network selection and hyperparameters."""

    name: str = "unet"
    base_channels: PositiveInt = 32
    depth: PositiveInt = 3
    param_embed_dim: PositiveInt = 64
    norm_groups: PositiveInt = 8
    share_backbone: bool = False
    use_privileged_critic: bool = True

    def to_model_kwargs(self) -> dict:
        return self.model_dump(exclude={"name"})


class RewardConfig(_StrictModel):
    """Reward shaping and terminal bonus/penalty weights."""

    base_pass_reward: float = 1.0
    economy_bonus: float = 5.0
    failure_penalty: float = -1.0
    dense_passing_weight: float = 1.0
    open_slab_column_penalty: float = -0.4


class PPOConfig(_StrictModel):
    """CleanRL-style PPO hyperparameters."""

    name: Literal["ppo"] = "ppo"
    learning_rate: PositiveFloat = 3e-4
    anneal_lr: bool = True
    num_steps: PositiveInt = 20
    gamma: float = Field(default=0.99, gt=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    num_minibatches: PositiveInt = 4
    update_epochs: PositiveInt = 4
    norm_adv: bool = True
    clip_coef: PositiveFloat = 0.2
    clip_vloss: bool = True
    ent_coef: float = Field(default=0.01, ge=0.0)
    vf_coef: float = Field(default=0.5, ge=0.0)
    max_grad_norm: PositiveFloat = 0.5
    target_kl: PositiveFloat | None = None


class WandbConfig(_StrictModel):
    """Weights & Biases experiment tracking, artifact, and eval image settings."""

    mode: Literal["disabled", "online", "offline"] = "disabled"
    project: str = "alphaslab"
    entity: str | None = None
    tags: list[str] = Field(default_factory=list)
    log_checkpoints: bool = True
    eval_interval: int = Field(default=50, ge=0)
    eval_num_slabs: PositiveInt = 4
    eval_seed: int = 9999


class LoggingConfig(_StrictModel):
    """Logging and checkpointing settings."""

    log_interval: PositiveInt = 10
    save_interval: int = Field(default=100, ge=0)
    checkpoint_dir: str = "checkpoints"
    wandb: WandbConfig = Field(default_factory=WandbConfig)


class TrainConfig(_StrictModel):
    """Top-level training configuration parsed from Hydra."""

    seed: int = 42
    device: str = "auto"
    amp_bf16: bool = True
    compile_model: bool = False
    total_timesteps: PositiveInt = 1_000_000
    exp_name: str = "alphaslab_ppo"
    resume_from: str | None = None

    env: EnvConfig = Field(default_factory=EnvConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    algo: PPOConfig = Field(default_factory=PPOConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @property
    def batch_size(self) -> int:
        """Total rollout transitions collected per update."""
        return self.env.num_envs * self.algo.num_steps

    @property
    def minibatch_size(self) -> int:
        """Transitions per PPO minibatch."""
        return self.batch_size // self.algo.num_minibatches

    def resolve_device(self) -> torch.device:
        """Resolve 'auto' to cuda > mps > cpu, or construct the requested device."""
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @classmethod
    def from_omegaconf(cls, cfg: DictConfig) -> "TrainConfig":
        """Convert a Hydra DictConfig into a validated TrainConfig."""
        raw = OmegaConf.to_container(cfg, resolve=True)
        return cls.model_validate(raw)
