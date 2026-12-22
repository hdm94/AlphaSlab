"""Hydra-powered PureJaxRL training entrypoint (`alphaslab-train-jax`)."""

import logging
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from alphaslab.datagen.sampler import SamplerConfig
from alphaslab.training.config import TrainConfig
from alphaslab.training.logging_utils import WandbLogger
from alphaslab_jax.env.rewards import RewardConfig
from alphaslab_jax.env.slab_env import SlabEnvConfig
from alphaslab_jax.pool import build_or_load_slab_pool
from alphaslab_jax.ppo import train_ppo_jax

logger = logging.getLogger(__name__)

_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


def run_training_jax(config: TrainConfig) -> dict[str, float]:
    """Build/load GPU `SlabPool` and run PureJaxRL PPO training."""
    datagen_path = Path(to_absolute_path(config.data.datagen_config))
    sampler_cfg = SamplerConfig.from_yaml(datagen_path)
    grid_scale = sampler_cfg.geometry.grid_scale

    cache_path = to_absolute_path(config.data.pool_path) if config.data.pool_path else None
    pool = build_or_load_slab_pool(
        sampler_config=sampler_cfg,
        num_slabs=config.data.pool_size,
        canvas_size=config.env.canvas_size,
        seed=config.seed,
        cache_path=cache_path,
        max_columns=config.env.max_columns,
        edge_dist_px=config.env.edge_dist_px,
        min_column_spacing=config.env.min_column_spacing,
        num_workers=config.data.num_workers,
    )

    eval_pool = None
    if config.logging.wandb.eval_interval > 0:
        eval_pool = build_or_load_slab_pool(
            sampler_config=sampler_cfg,
            num_slabs=config.logging.wandb.eval_num_slabs,
            canvas_size=config.env.canvas_size,
            seed=config.logging.wandb.eval_seed,
            cache_path=None,
            max_columns=config.env.max_columns,
            edge_dist_px=config.env.edge_dist_px,
            min_column_spacing=config.env.min_column_spacing,
            num_workers=0,
        )

    env_cfg = SlabEnvConfig(
        canvas_h=config.env.canvas_size[0],
        canvas_w=config.env.canvas_size[1],
        max_columns=config.env.max_columns,
        budget_factor=config.env.budget_factor,
        grid_scale=grid_scale,
        min_column_spacing=config.env.min_column_spacing,
        edge_dist_px=config.env.edge_dist_px,
        auto_reset=config.env.auto_reset,
        reward=RewardConfig(
            base_pass_reward=config.reward.base_pass_reward,
            economy_bonus=config.reward.economy_bonus,
            failure_penalty=config.reward.failure_penalty,
            dense_passing_weight=config.reward.dense_passing_weight,
            open_slab_column_penalty=config.reward.open_slab_column_penalty,
        ),
    )

    if config.resume_from:
        config = config.model_copy(update={"resume_from": to_absolute_path(config.resume_from)})
    wb_logger = WandbLogger(config)
    try:
        return train_ppo_jax(
            config=config,
            pool=pool,
            env_cfg=env_cfg,
            eval_pool=eval_pool,
            wb_logger=wb_logger,
        )
    finally:
        wb_logger.finish()


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="train")
def main(cfg: DictConfig) -> None:
    config = TrainConfig.from_omegaconf(cfg)
    run_training_jax(config)


if __name__ == "__main__":
    main()
