"""Hydra-powered training entrypoint for AlphaSlab."""

import logging
from pathlib import Path
import random

import hydra
from hydra.utils import to_absolute_path
import numpy as np
from omegaconf import DictConfig
import torch

from alphaslab.datagen.dataloader import make_dataloader, make_online_dataloader
from alphaslab.datagen.feasibility import FeasibilityChecker
from alphaslab.datagen.sampler import SamplerConfig
from alphaslab.design_codes import get_design_code
from alphaslab.env.rewards import RewardCalculator
from alphaslab.env.vectorised_env import VectorisedSlabEnv
from alphaslab.models import get_model
from alphaslab.physics import get_physics_engine
from alphaslab.training.config import TrainConfig
from alphaslab.training.logging_utils import WandbLogger
from alphaslab.training.ppo import PPOTrainer

logger = logging.getLogger(__name__)

_CONFIG_DIR = str(Path(__file__).resolve().parents[3] / "configs")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(config: TrainConfig) -> dict[str, float]:
    """Instantiate all training components from config and run PPO."""
    
    _seed_everything(config.seed)
    device = config.resolve_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    logger.info("Experiment: %s (seed=%d)", config.exp_name, config.seed)
    logger.info("Resolved device: %s (requested=%s)", device, config.device)
    logger.info(
        "Env: engine=%s, code=%s, canvas_size=%s, num_envs=%d, max_columns=%d, budget_factor=%g",
        config.env.physics_engine,
        config.env.design_code,
        config.env.canvas_size,
        config.env.num_envs,
        config.env.max_columns,
        config.env.budget_factor,
    )
    logger.info(
        "Model: name=%s, base_channels=%d, depth=%d, share_backbone=%s, priv_critic=%s",
        config.model.name,
        config.model.base_channels,
        config.model.depth,
        config.model.share_backbone,
        config.model.use_privileged_critic,
    )
    logger.info(
        "PPO: lr=%g, gamma=%g, gae_lambda=%g, rollout_batch=%d, minibatch=%d",
        config.algo.learning_rate,
        config.algo.gamma,
        config.algo.gae_lambda,
        config.batch_size,
        config.minibatch_size,
    )

    datagen_path = Path(to_absolute_path(config.data.datagen_config))
    sampler_cfg = SamplerConfig.from_yaml(datagen_path)
    grid_scale = sampler_cfg.geometry.grid_scale

    design_code = get_design_code(config.env.design_code)

    physics_engine = get_physics_engine(
        config.env.physics_engine,
        batch_size=config.env.num_envs,
        canvas_size=config.env.canvas_size,
        max_columns=config.env.max_columns,
        grid_scale=grid_scale,
        device=device,
    )

    dl_kwargs: dict = {
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory and device.type == "cuda",
    }
    if config.data.num_workers > 0:
        dl_kwargs["prefetch_factor"] = config.data.prefetch_factor
        dl_kwargs["persistent_workers"] = True

    if config.data.dataset_path is not None:
        dataloader = make_dataloader(
            to_absolute_path(config.data.dataset_path),
            batch_size=config.env.num_envs,
            canvas_size=config.env.canvas_size,
            **dl_kwargs,
        )
    else:
        feasibility = FeasibilityChecker(
            design_code=design_code,
            max_columns=config.env.max_columns,
            edge_dist_px=config.env.edge_dist_px,
            min_column_spacing=config.env.min_column_spacing,
        )
        dataloader = make_online_dataloader(
            sampler_cfg,
            batch_size=config.env.num_envs,
            canvas_size=config.env.canvas_size,
            seed=config.seed,
            feasibility_fn=feasibility,
            **dl_kwargs,
        )

    reward_calculator = RewardCalculator(
        batch_size=config.env.num_envs,
        device=device,
        **config.reward.model_dump(),
    )

    env = VectorisedSlabEnv(
        dataloader=dataloader,
        physics_engine=physics_engine,
        design_code=design_code,
        batch_size=config.env.num_envs,
        canvas_size=config.env.canvas_size,
        max_columns=config.env.max_columns,
        budget_factor=config.env.budget_factor,
        min_column_spacing=config.env.min_column_spacing,
        edge_dist_px=config.env.edge_dist_px,
        device=device,
        auto_reset=config.env.auto_reset,
        validate_actions=config.env.validate_actions,
        reward_calculator=reward_calculator,
    )

    model = get_model(config.model.name, **config.model.to_model_kwargs())
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Instantiated %s with %s parameters", type(model).__name__, f"{n_params:,}")

    # Fixed held-out test batch for periodic greedy evaluation & W&B slab rendering
    eval_batch = None
    if config.logging.wandb.eval_interval > 0:
        eval_feasibility = FeasibilityChecker(
            design_code=design_code,
            max_columns=config.env.max_columns,
            edge_dist_px=config.env.edge_dist_px,
            min_column_spacing=config.env.min_column_spacing,
        )
        eval_dl = make_online_dataloader(
            sampler_cfg,
            batch_size=config.logging.wandb.eval_num_slabs,
            canvas_size=config.env.canvas_size,
            seed=config.logging.wandb.eval_seed,
            feasibility_fn=eval_feasibility,
        )
        eval_batch = next(iter(eval_dl))

    wb_logger = WandbLogger(config)
    trainer = PPOTrainer(
        config=config,
        env=env,
        model=model,
        device=device,
        wb_logger=wb_logger,
        eval_batch=eval_batch,
        grid_scale=grid_scale,
    )
    try:
        return trainer.train()
    finally:
        wb_logger.finish()


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="train")
def main(cfg: DictConfig) -> None:
    config = TrainConfig.from_omegaconf(cfg)
    run_training(config)


if __name__ == "__main__":
    main()
