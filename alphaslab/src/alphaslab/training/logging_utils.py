"""Weights & Biases logging, checkpoint artifacts, and held-out test-slab evaluation rendering."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from alphaslab.data_models import CellType
from alphaslab.design_codes import get_design_code
from alphaslab.env.rewards import RewardCalculator
from alphaslab.env.vectorised_env import BatchTuple, VectorisedSlabEnv
from alphaslab.models.base import BaseActorCritic
from alphaslab.physics import get_physics_engine
from alphaslab.training.config import TrainConfig

logger = logging.getLogger(__name__)


class WandbLogger:
    """Thin W&B wrapper that degrades to a clean no-op when `mode == 'disabled'`."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.wb_cfg = config.logging.wandb
        self.enabled = self.wb_cfg.mode != "disabled"
        self.run: Any = None
        self._wandb: Any = None

        if self.enabled:
            import wandb

            self._wandb = wandb
            self.run = wandb.init(
                project=self.wb_cfg.project,
                entity=self.wb_cfg.entity,
                name=config.exp_name,
                tags=self.wb_cfg.tags,
                mode=self.wb_cfg.mode,
                config=config.model_dump(),
            )
            logger.info(
                "Initialised W&B run: project=%s mode=%s name=%s",
                self.wb_cfg.project,
                self.wb_cfg.mode,
                config.exp_name,
            )

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if self.enabled and self.run is not None:
            self.run.log(metrics, step=step)

    def log_checkpoint(self, path: Path, update: int, global_step: int) -> None:
        if not (self.enabled and self.run is not None and self.wb_cfg.log_checkpoints):
            return
        artifact = self._wandb.Artifact(
            name=f"{self.config.exp_name}-checkpoint",
            type="model",
            metadata={"update": update, "global_step": global_step},
        )
        artifact.add_file(str(path))
        self.run.log_artifact(artifact, aliases=["latest", f"u{update:05d}"])

    def log_figure(self, key: str, fig: Any, step: int) -> None:
        if self.enabled and self.run is not None:
            self.run.log({key: self._wandb.Image(fig)}, step=step)

    def finish(self) -> None:
        if self.enabled and self.run is not None:
            self.run.finish()
            self.run = None


@torch.no_grad()
def evaluate_test_slabs(
    model: BaseActorCritic,
    eval_batch: BatchTuple,
    config: TrainConfig,
    grid_scale: float,
    device: torch.device,
) -> tuple[dict[str, float], Any | None]:
    """Run a greedy rollout on a fixed held-out test batch and render populated slabs.

    Returns `(eval_metrics, matplotlib_figure_or_None)`.
    """
    num_slabs = int(eval_batch[0].shape[0])
    design_code = get_design_code(config.env.design_code)
    physics_engine = get_physics_engine(
        config.env.physics_engine,
        batch_size=num_slabs,
        canvas_size=config.env.canvas_size,
        max_columns=config.env.max_columns,
        grid_scale=grid_scale,
        device=device,
    )
    reward_calc = RewardCalculator(
        batch_size=num_slabs,
        device=device,
        **config.reward.model_dump(),
    )
    eval_env = VectorisedSlabEnv(
        dataloader=[eval_batch],
        physics_engine=physics_engine,
        design_code=design_code,
        batch_size=num_slabs,
        canvas_size=config.env.canvas_size,
        max_columns=config.env.max_columns,
        budget_factor=config.env.budget_factor,
        min_column_spacing=config.env.min_column_spacing,
        edge_dist_px=config.env.edge_dist_px,
        device=device,
        auto_reset=False,
        validate_actions=False,
        reward_calculator=reward_calc,
    )

    was_training = model.training
    model.eval()
    obs = eval_env.reset()

    finished = torch.zeros(num_slabs, dtype=torch.bool, device=device)
    snapshots: list[dict[str, Any] | None] = [None] * num_slabs

    for _ in range(config.env.max_columns):
        if bool(finished.all()):
            break

        # Greedy action selection from masked policy logits (falls back to sampled if non-UNet)
        actions = _greedy_actions(model, obs)
        obs, _rewards, terminated, truncated, info = eval_env.step(actions)
        done = terminated | truncated
        just_done = done & ~finished

        if bool(just_done.any()):
            for idx in just_done.nonzero(as_tuple=False).squeeze(-1).tolist():
                snapshots[idx] = _capture_snapshot(eval_env, info, idx)
            finished = finished | just_done

    # Capture any slab that didn't terminate within max_columns
    for idx in range(num_slabs):
        if snapshots[idx] is None:
            snapshots[idx] = _capture_snapshot(eval_env, info, idx)

    if was_training:
        model.train()

    final_snaps = [s for s in snapshots if s is not None]
    metrics = {
        "eval/pass_rate": float(np.mean([s["passed"] for s in final_snaps])),
        "eval/mean_cols": float(np.mean([s["num_cols"] for s in final_snaps])),
        "eval/mean_economy": float(np.mean([s["economy"] for s in final_snaps])),
        "eval/mean_max_util": float(np.mean([min(s["max_util"], 10.0) for s in final_snaps])),
    }
    fig = _render_test_slab_gallery(final_snaps, max_columns=config.env.max_columns)
    return metrics, fig


def _greedy_actions(model: BaseActorCritic, obs: Any) -> Tensor:
    """Pick argmax legal action per slab (uses actor logits if available, else samples)."""
    if hasattr(model, "_encode_spatial") and hasattr(model, "actor_encoder"):
        x = model._encode_spatial(obs)
        cond = model._encode_cond(obs)
        bottleneck, skips = model.actor_encoder(x, cond)
        h = bottleneck
        for up, skip in zip(model.actor_ups, reversed(skips), strict=True):
            h = up(h, skip, cond)
        logits = model.actor_head(h).flatten(1).masked_fill(~obs.flat_action_mask, -1e9)
        return logits.argmax(dim=-1)
    actions, _, _, _ = model.get_action_and_value(obs)
    return actions


def _capture_snapshot(eval_env: VectorisedSlabEnv, info: dict[str, Any], idx: int) -> dict[str, Any]:
    eng = eval_env.physics_engine
    k = int(eng.num_columns[idx].item())
    max_util = max(
        float(info["max_punching_util"][idx].item()),
        float(info["max_bending_util"][idx].item()),
        float(info["max_deflection_util"][idx].item()),
    )
    return {
        "voronoi": eng.voronoi_map[idx].detach().cpu().numpy().copy(),
        "walls": (eval_env.geometry[idx, int(CellType.STRUCTURAL_WALL)] > 0.5).detach().cpu().numpy().copy(),
        "coords": eng.col_coords[idx, :k].detach().cpu().numpy().copy(),
        "num_cols": k,
        "min_cols": int(info["min_columns"][idx].item()),
        "budget": int(info["column_budget"][idx].item()),
        "passed": bool(info["code_satisfied"][idx].item()),
        "economy": float(info["economy_factor"][idx].item()),
        "max_util": max_util,
    }


def _render_test_slab_gallery(snapshots: list[dict[str, Any]], max_columns: int) -> Any | None:
    """Render a headless Matplotlib gallery of populated test slabs with columns & Voronoi cells."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping W&B test slab image logging.")
        return None

    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.2))
    if n == 1:
        axes = [axes]

    for i, (ax, snap) in enumerate(zip(axes, snapshots, strict=True)):
        vor = snap["voronoi"]
        masked = np.ma.masked_where(vor < 0, vor)
        ax.imshow(masked, origin="upper", cmap="tab20", vmin=0, vmax=max_columns)

        wy, wx = np.where(snap["walls"])
        if wy.size > 0:
            ax.scatter(wx, wy, c="black", s=6, marker="s")

        coords = snap["coords"]
        if coords.shape[0] > 0:
            ax.scatter(
                coords[:, 1],
                coords[:, 0],
                c="white",
                edgecolors="black",
                s=55,
                linewidths=1.2,
                zorder=5,
            )

        status = "PASS" if snap["passed"] else "FAIL"
        color = "green" if snap["passed"] else "crimson"
        ax.set_title(
            f"Test {i} [{status}] | cols={snap['num_cols']} (min={snap['min_cols']}, bdg={snap['budget']})\n"
            f"u_max={snap['max_util']:.2f} | econ={snap['economy']:.2f}",
            fontsize=8.5,
            color=color,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    return fig
