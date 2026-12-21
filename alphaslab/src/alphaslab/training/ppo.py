"""CleanRL-style GPU-native PPO trainer and rollout buffer for AlphaSlab."""

import logging
from pathlib import Path
import time

import torch
from torch import Tensor, nn

from alphaslab.data_models import CellType, CriticPrivObs, ParamIdx
from alphaslab.env.vectorised_env import BatchTuple, EnvObs, VectorisedSlabEnv
from alphaslab.models.base import BaseActorCritic
from alphaslab.training.config import TrainConfig
from alphaslab.training.logging_utils import WandbLogger, evaluate_test_slabs

logger = logging.getLogger(__name__)


class RolloutBuffer:
    """Pre-allocated GPU rollout storage of shape `(num_steps, num_envs, ...)`."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        canvas_size: tuple[int, int],
        device: torch.device,
        num_cell_types: int = len(CellType),
        param_dim: int = len(ParamIdx),
        util_map_channels: int = 3,
        priv_scalar_dim: int = 5,
    ) -> None:
        h, w = canvas_size
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device

        # Observations
        self.geometry = torch.zeros((num_steps, num_envs, num_cell_types, h, w), dtype=torch.float32, device=device)
        self.loading = torch.zeros((num_steps, num_envs, h, w), dtype=torch.float32, device=device)
        self.params = torch.zeros((num_steps, num_envs, param_dim), dtype=torch.float32, device=device)
        self.action_mask = torch.zeros((num_steps, num_envs, h, w), dtype=torch.bool, device=device)
        self.budget_remaining = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.util_maps = torch.zeros((num_steps, num_envs, util_map_channels, h, w), dtype=torch.float32, device=device)
        self.priv_scalars = torch.zeros((num_steps, num_envs, priv_scalar_dim), dtype=torch.float32, device=device)

        # Transitions
        self.actions = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        # Computed after rollout
        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

    def store(
        self,
        step: int,
        obs: EnvObs,
        done: Tensor,
        action: Tensor,
        log_prob: Tensor,
        value: Tensor,
        reward: Tensor,
    ) -> None:
        self.geometry[step] = obs.geometry
        self.loading[step] = obs.loading
        self.params[step] = obs.params
        self.action_mask[step] = obs.action_mask
        self.budget_remaining[step] = obs.budget_remaining
        self.util_maps[step] = obs.util_maps
        if obs.critic_priv is not None:
            self.priv_scalars[step] = obs.critic_priv.scalars

        self.dones[step] = done
        self.actions[step] = action
        self.log_probs[step] = log_prob
        self.values[step] = value
        self.rewards[step] = reward

    def compute_gae(
        self,
        next_value: Tensor,
        next_done: Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute Generalized Advantage Estimation and lambda-returns in-place."""
        last_gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_nonterminal = 1.0 - next_done
                next_val = next_value
            else:
                next_nonterminal = 1.0 - self.dones[t + 1]
                next_val = self.values[t + 1]

            delta = self.rewards[t] + gamma * next_val * next_nonterminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def build_flat_views(self) -> dict[str, Tensor]:
        """Flatten `(T, B, ...)` storage to `(T * B, ...)` once before minibatch epochs."""
        return {
            "geometry": self.geometry.flatten(0, 1),
            "loading": self.loading.flatten(0, 1),
            "params": self.params.flatten(0, 1),
            "action_mask": self.action_mask.flatten(0, 1),
            "budget_remaining": self.budget_remaining.flatten(0, 1),
            "util_maps": self.util_maps.flatten(0, 1),
            "priv_scalars": self.priv_scalars.flatten(0, 1),
            "actions": self.actions.flatten(0, 1),
            "log_probs": self.log_probs.flatten(0, 1),
            "values": self.values.flatten(0, 1),
            "advantages": self.advantages.flatten(0, 1),
            "returns": self.returns.flatten(0, 1),
        }

    @staticmethod
    def slice_obs(flat: dict[str, Tensor], mb_inds: Tensor) -> EnvObs:
        return EnvObs(
            geometry=flat["geometry"][mb_inds],
            loading=flat["loading"][mb_inds],
            params=flat["params"][mb_inds],
            action_mask=flat["action_mask"][mb_inds],
            budget_remaining=flat["budget_remaining"][mb_inds],
            util_maps=flat["util_maps"][mb_inds],
            critic_priv=CriticPrivObs(
                scalars=flat["priv_scalars"][mb_inds],
            ),
        )


class PPOTrainer:
    """CleanRL-style PPO training loop over `VectorisedSlabEnv`."""

    def __init__(
        self,
        config: TrainConfig,
        env: VectorisedSlabEnv,
        model: BaseActorCritic,
        device: torch.device,
        wb_logger: WandbLogger | None = None,
        eval_batch: BatchTuple | None = None,
        grid_scale: float = 0.5,
    ) -> None:
        self.config = config
        self.env = env
        self.model = model.to(device)
        self.device = device
        self.wb_logger = wb_logger
        self.eval_batch = eval_batch
        self.grid_scale = grid_scale

        self.use_bf16 = (
            config.amp_bf16
            and device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        if self.use_bf16:
            logger.info("Enabled CUDA bfloat16 mixed precision (autocast)")

        if config.compile_model:
            logger.info("Compiling actor-critic forward methods with torch.compile")
            self._get_action_and_value = torch.compile(self.model.get_action_and_value)
            self._get_value = torch.compile(self.model.get_value)
        else:
            self._get_action_and_value = self.model.get_action_and_value
            self._get_value = self.model.get_value

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.algo.learning_rate,
            eps=1e-5,
        )
        self.buffer = RolloutBuffer(
            num_steps=config.algo.num_steps,
            num_envs=config.env.num_envs,
            canvas_size=config.env.canvas_size,
            device=device,
        )

    def _save_checkpoint(self, update: int, global_step: int) -> Path:
        ckpt_dir = Path(self.config.logging.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{self.config.exp_name}_u{update:05d}.pt"
        torch.save(
            {
                "update": update,
                "global_step": global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config.model_dump(),
            },
            path,
        )
        return path

    def train(self) -> dict[str, float]:
        cfg = self.config
        algo = cfg.algo
        batch_size = cfg.batch_size
        minibatch_size = max(1, cfg.minibatch_size)
        num_updates = max(1, cfg.total_timesteps // batch_size)

        obs = self.env.reset()
        next_done = torch.zeros(cfg.env.num_envs, dtype=torch.float32, device=self.device)
        ep_returns = torch.zeros(cfg.env.num_envs, dtype=torch.float32, device=self.device)

        global_step = 0
        start_time = time.perf_counter()
        last_metrics: dict[str, float] = {}

        logger.info(
            "Starting PPO training: %d updates (%d timesteps, batch=%d, minibatch=%d)",
            num_updates,
            num_updates * batch_size,
            batch_size,
            minibatch_size,
        )

        for update in range(1, num_updates + 1):
            if algo.anneal_lr:
                frac = 1.0 - (update - 1.0) / num_updates
                self.optimizer.param_groups[0]["lr"] = frac * algo.learning_rate

            # --- 1. Rollout collection (branchless GPU stat accumulation; zero per-step .item() syncs) ---
            ep_count_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ep_pass_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ep_return_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ep_len_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ep_econ_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ep_pass_frac_t = torch.zeros((), dtype=torch.float32, device=self.device)
            wall_col_t = torch.zeros((), dtype=torch.float32, device=self.device)

            self.model.eval()
            with torch.no_grad(), torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                for step in range(algo.num_steps):
                    global_step += cfg.env.num_envs
                    action, log_prob, _, value = self._get_action_and_value(obs)
                    next_obs, reward, terminated, truncated, info = self.env.step(action)

                    self.buffer.store(step, obs, next_done, action, log_prob, value, reward)

                    ep_returns = ep_returns + reward
                    done_f = (terminated | truncated).to(dtype=torch.float32)
                    ep_count_t += done_f.sum()
                    ep_pass_t += (info["code_satisfied"].to(dtype=torch.float32) * done_f).sum()
                    ep_return_t += (ep_returns * done_f).sum()
                    ep_len_t += (info["step_count"].to(dtype=torch.float32) * done_f).sum()
                    ep_econ_t += (info["economy_factor"] * done_f).sum()
                    ep_pass_frac_t += (info["passing_frac"] * done_f).sum()
                    if "in_arch_wall" in info:
                        wall_col_t += info["in_arch_wall"].to(dtype=torch.float32).mean()
                    ep_returns = ep_returns * (1.0 - done_f)

                    obs = next_obs
                    next_done = done_f

                next_value = self._get_value(obs)
                self.buffer.compute_gae(next_value, next_done, algo.gamma, algo.gae_lambda)

            # --- 2. PPO minibatch updates ---
            self.model.train()
            flat = self.buffer.build_flat_views()
            pg_loss_t = torch.zeros((), dtype=torch.float32, device=self.device)
            v_loss_t = torch.zeros((), dtype=torch.float32, device=self.device)
            ent_t = torch.zeros((), dtype=torch.float32, device=self.device)
            kl_t = torch.zeros((), dtype=torch.float32, device=self.device)
            clipfrac_t = torch.zeros((), dtype=torch.float32, device=self.device)

            for _epoch in range(algo.update_epochs):
                perm = torch.randperm(batch_size, device=self.device)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = perm[start : start + minibatch_size]
                    mb_obs = self.buffer.slice_obs(flat, mb_inds)
                    with torch.amp.autocast(
                        device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16
                    ):
                        _, new_log_prob, entropy, new_value = self._get_action_and_value(
                            mb_obs, flat["actions"][mb_inds]
                        )

                    log_ratio = new_log_prob - flat["log_probs"][mb_inds]
                    ratio = log_ratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > algo.clip_coef).float().mean()

                    mb_adv = flat["advantages"][mb_inds]
                    if algo.norm_adv and mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    # Policy loss
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - algo.clip_coef, 1.0 + algo.clip_coef)
                    pg_loss = torch.maximum(pg_loss1, pg_loss2).mean()

                    # Value loss
                    mb_ret = flat["returns"][mb_inds]
                    if algo.clip_vloss:
                        mb_old_val = flat["values"][mb_inds]
                        v_loss_unclipped = (new_value - mb_ret).pow(2)
                        v_clipped = mb_old_val + torch.clamp(
                            new_value - mb_old_val, -algo.clip_coef, algo.clip_coef
                        )
                        v_loss_clipped = (v_clipped - mb_ret).pow(2)
                        v_loss = 0.5 * torch.maximum(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * (new_value - mb_ret).pow(2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - algo.ent_coef * entropy_loss + algo.vf_coef * v_loss

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), algo.max_grad_norm)
                    self.optimizer.step()

                    pg_loss_t = pg_loss.detach()
                    v_loss_t = v_loss.detach()
                    ent_t = entropy_loss.detach()
                    kl_t = approx_kl.detach()
                    clipfrac_t = clipfrac.detach()

                if algo.target_kl is not None and float(kl_t.item()) > algo.target_kl:
                    break

            # Single GPU -> CPU sync per update
            stats = torch.stack(
                [
                    ep_count_t,
                    ep_pass_t,
                    ep_return_t,
                    ep_len_t,
                    ep_econ_t,
                    ep_pass_frac_t,
                    wall_col_t,
                    pg_loss_t,
                    v_loss_t,
                    ent_t,
                    kl_t,
                    clipfrac_t,
                ]
            ).tolist()
            (
                ep_count_f,
                ep_pass_count,
                ep_return_sum,
                ep_len_sum,
                ep_econ_sum,
                ep_pass_frac_sum,
                wall_col_sum,
                pg_loss_val,
                v_loss_val,
                ent_val,
                kl_val,
                clipfrac_val,
            ) = stats
            ep_count = int(ep_count_f)

            elapsed = max(time.perf_counter() - start_time, 1e-6)
            sps = global_step / elapsed
            pass_rate = ep_pass_count / ep_count if ep_count > 0 else 0.0
            mean_ret = ep_return_sum / ep_count if ep_count > 0 else 0.0
            mean_len = ep_len_sum / ep_count if ep_count > 0 else 0.0
            mean_econ = ep_econ_sum / ep_count if ep_count > 0 else 0.0
            mean_pass_frac = ep_pass_frac_sum / ep_count if ep_count > 0 else 0.0
            wall_col_frac = wall_col_sum / max(algo.num_steps, 1)
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            last_metrics = {
                "global_step": float(global_step),
                "sps": sps,
                "pass_rate": pass_rate,
                "mean_return": mean_ret,
                "mean_ep_len": mean_len,
                "mean_economy": mean_econ,
                "mean_passing_frac": mean_pass_frac,
                "wall_col_frac": wall_col_frac,
                "pg_loss": pg_loss_val,
                "v_loss": v_loss_val,
                "entropy": ent_val,
                "approx_kl": kl_val,
                "clipfrac": clipfrac_val,
                "lr": current_lr,
            }

            if self.wb_logger is not None:
                self.wb_logger.log_metrics(
                    {
                        "episode/pass_rate": pass_rate,
                        "episode/return": mean_ret,
                        "episode/length": mean_len,
                        "episode/economy_factor": mean_econ,
                        "episode/passing_frac": mean_pass_frac,
                        "episode/wall_col_frac": wall_col_frac,
                        "train/pg_loss": pg_loss_val,
                        "train/v_loss": v_loss_val,
                        "train/entropy": ent_val,
                        "train/approx_kl": kl_val,
                        "train/clipfrac": clipfrac_val,
                        "train/lr": current_lr,
                        "perf/sps": sps,
                    },
                    step=global_step,
                )

            if update == 1 or update % cfg.logging.log_interval == 0 or update == num_updates:
                logger.info(
                    "Update %d/%d (step=%d, sps=%.0f) | ep=%d pass=%.1f%% ret=%.3f len=%.1f | "
                    "pg=%.4f vf=%.4f ent=%.3f kl=%.4f clip=%.2f",
                    update,
                    num_updates,
                    global_step,
                    sps,
                    ep_count,
                    100.0 * pass_rate,
                    mean_ret,
                    mean_len,
                    pg_loss_val,
                    v_loss_val,
                    ent_val,
                    kl_val,
                    clipfrac_val,
                )

            eval_interval = cfg.logging.wandb.eval_interval
            if (
                self.eval_batch is not None
                and eval_interval > 0
                and (update == 1 or update % eval_interval == 0 or update == num_updates)
            ):
                eval_metrics, fig = evaluate_test_slabs(
                    model=self.model,
                    eval_batch=self.eval_batch,
                    config=cfg,
                    grid_scale=self.grid_scale,
                    device=self.device,
                )
                if self.wb_logger is not None:
                    self.wb_logger.log_metrics(eval_metrics, step=global_step)
                    if fig is not None:
                        self.wb_logger.log_figure("eval/test_slabs", fig, step=global_step)
                if fig is not None:
                    import matplotlib.pyplot as plt

                    plt.close(fig)

            if cfg.logging.save_interval > 0 and (update % cfg.logging.save_interval == 0 or update == num_updates):
                ckpt_path = self._save_checkpoint(update, global_step)
                logger.info("Saved checkpoint to %s", ckpt_path)
                if self.wb_logger is not None:
                    self.wb_logger.log_checkpoint(ckpt_path, update, global_step)

        return last_metrics
