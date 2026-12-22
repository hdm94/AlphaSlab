"""PureJaxRL-style PPO trainer for `alphaslab_jax` using `jax.lax.scan`, `jax.vmap`, and Flax NNX."""

from dataclasses import dataclass
import logging
from pathlib import Path
import pickle
import time
from typing import Any

from flax import nnx, struct
import jax
from jax import Array
import jax.numpy as jnp
import numpy as np
import optax

from alphaslab.training.config import TrainConfig
from alphaslab.training.logging_utils import WandbLogger, _render_test_slab_gallery
from alphaslab_jax.env.slab_env import SlabEnvConfig, reset, reset_from_slab, step, step_no_reset
from alphaslab_jax.models.unet import UNetActorCritic
from alphaslab_jax.types import CellType, CriticPrivObs, EnvObs, EnvState, SlabPool

logger = logging.getLogger(__name__)


@struct.dataclass
class CompactObs:
    """Compact rollout-buffer observation (~3.5x smaller than float32 one-hot `EnvObs`)."""

    geometry_idx: Array  # (B, H, W) uint8
    loading: Array  # (B, H, W) float_dtype (bf16 on GPU, fp32 on CPU)
    params: Array  # (B, P) float32
    action_mask: Array  # (B, H, W) bool
    budget_remaining: Array  # (B,) float32
    util_maps: Array  # (B, H, W, 3) float_dtype (bf16 on GPU, fp32 on CPU)
    priv_scalars: Array  # (B, 5) float32


def _pack_obs(obs: EnvObs, geometry_idx: Array, float_dtype: jnp.dtype) -> CompactObs:
    return CompactObs(
        geometry_idx=geometry_idx,
        loading=obs.loading.astype(float_dtype),
        params=obs.params,
        action_mask=obs.action_mask,
        budget_remaining=obs.budget_remaining,
        util_maps=obs.util_maps.astype(float_dtype),
        priv_scalars=obs.critic_priv.scalars,
    )


def _unpack_obs(c: CompactObs) -> EnvObs:
    return EnvObs(
        geometry=jax.nn.one_hot(c.geometry_idx, len(CellType), dtype=jnp.float32),
        loading=c.loading.astype(jnp.float32),
        params=c.params,
        action_mask=c.action_mask,
        budget_remaining=c.budget_remaining,
        util_maps=c.util_maps.astype(jnp.float32),
        critic_priv=CriticPrivObs(scalars=c.priv_scalars),
    )


@struct.dataclass
class Transition:
    obs: CompactObs
    done: Array  # (B,) float32 — whether `obs` was the start of a new episode
    action: Array  # (B,) int32
    log_prob: Array  # (B,) float32
    value: Array  # (B,) float32
    reward: Array  # (B,) float32
    ep_done: Array  # (B,) float32 — terminated | truncated after action
    passed: Array  # (B,) float32
    step_count: Array  # (B,) float32
    economy: Array  # (B,) float32
    passing_frac: Array  # (B,) float32
    in_arch_wall: Array  # (B,) float32


@struct.dataclass
class RunnerState:
    params: Any
    opt_state: optax.OptState
    env_state: EnvState
    last_done: Array  # (B,) float32
    ep_returns: Array  # (B,) float32
    rng: Array
    update_idx: Array  # () int32


@dataclass
class PPOHyperParams:
    num_envs: int
    num_steps: int
    num_updates: int
    num_minibatches: int
    update_epochs: int
    gamma: float
    gae_lambda: float
    clip_coef: float
    clip_vloss: bool
    ent_coef: float
    vf_coef: float
    norm_adv: bool


def _save_checkpoint(
    path: Path,
    params: Any,
    config: TrainConfig,
    update: int,
    global_step: int,
    opt_state: Any | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "update": update,
        "global_step": global_step,
        "params": jax.device_get(params),
        "config": config.model_dump(),
    }
    if opt_state is not None:
        payload["opt_state"] = jax.device_get(opt_state)
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def _make_update_fn(
    graphdef: Any,
    tx: optax.GradientTransformation,
    pool: SlabPool,
    env_cfg: SlabEnvConfig,
    hp: PPOHyperParams,
    obs_dtype: jnp.dtype = jnp.float32,
):
    """Build a single JIT-able PureJaxRL update step: rollout -> GAE -> minibatch epochs."""
    vmap_step = jax.vmap(step, in_axes=(0, 0, 0, None, None))
    batch_size = hp.num_envs * hp.num_steps
    minibatch_size = max(1, batch_size // hp.num_minibatches)
    num_mb = batch_size // minibatch_size

    def _update_step(runner: RunnerState, _unused: Any) -> tuple[RunnerState, dict[str, Array]]:
        params, opt_state, env_state, last_done, ep_returns, rng, update_idx = (
            runner.params,
            runner.opt_state,
            runner.env_state,
            runner.last_done,
            runner.ep_returns,
            runner.rng,
            runner.update_idx,
        )
        model = nnx.merge(graphdef, params)

        # --- 1. Rollout via lax.scan ---
        def _env_step(carry: tuple[EnvState, Array, Array], _u: Any):
            e_state, l_done, step_rng = carry
            step_rng, act_rng, rst_rng = jax.random.split(step_rng, 3)
            action, log_prob, _, value = model.get_action_and_value(e_state.obs, act_rng)

            rst_rngs = jax.random.split(rst_rng, hp.num_envs)
            next_e_state, _next_obs, reward, terminated, truncated, info = vmap_step(
                rst_rngs, e_state, action, pool, env_cfg
            )
            ep_done = (terminated | truncated).astype(jnp.float32)

            transition = Transition(
                obs=_pack_obs(e_state.obs, e_state.geometry_idx, obs_dtype),
                done=l_done,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                ep_done=ep_done,
                passed=info["code_satisfied"].astype(jnp.float32),
                step_count=info["step_count"].astype(jnp.float32),
                economy=info["economy_factor"].astype(jnp.float32),
                passing_frac=info["passing_frac"].astype(jnp.float32),
                in_arch_wall=info["in_arch_wall"].astype(jnp.float32),
            )
            return (next_e_state, ep_done, step_rng), transition

        rng, rollout_rng = jax.random.split(rng)
        (env_state, last_done, _), traj = jax.lax.scan(
            _env_step, (env_state, last_done, rollout_rng), None, length=hp.num_steps
        )
        next_value = model.get_value(env_state.obs)

        # --- Episode return tracking across scan ---
        def _ep_accum(ep_ret: Array, rew_done: tuple[Array, Array]):
            rew, done = rew_done
            ep_ret = ep_ret + rew
            finished_ret = ep_ret * done
            ep_ret = ep_ret * (1.0 - done)
            return ep_ret, finished_ret

        ep_returns, finished_returns = jax.lax.scan(
            _ep_accum, ep_returns, (traj.reward, traj.ep_done)
        )
        ep_count = jnp.sum(traj.ep_done)
        ep_denom = jnp.maximum(ep_count, 1.0)
        ep_pass_rate = jnp.sum(traj.passed * traj.ep_done) / ep_denom
        ep_mean_ret = jnp.sum(finished_returns) / ep_denom
        ep_mean_len = jnp.sum(traj.step_count * traj.ep_done) / ep_denom
        ep_mean_econ = jnp.sum(traj.economy * traj.ep_done) / ep_denom
        ep_mean_pass_frac = jnp.sum(traj.passing_frac * traj.ep_done) / ep_denom
        wall_col_frac = jnp.mean(traj.in_arch_wall)

        # --- 2. GAE via reverse lax.scan ---
        def _gae_step(carry: tuple[Array, Array], transition: Transition):
            gae, next_val = carry
            next_nonterm = 1.0 - transition.ep_done
            delta = transition.reward + hp.gamma * next_val * next_nonterm - transition.value
            gae = delta + hp.gamma * hp.gae_lambda * next_nonterm * gae
            return (gae, transition.value), gae

        _, advantages = jax.lax.scan(
            _gae_step,
            (jnp.zeros(hp.num_envs, dtype=jnp.float32), next_value),
            traj,
            reverse=True,
        )
        returns = advantages + traj.value

        # Flatten (T, B, ...) -> (T*B, ...)
        flat_obs = jax.tree_util.tree_map(lambda x: x.reshape((batch_size,) + x.shape[2:]), traj.obs)
        flat_actions = traj.action.reshape(batch_size)
        flat_log_probs = traj.log_prob.reshape(batch_size)
        flat_values = traj.value.reshape(batch_size)
        flat_adv = advantages.reshape(batch_size)
        flat_ret = returns.reshape(batch_size)

        # --- 3. PPO minibatch epochs via nested lax.scan ---
        def _loss_fn(p: Any, mb_cobs: CompactObs, mb_act: Array, mb_lp: Array, mb_val: Array, mb_adv: Array, mb_ret: Array, loss_rng: Array):
            m = nnx.merge(graphdef, p)
            mb_obs = _unpack_obs(mb_cobs)
            _, new_lp, entropy, new_val = m.get_action_and_value(mb_obs, loss_rng, action=mb_act)

            log_ratio = new_lp - mb_lp
            ratio = jnp.exp(log_ratio)
            approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
            clipfrac = jnp.mean((jnp.abs(ratio - 1.0) > hp.clip_coef).astype(jnp.float32))

            if hp.norm_adv:
                mb_adv = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + 1e-8)

            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * jnp.clip(ratio, 1.0 - hp.clip_coef, 1.0 + hp.clip_coef)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

            if hp.clip_vloss:
                v_unclipped = (new_val - mb_ret) ** 2
                v_clipped = mb_val + jnp.clip(new_val - mb_val, -hp.clip_coef, hp.clip_coef)
                v_loss = 0.5 * jnp.mean(jnp.maximum(v_unclipped, (v_clipped - mb_ret) ** 2))
            else:
                v_loss = 0.5 * jnp.mean((new_val - mb_ret) ** 2)

            ent_loss = jnp.mean(entropy)
            total_loss = pg_loss - hp.ent_coef * ent_loss + hp.vf_coef * v_loss
            return total_loss, (pg_loss, v_loss, ent_loss, approx_kl, clipfrac)

        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

        def _epoch_step(carry: tuple[Any, optax.OptState, Array], _u: Any):
            p, o_state, ep_rng = carry
            ep_rng, perm_rng = jax.random.split(ep_rng)
            perm = jax.random.permutation(perm_rng, batch_size)[: num_mb * minibatch_size]
            perm = perm.reshape(num_mb, minibatch_size)

            def _mb_step(mb_carry: tuple[Any, optax.OptState, Array], mb_inds: Array):
                mp, mo, mb_rng = mb_carry
                mb_rng, l_rng = jax.random.split(mb_rng)
                mb_obs = jax.tree_util.tree_map(lambda x: x[mb_inds], flat_obs)
                (_, aux), grads = grad_fn(
                    mp,
                    mb_obs,
                    flat_actions[mb_inds],
                    flat_log_probs[mb_inds],
                    flat_values[mb_inds],
                    flat_adv[mb_inds],
                    flat_ret[mb_inds],
                    l_rng,
                )
                updates, mo = tx.update(grads, mo, mp)
                mp = optax.apply_updates(mp, updates)
                return (mp, mo, mb_rng), aux

            (p, o_state, ep_rng), mb_aux = jax.lax.scan(_mb_step, (p, o_state, ep_rng), perm)
            return (p, o_state, ep_rng), jax.tree_util.tree_map(lambda x: x[-1], mb_aux)

        rng, train_rng = jax.random.split(rng)
        (params, opt_state, _), ep_aux = jax.lax.scan(
            _epoch_step, (params, opt_state, train_rng), None, length=hp.update_epochs
        )
        pg_loss, v_loss, ent, approx_kl, clipfrac = jax.tree_util.tree_map(lambda x: x[-1], ep_aux)

        metrics = {
            "ep_count": ep_count,
            "pass_rate": ep_pass_rate,
            "mean_return": ep_mean_ret,
            "mean_ep_len": ep_mean_len,
            "mean_economy": ep_mean_econ,
            "mean_passing_frac": ep_mean_pass_frac,
            "wall_col_frac": wall_col_frac,
            "pg_loss": pg_loss,
            "v_loss": v_loss,
            "entropy": ent,
            "approx_kl": approx_kl,
            "clipfrac": clipfrac,
        }
        next_runner = RunnerState(
            params=params,
            opt_state=opt_state,
            env_state=env_state,
            last_done=last_done,
            ep_returns=ep_returns,
            rng=rng,
            update_idx=update_idx + jnp.int32(1),
        )
        return next_runner, metrics

    return _update_step


def evaluate_test_slabs_jax(
    graphdef: Any,
    params: Any,
    eval_pool: SlabPool,
    env_cfg: SlabEnvConfig,
) -> tuple[dict[str, float], Any | None]:
    """Greedy rollout on fixed held-out test slabs + Matplotlib Voronoi gallery."""
    eval_cfg = env_cfg.replace(auto_reset=False)
    num_slabs = eval_pool.num_slabs
    model = nnx.merge(graphdef, params)

    state = jax.vmap(reset_from_slab, in_axes=(0, 0, 0, None))(
        eval_pool.geometry, eval_pool.loading, eval_pool.params, eval_cfg
    )
    vmap_step = jax.vmap(step_no_reset, in_axes=(0, 0, None))

    finished = np.zeros(num_slabs, dtype=bool)
    snapshots: list[dict[str, Any] | None] = [None] * num_slabs

    for _ in range(eval_cfg.max_columns):
        if finished.all():
            break
        logits, _ = model.get_logits_and_value(state.obs)
        actions = jnp.argmax(logits, axis=-1)
        state, _obs, _r, term, trunc, info = vmap_step(state, actions, eval_cfg)
        done = np.asarray(term | trunc)

        for idx in range(num_slabs):
            if not finished[idx] and done[idx]:
                snapshots[idx] = _capture_snapshot_jax(state, info, idx)
                finished[idx] = True

    for idx in range(num_slabs):
        if snapshots[idx] is None:
            snapshots[idx] = _capture_snapshot_jax(state, info, idx)

    snaps = [s for s in snapshots if s is not None]
    metrics = {
        "eval/pass_rate": float(np.mean([s["passed"] for s in snaps])),
        "eval/mean_cols": float(np.mean([s["num_cols"] for s in snaps])),
        "eval/mean_economy": float(np.mean([s["economy"] for s in snaps])),
        "eval/mean_max_util": float(np.mean([min(s["max_util"], 10.0) for s in snaps])),
    }
    fig = _render_test_slab_gallery(snaps[:4], max_columns=eval_cfg.max_columns)
    return metrics, fig


def _capture_snapshot_jax(state: EnvState, info: dict[str, Array], idx: int) -> dict[str, Any]:
    k = int(np.asarray(state.num_columns[idx]))
    max_util = max(
        float(np.asarray(info["max_punching_util"][idx])),
        float(np.asarray(info["max_bending_util"][idx])),
        float(np.asarray(info["max_deflection_util"][idx])),
    )
    return {
        "voronoi": np.asarray(state.voronoi_map[idx]).copy(),
        "walls": (np.asarray(state.geometry_idx[idx]) == int(CellType.STRUCTURAL_WALL)).copy(),
        "coords": np.asarray(state.col_coords[idx, :k]).copy(),
        "num_cols": k,
        "min_cols": int(np.asarray(info["min_columns"][idx])),
        "budget": int(np.asarray(info["column_budget"][idx])),
        "passed": bool(np.asarray(info["code_satisfied"][idx])),
        "economy": float(np.asarray(info["economy_factor"][idx])),
        "max_util": max_util,
    }


def train_ppo_jax(
    config: TrainConfig,
    pool: SlabPool,
    env_cfg: SlabEnvConfig,
    eval_pool: SlabPool | None = None,
    wb_logger: WandbLogger | None = None,
) -> dict[str, float]:
    """Run PureJaxRL PPO training in chunked `jax.lax.scan` blocks for live logging."""
    algo = config.algo
    batch_size = config.batch_size
    num_updates = max(1, config.total_timesteps // batch_size)
    chunk_size = max(1, min(config.logging.log_interval, num_updates))

    # Select BF16 compute on CUDA if requested
    default_dev = jax.devices()[0]
    use_bf16 = config.amp_bf16 and default_dev.platform == "gpu"
    model_dtype = jnp.bfloat16 if use_bf16 else jnp.float32
    logger.info("JAX device=%s | dtype=%s | pool_size=%d", default_dev, model_dtype, pool.num_slabs)

    model = UNetActorCritic(
        base_channels=config.model.base_channels,
        depth=config.model.depth,
        param_embed_dim=config.model.param_embed_dim,
        norm_groups=config.model.norm_groups,
        share_backbone=config.model.share_backbone,
        use_privileged_critic=config.model.use_privileged_critic,
        dtype=model_dtype,
        rngs=nnx.Rngs(config.seed),
    )
    graphdef, params = nnx.split(model)
    n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    logger.info("Instantiated Flax NNX UNetActorCritic with %s parameters", f"{n_params:,}")

    start_update = 0
    start_step = 0
    saved_opt_state = None
    if config.resume_from is not None:
        ckpt_path_in = Path(config.resume_from).expanduser()
        if not ckpt_path_in.is_absolute():
            ckpt_path_in = ckpt_path_in.resolve()
        with open(ckpt_path_in, "rb") as f:
            ckpt = pickle.load(f)
        start_update = int(ckpt["update"])
        start_step = int(ckpt.get("global_step", start_update * batch_size))
        params = jax.tree_util.tree_map(
            lambda ref, loaded: jnp.asarray(loaded, dtype=ref.dtype),
            params,
            ckpt["params"],
        )
        saved_opt_state = ckpt.get("opt_state")
        logger.info(
            "Resumed weights from %s (update=%d, global_step=%d, opt_state=%s)",
            ckpt_path_in,
            start_update,
            start_step,
            "loaded" if saved_opt_state is not None else "re-initialised",
        )

    remaining_updates = max(1, num_updates - start_update)
    if algo.anneal_lr:
        if saved_opt_state is not None:
            total_opt_steps = num_updates * algo.update_epochs * algo.num_minibatches
            lr_sched = optax.linear_schedule(algo.learning_rate, 0.0, total_opt_steps)
        else:
            frac_done = min(1.0, start_update / max(1, num_updates))
            resumed_lr = algo.learning_rate * (1.0 - frac_done)
            rem_opt_steps = remaining_updates * algo.update_epochs * algo.num_minibatches
            lr_sched = optax.linear_schedule(resumed_lr, 0.0, rem_opt_steps)
    else:
        lr_sched = algo.learning_rate

    tx = optax.chain(
        optax.clip_by_global_norm(algo.max_grad_norm),
        optax.adam(learning_rate=lr_sched, eps=1e-5),
    )
    opt_state = tx.init(params)
    if saved_opt_state is not None:
        opt_state = jax.tree_util.tree_map(
            lambda ref, loaded: jnp.asarray(loaded, dtype=ref.dtype),
            opt_state,
            saved_opt_state,
        )

    rng = jax.random.fold_in(jax.random.PRNGKey(config.seed), start_update)
    rng, rst_rng = jax.random.split(rng)
    env_state = jax.vmap(reset, in_axes=(0, None, None))(
        jax.random.split(rst_rng, config.env.num_envs), pool, env_cfg
    )
    runner = RunnerState(
        params=params,
        opt_state=opt_state,
        env_state=env_state,
        last_done=jnp.zeros(config.env.num_envs, dtype=jnp.float32),
        ep_returns=jnp.zeros(config.env.num_envs, dtype=jnp.float32),
        rng=rng,
        update_idx=jnp.array(start_update, dtype=jnp.int32),
    )

    hp = PPOHyperParams(
        num_envs=config.env.num_envs,
        num_steps=algo.num_steps,
        num_updates=num_updates,
        num_minibatches=algo.num_minibatches,
        update_epochs=algo.update_epochs,
        gamma=algo.gamma,
        gae_lambda=algo.gae_lambda,
        clip_coef=algo.clip_coef,
        clip_vloss=algo.clip_vloss,
        ent_coef=algo.ent_coef,
        vf_coef=algo.vf_coef,
        norm_adv=algo.norm_adv,
    )
    update_fn = _make_update_fn(graphdef, tx, pool, env_cfg, hp, obs_dtype=model_dtype)

    @jax.jit
    def _run_chunk(r: RunnerState):
        return jax.lax.scan(update_fn, r, None, length=chunk_size)

    @jax.jit
    def _run_one(r: RunnerState):
        return jax.lax.scan(update_fn, r, None, length=1)

    logger.info(
        "Starting PureJaxRL PPO: %d updates (%d timesteps, batch=%d, chunk=%d)",
        num_updates,
        num_updates * batch_size,
        batch_size,
        chunk_size,
    )

    start_time = time.perf_counter()
    update_done = start_update
    last_metrics: dict[str, float] = {}

    while update_done < num_updates:
        remaining = num_updates - update_done
        if remaining >= chunk_size:
            runner, chunk_metrics = _run_chunk(runner)
            steps_in_chunk = chunk_size
        else:
            runner, chunk_metrics = _run_one(runner)
            steps_in_chunk = 1

        # Synchronise once per chunk
        chunk_metrics = jax.device_get(chunk_metrics)
        update_done += steps_in_chunk
        global_step = update_done * batch_size
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        sps = max(0, global_step - start_step) / elapsed

        last_metrics = {
            "global_step": float(global_step),
            "sps": sps,
            "pass_rate": float(chunk_metrics["pass_rate"][-1]),
            "mean_return": float(chunk_metrics["mean_return"][-1]),
            "mean_ep_len": float(chunk_metrics["mean_ep_len"][-1]),
            "mean_economy": float(chunk_metrics["mean_economy"][-1]),
            "mean_passing_frac": float(chunk_metrics["mean_passing_frac"][-1]),
            "wall_col_frac": float(chunk_metrics["wall_col_frac"][-1]),
            "pg_loss": float(chunk_metrics["pg_loss"][-1]),
            "v_loss": float(chunk_metrics["v_loss"][-1]),
            "entropy": float(chunk_metrics["entropy"][-1]),
            "approx_kl": float(chunk_metrics["approx_kl"][-1]),
            "clipfrac": float(chunk_metrics["clipfrac"][-1]),
        }

        if wb_logger is not None:
            wb_logger.log_metrics(
                {
                    "episode/pass_rate": last_metrics["pass_rate"],
                    "episode/return": last_metrics["mean_return"],
                    "episode/length": last_metrics["mean_ep_len"],
                    "episode/economy_factor": last_metrics["mean_economy"],
                    "episode/passing_frac": last_metrics["mean_passing_frac"],
                    "episode/wall_col_frac": last_metrics["wall_col_frac"],
                    "train/pg_loss": last_metrics["pg_loss"],
                    "train/v_loss": last_metrics["v_loss"],
                    "train/entropy": last_metrics["entropy"],
                    "train/approx_kl": last_metrics["approx_kl"],
                    "train/clipfrac": last_metrics["clipfrac"],
                    "perf/sps": sps,
                },
                step=global_step,
            )

        logger.info(
            "Update %d/%d (step=%d, sps=%.0f) | ep=%d pass=%.1f%% ret=%.3f len=%.1f | "
            "pg=%.4f vf=%.4f ent=%.3f kl=%.4f clip=%.2f",
            update_done,
            num_updates,
            global_step,
            sps,
            int(chunk_metrics["ep_count"][-1]),
            100.0 * last_metrics["pass_rate"],
            last_metrics["mean_return"],
            last_metrics["mean_ep_len"],
            last_metrics["pg_loss"],
            last_metrics["v_loss"],
            last_metrics["entropy"],
            last_metrics["approx_kl"],
            last_metrics["clipfrac"],
        )

        eval_interval = config.logging.wandb.eval_interval
        if (
            eval_pool is not None
            and eval_interval > 0
            and (update_done == steps_in_chunk or update_done % eval_interval == 0 or update_done == num_updates)
        ):
            eval_metrics, fig = evaluate_test_slabs_jax(graphdef, runner.params, eval_pool, env_cfg)
            if wb_logger is not None:
                wb_logger.log_metrics(eval_metrics, step=global_step)
                if fig is not None:
                    wb_logger.log_figure("eval/test_slabs", fig, step=global_step)
            if fig is not None:
                import matplotlib.pyplot as plt

                plt.close(fig)

        if config.logging.save_interval > 0 and (
            update_done % config.logging.save_interval == 0 or update_done == num_updates
        ):
            ckpt_path = Path(config.logging.checkpoint_dir) / f"{config.exp_name}_jax_u{update_done:05d}.pkl"
            _save_checkpoint(ckpt_path, runner.params, config, update_done, global_step, opt_state=runner.opt_state)
            logger.info("Saved checkpoint to %s", ckpt_path)
            if wb_logger is not None:
                wb_logger.log_checkpoint(ckpt_path, update_done, global_step)

    return last_metrics
