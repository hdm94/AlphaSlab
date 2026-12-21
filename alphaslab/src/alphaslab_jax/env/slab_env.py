"""Pure-JAX single-environment slab column placement (composed with `jax.vmap` & `jax.lax.scan`)."""

import math
from typing import Any

from flax import struct
import jax
from jax import Array
import jax.numpy as jnp

from alphaslab_jax.design_codes.eurocode2 import EC2Config, tributary_limits, verify
from alphaslab_jax.env.rewards import RewardConfig, compute_reward, passing_fraction
from alphaslab_jax.physics.voronoi import (
    VoronoiConfig,
    add_column,
    compute_load_effects,
    init_voronoi_state,
)
from alphaslab_jax.types import (
    CellType,
    CriticPrivObs,
    EnvObs,
    EnvState,
    SlabPool,
    VerificationResult,
)

_PRIV_CAP = 1e4


@struct.dataclass
class SlabEnvConfig:
    """Static configuration for `alphaslab_jax.env.slab_env`."""

    canvas_h: int = 48
    canvas_w: int = 48
    max_columns: int = 20
    budget_factor: float = 2.0
    grid_scale: float = 0.5
    min_column_spacing: float = 1.0  # [m]
    edge_dist_px: int = 2  # [cells]
    auto_reset: bool = True
    default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0)
    k_hog: float = 12.0
    k_sag: float = 24.0
    k_deflection: float = 384.0
    ec2: EC2Config = EC2Config()
    reward: RewardConfig = RewardConfig()

    @property
    def min_column_spacing_px(self) -> int:
        return (
            int(math.ceil(self.min_column_spacing / self.grid_scale))
            if self.min_column_spacing > 0.0
            else 0
        )

    @property
    def voronoi(self) -> VoronoiConfig:
        c1, c2, _ = self.default_col_section
        return VoronoiConfig(
            canvas_h=self.canvas_h,
            canvas_w=self.canvas_w,
            max_columns=self.max_columns,
            grid_scale=self.grid_scale,
            default_col_section=self.default_col_section,
            col_radius=0.5 * min(c1, c2),
            k_hog=self.k_hog,
            k_sag=self.k_sag,
            k_deflection=self.k_deflection,
        )


def _conv2d_same(mask_f32: Array, kernel_f32: Array) -> Array:
    """Single-channel 2D convolution `(H, W) * (kh, kw) -> (H, W)` with SAME zero-padding."""
    inp = mask_f32[None, None, :, :]  # (1, 1, H, W)
    ker = kernel_f32[None, None, :, :]  # (1, 1, kh, kw)
    out = jax.lax.conv_general_dilated(
        inp,
        ker,
        window_strides=(1, 1),
        padding="SAME",
    )
    return out[0, 0]


def _compute_static_mask(geometry_idx: Array, edge_dist_px: int) -> Array:
    """Erode supported floor plate (`SLAB | ARCHITECTURAL_WALL`) by `edge_dist_px`."""
    cross = jnp.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    supported = (
        (geometry_idx == int(CellType.SLAB))
        | (geometry_idx == int(CellType.ARCHITECTURAL_WALL))
    ).astype(jnp.float32)
    for _ in range(edge_dist_px):
        supported = (_conv2d_same(supported, cross) >= 4.5).astype(jnp.float32)
    return supported > 0.5


def _compute_action_mask(
    geometry_idx: Array,
    static_mask: Array,
    min_column_spacing_px: int,
) -> Array:
    """Exclude cells within `min_column_spacing_px` disk of any placed column."""
    columns = (geometry_idx == int(CellType.COLUMN)).astype(jnp.float32)
    if min_column_spacing_px == 0:
        return static_mask & (columns == 0.0)

    coords = jnp.arange(-min_column_spacing_px, min_column_spacing_px + 1)
    yy, xx = jnp.meshgrid(coords, coords, indexing="ij")
    disk = ((xx**2 + yy**2) <= min_column_spacing_px**2).astype(jnp.float32)
    excluded = _conv2d_same(columns, disk) > 0.5
    return static_mask & (~excluded)


def _estimate_budgets(
    slab_mask: Array,
    loading: Array,
    params: Array,
    cfg: SlabEnvConfig,
) -> tuple[Array, Array]:
    """Compute theoretical `(min_columns, column_budget)` scalars from shear, moment, deflection."""
    cell_area = cfg.grid_scale**2
    slab_area = jnp.maximum(jnp.sum(slab_mask).astype(jnp.float32), 1.0) * cell_area
    total_load = jnp.sum(loading * slab_mask.astype(jnp.float32)) * cell_area
    q_avg = jnp.maximum(total_load / slab_area, 1e-6)

    limits = tributary_limits(
        q=q_avg,
        params=params,
        col_section=jnp.asarray(cfg.default_col_section, dtype=jnp.float32),
        k_hog=cfg.k_hog,
        k_deflection=cfg.k_deflection,
        cfg=cfg.ec2,
    )
    min_cols = jnp.clip(
        jnp.ceil(slab_area / limits.a_max).astype(jnp.int32),
        1,
        cfg.max_columns,
    )
    budget = jnp.clip(
        jnp.ceil(cfg.budget_factor * min_cols.astype(jnp.float32)).astype(jnp.int32),
        1,
        cfg.max_columns,
    )
    return min_cols, budget


def _squash(x: Array) -> Array:
    return jnp.log1p(jnp.clip(x, 0.0, _PRIV_CAP))


def _build_obs(
    geometry_idx: Array,
    loading: Array,
    params: Array,
    action_mask: Array,
    step_count: Array,
    min_columns: Array,
    column_budget: Array,
    verification: VerificationResult,
    cfg: SlabEnvConfig,
) -> EnvObs:
    geom_oh = jax.nn.one_hot(geometry_idx, len(CellType), dtype=jnp.float32)  # (H, W, 5)
    util_maps = jnp.stack(
        [
            _squash(verification.shear_util_map),
            _squash(verification.bending_util_map),
            _squash(verification.deflection_util_map),
        ],
        axis=-1,
    )  # (H, W, 3)

    budget_f = jnp.maximum(column_budget.astype(jnp.float32), 1.0)
    budget_remaining = jnp.maximum((budget_f - step_count.astype(jnp.float32)) / budget_f, 0.0)

    columns_saved = (column_budget - step_count).astype(jnp.float32)
    max_saveable = jnp.maximum((column_budget - min_columns).astype(jnp.float32), 1.0)
    economy_factor = jnp.maximum(columns_saved / max_saveable, 0.0)
    min_col_ratio = min_columns.astype(jnp.float32) / float(cfg.max_columns)

    priv_scalars = jnp.stack(
        [
            _squash(verification.max_punching_util),
            _squash(verification.max_bending_util),
            _squash(verification.max_deflection_util),
            min_col_ratio,
            economy_factor,
        ],
        axis=0,
    )  # (5,)

    return EnvObs(
        geometry=geom_oh,
        loading=loading.astype(jnp.float32),
        params=params.astype(jnp.float32),
        action_mask=action_mask,
        budget_remaining=budget_remaining,
        util_maps=util_maps,
        critic_priv=CriticPrivObs(scalars=priv_scalars),
    )


def reset_from_slab(
    geometry_idx: Array,
    loading: Array,
    params: Array,
    cfg: SlabEnvConfig,
    wall_dist_sq: Array | None = None,
) -> EnvState:
    """Initialise an `EnvState` from an explicit `(geometry_idx, loading, params)` slab."""
    geom_u8 = geometry_idx.astype(jnp.uint8)
    load_f32 = loading.astype(jnp.float32)
    params_f32 = params.astype(jnp.float32)

    static_mask = _compute_static_mask(geom_u8, cfg.edge_dist_px)
    action_mask = _compute_action_mask(geom_u8, static_mask, cfg.min_column_spacing_px)
    slab_mask, min_dist_sq, voronoi_map, col_coords, col_sections, num_columns = init_voronoi_state(
        geom_u8, cfg.voronoi, wall_dist_sq=wall_dist_sq
    )
    min_columns, column_budget = _estimate_budgets(slab_mask, load_f32, params_f32, cfg)
    step_count = jnp.array(0, dtype=jnp.int32)

    load_effects = compute_load_effects(
        slab_mask, min_dist_sq, voronoi_map, col_sections, load_f32, params_f32, cfg.voronoi
    )
    verification = verify(load_effects, params_f32, cfg.ec2)
    prev_passing_frac = passing_fraction(verification, slab_mask)
    obs = _build_obs(
        geom_u8,
        load_f32,
        params_f32,
        action_mask,
        step_count,
        min_columns,
        column_budget,
        verification,
        cfg,
    )

    return EnvState(
        geometry_idx=geom_u8,
        loading=load_f32,
        params=params_f32,
        static_mask=static_mask,
        action_mask=action_mask,
        slab_mask=slab_mask,
        min_dist_sq=min_dist_sq,
        voronoi_map=voronoi_map,
        col_coords=col_coords,
        col_sections=col_sections,
        num_columns=num_columns,
        step_count=step_count,
        min_columns=min_columns,
        column_budget=column_budget,
        prev_passing_frac=prev_passing_frac,
        obs=obs,
    )


def reset(rng: Array, pool: SlabPool, cfg: SlabEnvConfig) -> EnvState:
    """Sample a random slab from the GPU-resident `SlabPool` and initialise `EnvState`."""
    idx = jax.random.randint(rng, shape=(), minval=0, maxval=pool.num_slabs)
    return reset_from_slab(
        pool.geometry[idx],
        pool.loading[idx],
        pool.params[idx],
        cfg,
        wall_dist_sq=pool.wall_dist_sq[idx],
    )


def step_no_reset(
    state: EnvState,
    action: Array,
    cfg: SlabEnvConfig,
) -> tuple[EnvState, EnvObs, Array, Array, Array, dict[str, Any]]:
    """Advance one slab by placing a column at flat index `action = row * W + col`."""
    row = (action // cfg.canvas_w).astype(jnp.int32)
    col = (action % cfg.canvas_w).astype(jnp.int32)

    # Record whether the chosen cell is inside an architectural wall BEFORE overwriting
    in_arch_wall = state.geometry_idx[row, col] == jnp.uint8(CellType.ARCHITECTURAL_WALL)

    # Flip placed cell to COLUMN
    geom_u8 = state.geometry_idx.at[row, col].set(jnp.uint8(CellType.COLUMN))
    step_count = state.step_count + jnp.int32(1)
    action_mask = _compute_action_mask(geom_u8, state.static_mask, cfg.min_column_spacing_px)
    no_valid_actions = ~jnp.any(action_mask)

    min_dist_sq, voronoi_map, col_coords, col_sections, num_columns = add_column(
        state.slab_mask,
        state.min_dist_sq,
        state.voronoi_map,
        state.col_coords,
        state.col_sections,
        state.num_columns,
        row,
        col,
        cfg.voronoi,
    )

    load_effects = compute_load_effects(
        state.slab_mask,
        min_dist_sq,
        voronoi_map,
        col_sections,
        state.loading,
        state.params,
        cfg.voronoi,
    )
    verification = verify(load_effects, state.params, cfg.ec2)

    columns_saved = (state.column_budget - step_count).astype(jnp.float32)
    max_saveable = jnp.maximum((state.column_budget - state.min_columns).astype(jnp.float32), 1.0)
    economy_factor = jnp.maximum(columns_saved / max_saveable, 0.0)

    budget_exhausted = step_count >= state.column_budget
    failed = (budget_exhausted | no_valid_actions) & (~verification.passed)
    reward, new_passing_frac = compute_reward(
        verification=verification,
        slab_mask=state.slab_mask,
        prev_passing_frac=state.prev_passing_frac,
        economy_factor=economy_factor,
        failed=failed,
        in_arch_wall=in_arch_wall,
        cfg=cfg.reward,
    )

    terminated = verification.passed | no_valid_actions
    truncated = budget_exhausted & (~terminated)

    obs = _build_obs(
        geom_u8,
        state.loading,
        state.params,
        action_mask,
        step_count,
        state.min_columns,
        state.column_budget,
        verification,
        cfg,
    )
    next_state = EnvState(
        geometry_idx=geom_u8,
        loading=state.loading,
        params=state.params,
        static_mask=state.static_mask,
        action_mask=action_mask,
        slab_mask=state.slab_mask,
        min_dist_sq=min_dist_sq,
        voronoi_map=voronoi_map,
        col_coords=col_coords,
        col_sections=col_sections,
        num_columns=num_columns,
        step_count=step_count,
        min_columns=state.min_columns,
        column_budget=state.column_budget,
        prev_passing_frac=new_passing_frac,
        obs=obs,
    )
    info = {
        "code_satisfied": verification.passed,
        "budget_exhausted": budget_exhausted,
        "no_valid_actions": no_valid_actions,
        "step_count": step_count,
        "max_punching_util": verification.max_punching_util,
        "max_bending_util": verification.max_bending_util,
        "max_deflection_util": verification.max_deflection_util,
        "passing_frac": new_passing_frac,
        "economy_factor": economy_factor,
        "min_columns": state.min_columns,
        "column_budget": state.column_budget,
        "in_arch_wall": in_arch_wall,
    }
    return next_state, obs, reward, terminated, truncated, info


def step(
    rng: Array,
    state: EnvState,
    action: Array,
    pool: SlabPool,
    cfg: SlabEnvConfig,
) -> tuple[EnvState, EnvObs, Array, Array, Array, dict[str, Any]]:
    """Step one env with lazy auto-reset (`lax.cond`) on `terminated | truncated`."""
    stepped_state, obs, reward, terminated, truncated, info = step_no_reset(state, action, cfg)
    if not cfg.auto_reset:
        return stepped_state, obs, reward, terminated, truncated, info

    done = terminated | truncated
    next_state = jax.lax.cond(
        done,
        lambda: reset(rng, pool, cfg),
        lambda: stepped_state,
    )
    return next_state, next_state.obs, reward, terminated, truncated, info
