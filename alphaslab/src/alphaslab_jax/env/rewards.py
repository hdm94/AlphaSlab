"""Pure-JAX configurable reward functions for AlphaSlab."""

from flax import struct
from jax import Array
import jax.numpy as jnp

from alphaslab_jax.types import VerificationResult


@struct.dataclass
class RewardConfig:
    """Reward shaping and terminal bonus/penalty weights."""

    base_pass_reward: float = 1.0
    economy_bonus: float = 5.0
    failure_penalty: float = -1.0
    dense_passing_weight: float = 1.0
    open_slab_column_penalty: float = -0.4


def passing_fraction(verification: VerificationResult, slab_mask: Array) -> Array:
    """Fraction of supported slab cells with shear, bending, and deflection util <= 1.0."""
    cell_ok = (
        (verification.shear_util_map <= 1.0)
        & (verification.bending_util_map <= 1.0)
        & (verification.deflection_util_map <= 1.0)
        & slab_mask
    )
    slab_cells = jnp.maximum(jnp.sum(slab_mask).astype(jnp.float32), 1.0)
    return jnp.sum(cell_ok).astype(jnp.float32) / slab_cells


def compute_reward(
    verification: VerificationResult,
    slab_mask: Array,
    prev_passing_frac: Array,
    economy_factor: Array,
    failed: Array,
    in_arch_wall: Array | None = None,
    cfg: RewardConfig = RewardConfig(),
) -> tuple[Array, Array]:
    """Compute `(reward, new_passing_frac)` for a single step."""
    new_passing_frac = passing_fraction(verification, slab_mask)
    dense_reward = cfg.dense_passing_weight * (new_passing_frac - prev_passing_frac)

    placement_penalty = (
        jnp.zeros((), dtype=jnp.float32)
        if in_arch_wall is None
        else jnp.where(in_arch_wall, 0.0, cfg.open_slab_column_penalty)
    )

    pass_reward = cfg.base_pass_reward + cfg.economy_bonus * economy_factor
    terminal_reward = jnp.where(
        verification.passed,
        pass_reward,
        jnp.where(failed, cfg.failure_penalty, 0.0),
    )
    return dense_reward + placement_penalty + terminal_reward, new_passing_frac
