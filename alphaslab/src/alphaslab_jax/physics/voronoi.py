"""Pure-JAX Voronoi tributary-area physics engine (single-env, composed with `jax.vmap`)."""

import math

from flax import struct
from jax import Array
import jax.numpy as jnp

from alphaslab_jax.types import CellType, LoadEffects, ParamIdx


@struct.dataclass
class VoronoiConfig:
    """Static configuration for the Voronoi tributary-area physics engine."""

    canvas_h: int = 48
    canvas_w: int = 48
    max_columns: int = 20
    grid_scale: float = 0.5
    default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0)
    col_radius: float = 0.2  # 0.5 * min(c1, c2)
    k_hog: float = 12.0
    k_sag: float = 24.0
    k_deflection: float = 384.0

    @property
    def wall_id(self) -> int:
        return self.max_columns

    @property
    def unowned_id(self) -> int:
        return -1


def _wall_distance_sq(wall_mask: Array, canvas_h: int, canvas_w: int) -> Array:
    """Exact 2-pass separable squared Euclidean distance to nearest structural wall `(H, W)`."""
    y = jnp.arange(canvas_h, dtype=jnp.float32)
    x = jnp.arange(canvas_w, dtype=jnp.float32)
    dy_sq = (y[:, None] - y[None, :]) ** 2  # (H, H) [target_y, source_y]
    dx_sq = (x[:, None] - x[None, :]) ** 2  # (W, W) [target_x, source_x]

    wall_cost = jnp.where(wall_mask, 0.0, jnp.inf)  # (H, W)
    # Pass 1: min over source_y for each (target_y, x)
    d1 = jnp.min(dy_sq[:, :, None] + wall_cost[None, :, :], axis=1)  # (H, W)
    # Pass 2: min over source_x for each (y, target_x)
    d2 = jnp.min(d1[:, None, :] + dx_sq[None, :, :], axis=2)  # (H, W)
    return d2


def init_voronoi_state(
    geometry_idx: Array,
    cfg: VoronoiConfig,
    wall_dist_sq: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Extract slab mask and seed Voronoi state from structural walls.

    When `wall_dist_sq` is precomputed in `SlabPool`, skips the on-GPU 2-pass EDT.
    Returns `(slab_mask, min_dist_sq, voronoi_map, col_coords, col_sections, num_columns)`.
    """
    slab_mask = (geometry_idx == int(CellType.SLAB)) | (
        geometry_idx == int(CellType.ARCHITECTURAL_WALL)
    )
    if wall_dist_sq is None:
        wall_mask = geometry_idx == int(CellType.STRUCTURAL_WALL)
        wall_dist_sq = _wall_distance_sq(wall_mask, cfg.canvas_h, cfg.canvas_w)
    min_dist_sq = jnp.where(slab_mask, wall_dist_sq, jnp.inf)
    has_wall_owner = slab_mask & jnp.isfinite(wall_dist_sq)
    voronoi_map = jnp.where(has_wall_owner, cfg.wall_id, cfg.unowned_id).astype(jnp.int32)

    col_coords = jnp.full((cfg.max_columns, 2), -1, dtype=jnp.int32)
    col_sections = jnp.zeros((cfg.max_columns, 3), dtype=jnp.float32)
    num_columns = jnp.array(0, dtype=jnp.int32)
    return slab_mask, min_dist_sq, voronoi_map, col_coords, col_sections, num_columns


def add_column(
    slab_mask: Array,
    min_dist_sq: Array,
    voronoi_map: Array,
    col_coords: Array,
    col_sections: Array,
    num_columns: Array,
    row: Array,
    col: Array,
    cfg: VoronoiConfig,
    section: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Incrementally update Voronoi ownership for one newly placed column."""
    col_id = num_columns
    col_coords = col_coords.at[col_id, 0].set(row.astype(jnp.int32))
    col_coords = col_coords.at[col_id, 1].set(col.astype(jnp.int32))

    sec = (
        jnp.asarray(cfg.default_col_section, dtype=jnp.float32)
        if section is None
        else section.astype(jnp.float32)
    )
    col_sections = col_sections.at[col_id].set(sec)

    y = jnp.arange(cfg.canvas_h, dtype=jnp.float32)[:, None]
    x = jnp.arange(cfg.canvas_w, dtype=jnp.float32)[None, :]
    dist_sq = (y - row.astype(jnp.float32)) ** 2 + (x - col.astype(jnp.float32)) ** 2

    closer = (dist_sq < min_dist_sq) & slab_mask
    min_dist_sq = jnp.where(closer, dist_sq, min_dist_sq)
    voronoi_map = jnp.where(closer, col_id, voronoi_map)
    num_columns = col_id + jnp.int32(1)
    return min_dist_sq, voronoi_map, col_coords, col_sections, num_columns


def _scatter_indices(voronoi_map: Array, cfg: VoronoiConfig) -> Array:
    sink_id = cfg.max_columns + 1
    return jnp.where(voronoi_map >= 0, voronoi_map, sink_id).reshape(-1)


def tributary_loads(loading: Array, voronoi_map: Array, cfg: VoronoiConfig) -> tuple[Array, Array]:
    """Total applied load [kN] owned by each column `(K,)` and structural walls `()`."""
    idx = _scatter_indices(voronoi_map, cfg)
    cell_loads = (loading.astype(jnp.float32) * (cfg.grid_scale**2)).reshape(-1)
    out = jnp.zeros(cfg.max_columns + 2, dtype=jnp.float32).at[idx].add(cell_loads)
    return out[: cfg.max_columns], out[cfg.wall_id]


def tributary_areas(voronoi_map: Array, cfg: VoronoiConfig) -> tuple[Array, Array]:
    """Tributary area [m^2] owned by each column `(K,)` and structural walls `()`."""
    idx = _scatter_indices(voronoi_map, cfg)
    cell_area = jnp.full(cfg.canvas_h * cfg.canvas_w, cfg.grid_scale**2, dtype=jnp.float32)
    out = jnp.zeros(cfg.max_columns + 2, dtype=jnp.float32).at[idx].add(cell_area)
    return out[: cfg.max_columns], out[cfg.wall_id]


def max_tributary_radius(min_dist_sq: Array, voronoi_map: Array, cfg: VoronoiConfig) -> tuple[Array, Array]:
    """Max Euclidean distance [m] from each support to any cell in its Voronoi region."""
    idx = _scatter_indices(voronoi_map, cfg)
    finite_dist = jnp.where(
        jnp.isfinite(min_dist_sq),
        jnp.sqrt(jnp.maximum(min_dist_sq, 0.0)) * cfg.grid_scale,
        0.0,
    ).reshape(-1)
    out = jnp.zeros(cfg.max_columns + 2, dtype=jnp.float32).at[idx].max(finite_dist)
    return out[: cfg.max_columns], out[cfg.wall_id]


def _gather_owner(col_vals: Array, wall_val: Array, idx: Array, cfg: VoronoiConfig) -> Array:
    table = jnp.concatenate([col_vals, wall_val[None], jnp.zeros((1,), dtype=col_vals.dtype)], axis=0)
    return table[idx].reshape(cfg.canvas_h, cfg.canvas_w)


def _mask_load_effect(field: Array, slab_mask: Array, voronoi_map: Array, cfg: VoronoiConfig) -> Array:
    is_unsupported = slab_mask & (voronoi_map == cfg.unowned_id)
    out = jnp.where(slab_mask, field, 0.0)
    return jnp.where(is_unsupported, jnp.inf, out)


def compute_load_effects(
    slab_mask: Array,
    min_dist_sq: Array,
    voronoi_map: Array,
    col_sections: Array,
    loading: Array,
    params: Array,
    cfg: VoronoiConfig,
) -> LoadEffects:
    """Compute shear [kN/m], signed moment [kN·m/m], deflection [mm], and column reactions [kN]."""
    col_loads, wall_load = tributary_loads(loading, voronoi_map, cfg)
    col_areas, wall_area = tributary_areas(voronoi_map, cfg)
    col_radii, wall_radius = max_tributary_radius(min_dist_sq, voronoi_map, cfg)

    col_q = col_loads / jnp.maximum(col_areas, 1e-6)
    wall_q = wall_load / jnp.maximum(wall_area, 1e-6)

    idx = _scatter_indices(voronoi_map, cfg)
    r = jnp.where(
        jnp.isfinite(min_dist_sq),
        jnp.sqrt(jnp.maximum(min_dist_sq, 0.0)) * cfg.grid_scale,
        0.0,
    )
    r_max = jnp.maximum(_gather_owner(col_radii, wall_radius, idx, cfg), cfg.grid_scale)
    xi = jnp.clip(r / r_max, 0.0, 1.0)
    v_owner = _gather_owner(col_loads, wall_load, idx, cfg)
    q_owner = _gather_owner(col_q, wall_q, idx, cfg)
    span = math.sqrt(2.0) * r_max  # exact L on square bays (removes sqrt(2) diagonal inflation)

    # 1. Shear intensity [kN/m]
    r_eff = jnp.maximum(r, cfg.col_radius)
    col_shear = v_owner * (1.0 - xi * xi) / (2.0 * math.pi * r_eff)
    wall_shear = wall_q * jnp.maximum(wall_radius - r, 0.0)
    is_col = (voronoi_map >= 0) & (voronoi_map < cfg.wall_id)
    is_wall = voronoi_map == cfg.wall_id
    shear = jnp.where(is_col, col_shear, jnp.where(is_wall, wall_shear, 0.0))
    shear = _mask_load_effect(shear, slab_mask, voronoi_map, cfg)

    # 2. Signed bending moment [kN·m/m]
    sagging = (q_owner * span * span / cfg.k_sag) * (xi * xi)
    one_minus_xi = 1.0 - xi
    hogging = -(q_owner * span * span / cfg.k_hog) * (one_minus_xi * one_minus_xi)
    moment = _mask_load_effect(sagging + hogging, slab_mask, voronoi_map, cfg)

    # 3. Downward deflection [mm]
    flexural_rigidity = jnp.maximum(params[int(ParamIdx.FLEXURAL_RIGIDITY)], 1e-6)
    w_max_mm = (1e6 * q_owner * (span**4)) / (cfg.k_deflection * flexural_rigidity)
    shape = (xi * xi) * ((2.0 - xi) ** 2)
    deflection = _mask_load_effect(w_max_mm * shape, slab_mask, voronoi_map, cfg)

    return LoadEffects(
        shear=shear,
        moment=moment,
        deflection=deflection,
        column_reactions=col_loads,
        col_sections=col_sections,
        span_map=span,
    )
