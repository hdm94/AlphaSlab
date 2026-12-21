"""Immutable PyTree state and observation dataclasses for `alphaslab_jax`."""

from enum import IntEnum

from flax import struct
import jax
from jax import Array


class CellType(IntEnum):
    VOID = 0
    SLAB = 1
    ARCHITECTURAL_WALL = 2
    STRUCTURAL_WALL = 3
    COLUMN = 4


class ParamIdx(IntEnum):
    """Column indices for the `(P,)` / `(B, P)` slab parameter array."""

    THICKNESS = 0  # h [m]
    YOUNGS_MODULUS = 1  # E [Pa]
    POISSONS_RATIO = 2  # nu [-]
    DENSITY = 3  # rho [kg/m^3]
    FLEXURAL_RIGIDITY = 4  # D [N·m]
    F_CK = 5  # characteristic concrete cylinder strength [MPa]
    F_YK = 6  # characteristic reinforcement yield strength [MPa]
    EFFECTIVE_DEPTH = 7  # d [m]
    RHO_L = 8  # longitudinal tension reinforcement ratio [-]


@struct.dataclass
class SlabPool:
    """Pre-generated GPU-resident pool of feasible slabs for zero-CPU-overhead resets."""

    geometry: Array  # (N, H, W) uint8 CellType grid (one-hot expanded on device)
    loading: Array  # (N, H, W) float32 ULS design load [kN/m^2]
    params: Array  # (N, P) float32 slab material/rebar parameters
    wall_dist_sq: Array  # (N, H, W) float32 squared distance [cells^2] to nearest structural wall

    @property
    def num_slabs(self) -> int:
        return int(self.geometry.shape[0])

    @property
    def canvas_size(self) -> tuple[int, int]:
        return (int(self.geometry.shape[1]), int(self.geometry.shape[2]))


@struct.dataclass
class LoadEffects:
    """Code-agnostic load effects for a single slab (or vmapped batch)."""

    shear: Array  # (H, W) shear intensity [kN/m]
    moment: Array  # (H, W) signed bending moment [kN·m/m]
    deflection: Array  # (H, W) downward deflection [mm]
    column_reactions: Array  # (max_columns,) total column axial/punching load V_Ed [kN]
    col_sections: Array  # (max_columns, 3) placed column [c1, c2, theta] in [m, m, rad]
    span_map: Array  # (H, W) effective span L [m]


@struct.dataclass
class DesignCapacities:
    """Per-slab structural capacities used for verification and min-column bounds."""

    punching_allow_kn: Array  # () allowable column load V_Rd,c / beta [kN]
    flexural_rd: Array  # () design flexural resistance m_Rd [kN·m/m]
    deflection_span_ratio: float  # L / w_lim (e.g. 250.0 for EC2)


@struct.dataclass
class TributaryLimits:
    """Max permissible column tributary area and span limits under a uniform load `q`."""

    a_max: Array  # () governing max tributary area per column [m^2]
    l_max_moment: Array  # () max span from bending moment limit [m]
    l_max_deflection: Array  # () max span from deflection limit [m]


@struct.dataclass
class VerificationResult:
    """Dimensionless design-code utilisation ratios and pass/fail flag for a single slab."""

    passed: Array  # () bool
    punching_util: Array  # (max_columns,) float32 — 0.0 in unused slots
    max_punching_util: Array  # () float32
    max_bending_util: Array  # () float32
    max_deflection_util: Array  # () float32
    shear_util_map: Array  # (H, W) float32
    bending_util_map: Array  # (H, W) float32
    deflection_util_map: Array  # (H, W) float32


@struct.dataclass
class CriticPrivObs:
    """Simulator-only privileged scalar features for the critic."""

    scalars: Array  # (5,) log1p-compressed [punch, bend, defl] + [min_cols/max_cols, economy]


@struct.dataclass
class EnvObs:
    """Observation pytree (single env or vmapped batch)."""

    geometry: Array  # (H, W, 5) float32 one-hot CellType grid (NHWC for Flax)
    loading: Array  # (H, W) float32 ULS design load [kN/m^2]
    params: Array  # (P,) float32 slab material/rebar parameters
    action_mask: Array  # (H, W) bool — True where a column may be placed
    budget_remaining: Array  # () float32 fraction of per-slab column budget remaining
    util_maps: Array  # (H, W, 3) float32 log1p-compressed [shear, bending, deflection] utils (NHWC)
    critic_priv: CriticPrivObs


@struct.dataclass
class EnvState:
    """Complete immutable environment + physics + reward state for a single slab."""

    # Static slab inputs
    geometry_idx: Array  # (H, W) uint8 CellType grid (SLAB -> COLUMN flipped on placement)
    loading: Array  # (H, W) float32 ULS design load [kN/m^2]
    params: Array  # (P,) float32 slab material/rebar parameters
    static_mask: Array  # (H, W) bool eroded SLAB mask (edge setback)
    action_mask: Array  # (H, W) bool current legal placements

    # Incremental Voronoi & column state
    slab_mask: Array  # (H, W) bool cells requiring structural support
    min_dist_sq: Array  # (H, W) float32 squared distance [cells^2] to nearest support
    voronoi_map: Array  # (H, W) int32 owner ID (0..K-1 cols, K wall, -1 unowned)
    col_coords: Array  # (max_columns, 2) int32 placed (row, col) (-1 unused)
    col_sections: Array  # (max_columns, 3) float32 [c1, c2, theta] [m, m, rad]
    num_columns: Array  # () int32

    # Episode / budget / reward state
    step_count: Array  # () int32
    min_columns: Array  # () int32
    column_budget: Array  # () int32
    prev_passing_frac: Array  # () float32
    obs: EnvObs  # cached current observation


def pool_to_device(pool: SlabPool, device: jax.Device | None = None) -> SlabPool:
    """Transfer a `SlabPool` onto `device` (or the default JAX device)."""
    if device is None:
        return jax.device_put(pool)
    return jax.device_put(pool, device=device)
