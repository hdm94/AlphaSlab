from dataclasses import dataclass
from enum import IntEnum

from torch import Tensor


class CellType(IntEnum):
    VOID = 0
    SLAB = 1
    ARCHITECTURAL_WALL = 2
    STRUCTURAL_WALL = 3
    COLUMN = 4


class ParamIdx(IntEnum):
    """Column indices for the batched `(B, P)` slab parameter tensor."""

    THICKNESS = 0  # h [m]
    YOUNGS_MODULUS = 1  # E [Pa]
    POISSONS_RATIO = 2  # nu [-]
    DENSITY = 3  # rho [kg/m^3]
    FLEXURAL_RIGIDITY = 4  # D [N·m]
    F_CK = 5  # characteristic concrete cylinder strength [MPa]
    F_YK = 6  # characteristic reinforcement yield strength [MPa]
    EFFECTIVE_DEPTH = 7  # d [m]
    RHO_L = 8  # longitudinal tension reinforcement ratio [-]


@dataclass
class LoadEffects:
    """Code-agnostic batched structural load effects produced by a physics engine."""

    shear: Tensor  # (B, H, W) shear intensity [kN/m]
    moment: Tensor  # (B, H, W) signed bending moment [kN·m/m]
    deflection: Tensor  # (B, H, W) downward deflection [mm]
    column_reactions: Tensor  # (B, max_columns) total column axial/punching load V_Ed [kN]
    col_sections: Tensor  # (B, max_columns, 3) placed column [c1, c2, theta] in [m, m, rad]
    span_map: Tensor | None = None  # optional (B, H, W) effective span L [m] for L/ratio deflection checks


@dataclass
class CriticPrivObs:
    """Simulator-only privileged scalar features injected into the critic during training."""

    scalars: Tensor  # (B, 5) log-compressed [punch, bend, defl] utils + [min_cols/max_cols, economy]
