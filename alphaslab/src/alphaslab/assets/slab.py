import math

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, asdict

from pydantic import BaseModel, Field, ConfigDict, computed_field

from alphaslab.assets.column import Column
from alphaslab.design_codes import BaseDesignCode
from alphaslab.data_models import CellType, ParamIdx
from alphaslab.env.env_utils import get_action_mask, get_static_constraints

class SlabGeometry:
    def __init__(self, geom_arr: np.ndarray, grid_scale: float = 1.0, regions: np.ndarray | None = None):
        self.mask = geom_arr.copy()  # CellType grid; copied because add_column writes COLUMN cells into it
        self.grid_scale = grid_scale  # metres per cell
        self.regions = regions  # 1-based room labels, 0 = not a room (walls, void)

    @property
    def shape(self) -> tuple[int, int]:
        return self.mask.shape

    def one_hot(self) -> np.ndarray:
        """(len(CellType), H, W) float32 one-hot encoding of the cell grid."""
        return (self.mask[None] == np.arange(len(CellType))[:, None, None]).astype(np.float32)


class SlabLoading:
    def __init__(self, field: np.ndarray, region_usage: dict[int, tuple[str, float]] | None = None):
        self.field = field  # per-cell ULS design load [kN/m^2]
        self.region_usage = region_usage or {}  # region label -> (EC1 use category, q_k [kN/m^2])

    def total_load(self, grid_scale: float) -> float:
        """Total applied load [kN]."""
        return float(self.field.sum() * grid_scale**2)

class SlabParams(BaseModel):
    # Enforce immutability (equivalent to frozen=True) and forbid unknown keys
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Declarative physical constraints replace manual __post_init__ checks
    thickness: float = Field(..., gt=0, description="Slab thickness in meters")
    youngs_modulus: float = Field(..., gt=0, description="Young's modulus in Pa")
    poissons_ratio: float = Field(default=0.2, ge=0.0, lt=0.5)
    density: float = Field(default=2500.0, gt=0, description="Density in kg/m^3")
    concrete_grade: str = Field(default="C30/37", pattern=r"^C\d+/\d+$")
    f_yk: float = Field(default=500.0, gt=0, description="Reinforcement yield strength in MPa")
    cover: float = Field(default=0.030, ge=0, description="Nominal concrete cover in meters")
    bar_dia: float = Field(default=0.016, gt=0, description="Reinforcement bar diameter in meters")
    bar_spacing: float = Field(default=0.150, gt=0, description="Reinforcement bar spacing in meters")

    @computed_field
    @property
    def flexural_rigidity(self) -> float:
        """Plate bending stiffness D = E * h^3 / (12 * (1 - nu^2)) [N*m]."""
        return (self.youngs_modulus * self.thickness**3) / (
            12.0 * (1.0 - self.poissons_ratio**2)
        )

    @computed_field
    @property
    def f_ck(self) -> float:
        """Characteristic concrete cylinder strength [MPa] parsed from concrete_grade."""
        return float(self.concrete_grade.removeprefix("C").split("/")[0])

    @computed_field
    @property
    def effective_depth(self) -> float:
        """Average effective slab depth d [m] across orthogonal reinforcement layers."""
        return max(self.thickness - self.cover - 1.5 * self.bar_dia, 0.02)

    @computed_field
    @property
    def rho_l(self) -> float:
        """Longitudinal tension reinforcement ratio A_s / (b * d) [-]."""
        a_s_per_m = 0.25 * math.pi * (self.bar_dia**2) / self.bar_spacing
        return a_s_per_m / self.effective_depth

    def to_feature_vector(self) -> np.ndarray:
        """Pack slab parameters into a 1D float32 array ordered by `ParamIdx`."""
        vec = np.empty(len(ParamIdx), dtype=np.float32)
        vec[ParamIdx.THICKNESS] = self.thickness
        vec[ParamIdx.YOUNGS_MODULUS] = self.youngs_modulus
        vec[ParamIdx.POISSONS_RATIO] = self.poissons_ratio
        vec[ParamIdx.DENSITY] = self.density
        vec[ParamIdx.FLEXURAL_RIGIDITY] = self.flexural_rigidity
        vec[ParamIdx.F_CK] = self.f_ck
        vec[ParamIdx.F_YK] = self.f_yk
        vec[ParamIdx.EFFECTIVE_DEPTH] = self.effective_depth
        vec[ParamIdx.RHO_L] = self.rho_l
        return vec


class Slab:
    def __init__(self,
                 geometry: SlabGeometry,
                 loading: SlabLoading,
                 params: SlabParams,
                 code: BaseDesignCode,
                 min_column_spacing: float = 1.0): 
        """

        """

        self.geometry = geometry
        self.loading = loading
        self.params = params
        self.code = code

        self.columns: list[Column] = []
        self.edge_mask = get_static_constraints(self.geometry.mask, edge_dist_px=2)
        self.min_column_spacing = min_column_spacing


    def get_legal_actions(self) -> list[tuple[int, int]]:
        """
        Find the possible actions given state of the environment.
        """
        # Columns may only go on plain slab cells. TODO: columns embedded in partition walls may be realistic.
        slab_cells = (self.geometry.mask == CellType.SLAB).astype(np.int8)
        min_radius_px = int(math.ceil(self.min_column_spacing / self.geometry.grid_scale))
        action_mask = get_action_mask(slab_cells, self.columns, min_radius_px)

        if int(np.count_nonzero(action_mask)) == 0:
            return []

        rows, cols = np.where(action_mask == 1)
        return list(zip(cols, rows, strict=True))

    def add_column(self, action: tuple[int]):
        legal_actions = self.get_legal_actions()

        if action not in legal_actions:
            raise ValueError(f"action {action} is not a valid action")

        col_id = len(self.columns) + 1
        self.columns.append(Column(col_id=col_id, centroid=action))
        self.geometry.mask[action[1], action[0]] = CellType.COLUMN

    def _get_column_coordinates(self) -> list[tuple[int, int]]:
        """
        Parse Columns to list of coordinate tuples
        """
        return [(column.x, column.y) for column in self.columns]