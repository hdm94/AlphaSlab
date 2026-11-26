import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, asdict

from pydantic import BaseModel, Field, ConfigDict, computed_field
import numpy as np

from alphaslab.assets.column import Column
from alphaslab.codes import DesignCode
from alphaslab.data_models import CellType
from alphaslab.env.env_utils import get_action_mask, get_static_constraints

class SlabGeometry:
    def __init__(self, geom_arr: np.ndarray, grid_scale: float = 1.0, regions: np.ndarray | None = None):
        self.mask = geom_arr  # CellType grid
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
    density: float = Field(default=2400.0, gt=0, description="Density in kg/m^3")
    concrete_grade: str = Field(default="C30/37", pattern=r"^C\d+/\d+$")

    @computed_field
    @property
    def flexural_rigidity(self) -> float:
        """Plate bending stiffness D = E * h^3 / (12 * (1 - nu^2)) [N*m]."""
        return (self.youngs_modulus * self.thickness**3) / (
            12.0 * (1.0 - self.poissons_ratio**2)
        )

    def to_feature_vector(self) -> np.ndarray:
        return np.array(
            [
                self.thickness,
                self.youngs_modulus,
                self.poissons_ratio,
                self.density,
                self.flexural_rigidity,
            ],
            dtype=np.float32,
        )


class Slab:
    def __init__(self,
                 geometry: SlabGeometry,
                 loading: SlabLoading,
                 params: SlabParams,
                 code: DesignCode,
                 min_column_spacing: int): 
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
        action_mask = get_action_mask(slab_cells, self.columns, self.min_column_spacing)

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

    def _get_column_coordinates(self) -> list[tuple[int, int]]:
        """
        Parse Columns to list of coordinate tuples
        """
        return [(column.x, column.y) for column in self.columns]