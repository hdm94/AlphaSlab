"""Load field rendering and sampling.

Each region (room bounded by walls) gets a constant imposed load from its EN 1991-1-1 use category.
Partition walls add their self-weight as a line load spread over the wall cells.
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import distance_transform_edt

from alphaslab.data_models import CellType
from alphaslab.datagen.specs import LoadingSpec, RegionLoad
from alphaslab.loads.ec1 import IMPOSED_LOADS, UseCategory


def region_imposed_loads(spec: LoadingSpec, regions: np.ndarray) -> dict[int, RegionLoad]:
    """Map each region label to its RegionLoad via the anchors; regions without an anchor use the fallback."""
    n = int(regions.max())
    fallback = RegionLoad(anchor=(0, 0), usage=spec.fallback_usage,
                          q_k=IMPOSED_LOADS[spec.fallback_usage].q_k_recommended)
    by_label = {i: fallback for i in range(1, n + 1)}
    for rl in spec.regions:
        label_at_anchor = int(regions[rl.anchor])
        if label_at_anchor > 0:
            by_label[label_at_anchor] = rl
    return by_label


def render_load_field(
    spec: LoadingSpec,
    cells: np.ndarray,
    regions: np.ndarray,
    grid_scale: float,
    self_weight_k: float = 0.0,
) -> np.ndarray:
    """Per-cell ULS design load [kN/m^2], zero on void cells.

    Room cells:                 gamma_g * (g_k + self_weight_k) + gamma_q * q_k(room)
    Wall cells:                 the area load of the nearest room (walls sit on the floor area too)
    Architectural wall cells:   + gamma_g * partition_load / grid_scale (kN/m line load over one cell width)
    """
    field = np.zeros(cells.shape, dtype=np.float32)
    if regions.max() == 0:
        return field

    lut = np.zeros(int(regions.max()) + 1, dtype=np.float32)
    for label_id, rl in region_imposed_loads(spec, regions).items():
        lut[label_id] = spec.gamma_g * (spec.g_k + self_weight_k) + spec.gamma_q * rl.q_k

    # every non-room cell takes the load of its nearest room
    _, (ir, ic) = distance_transform_edt(regions == 0, return_indices=True)
    field = lut[regions[ir, ic]]

    field[cells == CellType.ARCHITECTURAL_WALL] += spec.gamma_g * spec.partition_load / grid_scale
    field[cells == CellType.VOID] = 0.0

    # TODO: patch loads (factored, masked by geometry)
    # TODO: line loads (rasterise segment, distribute kN/m over cell width using grid_scale)
    return field


def region_anchor(regions: np.ndarray, label_id: int) -> tuple[int, int]:
    """The cell of a region closest to its centroid (always inside the region, even if non-convex)."""
    cells = np.argwhere(regions == label_id)
    nearest = np.argmin(np.sum((cells - cells.mean(axis=0)) ** 2, axis=1))
    return int(cells[nearest, 0]), int(cells[nearest, 1])


class LoadingSamplerConfig(BaseModel):
    g_k: tuple[float, float] = (1.0, 2.0)  # superimposed dead load (finishes, services) [kN/m^2]
    partition_load: tuple[float, float] = (1.0, 3.0)  # partition self-weight [kN/m]
    usage_weights: dict[UseCategory, float] = Field(
        default_factory=lambda: {
            UseCategory.A_FLOOR: 3.0,
            UseCategory.B: 3.0,
            UseCategory.C1: 1.0,
            UseCategory.C3: 1.5,
            UseCategory.D1: 1.0,
            UseCategory.A_STAIRS: 0.3,
            UseCategory.E1: 0.3,
        }
    )
    q_k_mode: Literal["recommended", "range"] = "range"
    fallback_usage: UseCategory = UseCategory.C3


class LoadingSampler:
    def __init__(self, config: LoadingSamplerConfig):
        self.config = config

    def sample(self, rng: np.random.Generator, regions: np.ndarray) -> LoadingSpec:
        cfg = self.config
        usages = list(cfg.usage_weights)
        weights = np.array([cfg.usage_weights[u] for u in usages], dtype=float)

        region_loads = []
        for label_id in range(1, int(regions.max()) + 1):
            usage = usages[rng.choice(len(usages), p=weights / weights.sum())]
            imposed = IMPOSED_LOADS[usage]
            q_k = imposed.q_k_recommended if cfg.q_k_mode == "recommended" else rng.uniform(*imposed.q_k_range)
            region_loads.append(RegionLoad(anchor=region_anchor(regions, label_id), usage=usage, q_k=round(float(q_k), 2)))

        # TODO: sample patches/lines placed within the rendered geometry
        return LoadingSpec(
            g_k=round(float(rng.uniform(*cfg.g_k)), 2),
            regions=region_loads,
            fallback_usage=cfg.fallback_usage,
            partition_load=round(float(rng.uniform(*cfg.partition_load)), 2),
        )
