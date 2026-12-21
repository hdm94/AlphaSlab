"""Analytical solvability / feasibility checks for sampled slabs."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from scipy.ndimage import distance_transform_edt

from alphaslab.assets.slab import Slab
from alphaslab.data_models import CellType
from alphaslab.design_codes.base import BaseDesignCode
from alphaslab.env.env_utils import get_static_constraints


def is_slab_feasible(
    slab: Slab,
    *,
    design_code: BaseDesignCode | None = None,
    max_columns: int = 20,
    edge_dist_px: int = 2,
    min_column_spacing: float = 1.0,
    default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0),
    packing_margin: float = 1.25,
    k_hog: float = 12.0,
    k_deflection: float = 384.0,
) -> bool:
    """Fast analytical feasibility check for a `(geometry, loading, params)` slab.

    Returns `True` iff the slab passes all three necessary conditions:
      1. `static_mask` has at least one legal placement and `packing_margin * min_columns <= max_placeable`
         and `min_columns <= max_columns`.
      2. Unavoidable edge-setback span `2 * edge_dist_px * grid_scale` does not exceed
         bending or deflection span limits.
      3. Local peak load (`q_max`) does not require tributary area smaller than `d_min^2`.
    """
    code = design_code or slab.code
    grid_scale = slab.geometry.grid_scale
    cell_area = grid_scale**2
    spacing_m = min_column_spacing

    geom_mask = slab.geometry.mask
    slab_cells = geom_mask == CellType.SLAB
    supported_cells = slab_cells | (geom_mask == CellType.ARCHITECTURAL_WALL)

    slab_area = float(supported_cells.sum()) * cell_area
    if slab_area <= 0.0:
        return False

    static_mask = get_static_constraints(supported_cells.astype(np.int8), edge_dist_px=edge_dist_px) > 0
    static_cells = int(static_mask.sum())
    if static_cells == 0:
        return False

    # Geometric packing ceiling on static_mask given min_column_spacing [m]
    d_min = max(float(spacing_m), grid_scale)  # [m]
    static_area = static_cells * cell_area  # [m^2]
    max_placeable = max(1, int(math.floor(static_area / (d_min**2))))

    load_vals = slab.loading.field[supported_cells]
    q_avg = max(float(load_vals.mean()), 1e-6)  # [kN/m^2]
    q_max = max(float(load_vals.max()), q_avg)  # [kN/m^2]

    # Evaluate average and peak-load limits in one batched call (B = 2)
    params_t = torch.from_numpy(slab.params.to_feature_vector()).unsqueeze(0).expand(2, -1)
    q_t = torch.tensor([q_avg, q_max], dtype=torch.float32)
    col_sec_t = torch.tensor(default_col_section, dtype=torch.float32)
    limits = code.tributary_limits(
        q=q_t,
        params=params_t,
        col_section=col_sec_t,
        k_hog=k_hog,
        k_deflection=k_deflection,
    )

    # 1. Global column count vs. packing ceiling and env buffer ceiling
    a_max_avg = float(limits.a_max[0])
    min_columns = max(1, int(math.ceil(slab_area / a_max_avg)))
    if min_columns > max_columns:
        return False
    if packing_margin * min_columns > max_placeable:
        return False

    # 2. Unavoidable edge-setback cantilever reach
    min_edge_span = 2.0 * edge_dist_px * grid_scale
    if min_edge_span > min(float(limits.l_max_moment[0]), float(limits.l_max_deflection[0])):
        return False

    # 3. Local heavy-load hotspot vs. minimum column spacing
    if float(limits.a_max[1]) < d_min**2:
        return False

    # 4. Reject trivially-passing slabs that already pass on structural walls/cores alone (0 columns)
    wall_mask = geom_mask == CellType.STRUCTURAL_WALL
    if wall_mask.any():
        max_wall_dist_m = float(distance_transform_edt(~wall_mask)[supported_cells].max()) * grid_scale
        max_wall_span_m = 2.0 * max_wall_dist_m
        if max_wall_span_m <= min(float(limits.l_max_moment[0]), float(limits.l_max_deflection[0])):
            return False

    return True


@dataclass(frozen=True)
class FeasibilityChecker:
    """Pickleable callable wrapper around `is_slab_feasible` for PyTorch DataLoader workers."""

    design_code: BaseDesignCode | None = None
    max_columns: int = 20
    edge_dist_px: int = 2
    min_column_spacing: float = 1.0
    default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0)
    packing_margin: float = 1.25
    k_hog: float = 12.0
    k_deflection: float = 384.0

    def __call__(self, slab: Slab) -> bool:
        return is_slab_feasible(
            slab,
            design_code=self.design_code,
            max_columns=self.max_columns,
            edge_dist_px=self.edge_dist_px,
            min_column_spacing=self.min_column_spacing,
            default_col_section=self.default_col_section,
            packing_margin=self.packing_margin,
            k_hog=self.k_hog,
            k_deflection=self.k_deflection,
        )
