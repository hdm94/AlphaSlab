import numpy as np
from scipy.ndimage import distance_transform_edt

from alphaslab.evaluators.base_evaluator import BaseEvaluator
from alphaslab.utils import Column


class VoronoiEvaluator(BaseEvaluator):
    def __init__(
        self, shear_limit: float, bending_limit: float, moment_k: float, load_density: float, grid_scale: float
    ):
        self.q = load_density
        self.V_lim = shear_limit
        self.M_lim = bending_limit
        self.scale = grid_scale
        self.cell_area = grid_scale**2
        self.moment_k = moment_k

    def evaluate(self, slab_geometry: np.ndarray, columns: list[Column], return_map: bool = False) -> float:
        """
        Calculates score and optionally returns the ownership map.

        N.B. at present this calculation only considers shear by assigning loading to each column based
        on their voronoi surfaces. This should be refined to consider approximate bending moments too.

        Args:
            slab_geometry: 2D binary array.
            columns: List of Column objects.
            return_map: If True, returns (score, ownership_map)

        Returns:
            score (float): score for a given slab/column configuration
        """
        if not columns:
            if return_map:
                return -1000.0, {"ownership": None, "moment": None, "shear": None}
            return -1000.0

        # --- 1. SETUP GRIDS ---
        feature_grid = np.ones_like(slab_geometry)
        id_lookup = np.full_like(slab_geometry, -1, dtype=int)

        # Max ID tracking for sizing lookup arrays later
        max_col_id = 0

        for col in columns:
            if 0 <= col.y < slab_geometry.shape[0] and 0 <= col.x < slab_geometry.shape[1]:
                feature_grid[col.y, col.x] = 0
                id_lookup[col.y, col.x] = col.col_id
                max_col_id = max(max_col_id, col.col_id)

        # --- 2. DISTANCE & MOMENT MAP ---
        distances, indices = distance_transform_edt(feature_grid, return_distances=True, return_indices=True)

        dist_meters = distances * self.scale
        span_map = dist_meters * 2.0
        moment_map = (self.q * (span_map**2)) / self.moment_k
        moment_map = np.where(slab_geometry == 1, moment_map, 0.0)

        max_moment = np.max(moment_map)

        # --- 3. OWNERSHIP & SHEAR MAP ---
        # Get the Column ID for every pixel
        ownership_map = id_lookup[indices[0], indices[1]]
        ownership_map = np.where(slab_geometry == 1, ownership_map, -1)

        # Calculate counts (Areas)
        valid_regions = ownership_map[ownership_map != -1]
        unique_ids, counts = np.unique(valid_regions, return_counts=True)

        # Create a Shear Force Lookup Table (Index = Col ID, Value = Shear Force)
        # We assume IDs are integers. Size array to fit largest ID.
        shear_lookup = np.zeros(max_col_id + 1)

        # Calculate shear for each active ID and populate lookup
        current_shear_values = counts * self.cell_area * self.q
        shear_lookup[unique_ids] = current_shear_values

        # GENERATE SHEAR MAP (Broadcasting)
        # 1. Handle voids: map -1 to 0 temporarily so they don't crash the lookup
        safe_indices = np.maximum(ownership_map, 0)
        # 2. Apply lookup to create the map
        shear_map = shear_lookup[safe_indices]
        # 3. Restore voids to 0.0
        shear_map = np.where(ownership_map != -1, shear_map, 0.0)

        # --- 4. SCORING ---
        # We need the max shear for the score.
        # (We can just take max of our new map, or the calculated values)
        max_shear = np.max(current_shear_values) if len(current_shear_values) > 0 else 0

        # Utilization metrics for scoring
        # Note: We re-map to the original 'columns' list to ensure we account for
        # columns that might have 0 area (overshadowed)
        col_shears = np.array([shear_lookup[c.col_id] for c in columns])

        shear_util = col_shears / self.V_lim
        moment_util = max_moment / self.M_lim

        if max_shear > self.V_lim:
            score = -10.0 * np.max(shear_util)
        elif max_moment > self.M_lim:
            score = -10.0 * moment_util
        else:
            score = 100.0 / len(columns)
            min_util = np.min(shear_util) if len(shear_util) > 0 else 0
            score -= 10.0 * (1.0 - min_util)

        if return_map:
            return score, {"ownership": ownership_map, "moment": moment_map, "shear": shear_map}
        return score
