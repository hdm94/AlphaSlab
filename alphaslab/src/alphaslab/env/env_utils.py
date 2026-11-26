import numpy as np
from scipy.ndimage import binary_erosion

from alphaslab.assets.column import Column


def get_action_mask(slab_extents: np.ndarray, columns: list[Column], min_radius: int = 2) -> np.ndarray:
    """
    Generates a binary mask of valid actions, excluding areas around existing Column objects.

    Args:
        slab_extents (np.ndarray): 2D array where 1=Slab, 0=Void.
        columns (list[Column]): Columns in environment
        min_radius (int): The exclusion radius around each column (in grid cells).

    Returns:
        np.ndarray: A binary mask (same shape as slab_extents) where 1 is a valid move.
    """

    action_mask = slab_extents.copy()

    if not columns:
        return action_mask

    # convert a circle of radius min_radius into a boolean exclusion mask
    y_grid, x_grid = np.ogrid[-min_radius : min_radius + 1, -min_radius : min_radius + 1]
    exclusion_mask = x_grid**2 + y_grid**2 <= min_radius**2

    slab_height, slab_width = slab_extents.shape

    for col in columns:
        y, x = col.y, col.x

        # clamp the coordinates to ensure we don't slice outside the array
        y_min = max(0, y - min_radius)
        y_max = min(slab_height, y + min_radius + 1)
        x_min = max(0, x - min_radius)
        x_max = min(slab_width, x + min_radius + 1)

        # If the column is near an edge, we need to chop off part of the exclusion mask
        # so it matches the shape of the grid slice.
        mask_r_min = min_radius - (y - y_min)
        mask_r_max = min_radius + (y_max - y)
        mask_c_min = min_radius - (x - x_min)
        mask_c_max = min_radius + (x_max - x)

        # trim action_mask and exclusion_mask based on previously calculated limits
        action_slice = action_mask[y_min:y_max, x_min:x_max]
        exclusion_slice = exclusion_mask[mask_r_min:mask_r_max, mask_c_min:mask_c_max]

        # maintain 1s only where both the original mask was 1 AND the exclusion mask is 0
        action_mask[y_min:y_max, x_min:x_max] = action_slice & (~exclusion_slice)

    return action_mask


def get_static_constraints(slab_geometry: np.ndarray, edge_dist_px: int) -> np.ndarray:
    """
    Generates a one-time mask defining where columns are structurally ALLOWED
    based on Eurocode edge and hole spacing constraints.

    Args:
        slab_geometry (np.ndarray): 1 = Slab, 0 = Void.
        edge_dist_px (int): Min distance (in pixels) from slab outer edge.
                            (e.g. 300mm = ~1 grid cell)
        hole_dist_px (int): Min distance (in pixels) from any internal void.
                            (e.g. 500mm = ~2 grid cells)

    Returns:
        np.ndarray: Binary mask (1=Valid, 0=Invalid Zone)
    """
    eroded_slab = binary_erosion(slab_geometry, iterations=edge_dist_px)
    return eroded_slab.astype(int)
