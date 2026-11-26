import numpy as np


def rectangle(rows: int, cols: int) -> np.ndarray:
    """Simple rectangular slab."""
    return np.ones((rows, cols), dtype=np.int8)


def L_shape(rows: int, cols: int, cutout_rows: int, cutout_cols: int) -> np.ndarray:  # noqa: N802
    """L-shaped slab: full rectangle with a rectangular corner removed (top-right).

    Args:
        rows: Total height.
        cols: Total width.
        cutout_rows: Height of the removed corner.
        cutout_cols: Width of the removed corner.
    """
    slab = np.ones((rows, cols), dtype=np.int8)
    slab[:cutout_rows, cols - cutout_cols :] = 0
    return slab


def T_shape(rows: int, cols: int, stem_width: int) -> np.ndarray:  # noqa: N802
    """T-shaped slab: full-width top flange with a centered stem below.

    Args:
        rows: Total height (flange + stem).
        cols: Total width (flange width).
        stem_width: Width of the centered stem.
    """
    flange_rows = rows // 3
    slab = np.zeros((rows, cols), dtype=np.int8)
    slab[:flange_rows, :] = 1
    offset = (cols - stem_width) // 2
    slab[flange_rows:, offset : offset + stem_width] = 1
    return slab


def U_shape(rows: int, cols: int, opening_width: int, opening_depth: int) -> np.ndarray:  # noqa: N802
    """U-shaped slab: rectangle with a centered opening cut from the top edge.

    Args:
        rows: Total height.
        cols: Total width.
        opening_width: Width of the top opening.
        opening_depth: Depth of the top opening.
    """
    slab = np.ones((rows, cols), dtype=np.int8)
    offset = (cols - opening_width) // 2
    slab[:opening_depth, offset : offset + opening_width] = 0
    return slab


def opening(rows: int, cols: int, hole_origin: tuple[int, int], hole_size: tuple[int, int]) -> np.ndarray:
    """Rectangular slab with an interior rectangular opening.

    Args:
        rows: Total height.
        cols: Total width.
        hole_origin: (row, col) of the top-left corner of the hole.
        hole_size: (height, width) of the hole.
    """
    slab = np.ones((rows, cols), dtype=np.int8)
    r, c = hole_origin
    hr, hc = hole_size
    slab[r : r + hr, c : c + hc] = 0
    return slab
