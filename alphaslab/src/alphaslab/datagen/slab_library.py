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


def chamfered(
    rows: int,
    cols: int,
    corner: str = "top_right",
    chamfer_rows: int = 8,
    chamfer_cols: int = 8,
) -> np.ndarray:
    """Rectangular slab with a diagonal corner chamfer (non-orthogonal footprint)."""
    slab = np.ones((rows, cols), dtype=np.int8)
    rr, cc = np.indices((rows, cols))
    cr = max(1, min(chamfer_rows, rows - 2))
    cc_len = max(1, min(chamfer_cols, cols - 2))

    if corner == "top_right":
        cut = (rr / cr) + ((cols - 1 - cc) / cc_len) < 1.0
    elif corner == "top_left":
        cut = (rr / cr) + (cc / cc_len) < 1.0
    elif corner == "bottom_right":
        cut = ((rows - 1 - rr) / cr) + ((cols - 1 - cc) / cc_len) < 1.0
    elif corner == "bottom_left":
        cut = ((rows - 1 - rr) / cr) + (cc / cc_len) < 1.0
    else:
        raise ValueError(f"unknown corner {corner!r}")

    slab[cut] = 0
    return slab


def curved(
    rows: int,
    cols: int,
    side: str = "right",
    curve_depth: int = 6,
) -> np.ndarray:
    """Rectangular core with a smooth elliptical arc bow along one edge."""
    slab = np.zeros((rows, cols), dtype=np.int8)
    d = max(2, min(curve_depth, max(rows, cols) // 2))
    rr, cc = np.indices((rows, cols), dtype=float)

    if side in ("right", "left"):
        rect_w = cols - d
        ry = rows / 2.0
        cy = (rows - 1) / 2.0
        if side == "right":
            slab[:, :rect_w] = 1
            cx = rect_w - 1
            arc = ((rr - cy) / ry) ** 2 + (np.maximum(cc - cx, 0.0) / d) ** 2 <= 1.0
            slab[(cc >= cx) & arc] = 1
        else:
            slab[:, d:] = 1
            cx = d
            arc = ((rr - cy) / ry) ** 2 + (np.maximum(cx - cc, 0.0) / d) ** 2 <= 1.0
            slab[(cc <= cx) & arc] = 1
    elif side in ("top", "bottom"):
        rect_h = rows - d
        rx = cols / 2.0
        cx = (cols - 1) / 2.0
        if side == "bottom":
            slab[:rect_h, :] = 1
            cy = rect_h - 1
            arc = (np.maximum(rr - cy, 0.0) / d) ** 2 + ((cc - cx) / rx) ** 2 <= 1.0
            slab[(rr >= cy) & arc] = 1
        else:
            slab[d:, :] = 1
            cy = d
            arc = (np.maximum(cy - rr, 0.0) / d) ** 2 + ((cc - cx) / rx) ** 2 <= 1.0
            slab[(rr <= cy) & arc] = 1
    else:
        raise ValueError(f"unknown side {side!r}")

    return slab


def stepped(
    rows: int,
    cols: int,
    step_rows: int = 8,
    step_cols: int = 8,
    corner: str = "top_right",
) -> np.ndarray:
    """Rectangular slab with a two-step architectural setback at one corner."""
    slab = np.ones((rows, cols), dtype=np.int8)
    sr = max(2, min(step_rows, rows // 2))
    sc = max(2, min(step_cols, cols // 2))
    sr2, sc2 = max(1, sr // 2), max(1, sc // 2)

    if corner == "top_right":
        slab[:sr, cols - sc2 :] = 0
        slab[:sr2, cols - sc :] = 0
    elif corner == "top_left":
        slab[:sr, :sc2] = 0
        slab[:sr2, :sc] = 0
    elif corner == "bottom_right":
        slab[rows - sr :, cols - sc2 :] = 0
        slab[rows - sr2 :, cols - sc :] = 0
    elif corner == "bottom_left":
        slab[rows - sr :, :sc2] = 0
        slab[rows - sr2 :, :sc] = 0
    else:
        raise ValueError(f"unknown corner {corner!r}")

    return slab
