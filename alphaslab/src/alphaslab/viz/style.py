"""Shared styling: colours, colormaps, norms and small Axes helpers."""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, ListedColormap, Normalize

from alphaslab.data_models import CellType

Units = Literal["m", "cells"]

CELL_COLOURS: dict[CellType, str] = {
    CellType.VOID: "#ffffff",
    CellType.SLAB: "#c9ccd1",
    CellType.ARCHITECTURAL_WALL: "#8fa3bf",
    CellType.STRUCTURAL_WALL: "#3b4a63",
    CellType.COLUMN: "#d62728",
}

COLUMN_STYLE = {"marker": "s", "color": "#d62728", "markersize": 7, "linestyle": "none"}
COLUMN_LABEL_STYLE = {"color": "white", "ha": "center", "va": "center", "fontsize": 6}
LEGAL_STYLE = {"colour": "#2ca02c", "alpha": 0.35}
EDGE_MASK_STYLE = {"colour": "#ff7f0e", "alpha": 0.25}
OUTLINE_STYLE = {"colors": "black", "linewidths": 0.8}

REGION_CMAP = "tab20"
SIGNED_CMAP = "RdBu_r"
UNSIGNED_CMAP = "viridis"


def cell_cmap() -> ListedColormap:
    return ListedColormap([CELL_COLOURS[c] for c in CellType])


def field_cmap(signed: bool) -> str:
    return SIGNED_CMAP if signed else UNSIGNED_CMAP


def field_norm(field: np.ndarray, signed: bool) -> Normalize:
    """Symmetric norm centred at 0 for signed quantities, min-max otherwise."""
    if signed:
        return CenteredNorm(vcenter=0.0, halfrange=float(np.nanmax(np.abs(field))) or 1.0)
    return Normalize(vmin=float(np.nanmin(field)), vmax=float(np.nanmax(field)))


def scale_for(grid_scale: float, units: Units) -> float:
    return grid_scale if units == "m" else 1.0


def extent_for(shape: tuple[int, int], scale: float) -> tuple[float, float, float, float]:
    """imshow extent so cell (row, col) spans [col, col+1] x [row, row+1] in scaled units, origin top-left."""
    rows, cols = shape
    return (0.0, cols * scale, rows * scale, 0.0)


def cell_centres(shape: tuple[int, int], scale: float) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = shape
    return (np.arange(cols) + 0.5) * scale, (np.arange(rows) + 0.5) * scale


def get_ax(ax: Axes | None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    return ax


def label_axes(ax: Axes, units: Units) -> None:
    ax.set_xlabel(f"x [{units}]")
    ax.set_ylabel(f"y [{units}]")
    ax.set_aspect("equal")
