"""Array-level drawing primitives. Each draws one thing onto an existing Axes."""

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.image import AxesImage

from alphaslab.assets.column import Column
from alphaslab.data_models import CellType
from alphaslab.viz.style import (
    COLUMN_LABEL_STYLE,
    COLUMN_STYLE,
    OUTLINE_STYLE,
    cell_centres,
    cell_cmap,
    extent_for,
)


def draw_geometry(ax: Axes, mask: np.ndarray, scale: float = 1.0) -> AxesImage:
    """Draw the cell-type grid (VOID/SLAB/walls/...)."""
    return ax.imshow(
        mask,
        cmap=cell_cmap(),
        vmin=-0.5,
        vmax=len(CellType) - 0.5,
        extent=extent_for(mask.shape, scale),
        interpolation="nearest",
    )


def draw_mask_overlay(ax: Axes, mask: np.ndarray, colour: str, alpha: float = 0.35, scale: float = 1.0) -> AxesImage:
    """Tint the cells where ``mask`` is truthy, e.g. legal actions."""
    return ax.imshow(
        np.ma.masked_where(mask == 0, np.ones_like(mask, dtype=float)),
        cmap=ListedColormap([colour]),
        alpha=alpha,
        extent=extent_for(mask.shape, scale),
        interpolation="nearest",
    )


def draw_outline(ax: Axes, mask: np.ndarray, scale: float = 1.0) -> None:
    """Draw the slab boundary (including openings) as a line."""
    # pad so edges touching the array boundary are closed, upsample so contour corners stay near-square
    k = 8
    padded = np.kron(np.pad(mask > 0, 1), np.ones((k, k))).astype(float)
    xs = ((np.arange(padded.shape[1]) + 0.5) / k - 1) * scale
    ys = ((np.arange(padded.shape[0]) + 0.5) / k - 1) * scale
    ax.contour(xs, ys, padded, levels=[0.5], **OUTLINE_STYLE)


def draw_columns(ax: Axes, columns: Sequence[Column], scale: float = 1.0, label: bool = True) -> None:
    if not columns:
        return
    xs = [(c.x + 0.5) * scale for c in columns]
    ys = [(c.y + 0.5) * scale for c in columns]
    ax.plot(xs, ys, **COLUMN_STYLE)
    if label:
        for c, x, y in zip(columns, xs, ys, strict=True):
            ax.annotate(str(c.col_id), (x, y), **COLUMN_LABEL_STYLE)


def draw_field(
    ax: Axes,
    field: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    norm: Normalize,
    cmap: str,
    scale: float = 1.0,
    colorbar: bool = True,
    label: str = "",
) -> AxesImage:
    """Draw a scalar field, hiding cells outside ``mask``."""
    data = field if mask is None else np.ma.masked_where(mask == 0, field)
    im = ax.imshow(data, cmap=cmap, norm=norm, extent=extent_for(field.shape, scale), interpolation="nearest")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, label=label, shrink=0.8)
    return im


def draw_contours(
    ax: Axes,
    field: np.ndarray,
    mask: np.ndarray | None = None,
    levels: int | Sequence[float] = 8,
    scale: float = 1.0,
) -> None:
    data = field if mask is None else np.ma.masked_where(mask == 0, field)
    xs, ys = cell_centres(field.shape, scale)
    cs = ax.contour(xs, ys, data, levels=levels, colors="black", linewidths=0.5, alpha=0.6)
    ax.clabel(cs, fontsize=6)
