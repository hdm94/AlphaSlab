"""Plots of slab geometry, columns and loading."""

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from alphaslab.assets.slab import Slab
from alphaslab.data_models import CellType
from alphaslab.datagen.specs import SlabSpec
from alphaslab.viz.layers import draw_columns, draw_field, draw_geometry, draw_mask_overlay, draw_outline
from alphaslab.viz.style import (
    CELL_COLOURS,
    EDGE_MASK_STYLE,
    LEGAL_STYLE,
    REGION_CMAP,
    Units,
    extent_for,
    field_cmap,
    field_norm,
    get_ax,
    label_axes,
    scale_for,
)


def legal_action_mask(slab: Slab) -> np.ndarray:
    legal = np.zeros(slab.geometry.shape, dtype=np.int8)
    for x, y in slab.get_legal_actions():
        legal[y, x] = 1
    return legal


def plot_slab(
    slab: Slab,
    ax: Axes | None = None,
    *,
    show_columns: bool = True,
    show_legal: bool = False,
    show_edge_mask: bool = False,
    legend: bool = False,
    units: Units = "m",
    title: str | None = None,
) -> Axes:
    ax = get_ax(ax)
    scale = scale_for(slab.geometry.grid_scale, units)
    mask = slab.geometry.mask

    draw_geometry(ax, mask, scale)
    if show_edge_mask:
        draw_mask_overlay(ax, slab.edge_mask, scale=scale, **EDGE_MASK_STYLE)
    if show_legal:
        draw_mask_overlay(ax, legal_action_mask(slab), scale=scale, **LEGAL_STYLE)
    draw_outline(ax, mask, scale)
    if show_columns:
        draw_columns(ax, slab.columns, scale)

    label_axes(ax, units)
    if legend:
        add_cell_type_legend(ax, present_only=np.unique(mask))
    if title is not None:
        ax.set_title(title)
    return ax


def add_cell_type_legend(ax: Axes, present_only: Sequence[int] | None = None) -> None:
    types = [c for c in CellType if present_only is None or c in present_only]
    handles = [
        Patch(facecolor=CELL_COLOURS[c], edgecolor="grey", label=c.name.replace("_", " ").title()) for c in types
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7, frameon=False)


def plot_regions(
    slab: Slab,
    ax: Axes | None = None,
    *,
    show_usage: bool = True,
    show_columns: bool = True,
    units: Units = "m",
    title: str | None = None,
) -> Axes:
    """Rooms (regions bounded by walls) in distinct colours, labelled with use category and q_k."""
    ax = get_ax(ax)
    regions = slab.geometry.regions
    if regions is None:
        raise ValueError("slab has no region map; build it from a SlabSpec with a layout")

    scale = scale_for(slab.geometry.grid_scale, units)
    mask = slab.geometry.mask
    draw_geometry(ax, mask, scale)

    cmap = plt.get_cmap(REGION_CMAP)
    n = int(regions.max())
    colours = ListedColormap([cmap(i % cmap.N) for i in range(max(n, 1))])
    ax.imshow(
        np.ma.masked_where(regions == 0, regions - 1),
        cmap=colours,
        vmin=-0.5,
        vmax=max(n, 1) - 0.5,
        alpha=0.55,
        extent=extent_for(regions.shape, scale),
        interpolation="nearest",
    )
    draw_outline(ax, mask, scale)

    if show_usage:
        for label_id, (usage, q_k) in slab.loading.region_usage.items():
            cells = np.argwhere(regions == label_id)
            if len(cells) == 0:
                continue
            r, c = cells[np.argmin(np.sum((cells - cells.mean(axis=0)) ** 2, axis=1))]
            ax.annotate(f"{usage}\n{q_k:g}", ((c + 0.5) * scale, (r + 0.5) * scale),
                        ha="center", va="center", fontsize=6)
    if show_columns:
        draw_columns(ax, slab.columns, scale)

    label_axes(ax, units)
    if title is not None:
        ax.set_title(title)
    return ax


def plot_load_field(slab: Slab, ax: Axes | None = None, *, units: Units = "m", show_columns: bool = True) -> Axes:
    """Applied design load [kN/m^2] over the slab."""
    ax = get_ax(ax)
    scale = scale_for(slab.geometry.grid_scale, units)
    mask = slab.geometry.mask
    field = slab.loading.field

    draw_field(ax, field, mask, norm=field_norm(field, signed=False), cmap=field_cmap(False), scale=scale,
               label="Design load [kN/m$^2$]")
    draw_outline(ax, mask, scale)
    if show_columns:
        draw_columns(ax, slab.columns, scale)
    label_axes(ax, units)
    return ax


def plot_slab_gallery(
    slabs: Sequence[Slab | SlabSpec],
    ncols: int = 4,
    titles: Sequence[str] | None = None,
    panel_size: float = 3.0,
    **plot_slab_kwargs,
) -> Figure:
    """Grid of slabs for eyeballing a batch of (synthetic) samples. Specs are built on the fly."""
    from alphaslab.datagen.builder import SlabBuilder

    builder = SlabBuilder()
    nrows = math.ceil(len(slabs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows), squeeze=False)

    for i, ax in enumerate(axes.flat):
        if i >= len(slabs):
            ax.axis("off")
            continue
        item = slabs[i]
        if isinstance(item, SlabSpec):
            title = titles[i] if titles else f"#{item.id} {item.geometry.base.kind}"
            item = builder.build(item)
        else:
            title = titles[i] if titles else None
        plot_slab(item, ax, title=title, **plot_slab_kwargs)

    fig.tight_layout()
    return fig
