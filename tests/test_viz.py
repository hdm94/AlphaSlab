import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm
from matplotlib.figure import Figure

from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
from alphaslab.viz import plot_load_field, plot_slab, plot_slab_gallery
from alphaslab.viz.style import field_norm


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def specs():
    return SlabSpecSampler(SamplerConfig(), seed=0).sample_n(5)


@pytest.fixture
def slab(specs):
    slab = SlabBuilder().build(specs[0])
    slab.add_column(slab.get_legal_actions()[len(slab.get_legal_actions()) // 2])
    return slab


def test_plot_slab_uses_given_axes(slab):
    _, ax = plt.subplots()
    assert plot_slab(slab, ax, show_legal=True, show_edge_mask=True) is ax


@pytest.mark.parametrize("units", ["m", "cells"])
def test_plot_slab_extent_matches_units(slab, units):
    ax = plot_slab(slab, units=units)
    rows, cols = slab.geometry.shape
    scale = slab.geometry.grid_scale if units == "m" else 1.0
    assert ax.images[0].get_extent() == [0.0, cols * scale, rows * scale, 0.0]


def test_plot_load_field(slab):
    assert isinstance(plot_load_field(slab), Axes)


def test_gallery_accepts_specs_and_slabs(specs, slab):
    fig = plot_slab_gallery([*specs, slab], ncols=3)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 6


def test_signed_norm_centred_at_zero():
    norm = field_norm(np.array([-1.0, 3.0]), signed=True)
    assert isinstance(norm, CenteredNorm)
    assert norm.vmin == -3.0 and norm.vmax == 3.0


def test_plot_regions_and_legend(slab):
    from alphaslab.viz import plot_regions

    assert isinstance(plot_regions(slab), Axes)
    ax = plot_slab(slab, legend=True)
    assert ax.get_legend() is not None


def test_plot_slab_summary(slab, specs):
    from alphaslab.assets.slab import SlabGeometry
    from alphaslab.viz import plot_slab_summary

    fig = plot_slab_summary(slab)
    assert len([ax for ax in fig.axes if ax.get_label() != "<colorbar>"]) == 3

    fig = plot_slab_summary(specs[1], panels=("cells", "load"))
    assert len([ax for ax in fig.axes if ax.get_label() != "<colorbar>"]) == 2
    assert specs[1].geometry.base.kind in fig._suptitle.get_text()

    slab.geometry = SlabGeometry(slab.geometry.mask, slab.geometry.grid_scale)  # no region map
    assert len([ax for ax in plot_slab_summary(slab).axes if ax.get_label() != "<colorbar>"]) == 2

    with pytest.raises(ValueError):
        plot_slab_summary(slab, panels=("bending",))
