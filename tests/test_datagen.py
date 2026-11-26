import numpy as np
import pytest

from alphaslab.assets.slab import Slab
from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.geometry import render_geometry, validate_geometry
from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
from alphaslab.datagen.store import SpecStore


@pytest.fixture
def specs():
    return SlabSpecSampler(SamplerConfig(), seed=0).sample_n(10)


def test_sampling_is_reproducible(specs):
    assert specs == SlabSpecSampler(SamplerConfig(), seed=0).sample_n(10)


def test_spec_regenerates_from_own_seed(specs):
    sampler = SlabSpecSampler(SamplerConfig(), seed=123)
    for spec in specs:
        assert sampler.sample_from_seed(spec.seed, spec_id=spec.id) == spec


def test_sampled_geometry_is_valid(specs):
    cfg = SamplerConfig().geometry
    for spec in specs:
        assert validate_geometry(render_geometry(spec.geometry), cfg.min_area, cfg.min_width) == []


def test_store_roundtrip(specs, tmp_path):
    store = SpecStore(tmp_path / "specs.jsonl")
    store.write(specs)
    assert len(store) == len(specs)
    assert store[3] == specs[3]
    assert list(store) == specs


def test_builder_produces_slab(specs):
    slab = SlabBuilder().build(specs[0])
    assert isinstance(slab, Slab)
    assert slab.loading.field.shape == slab.geometry.shape
    assert np.all(slab.loading.field[slab.geometry.mask == 0] == 0)
    assert slab.get_legal_actions()


def test_config_from_yaml():
    from pathlib import Path

    import alphaslab

    path = Path(alphaslab.__file__).parents[2] / "configs" / "datagen.yaml"
    assert SamplerConfig.from_yaml(path) == SamplerConfig()


def test_torch_dataset_and_loader(specs, tmp_path):
    pytest.importorskip("torch")
    from alphaslab.datagen.dataloader import make_dataloader

    store = SpecStore(tmp_path / "specs.jsonl")
    store.write(specs)
    geom, load, params = next(iter(make_dataloader(store.path, batch_size=4)))
    assert geom.ndim == 4 and load.ndim == 3 and params.shape[0] == 4
    assert geom.shape[-2:] == load.shape[-2:]


# --- wall layouts and per-region loading ---

from scipy.ndimage import binary_dilation, distance_transform_edt  # noqa: E402

from alphaslab.data_models import CellType  # noqa: E402
from alphaslab.datagen.geometry import render_geometry  # noqa: E402
from alphaslab.datagen.layout import SQUARE, draw_line_4conn, internal_voids, render_layout  # noqa: E402
from alphaslab.datagen.loading import region_imposed_loads  # noqa: E402
from alphaslab.loads.ec1 import IMPOSED_LOADS  # noqa: E402

STRATEGIES = ["bsp", "corridor"]


def specs_for(strategy, n=12, seed=0, shapes=None):
    cfg = SamplerConfig()
    cfg.layout.strategy_weights = {strategy: 1.0}
    if shapes:
        cfg.geometry.shape_weights = {k: 1.0 for k in shapes}
    return SlabSpecSampler(cfg, seed=seed).sample_n(n)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_is_reproducible(strategy):
    assert specs_for(strategy, seed=5) == specs_for(strategy, seed=5)
    used = [s.layout.walls.strategy for s in specs_for(strategy)]
    assert strategy in used
    assert set(used) <= {strategy, "bsp"}  # bsp is the fallback when a strategy isn't eligible


def test_corridor_only_on_deep_enough_plates():
    from alphaslab.datagen.layout import CorridorGenerator, CorridorConfig, structural_ring

    corridor = CorridorGenerator(CorridorConfig())
    for spec in specs_for("corridor", n=30):
        base = render_geometry(spec.geometry)
        available = (base > 0) & ~structural_ring(base, spec.layout.structural_wall_thickness)
        eligible = corridor.eligible(available, spec.geometry.grid_scale)
        assert (spec.layout.walls.strategy == "corridor") == eligible


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_structural_ring_around_internal_openings_only(strategy):
    for spec in specs_for(strategy, shapes=["opening", "L", "U"]):
        base = render_geometry(spec.geometry)
        cells, _ = render_layout(spec.layout, base)
        ring_zone = binary_dilation(internal_voids(base), structure=SQUARE, iterations=spec.layout.structural_wall_thickness)
        structural = cells == CellType.STRUCTURAL_WALL
        assert np.array_equal(structural, ring_zone & (base > 0))
        if spec.geometry.base.kind == "opening":
            assert structural.any()
        else:
            assert not structural.any()  # L/U cut-outs are exterior, not openings


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_regions_are_separated_by_walls(strategy):
    for spec in specs_for(strategy):
        cells, regions = render_layout(spec.layout, render_geometry(spec.geometry))
        assert np.array_equal(regions > 0, cells == CellType.SLAB)
        for a, b in ((regions[:, :-1], regions[:, 1:]), (regions[:-1, :], regions[1:, :])):
            touching = (a > 0) & (b > 0)
            assert np.all(a[touching] == b[touching])
        areas = np.bincount(regions.ravel())[1:]
        assert areas.min() >= spec.layout.min_region_area


def test_draw_line_4conn_has_no_diagonal_steps():
    cells = draw_line_4conn((0.0, 0.0), (7.0, 11.0))
    assert cells[0] == (0, 0) and cells[-1] == (7, 11)
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:]):
        assert abs(r1 - r0) + abs(c1 - c0) == 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_load_constant_per_region_with_partition_line_load(strategy):
    for spec in specs_for(strategy):
        slab = SlabBuilder().build(spec)
        cells, regions, field = slab.geometry.mask, slab.geometry.regions, slab.loading.field
        lo = spec.loading
        by_label = region_imposed_loads(lo, regions)

        for label_id, rl in by_label.items():
            expected = lo.gamma_g * lo.g_k + lo.gamma_q * rl.q_k
            assert np.allclose(field[regions == label_id], expected)

        _, (ir, ic) = distance_transform_edt(regions == 0, return_indices=True)
        nearest = regions[ir, ic]
        arch = cells == CellType.ARCHITECTURAL_WALL
        partition = lo.gamma_g * lo.partition_load / spec.geometry.grid_scale
        for r, c in np.argwhere(arch):
            rl = by_label[int(nearest[r, c])]
            assert np.isclose(field[r, c], lo.gamma_g * lo.g_k + lo.gamma_q * rl.q_k + partition, atol=1e-4)
        assert np.all(field[cells == CellType.VOID] == 0)


def test_region_q_k_within_ec1_range(specs):
    for spec in specs:
        assert spec.loading.regions
        for rl in spec.loading.regions:
            lo, hi = IMPOSED_LOADS[rl.usage].q_k_range
            assert lo <= rl.q_k <= hi


def test_columns_not_legal_on_walls(specs):
    for spec in specs:
        slab = SlabBuilder().build(spec)
        slab.add_column(slab.get_legal_actions()[0])
        for x, y in slab.get_legal_actions():
            assert slab.geometry.mask[y, x] == CellType.SLAB
