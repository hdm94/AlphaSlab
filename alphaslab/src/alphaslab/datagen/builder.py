"""Turns a ``SlabSpec`` into a fully instantiated ``Slab``."""

from alphaslab.assets.slab import Slab, SlabGeometry, SlabLoading
from alphaslab.design_codes import BaseDesignCode, get_design_code
from alphaslab.datagen.geometry import render_geometry
from alphaslab.datagen.layout import render_layout
from alphaslab.datagen.loading import region_imposed_loads, render_load_field
from alphaslab.datagen.params import to_slab_params
from alphaslab.datagen.specs import SlabSpec


class SlabBuilder:
    def __init__(self, code_registry: dict[str, BaseDesignCode] | None = None):
        self.code_registry = code_registry or {}

    def _resolve_code(self, name: str) -> BaseDesignCode:
        if name in self.code_registry:
            return self.code_registry[name]
        return get_design_code(name)

    def build(self, spec: SlabSpec) -> Slab:
        grid_scale = spec.geometry.grid_scale
        base_mask = render_geometry(spec.geometry)
        cells, regions = render_layout(spec.layout, base_mask)
        self_weight_k = spec.params.density * 9.81e-3 * spec.params.thickness  # [kN/m^2]
        load_field = render_load_field(spec.loading, cells, regions, grid_scale, self_weight_k=self_weight_k)
        region_usage = {i: (rl.usage.value, rl.q_k) for i, rl in region_imposed_loads(spec.loading, regions).items()}

        return Slab(
            geometry=SlabGeometry(cells, grid_scale=grid_scale, regions=regions),
            loading=SlabLoading(load_field, region_usage=region_usage),
            params=to_slab_params(spec.params),
            code=self._resolve_code(spec.code),
        )
