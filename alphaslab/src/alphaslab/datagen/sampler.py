"""Top-level spec sampler combining the geometry, loading and params samplers."""

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, Field

from alphaslab.datagen.geometry import GeometrySampler, GeometrySamplerConfig, render_geometry
from alphaslab.datagen.layout import LayoutSampler, LayoutSamplerConfig, render_layout
from alphaslab.datagen.loading import LoadingSampler, LoadingSamplerConfig
from alphaslab.datagen.params import ParamsSampler, ParamsSamplerConfig
from alphaslab.datagen.specs import SlabSpec


class SamplerConfig(BaseModel):
    geometry: GeometrySamplerConfig = Field(default_factory=GeometrySamplerConfig)
    layout: LayoutSamplerConfig = Field(default_factory=LayoutSamplerConfig)
    loading: LoadingSamplerConfig = Field(default_factory=LoadingSamplerConfig)
    params: ParamsSamplerConfig = Field(default_factory=ParamsSamplerConfig)
    min_column_spacing: tuple[int, int] = (2, 4)  # [cells]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SamplerConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))


class SlabSpecSampler:
    """Draws ``SlabSpec``s. Each spec gets its own seed so it can be regenerated in isolation."""

    def __init__(self, config: SamplerConfig, seed: int = 0):
        self.config = config
        self.seed_seq = np.random.SeedSequence(seed)
        self.geometry_sampler = GeometrySampler(config.geometry)
        self.layout_sampler = LayoutSampler(config.layout)
        self.loading_sampler = LoadingSampler(config.loading)
        self.params_sampler = ParamsSampler(config.params)
        self._next_id = 0

    def sample(self) -> SlabSpec:
        seed = int(self.seed_seq.spawn(1)[0].generate_state(1)[0])
        spec = self.sample_from_seed(seed, spec_id=self._next_id)
        self._next_id += 1
        return spec

    def sample_from_seed(self, seed: int, spec_id: int = 0) -> SlabSpec:
        rng = np.random.default_rng(seed)
        geometry = self.geometry_sampler.sample(rng)
        base_mask = render_geometry(geometry)
        layout = self.layout_sampler.sample(rng, base_mask, geometry.grid_scale)
        _, regions = render_layout(layout, base_mask, self.layout_sampler.generators)
        return SlabSpec(
            id=spec_id,
            seed=seed,
            geometry=geometry,
            layout=layout,
            loading=self.loading_sampler.sample(rng, regions),
            params=self.params_sampler.sample(rng),
            min_column_spacing=int(rng.integers(self.config.min_column_spacing[0], self.config.min_column_spacing[1] + 1)),
        )

    def sample_n(self, n: int) -> list[SlabSpec]:
        return [self.sample() for _ in range(n)]
