"""Material / section parameter sampling."""

import numpy as np
from pydantic import BaseModel, Field

from alphaslab.assets.section_properties import Concrete
from alphaslab.assets.slab import SlabParams
from alphaslab.datagen.specs import ParamsSpec


class ParamsSamplerConfig(BaseModel):
    concrete_grades: list[str] = Field(default_factory=lambda: ["C25/30", "C30/37", "C35/45", "C40/50"])
    thickness: tuple[float, float] = (0.2, 0.35)  # [m]
    thickness_step: float = 0.025  # [m]
    f_yk_values: list[float] = Field(default_factory=lambda: [500.0])  # [MPa]
    cover_values: list[float] = Field(default_factory=lambda: [0.025, 0.030, 0.035])  # [m]
    bar_dia_values: list[float] = Field(default_factory=lambda: [0.012, 0.016, 0.020])  # [m]
    bar_spacing_values: list[float] = Field(default_factory=lambda: [0.100, 0.125, 0.150, 0.200])  # [m]


class ParamsSampler:
    def __init__(self, config: ParamsSamplerConfig):
        self.config = config

    def sample(self, rng: np.random.Generator) -> ParamsSpec:
        cfg = self.config
        thicknesses = np.arange(cfg.thickness[0], cfg.thickness[1] + 1e-9, cfg.thickness_step)
        return ParamsSpec(
            thickness=round(float(rng.choice(thicknesses)), 4),
            concrete_grade=str(rng.choice(cfg.concrete_grades)),
            f_yk=float(rng.choice(cfg.f_yk_values)),
            cover=float(rng.choice(cfg.cover_values)),
            bar_dia=float(rng.choice(cfg.bar_dia_values)),
            bar_spacing=float(rng.choice(cfg.bar_spacing_values)),
        )


def to_slab_params(spec: ParamsSpec) -> SlabParams:
    concrete = Concrete.ec2_grade(spec.concrete_grade)
    return SlabParams(
        thickness=spec.thickness,
        youngs_modulus=concrete.E_cm * 1e6,  # MPa -> Pa
        poissons_ratio=spec.poissons_ratio,
        density=spec.density,
        concrete_grade=spec.concrete_grade,
        f_yk=spec.f_yk,
        cover=spec.cover,
        bar_dia=spec.bar_dia,
        bar_spacing=spec.bar_spacing,
    )
