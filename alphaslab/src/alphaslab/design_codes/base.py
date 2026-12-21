from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from alphaslab.data_models import LoadEffects, ParamIdx


@dataclass
class DesignCapacities:
    """Batched per-slab structural capacities used for both verification and min-column bounds."""

    punching_allow_kn: Tensor  # (B,) allowable column load V_Rd,c / beta [kN]
    flexural_rd: Tensor  # (B,) design flexural resistance m_Rd [kN·m/m]
    deflection_span_ratio: float  # L / w_lim (e.g. 250.0 for EC2)


@dataclass
class TributaryLimits:
    """Max permissible column tributary area and span limits under a uniform load `q`."""

    a_max: Tensor  # (B,) governing max tributary area per column [m^2]
    l_max_moment: Tensor  # (B,) max span from bending moment limit [m]
    l_max_deflection: Tensor  # (B,) max span from deflection limit [m]


@dataclass
class VerificationResult:
    """Dimensionless design-code utilisation ratios and pass/fail flags for a batch."""

    passed: Tensor  # (B,) bool — True where all checks <= 1.0 and slab is supported
    punching_util: Tensor  # (B, max_columns) float32 — 0.0 in unused column slots
    max_punching_util: Tensor  # (B,) float32
    max_bending_util: Tensor  # (B,) float32
    max_deflection_util: Tensor  # (B,) float32
    shear_util_map: Tensor  # (B, H, W) float32 per-cell shear utilisation
    bending_util_map: Tensor  # (B, H, W) float32 per-cell bending utilisation
    deflection_util_map: Tensor  # (B, H, W) float32 per-cell deflection utilisation


class BaseDesignCode(ABC):
    """Abstract base class for regional structural design codes (e.g. EC2, ACI 318)."""

    @abstractmethod
    def design_capacities(
        self,
        params: Tensor,
        col_section: Tensor,
    ) -> DesignCapacities:
        """Batched per-slab design capacities for a reference column section `[c1, c2, theta]`."""

    def tributary_limits(
        self,
        q: Tensor,
        params: Tensor,
        col_section: Tensor,
        k_hog: float = 12.0,
        k_deflection: float = 384.0,
    ) -> TributaryLimits:
        """Governing max tributary area and span limits under ULS load `q` `(B,)` [kN/m^2]."""
        params = params.to(dtype=torch.float32)
        q = q.to(device=params.device, dtype=torch.float32).clamp(min=1e-6)
        caps = self.design_capacities(params, col_section)

        # 1. Punching shear: A_max = V_allow / q
        a_max_shear = caps.punching_allow_kn / q

        # 2. Bending moment: q * L^2 / k_hog <= m_Rd
        l_max_moment = torch.sqrt(((k_hog * caps.flexural_rd) / q).clamp(min=0.0))

        # 3. Deflection: (1e3 * q * L^4) / (k_defl * D) <= L / span_ratio
        flexural_rigidity = params[:, int(ParamIdx.FLEXURAL_RIGIDITY)].clamp(min=1e-6)
        l_max_deflection = (
            (k_deflection * flexural_rigidity) / (caps.deflection_span_ratio * 1000.0 * q)
        ).pow(1.0 / 3.0)

        a_max = torch.minimum(
            torch.minimum(a_max_shear, l_max_moment.pow(2)),
            l_max_deflection.pow(2),
        ).clamp(min=1e-6)
        return TributaryLimits(
            a_max=a_max,
            l_max_moment=l_max_moment,
            l_max_deflection=l_max_deflection,
        )

    @abstractmethod
    def _check_punching_shear(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """Per-column punching shear utilisation `(B, max_columns)` (`0.0` for unused slots)."""

    @abstractmethod
    def _check_shear_map(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """Per-cell shear utilisation map `(B, H, W)` (`demand / capacity`)."""

    @abstractmethod
    def _check_bending(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """Per-cell flexural utilisation map `(B, H, W)` (`|M| / m_Rd`)."""

    @abstractmethod
    def _check_deflection(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """Per-cell deflection utilisation map `(B, H, W)` (`w / w_lim`)."""

    def verify(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> VerificationResult:
        """Run all batched code checks and return utilisations + pass/fail flags."""
        punching_util = self._check_punching_shear(load_effects, params)
        shear_util_map = self._check_shear_map(load_effects, params)
        bending_util_map = self._check_bending(load_effects, params)
        deflection_util_map = self._check_deflection(load_effects, params)

        max_punching = punching_util.amax(dim=1)
        max_bending = bending_util_map.flatten(1).amax(dim=1)
        max_deflection = deflection_util_map.flatten(1).amax(dim=1)

        has_unsupported = torch.isinf(load_effects.shear).flatten(1).any(dim=1)
        max_punching = torch.where(has_unsupported, float("inf"), max_punching)
        max_bending = torch.where(has_unsupported, float("inf"), max_bending)
        max_deflection = torch.where(has_unsupported, float("inf"), max_deflection)

        passed = (
            (~has_unsupported)
            & (max_punching <= 1.0)
            & (max_bending <= 1.0)
            & (max_deflection <= 1.0)
        )
        return VerificationResult(
            passed=passed,
            punching_util=punching_util,
            max_punching_util=max_punching,
            max_bending_util=max_bending,
            max_deflection_util=max_deflection,
            shear_util_map=shear_util_map,
            bending_util_map=bending_util_map,
            deflection_util_map=deflection_util_map,
        )
