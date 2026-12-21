from dataclasses import dataclass
import math

import torch
from torch import Tensor

from alphaslab.data_models import LoadEffects, ParamIdx
from alphaslab.design_codes.base import BaseDesignCode, DesignCapacities


@dataclass(frozen=True)
class Eurocode2(BaseDesignCode):
    """EN 1992-1-1 (Eurocode 2) reinforced concrete slab design checks.

    Attributes hold only Eurocode 2 / National Annex constants and partial factors;
    per-slab material and reinforcement properties are read from `params` via `ParamIdx`.
    """

    gamma_c: float = 1.5
    gamma_s: float = 1.15
    alpha_cc: float = 0.85
    C_Rd_c: float = 0.18  # recommended form uses C_Rd,c / gamma_c = 0.18 / 1.5 = 0.12
    beta_interior: float = 1.15  # EN 1992-1-1 §6.4.3(6) simplified eccentricity factor
    k_bal: float = 0.167  # EC2 singly reinforced concrete-crushing limit M / (f_cd * b * d^2)
    deflection_span_ratio: float = 250.0  # EN 1992-1-1 §7.4.1(4) L / 250 limit
    fallback_deflection_limit_mm: float = 25.0  # used only if LoadEffects.span_map is None

    # ------------------------------------------------------------------
    # Batched GPU capacity helpers
    # ------------------------------------------------------------------

    def _batched_v_rd_c_stress(self, params: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(v_rd_c [MPa], d_mm [mm])` of shape `(B,)` per EN 1992-1-1 §6.4.4."""
        d_mm = (params[:, int(ParamIdx.EFFECTIVE_DEPTH)] * 1000.0).clamp(min=20.0)
        f_ck = params[:, int(ParamIdx.F_CK)].clamp(min=12.0)
        rho = params[:, int(ParamIdx.RHO_L)].clamp(min=0.0, max=0.02)

        k = (1.0 + torch.sqrt(200.0 / d_mm)).clamp(max=2.0)
        v_min = 0.035 * k.pow(1.5) * torch.sqrt(f_ck)
        v_rd_c = torch.maximum(
            (self.C_Rd_c / self.gamma_c) * k * (100.0 * rho * f_ck).pow(1.0 / 3.0),
            v_min,
        )
        return v_rd_c, d_mm

    def _batched_m_rd_knm_per_m(self, params: Tensor) -> Tensor:
        """Return design flexural capacity `m_Rd` [kN·m/m] of shape `(B,)` (EC2 §3.1.7)."""
        d_mm = (params[:, int(ParamIdx.EFFECTIVE_DEPTH)] * 1000.0).clamp(min=20.0)
        f_ck = params[:, int(ParamIdx.F_CK)].clamp(min=12.0)
        f_yk = params[:, int(ParamIdx.F_YK)].clamp(min=100.0)
        rho = params[:, int(ParamIdx.RHO_L)].clamp(min=1e-5)

        f_cd = self.alpha_cc * f_ck / self.gamma_c
        f_yd = f_yk / self.gamma_s
        omega = rho * f_yd / f_cd
        z_over_d = (1.0 - 0.5 * omega).clamp(min=0.5, max=0.95)

        # N·mm/mm divided by 1000 -> kN·m/m
        m_rd_steel = (rho * f_yd * d_mm.pow(2) * z_over_d) / 1000.0
        m_rd_conc = (self.k_bal * f_cd * d_mm.pow(2)) / 1000.0
        return torch.minimum(m_rd_steel, m_rd_conc)

    def design_capacities(
        self,
        params: Tensor,
        col_section: Tensor,
    ) -> DesignCapacities:
        """Batched per-slab capacities for a reference column section `[c1, c2, theta]`."""
        params = params.to(dtype=torch.float32)
        col_section = col_section.to(device=params.device, dtype=torch.float32)

        v_rd_c, d_mm = self._batched_v_rd_c_stress(params)  # (B,), (B,)
        c1_mm = col_section[0] * 1000.0
        c2_mm = col_section[1] * 1000.0
        u_1_mm = 2.0 * (c1_mm + c2_mm) + 4.0 * math.pi * d_mm
        v_rd_c_kn = (v_rd_c * u_1_mm * d_mm) / 1000.0
        punching_allow_kn = v_rd_c_kn / self.beta_interior

        flexural_rd = self._batched_m_rd_knm_per_m(params)
        return DesignCapacities(
            punching_allow_kn=punching_allow_kn,
            flexural_rd=flexural_rd,
            deflection_span_ratio=self.deflection_span_ratio,
        )

    # ------------------------------------------------------------------
    # Batched GPU verification checks
    # ------------------------------------------------------------------

    def _check_punching_shear(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """EN 1992-1-1 §6.4.4 per-column punching shear utilisation `(B, max_columns)`."""
        device = load_effects.column_reactions.device
        params = params.to(device=device, dtype=torch.float32)

        v_rd_c, d_mm = self._batched_v_rd_c_stress(params)
        v_rd_c = v_rd_c.unsqueeze(1)  # (B, 1) [MPa]
        d_mm = d_mm.unsqueeze(1)  # (B, 1) [mm]

        c1_mm = load_effects.col_sections[..., 0] * 1000.0  # (B, K)
        c2_mm = load_effects.col_sections[..., 1] * 1000.0  # (B, K)
        active = (c1_mm > 0.0) & (c2_mm > 0.0)

        u_1_mm = 2.0 * (c1_mm + c2_mm) + 4.0 * math.pi * d_mm  # (B, K) [mm]
        v_rd_c_kn = (v_rd_c * u_1_mm * d_mm) / 1000.0  # (B, K) [kN]

        v_ed_kn = self.beta_interior * load_effects.column_reactions  # (B, K) [kN]
        util = v_ed_kn / v_rd_c_kn.clamp(min=1e-6)
        return torch.where(active, util, 0.0)

    def _check_shear_map(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """Per-cell shear intensity utilisation `v(y, x) / (v_Rd,c * d)` of shape `(B, H, W)`."""
        device = load_effects.shear.device
        params = params.to(device=device, dtype=torch.float32)

        v_rd_c, d_mm = self._batched_v_rd_c_stress(params)  # (B,) [MPa], (B,) [mm]
        # v_Rd,c [N/mm^2] * d [mm] = [N/mm] = [kN/m]
        v_cap_kn_per_m = (v_rd_c * d_mm).clamp(min=1e-6).view(-1, 1, 1)
        return load_effects.shear / v_cap_kn_per_m

    def _check_bending(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """EN 1992-1-1 §3.1.7 per-cell flexural utilisation `|M(y, x)| / m_Rd` of shape `(B, H, W)`."""
        device = load_effects.moment.device
        params = params.to(device=device, dtype=torch.float32)

        m_rd = self._batched_m_rd_knm_per_m(params).clamp(min=1e-6).view(-1, 1, 1)  # (B, 1, 1) [kN·m/m]
        return load_effects.moment.abs() / m_rd

    def _check_deflection(
        self,
        load_effects: LoadEffects,
        params: Tensor,
    ) -> Tensor:
        """EN 1992-1-1 §7.4.1(4) per-cell deflection utilisation `w(y, x) / w_lim` of shape `(B, H, W)`."""
        w_mm = load_effects.deflection  # (B, H, W) [mm]
        if load_effects.span_map is not None:
            w_lim_mm = (load_effects.span_map * 1000.0 / self.deflection_span_ratio).clamp(min=1e-3)
        else:
            w_lim_mm = self.fallback_deflection_limit_mm
        return w_mm / w_lim_mm
