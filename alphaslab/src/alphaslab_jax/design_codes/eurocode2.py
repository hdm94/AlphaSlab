"""Pure-JAX EN 1992-1-1 (Eurocode 2) slab verification and capacity functions."""

import math

from flax import struct
from jax import Array
import jax.numpy as jnp

from alphaslab_jax.types import (
    DesignCapacities,
    LoadEffects,
    ParamIdx,
    TributaryLimits,
    VerificationResult,
)


@struct.dataclass
class EC2Config:
    """EN 1992-1-1 / National Annex constants and partial factors."""

    gamma_c: float = 1.5
    gamma_s: float = 1.15
    alpha_cc: float = 0.85
    C_Rd_c: float = 0.18
    beta_interior: float = 1.15
    k_bal: float = 0.167
    deflection_span_ratio: float = 250.0


def _v_rd_c_stress(params: Array, cfg: EC2Config) -> tuple[Array, Array]:
    """Return `(v_rd_c [MPa], d_mm [mm])` per EN 1992-1-1 §6.4.4."""
    d_mm = jnp.maximum(params[int(ParamIdx.EFFECTIVE_DEPTH)] * 1000.0, 20.0)
    f_ck = jnp.maximum(params[int(ParamIdx.F_CK)], 12.0)
    rho = jnp.clip(params[int(ParamIdx.RHO_L)], 0.0, 0.02)

    k = jnp.minimum(1.0 + jnp.sqrt(200.0 / d_mm), 2.0)
    v_min = 0.035 * (k**1.5) * jnp.sqrt(f_ck)
    v_rd_c = jnp.maximum(
        (cfg.C_Rd_c / cfg.gamma_c) * k * ((100.0 * rho * f_ck) ** (1.0 / 3.0)),
        v_min,
    )
    return v_rd_c, d_mm


def _m_rd_knm_per_m(params: Array, cfg: EC2Config) -> Array:
    """Return design flexural capacity `m_Rd` [kN·m/m] per EN 1992-1-1 §3.1.7."""
    d_mm = jnp.maximum(params[int(ParamIdx.EFFECTIVE_DEPTH)] * 1000.0, 20.0)
    f_ck = jnp.maximum(params[int(ParamIdx.F_CK)], 12.0)
    f_yk = jnp.maximum(params[int(ParamIdx.F_YK)], 100.0)
    rho = jnp.maximum(params[int(ParamIdx.RHO_L)], 1e-5)

    f_cd = cfg.alpha_cc * f_ck / cfg.gamma_c
    f_yd = f_yk / cfg.gamma_s
    omega = rho * f_yd / f_cd
    z_over_d = jnp.clip(1.0 - 0.5 * omega, 0.5, 0.95)

    m_rd_steel = (rho * f_yd * (d_mm**2) * z_over_d) / 1000.0
    m_rd_conc = (cfg.k_bal * f_cd * (d_mm**2)) / 1000.0
    return jnp.minimum(m_rd_steel, m_rd_conc)


def design_capacities(
    params: Array,
    col_section: Array,
    cfg: EC2Config = EC2Config(),
) -> DesignCapacities:
    """Per-slab design capacities for a reference column section `[c1, c2, theta]`."""
    v_rd_c, d_mm = _v_rd_c_stress(params, cfg)
    c1_mm = col_section[0] * 1000.0
    c2_mm = col_section[1] * 1000.0
    u_1_mm = 2.0 * (c1_mm + c2_mm) + 4.0 * math.pi * d_mm
    v_rd_c_kn = (v_rd_c * u_1_mm * d_mm) / 1000.0
    return DesignCapacities(
        punching_allow_kn=v_rd_c_kn / cfg.beta_interior,
        flexural_rd=_m_rd_knm_per_m(params, cfg),
        deflection_span_ratio=cfg.deflection_span_ratio,
    )


def tributary_limits(
    q: Array,
    params: Array,
    col_section: Array,
    k_hog: float = 12.0,
    k_deflection: float = 384.0,
    cfg: EC2Config = EC2Config(),
) -> TributaryLimits:
    """Governing max tributary area and span limits under ULS load `q` [kN/m^2]."""
    q = jnp.maximum(q, 1e-6)
    caps = design_capacities(params, col_section, cfg)

    a_max_shear = caps.punching_allow_kn / q
    l_max_moment = jnp.sqrt(jnp.maximum((k_hog * caps.flexural_rd) / q, 0.0))

    flexural_rigidity = jnp.maximum(params[int(ParamIdx.FLEXURAL_RIGIDITY)], 1e-6)
    l_max_deflection = (
        (k_deflection * flexural_rigidity) / (caps.deflection_span_ratio * 1000.0 * q)
    ) ** (1.0 / 3.0)

    a_max = jnp.maximum(
        jnp.minimum(jnp.minimum(a_max_shear, l_max_moment**2), l_max_deflection**2),
        1e-6,
    )
    return TributaryLimits(
        a_max=a_max,
        l_max_moment=l_max_moment,
        l_max_deflection=l_max_deflection,
    )


def verify(
    load_effects: LoadEffects,
    params: Array,
    cfg: EC2Config = EC2Config(),
) -> VerificationResult:
    """Run all EN 1992-1-1 checks for a single slab and return utilisations + pass flag."""
    v_rd_c, d_mm = _v_rd_c_stress(params, cfg)

    # Punching shear per column
    c1_mm = load_effects.col_sections[:, 0] * 1000.0
    c2_mm = load_effects.col_sections[:, 1] * 1000.0
    active = (c1_mm > 0.0) & (c2_mm > 0.0)
    u_1_mm = 2.0 * (c1_mm + c2_mm) + 4.0 * math.pi * d_mm
    v_rd_c_kn = (v_rd_c * u_1_mm * d_mm) / 1000.0
    v_ed_kn = cfg.beta_interior * load_effects.column_reactions
    punching_util = jnp.where(active, v_ed_kn / jnp.maximum(v_rd_c_kn, 1e-6), 0.0)

    # Per-cell utilisation maps
    v_cap_kn_per_m = jnp.maximum(v_rd_c * d_mm, 1e-6)
    shear_util_map = load_effects.shear / v_cap_kn_per_m

    m_rd = jnp.maximum(_m_rd_knm_per_m(params, cfg), 1e-6)
    bending_util_map = jnp.abs(load_effects.moment) / m_rd

    w_lim_mm = jnp.maximum(load_effects.span_map * 1000.0 / cfg.deflection_span_ratio, 1e-3)
    deflection_util_map = load_effects.deflection / w_lim_mm

    has_unsupported = jnp.any(jnp.isinf(load_effects.shear))
    max_punching = jnp.where(has_unsupported, jnp.inf, jnp.max(punching_util))
    max_bending = jnp.where(has_unsupported, jnp.inf, jnp.max(bending_util_map))
    max_deflection = jnp.where(has_unsupported, jnp.inf, jnp.max(deflection_util_map))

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
