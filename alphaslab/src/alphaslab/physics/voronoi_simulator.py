from dataclasses import dataclass
import math

import torch
from torch import Tensor

from alphaslab.data_models import LoadEffects, ParamIdx
from alphaslab.physics.base_engine import BaseEngine


@dataclass(frozen=True)
class _TributaryFields:
    """Cached per-cell Voronoi tributary fields shared across shear, moment, and deflection."""

    r: Tensor  # (B, H, W) distance to nearest support [m]
    r_max: Tensor  # (B, H, W) owner max tributary radius [m] (clamped >= grid_scale)
    xi: Tensor  # (B, H, W) normalised radial coordinate r / r_max in [0, 1]
    col_loads: Tensor  # (B, K) total tributary load per column [kN]
    v_owner: Tensor  # (B, H, W) owner total tributary load [kN]
    q_owner: Tensor  # (B, H, W) owner average ULS load density [kN/m^2]
    wall_q: Tensor  # (B,) average ULS load density on wall-owned slab [kN/m^2]
    wall_radii: Tensor  # (B,) max tributary radius of structural walls [m]


class VoronoiEngine(BaseEngine):
    """Voronoi tributary-area physics engine producing `(B, H, W)` load-effect maps."""

    def __init__(
        self,
        batch_size: int,
        canvas_size: tuple[int, int],
        max_columns: int,
        grid_scale: float = 1.0,
        device: torch.device | str = "cpu",
        edt_chunk_size: int = 64,
        default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0),
        col_radius: float | None = None,
        k_hog: float = 12.0,
        k_sag: float = 24.0,
        k_deflection: float = 384.0,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            canvas_size=canvas_size,
            max_columns=max_columns,
            grid_scale=grid_scale,
            device=device,
            edt_chunk_size=edt_chunk_size,
            default_col_section=default_col_section,
        )
        # Effective column radius [m] used to cap the 1 / (2*pi*r) shear singularity at r = 0
        self.col_radius = (
            col_radius if col_radius is not None else 0.5 * min(default_col_section[0], default_col_section[1])
        )
        # Continuous-strip moment and deflection denominators (fixed-fixed elastic defaults)
        self.k_hog = k_hog
        self.k_sag = k_sag
        self.k_deflection = k_deflection

    # ------------------------------------------------------------------
    # Shared Voronoi gather helpers
    # ------------------------------------------------------------------

    def _gather_owner(self, col_vals: Tensor, wall_vals: Tensor) -> Tensor:
        """Broadcast per-support `(B, K)` & `(B,)` values onto the `(B, H, W)` grid."""
        sink = torch.zeros(self.batch_size, 1, dtype=col_vals.dtype, device=self.device)
        table = torch.cat([col_vals, wall_vals.unsqueeze(1), sink], dim=1)  # (B, K + 2)
        idx = self._scatter_indices()  # (B, H * W)
        return torch.gather(table, 1, idx).view(self.batch_size, self.canvas_h, self.canvas_w)

    def _support_distance_m(self) -> Tensor:
        """Euclidean distance [m] from each cell to its nearest support (0.0 where non-finite)."""
        finite = torch.isfinite(self.min_dist_sq)
        return torch.where(
            finite,
            torch.sqrt(self.min_dist_sq.clamp(min=0.0)) * self.grid_scale,
            0.0,
        )

    def _tributary_fields(self, loading: Tensor) -> _TributaryFields:
        """Compute Voronoi tributary reductions once and broadcast onto the `(B, H, W)` grid."""
        col_loads, wall_loads = self.tributary_loads(loading)  # (B, K) [kN], (B,) [kN]
        col_areas, wall_areas = self.tributary_areas()  # (B, K) [m^2], (B,) [m^2]
        col_radii, wall_radii = self.max_tributary_radius()  # (B, K) [m], (B,) [m]

        col_q = col_loads / col_areas.clamp(min=1e-6)  # (B, K) [kN/m^2]
        wall_q = wall_loads / wall_areas.clamp(min=1e-6)  # (B,) [kN/m^2]

        r = self._support_distance_m()
        r_max = self._gather_owner(col_radii, wall_radii).clamp(min=self.grid_scale)
        xi = (r / r_max).clamp(0.0, 1.0)
        v_owner = self._gather_owner(col_loads, wall_loads)
        q_owner = self._gather_owner(col_q, wall_q)

        return _TributaryFields(
            r=r,
            r_max=r_max,
            xi=xi,
            col_loads=col_loads,
            v_owner=v_owner,
            q_owner=q_owner,
            wall_q=wall_q,
            wall_radii=wall_radii,
        )

    def _mask_load_effect(self, field: Tensor) -> Tensor:
        """Apply standard masking: `0.0` on void cells, `+inf` on unsupported slab cells."""
        is_unsupported = self.slab_mask & (self.voronoi_map == self.unowned_id)
        out = torch.where(self.slab_mask, field, 0.0)
        return torch.where(is_unsupported, float("inf"), out)

    # ------------------------------------------------------------------
    # Analytic load-effect maps
    # ------------------------------------------------------------------

    def _compute_shear_map(
        self,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
        *,
        fields: _TributaryFields | None = None,
    ) -> Tensor:
        """Batched shear intensity map `v(y, x)` [kN/m] of shape `(B, H, W)`.

        - Column-owned cells: axisymmetric radial tributary shear
            `v(r) = V_k * (1 - (r / R_k)^2) / (2 * pi * max(r, col_radius))`
        - Wall-owned cells: 1D line-support strip shear
            `v(r) = q_wall * (R_wall - r)`
        - Void cells: `0.0`; unsupported slab cells (no columns or walls): `+inf`.
        """
        f = fields or self._tributary_fields(loading)

        r_eff = f.r.clamp(min=self.col_radius)
        col_shear = f.v_owner * (1.0 - f.xi * f.xi) / (2.0 * math.pi * r_eff)

        wall_shear = f.wall_q.view(self.batch_size, 1, 1) * (
            f.wall_radii.view(self.batch_size, 1, 1) - f.r
        ).clamp(min=0.0)

        is_col = (self.voronoi_map >= 0) & (self.voronoi_map < self.wall_id)
        is_wall = self.voronoi_map == self.wall_id

        shear = torch.where(is_col, col_shear, torch.where(is_wall, wall_shear, 0.0))
        return self._mask_load_effect(shear)

    def _compute_sagging_moment(self, q_owner: Tensor, span: Tensor, xi: Tensor) -> Tensor:
        """Positive sagging moment [kN·m/m]: zero at supports (`xi=0`), peak at midspan (`xi=1`)."""
        return (q_owner * span * span / self.k_sag) * (xi * xi)

    def _compute_hogging_moment(self, q_owner: Tensor, span: Tensor, xi: Tensor) -> Tensor:
        """Negative hogging moment [kN·m/m]: peak at supports (`xi=0`), zero at midspan (`xi=1`)."""
        one_minus_xi = 1.0 - xi
        return -(q_owner * span * span / self.k_hog) * (one_minus_xi * one_minus_xi)

    def _compute_moment_map(
        self,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
        *,
        fields: _TributaryFields | None = None,
    ) -> Tensor:
        """Batched signed bending moment map `M(y, x)` [kN·m/m] of shape `(B, H, W)`.

        Combines parabolic hogging (negative at supports) and sagging (positive at
        Voronoi boundaries) via signed sum: `M = M_sag + M_hog`.
        Void cells are `0.0`; unsupported slab cells are `+inf`.
        """
        f = fields or self._tributary_fields(loading)
        span = math.sqrt(2.0) * f.r_max  # effective span L_k = sqrt(2) * R_k [m]

        sagging = self._compute_sagging_moment(f.q_owner, span, f.xi)
        hogging = self._compute_hogging_moment(f.q_owner, span, f.xi)
        return self._mask_load_effect(sagging + hogging)

    def _compute_deflection_map(
        self,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
        *,
        fields: _TributaryFields | None = None,
    ) -> Tensor:
        """Batched downward deflection map `w(y, x)` [mm] of shape `(B, H, W)`.

        Uses the fixed-fixed strip elastic deflection profile:
            `w(xi) = (q * L^4 / (k_deflection * D)) * xi^2 * (2 - xi)^2`
        where `q` is in [N/m^2] (`q_owner * 1e3`), `L = 2 * R_k` [m], and `D` [N·m]
        is the slab flexural rigidity from `params[:, 4]`. Result is converted to [mm].
        Zero deflection and zero slope at supports (`xi=0`); peak at midspan (`xi=1`).
        """
        f = fields or self._tributary_fields(loading)
        span = math.sqrt(2.0) * f.r_max  # [m]

        # Flexural rigidity D [N·m] -> (B, 1, 1)
        flexural_rigidity = (
            params[:, int(ParamIdx.FLEXURAL_RIGIDITY)]
            .to(device=self.device, dtype=torch.float32)
            .clamp(min=1e-6)
            .view(self.batch_size, 1, 1)
        )

        # (q [kN/m^2] * 1e3 [N/kN]) * L^4 [m^4] / (k * D [N·m]) -> [m]; * 1e3 -> [mm]
        w_max_mm = (1e6 * f.q_owner * span.pow(4)) / (self.k_deflection * flexural_rigidity)
        shape = (f.xi * f.xi) * (2.0 - f.xi).pow(2)
        return self._mask_load_effect(w_max_mm * shape)

    def compute_load_effects(self, geometry: Tensor, loading: Tensor, params: Tensor) -> LoadEffects:
        fields = self._tributary_fields(loading)
        shear = self._compute_shear_map(geometry, loading, params, fields=fields)
        moment = self._compute_moment_map(geometry, loading, params, fields=fields)
        deflection = self._compute_deflection_map(geometry, loading, params, fields=fields)
        return LoadEffects(
            shear=shear,
            moment=moment,
            deflection=deflection,
            column_reactions=fields.col_loads,
            col_sections=self.col_sections,
            span_map=2.0 * fields.r_max,
        )
