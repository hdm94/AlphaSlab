from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from alphaslab.data_models import CriticPrivObs, LoadEffects
from alphaslab.design_codes.base import BaseDesignCode, VerificationResult
from alphaslab.env.rewards import RewardCalculator
from alphaslab.physics.base_engine import BaseEngine

_PRIV_CAP = 1e4  # upper clamp before log1p so +inf on unsupported slabs stays finite


@dataclass
class StepEval:
    """Result of one batched structural evaluation step."""

    code_satisfied: Tensor  # (B,) bool
    rewards: Tensor  # (B,) float32
    load_effects: LoadEffects
    verification: VerificationResult
    info: dict[str, Any] = field(default_factory=dict)


class Orchestrator:
    """Coordinates the physics engine, design code verification, column budgets, and rewards."""

    def __init__(
        self,
        physics_engine: BaseEngine,
        design_code: BaseDesignCode,
        budget_factor: float = 2.0,
        reward_calculator: RewardCalculator | None = None,
    ) -> None:
        self.physics_engine = physics_engine
        self.design_code = design_code
        self.budget_factor = budget_factor

        device = physics_engine.device
        batch_size = physics_engine.batch_size
        self.reward_calculator = reward_calculator or RewardCalculator(
            batch_size=batch_size,
            device=device,
        )
        self.min_columns = torch.ones(batch_size, dtype=torch.long, device=device)
        self.column_budget = torch.full(
            (batch_size,), physics_engine.max_columns, dtype=torch.long, device=device
        )
        self._last_load_effects: LoadEffects | None = None
        self._last_verification: VerificationResult | None = None

    def reset(self, geometry: Tensor, loading: Tensor, params: Tensor) -> None:
        """Reset physics state and compute per-slab `min_columns` and `column_budget`."""
        self.physics_engine.reset(geometry)
        min_cols, budget = self._estimate_column_budgets(
            self.physics_engine.slab_mask, loading, params
        )
        self.min_columns = min_cols
        self.column_budget = budget
        self._last_load_effects = self.physics_engine.compute_load_effects(geometry, loading, params)
        self._last_verification = self._verify(self._last_load_effects, params)
        self.reward_calculator.reset(self._last_verification, self.physics_engine.slab_mask)

    def reset_idx(
        self,
        env_ids: Tensor,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
    ) -> None:
        """Partially reset physics state and recompute budgets for finished slabs."""
        if env_ids.numel() == 0:
            return
        self.physics_engine.reset_idx(env_ids, geometry)
        min_cols, budget = self._estimate_column_budgets(
            self.physics_engine.slab_mask[env_ids], loading, params
        )
        self.min_columns[env_ids] = min_cols
        self.column_budget[env_ids] = budget
        self.reward_calculator.reset_idx(env_ids)
        # Refresh cached load effects & verification lazily on next observation
        self._last_load_effects = None
        self._last_verification = None

    def get_obs_features(
        self,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
        step_count: Tensor,
    ) -> tuple[Tensor, CriticPrivObs]:
        """Build finite, log-compressed `(util_maps, critic_priv)` from current physics/code state.

        - `util_maps`: `(B, 3, H, W)` squashed `[shear_util, bending_util, deflection_util]`
          (observed by both actor and critic).
        - `critic_priv`: `(B, 5)` privileged scalar summary for the critic.
        """
        if self._last_load_effects is None or self._last_verification is None:
            self._last_load_effects = self.physics_engine.compute_load_effects(geometry, loading, params)
            self._last_verification = self._verify(self._last_load_effects, params)

        ver = self._last_verification

        def _squash(t: Tensor) -> Tensor:
            return torch.log1p(t.clamp(min=0.0, max=_PRIV_CAP))

        columns_saved = (self.column_budget - step_count).to(torch.float32)
        max_saveable = (self.column_budget - self.min_columns).clamp(min=1).to(torch.float32)
        economy_factor = (columns_saved / max_saveable).clamp(min=0.0)
        min_col_ratio = self.min_columns.to(torch.float32) / float(self.physics_engine.max_columns)

        scalars = torch.stack(
            [
                _squash(ver.max_punching_util),
                _squash(ver.max_bending_util),
                _squash(ver.max_deflection_util),
                min_col_ratio,
                economy_factor,
            ],
            dim=1,
        )  # (B, 5)

        util_maps = torch.stack(
            [
                _squash(ver.shear_util_map),
                _squash(ver.bending_util_map),
                _squash(ver.deflection_util_map),
            ],
            dim=1,
        )  # (B, 3, H, W)
        return util_maps, CriticPrivObs(scalars=scalars)

    def _estimate_column_budgets(
        self,
        slab_mask: Tensor,
        loading: Tensor,
        params: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute theoretical `(min_columns, column_budget)` `(K,)` from shear, moment, and deflection."""
        device = self.physics_engine.device
        loading = loading.to(device=device, dtype=torch.float32)
        params = params.to(device=device, dtype=torch.float32)

        cell_area = self.physics_engine.grid_scale**2
        slab_area = slab_mask.sum(dim=(1, 2)).to(torch.float32).clamp(min=cell_area) * cell_area  # [m^2]
        total_load = (loading * slab_mask).sum(dim=(1, 2)) * cell_area  # [kN]
        q_avg = (total_load / slab_area).clamp(min=1e-6)  # [kN/m^2]

        limits = self.design_code.tributary_limits(
            q=q_avg,
            params=params,
            col_section=self.physics_engine._default_col_section,
            k_hog=float(getattr(self.physics_engine, "k_hog", 12.0)),
            k_deflection=float(getattr(self.physics_engine, "k_deflection", 384.0)),
        )
        max_cols = self.physics_engine.max_columns

        min_columns = torch.ceil(slab_area / limits.a_max).to(torch.long).clamp(min=1, max=max_cols)
        column_budget = (
            torch.ceil(self.budget_factor * min_columns.to(torch.float32))
            .to(torch.long)
            .clamp(min=1, max=max_cols)
        )
        return min_columns, column_budget

    def evaluate_step(
        self,
        rows: Tensor,
        cols: Tensor,
        geometry: Tensor,
        loading: Tensor,
        params: Tensor,
        step_count: Tensor,
        no_valid_actions: Tensor | None = None,
        in_arch_wall: Tensor | None = None,
        col_sections: Tensor | None = None,
    ) -> StepEval:
        """Update physics with newly placed columns, verify code compliance, and compute rewards."""
        self.physics_engine.add_column(rows, cols, sections=col_sections)
        load_effects = self.physics_engine.compute_load_effects(geometry, loading, params)
        verification = self._verify(load_effects, params)
        self._last_load_effects = load_effects
        self._last_verification = verification

        columns_saved = (self.column_budget - step_count).to(torch.float32)
        max_saveable = (self.column_budget - self.min_columns).clamp(min=1).to(torch.float32)
        economy_factor = (columns_saved / max_saveable).clamp(min=0.0)

        budget_exhausted = step_count >= self.column_budget
        terminal_fail = budget_exhausted if no_valid_actions is None else (budget_exhausted | no_valid_actions)
        failed = terminal_fail & ~verification.passed

        rewards, passing_frac = self.reward_calculator.compute(
            verification=verification,
            slab_mask=self.physics_engine.slab_mask,
            economy_factor=economy_factor,
            failed=failed,
            in_arch_wall=in_arch_wall,
        )
        return StepEval(
            code_satisfied=verification.passed,
            rewards=rewards,
            load_effects=load_effects,
            verification=verification,
            info={
                "max_punching_util": verification.max_punching_util,
                "max_bending_util": verification.max_bending_util,
                "max_deflection_util": verification.max_deflection_util,
                "passing_frac": passing_frac,
                "economy_factor": economy_factor,
                "min_columns": self.min_columns.clone(),
                "column_budget": self.column_budget.clone(),
                **(
                    {"in_arch_wall": in_arch_wall}
                    if in_arch_wall is not None
                    else {}
                ),
            },
        )

    def _verify(self, load_effects: LoadEffects, params: Tensor) -> VerificationResult:
        """Check whether current column configurations meet design code requirements."""
        return self.design_code.verify(load_effects, params)
