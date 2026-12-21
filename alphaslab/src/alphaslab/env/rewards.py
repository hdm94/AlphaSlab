"""Configurable stateful reward calculator for AlphaSlab RL episodes."""

import torch
from torch import Tensor

from alphaslab.design_codes.base import VerificationResult


class RewardCalculator:
    """Computes dense passing-fraction shaping + terminal pass/economy/failure rewards.

    Tracks `prev_passing_frac` `(B,)` across steps so the dense reward is a telescoping
    potential difference `dense_passing_weight * (passing_frac - prev_passing_frac)`.
    """

    def __init__(
        self,
        batch_size: int,
        device: torch.device,
        base_pass_reward: float = 1.0,
        economy_bonus: float = 5.0,
        failure_penalty: float = -1.0,
        dense_passing_weight: float = 1.0,
        open_slab_column_penalty: float = -0.4,
    ) -> None:
        self.batch_size = batch_size
        self.device = device
        self.base_pass_reward = base_pass_reward
        self.economy_bonus = economy_bonus
        self.failure_penalty = failure_penalty
        self.dense_passing_weight = dense_passing_weight
        self.open_slab_column_penalty = open_slab_column_penalty

        self.prev_passing_frac = torch.zeros(batch_size, dtype=torch.float32, device=device)

    @staticmethod
    def passing_fraction(verification: VerificationResult, slab_mask: Tensor) -> Tensor:
        """Fraction of supported slab cells with shear, bending, and deflection util <= 1.0."""
        cell_ok = (
            (verification.shear_util_map <= 1.0)
            & (verification.bending_util_map <= 1.0)
            & (verification.deflection_util_map <= 1.0)
            & slab_mask
        )
        slab_cells = slab_mask.sum(dim=(1, 2)).to(torch.float32).clamp(min=1.0)
        return cell_ok.sum(dim=(1, 2)).to(torch.float32) / slab_cells

    def reset(self, verification: VerificationResult | None = None, slab_mask: Tensor | None = None) -> None:
        """Reset tracked passing fractions for all environments in the batch."""
        if verification is not None and slab_mask is not None:
            self.prev_passing_frac = self.passing_fraction(verification, slab_mask)
        else:
            self.prev_passing_frac.zero_()

    def reset_idx(self, env_ids: Tensor) -> None:
        """Reset tracked passing fractions for newly reset environments."""
        if env_ids.numel() > 0:
            self.prev_passing_frac[env_ids] = 0.0

    def compute(
        self,
        verification: VerificationResult,
        slab_mask: Tensor,
        economy_factor: Tensor,
        failed: Tensor,
        in_arch_wall: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute per-step `(rewards, passing_frac)` of shape `(B,)`."""
        passing_frac = self.passing_fraction(verification, slab_mask)
        dense_reward = self.dense_passing_weight * (passing_frac - self.prev_passing_frac)
        self.prev_passing_frac = passing_frac

        placement_penalty = (
            torch.zeros_like(dense_reward)
            if in_arch_wall is None
            else torch.where(in_arch_wall, 0.0, self.open_slab_column_penalty)
        )

        pass_reward = self.base_pass_reward + self.economy_bonus * economy_factor
        terminal_reward = torch.where(
            verification.passed,
            pass_reward,
            torch.where(failed, self.failure_penalty, 0.0),
        )
        return dense_reward + placement_penalty + terminal_reward, passing_frac
