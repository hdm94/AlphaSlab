from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from alphaslab.data_models import CellType, CriticPrivObs
from alphaslab.design_codes.base import BaseDesignCode
from alphaslab.env.orchestrator import Orchestrator
from alphaslab.env.rewards import RewardCalculator
from alphaslab.physics.base_engine import BaseEngine

BatchTuple = tuple[Tensor, Tensor, Tensor]


@dataclass
class EnvObs:
    """Batched GPU-resident observation for VectorisedSlabEnv."""

    geometry: Tensor  # (B, C, H, W) float32 one-hot CellType grid
    loading: Tensor  # (B, H, W) float32 ULS design load [kN/m^2]
    params: Tensor  # (B, P) float32 slab material/geometry parameters
    action_mask: Tensor  # (B, H, W) bool — True where a column may be placed
    budget_remaining: Tensor  # (B,) float32 fraction of per-slab column budget remaining in [0, 1]
    util_maps: Tensor  # (B, 3, H, W) float32 log1p-compressed [shear, bending, deflection] utilisations
    critic_priv: CriticPrivObs | None = None  # simulator-only privileged critic scalars

    @property
    def flat_action_mask(self) -> Tensor:
        """Flattened (B, H * W) boolean mask for masked categorical logits."""
        return self.action_mask.flatten(1)


class VectorisedSlabEnv:
    """PyTorch GPU-native vectorised environment for slab column placement.

    All state tensors, action masking, and physics evaluation remain on `device`
    to avoid GPU <-> CPU round-trips in CleanRL-style training loops.

    Actions are flat spatial indices in `[0, H * W)` where `action = y * W + x`.
    """

    def __init__(
        self,
        dataloader: Iterable[BatchTuple],
        physics_engine: BaseEngine,
        design_code: BaseDesignCode,
        batch_size: int,
        canvas_size: tuple[int, int],
        max_columns: int = 20,
        budget_factor: float = 2.0,
        min_column_spacing: float = 1.0,
        edge_dist_px: int = 2,
        device: torch.device | str = "cpu",
        auto_reset: bool = True,
        validate_actions: bool = False,
        reward_calculator: RewardCalculator | None = None,
    ) -> None:

        self.dataloader = dataloader
        self._data_iter: Iterator[BatchTuple] = iter(dataloader)
        self._buffer: BatchTuple | None = None

        self.orchestrator = Orchestrator(
            physics_engine=physics_engine,
            design_code=design_code,
            budget_factor=budget_factor,
            reward_calculator=reward_calculator,
        )

        self.batch_size = batch_size
        self.canvas_h, self.canvas_w = canvas_size
        self.num_actions = self.canvas_h * self.canvas_w
        self.num_cell_types = len(CellType)

        self.max_columns = max_columns
        self.min_column_spacing = min_column_spacing  # [m]
        self.min_column_spacing_px = (
            int(math.ceil(min_column_spacing / self.physics_engine.grid_scale))
            if min_column_spacing > 0.0
            else 0
        )
        self.edge_dist_px = edge_dist_px
        self.device = torch.device(device)
        self.auto_reset = auto_reset
        self.validate_actions = validate_actions

        # Precompute morphological kernels on device for GPU-native action masking
        self._erosion_kernel = self._make_cross_kernel(self.device)
        self._exclusion_kernel = self._make_disk_kernel(self.min_column_spacing_px, self.device)

        # State tensors (populated on first reset)
        self.geometry: Tensor = torch.empty(0, device=self.device)
        self.loading: Tensor = torch.empty(0, device=self.device)
        self.params: Tensor = torch.empty(0, device=self.device)
        self.static_mask: Tensor = torch.empty(0, dtype=torch.bool, device=self.device)
        self.action_mask: Tensor = torch.empty(0, dtype=torch.bool, device=self.device)
        self.step_count: Tensor = torch.zeros(batch_size, dtype=torch.long, device=self.device)

    # ------------------------------------------------------------------
    # Public RL interface
    # ------------------------------------------------------------------

    @property
    def physics_engine(self) -> BaseEngine:
        return self.orchestrator.physics_engine

    @property
    def design_code(self) -> BaseDesignCode:
        return self.orchestrator.design_code

    def reset(self) -> EnvObs:
        """Reset all environments in the batch with fresh slabs."""
        geom, load, params = self._sample_slabs(self.batch_size)
        self.geometry = geom
        self.loading = load
        self.params = params
        self.step_count.zero_()

        self.static_mask = self._compute_static_mask(self.geometry)
        self.action_mask = self._compute_action_mask(self.geometry, self.static_mask)
        self.orchestrator.reset(self.geometry, self.loading, self.params)
        return self._get_obs()

    def reset_idx(self, env_mask: Tensor) -> None:
        """Partially reset only the environments where `env_mask` (B,) is True."""
        env_ids = env_mask.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() == 0:
            return

        geom, load, params = self._sample_slabs(int(env_ids.numel()))
        self.geometry[env_ids] = geom
        self.loading[env_ids] = load
        self.params[env_ids] = params
        self.step_count[env_ids] = 0

        new_static = self._compute_static_mask(geom)
        self.static_mask[env_ids] = new_static
        self.action_mask[env_ids] = self._compute_action_mask(geom, new_static)
        self.orchestrator.reset_idx(env_ids, geom, load, params)

    def step(
        self, actions: Tensor
    ) -> tuple[EnvObs, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Place one column per environment and advance the batch by one step.

        Args:
            actions: `(B,)` integer tensor of flattened spatial indices `y * W + x`.

        Returns:
            obs: Next `EnvObs` (already reset for done envs if `auto_reset=True`).
            rewards: `(B,)` float32 tensor.
            terminated: `(B,)` bool tensor (design code satisfied or no legal moves left).
            truncated: `(B,)` bool tensor (column budget exhausted without terminating).
            info: Dict of diagnostic GPU tensors.
        """
        actions = actions.to(device=self.device, dtype=torch.long)
        rows = torch.div(actions, self.canvas_w, rounding_mode="floor")
        cols = actions % self.canvas_w
        batch_idx = torch.arange(self.batch_size, device=self.device)

        if self.validate_actions:
            valid = self.action_mask[batch_idx, rows, cols]
            if not bool(valid.all()):
                invalid_ids = (~valid).nonzero(as_tuple=False).squeeze(-1).tolist()
                raise ValueError(f"Illegal action(s) selected for env indices: {invalid_ids}")

        # Record whether the chosen cell is inside an architectural wall BEFORE overwriting
        in_arch_wall = self.geometry[batch_idx, int(CellType.ARCHITECTURAL_WALL), rows, cols] > 0.5

        # Place column: flip one-hot cell from SLAB / ARCHITECTURAL_WALL -> COLUMN
        self.geometry[batch_idx, int(CellType.SLAB), rows, cols] = 0.0
        self.geometry[batch_idx, int(CellType.ARCHITECTURAL_WALL), rows, cols] = 0.0
        self.geometry[batch_idx, int(CellType.COLUMN), rows, cols] = 1.0
        self.step_count += 1

        # Update dynamic action mask and run orchestrated physics + design code + reward step
        self.action_mask = self._compute_action_mask(self.geometry, self.static_mask)
        no_valid_actions = ~self.action_mask.flatten(1).any(dim=1)
        step_eval = self.orchestrator.evaluate_step(
            rows=rows,
            cols=cols,
            geometry=self.geometry,
            loading=self.loading,
            params=self.params,
            step_count=self.step_count,
            no_valid_actions=no_valid_actions,
            in_arch_wall=in_arch_wall,
        )
        code_satisfied = step_eval.code_satisfied
        rewards = step_eval.rewards

        # Stopping conditions:
        # 1. All design code conditions are met
        # 2. Per-slab column budget exhausted
        # 3. No valid spaces remain for columns
        budget_exhausted = self.step_count >= self.orchestrator.column_budget

        terminated = code_satisfied | no_valid_actions
        truncated = budget_exhausted & ~terminated
        done = terminated | truncated

        info: dict[str, Any] = {
            "code_satisfied": code_satisfied,
            "budget_exhausted": budget_exhausted,
            "no_valid_actions": no_valid_actions,
            "step_count": self.step_count.clone(),
            **step_eval.info,
        }

        if self.auto_reset and bool(done.any()):
            self.reset_idx(done)

        return self._get_obs(), rewards, terminated, truncated, info

    # ------------------------------------------------------------------
    # GPU-native masking
    # ------------------------------------------------------------------

    @staticmethod
    def _make_cross_kernel(device: torch.device) -> Tensor:
        """4-connected structuring element matching `scipy.ndimage.binary_erosion`."""
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=device,
        )
        return kernel.view(1, 1, 3, 3)

    @staticmethod
    def _make_disk_kernel(radius: int, device: torch.device) -> Tensor:
        """Circular exclusion kernel of radius `radius` matching `env_utils.get_action_mask`."""
        coords = torch.arange(-radius, radius + 1, device=device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        disk = ((xx**2 + yy**2) <= radius**2).to(dtype=torch.float32)
        return disk.view(1, 1, 2 * radius + 1, 2 * radius + 1)

    def _compute_static_mask(self, geometry: Tensor) -> Tensor:
        """Erode supported floor plate (`SLAB | ARCHITECTURAL_WALL`) by `edge_dist_px`."""
        supported = (
            (geometry[:, int(CellType.SLAB) : int(CellType.SLAB) + 1] > 0.5)
            | (
                geometry[
                    :, int(CellType.ARCHITECTURAL_WALL) : int(CellType.ARCHITECTURAL_WALL) + 1
                ]
                > 0.5
            )
        ).float()
        for _ in range(self.edge_dist_px):
            # A cell survives 4-connected erosion iff itself and all 4 neighbours are 1
            supported = (F.conv2d(supported, self._erosion_kernel, padding=1) >= 4.5).float()
        return supported.squeeze(1).bool()

    def _compute_action_mask(self, geometry: Tensor, static_mask: Tensor) -> Tensor:
        """Exclude cells within `min_column_spacing` [m] of any placed column."""
        columns = geometry[:, int(CellType.COLUMN) : int(CellType.COLUMN) + 1].float()
        if self.min_column_spacing_px == 0:
            return static_mask & (columns.squeeze(1) == 0.0)

        excluded = (
            F.conv2d(columns, self._exclusion_kernel, padding=self.min_column_spacing_px) > 0.5
        ).squeeze(1)
        return static_mask & ~excluded

    # ------------------------------------------------------------------
    # DataLoader sampling & fixed-canvas padding
    # ------------------------------------------------------------------

    def _next_dataloader_batch(self) -> BatchTuple:
        try:
            batch = next(self._data_iter)
        except StopIteration:
            self._data_iter = iter(self.dataloader)
            batch = next(self._data_iter)
        return self._pad_to_canvas(batch)

    def _pad_to_canvas(self, batch: BatchTuple) -> BatchTuple:
        """Pad incoming `(B, C, h, w)` and `(B, h, w)` tensors to the fixed canvas size."""
        geom, load, params = batch
        h, w = geom.shape[-2], geom.shape[-1]
        if h > self.canvas_h or w > self.canvas_w:
            raise ValueError(
                f"Slab batch spatial shape {(h, w)} exceeds fixed canvas {(self.canvas_h, self.canvas_w)}"
            )

        pad_h = self.canvas_h - h
        pad_w = self.canvas_w - w
        if pad_h > 0 or pad_w > 0:
            geom = F.pad(geom, (0, pad_w, 0, pad_h), value=0.0)
            # Mark padded cells as VOID in the one-hot channel
            if pad_h > 0:
                geom[:, int(CellType.VOID), h:, :] = 1.0
            if pad_w > 0:
                geom[:, int(CellType.VOID), :, w:] = 1.0
            load = F.pad(load, (0, pad_w, 0, pad_h), value=0.0)

        return (
            geom.to(dtype=torch.float32),
            load.to(dtype=torch.float32),
            params.to(dtype=torch.float32),
        )

    def _sample_slabs(self, n: int) -> BatchTuple:
        """Pop exactly `n` slabs from the dataloader buffer and move to `self.device`."""
        geoms: list[Tensor] = []
        loads: list[Tensor] = []
        params_list: list[Tensor] = []
        collected = 0

        while collected < n:
            if self._buffer is None or self._buffer[0].shape[0] == 0:
                self._buffer = self._next_dataloader_batch()

            buf_g, buf_l, buf_p = self._buffer
            take = min(n - collected, buf_g.shape[0])
            geoms.append(buf_g[:take])
            loads.append(buf_l[:take])
            params_list.append(buf_p[:take])
            self._buffer = (buf_g[take:], buf_l[take:], buf_p[take:])
            collected += take

        return (
            torch.cat(geoms, dim=0).to(self.device, non_blocking=True),
            torch.cat(loads, dim=0).to(self.device, non_blocking=True),
            torch.cat(params_list, dim=0).to(self.device, non_blocking=True),
        )

    def _get_obs(self) -> EnvObs:
        budget = self.orchestrator.column_budget.clamp(min=1).to(torch.float32)
        budget_remaining = ((budget - self.step_count.to(torch.float32)) / budget).clamp(min=0.0)
        util_maps, critic_priv = self.orchestrator.get_obs_features(
            self.geometry, self.loading, self.params, self.step_count
        )
        return EnvObs(
            geometry=self.geometry,
            loading=self.loading,
            params=self.params,
            action_mask=self.action_mask,
            budget_remaining=budget_remaining,
            util_maps=util_maps,
            critic_priv=critic_priv,
        )
