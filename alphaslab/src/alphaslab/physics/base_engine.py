from abc import ABC, abstractmethod

import torch
from torch import Tensor

from alphaslab.data_models import CellType, LoadEffects


class BaseEngine(ABC):
    """GPU-native batched physics engine with incremental Voronoi region tracking.

    Maintains per-slab Voronoi ownership (`voronoi_map`) and squared Euclidean
    distance to the nearest support (`min_dist_sq`) across a batch of `B` slabs.

    Owner ID convention in `voronoi_map`:
        - `0 .. max_columns - 1`: placed columns (index matches `col_coords[:, k]`)
        - `wall_id` (`max_columns`): structural wall support region
        - `unowned_id` (`-1`): void / outside slab (or slab with no supports yet)
    """

    def __init__(
        self,
        batch_size: int,
        canvas_size: tuple[int, int],
        max_columns: int,
        grid_scale: float = 1.0,
        device: torch.device | str = "cpu",
        edt_chunk_size: int = 64,
        default_col_section: tuple[float, float, float] = (0.4, 0.4, 0.0),
    ) -> None:
        self.batch_size = batch_size
        self.canvas_h, self.canvas_w = canvas_size
        self.max_columns = max_columns
        self.grid_scale = grid_scale
        self.device = torch.device(device)
        self.edt_chunk_size = edt_chunk_size
        self._default_col_section = torch.tensor(
            default_col_section, dtype=torch.float32, device=self.device
        )

        self.unowned_id: int = -1
        self.wall_id: int = max_columns

        # Precomputed coordinate grids for O(B * H * W) incremental Voronoi updates
        y = torch.arange(self.canvas_h, dtype=torch.float32, device=self.device)
        x = torch.arange(self.canvas_w, dtype=torch.float32, device=self.device)
        self._grid_y = y.view(1, self.canvas_h, 1)
        self._grid_x = x.view(1, 1, self.canvas_w)

        # Precomputed 1D squared-offset tables for exact 2-pass separable GPU EDT
        self._dy_sq = (y[:, None] - y[None, :]).pow(2).view(1, self.canvas_h, self.canvas_h, 1)
        self._dx_sq = (x[:, None] - x[None, :]).pow(2).view(1, 1, self.canvas_w, self.canvas_w)

        # Batched Voronoi and column state tensors on device
        self.slab_mask = torch.zeros(
            batch_size, self.canvas_h, self.canvas_w, dtype=torch.bool, device=self.device
        )
        self.min_dist_sq = torch.full(
            (batch_size, self.canvas_h, self.canvas_w),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        self.voronoi_map = torch.full(
            (batch_size, self.canvas_h, self.canvas_w),
            self.unowned_id,
            dtype=torch.long,
            device=self.device,
        )
        self.col_coords = torch.full(
            (batch_size, max_columns, 2), -1, dtype=torch.long, device=self.device
        )
        # Placed column cross sections [c1, c2, theta] in [m, m, rad] (0.0 for unused slots)
        self.col_sections = torch.zeros(
            (batch_size, max_columns, 3), dtype=torch.float32, device=self.device
        )
        self.num_columns = torch.zeros(batch_size, dtype=torch.long, device=self.device)

    # ------------------------------------------------------------------
    # Lifecycle (kept in sync with VectorisedSlabEnv)
    # ------------------------------------------------------------------

    def reset(self, geometry: Tensor) -> None:
        """Reset all slabs in the batch and seed Voronoi maps from structural walls."""
        geometry = geometry.to(device=self.device)
        slab_mask, min_dist_sq, voronoi_map = self._init_from_geometry(geometry)

        self.slab_mask = slab_mask
        self.min_dist_sq = min_dist_sq
        self.voronoi_map = voronoi_map
        self.col_coords.fill_(-1)
        self.col_sections.zero_()
        self.num_columns.zero_()

    def reset_idx(self, env_ids: Tensor, geometry: Tensor) -> None:
        """Partially reset only the slabs at `env_ids` (1D long indices, length K)."""
        if env_ids.numel() == 0:
            return

        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        geometry = geometry.to(device=self.device)
        slab_mask, min_dist_sq, voronoi_map = self._init_from_geometry(geometry)

        self.slab_mask[env_ids] = slab_mask
        self.min_dist_sq[env_ids] = min_dist_sq
        self.voronoi_map[env_ids] = voronoi_map
        self.col_coords[env_ids] = -1
        self.col_sections[env_ids] = 0.0
        self.num_columns[env_ids] = 0

    def add_column(
        self,
        rows: Tensor,
        cols: Tensor,
        sections: Tensor | None = None,
    ) -> None:
        """Incrementally update Voronoi maps after placing one column per slab.

        Args:
            rows: `(B,)` integer tensor of row (`y`) coordinates.
            cols: `(B,)` integer tensor of column (`x`) coordinates.
            sections: Optional `(B, 3)` float tensor of `[c1, c2, theta]` in `[m, m, rad]`.
                Defaults to `default_col_section`.
        """
        rows = rows.to(device=self.device, dtype=torch.long)
        cols = cols.to(device=self.device, dtype=torch.long)

        batch_idx = torch.arange(self.batch_size, device=self.device)
        col_id = self.num_columns

        # Record column coordinates and cross sections
        self.col_coords[batch_idx, col_id, 0] = rows
        self.col_coords[batch_idx, col_id, 1] = cols
        if sections is None:
            self.col_sections[batch_idx, col_id] = self._default_col_section
        else:
            self.col_sections[batch_idx, col_id] = sections.to(
                device=self.device, dtype=torch.float32
            )

        # Squared Euclidean distance from the newly placed column to every cell
        dy = self._grid_y - rows.to(torch.float32).view(-1, 1, 1)  # (B, H, 1)
        dx = self._grid_x - cols.to(torch.float32).view(-1, 1, 1)  # (B, 1, W)
        dist_sq = dy * dy + dx * dx  # (B, H, W)

        closer = (dist_sq < self.min_dist_sq) & self.slab_mask
        self.min_dist_sq = torch.where(closer, dist_sq, self.min_dist_sq)
        self.voronoi_map = torch.where(closer, col_id.view(-1, 1, 1), self.voronoi_map)
        self.num_columns = col_id + 1

    # ------------------------------------------------------------------
    # Vectorised Voronoi reductions (usable by any subclass)
    # ------------------------------------------------------------------

    def _scatter_indices(self) -> Tensor:
        """Map `voronoi_map` to non-negative scatter indices in `[0, max_columns + 1]`.

        Index `max_columns` is `wall_id`; `max_columns + 1` is the void/unowned sink.
        """
        sink_id = self.max_columns + 1
        return torch.where(self.voronoi_map >= 0, self.voronoi_map, sink_id).flatten(1)

    def tributary_loads(self, loading: Tensor) -> tuple[Tensor, Tensor]:
        """Total applied load [kN] owned by each column and by structural walls.

        Args:
            loading: `(B, H, W)` ULS design load [kN/m^2].

        Returns:
            column_loads: `(B, max_columns)` float32 [kN].
            wall_loads: `(B,)` float32 [kN].
        """
        idx = self._scatter_indices()
        cell_loads = (loading.to(self.device, dtype=torch.float32) * (self.grid_scale**2)).flatten(1)
        out = torch.zeros(
            self.batch_size, self.max_columns + 2, dtype=torch.float32, device=self.device
        )
        out.scatter_add_(1, idx, cell_loads)
        return out[:, : self.max_columns], out[:, self.wall_id]

    def tributary_areas(self) -> tuple[Tensor, Tensor]:
        """Tributary area [m^2] owned by each column and by structural walls.

        Returns:
            column_areas: `(B, max_columns)` float32 [m^2].
            wall_areas: `(B,)` float32 [m^2].
        """
        idx = self._scatter_indices()
        cell_area = torch.full(
            (self.batch_size, self.canvas_h * self.canvas_w),
            self.grid_scale**2,
            dtype=torch.float32,
            device=self.device,
        )
        out = torch.zeros(
            self.batch_size, self.max_columns + 2, dtype=torch.float32, device=self.device
        )
        out.scatter_add_(1, idx, cell_area)
        return out[:, : self.max_columns], out[:, self.wall_id]

    def max_tributary_radius(self) -> tuple[Tensor, Tensor]:
        """Max Euclidean distance [m] from each support to any cell in its Voronoi region.

        Returns:
            column_radii: `(B, max_columns)` float32 [m] (0.0 for unused/empty columns).
            wall_radii: `(B,)` float32 [m].
        """
        idx = self._scatter_indices()
        finite_dist = torch.where(
            torch.isfinite(self.min_dist_sq),
            torch.sqrt(self.min_dist_sq) * self.grid_scale,
            0.0,
        ).flatten(1)
        out = torch.zeros(
            self.batch_size, self.max_columns + 2, dtype=torch.float32, device=self.device
        )
        out.scatter_reduce_(1, idx, finite_dist, reduce="amax", include_self=True)
        return out[:, : self.max_columns], out[:, self.wall_id]

    # ------------------------------------------------------------------
    # Exact 2-pass separable GPU Euclidean distance transform for walls
    # ------------------------------------------------------------------

    def _init_from_geometry(self, geometry: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Extract supported slab mask and seed Voronoi state from structural walls."""
        # Slab cells and non-structural architectural walls both require structural support
        slab_mask = (geometry[:, int(CellType.SLAB)] > 0.5) | (
            geometry[:, int(CellType.ARCHITECTURAL_WALL)] > 0.5
        )
        wall_mask = geometry[:, int(CellType.STRUCTURAL_WALL)] > 0.5

        wall_dist_sq = self._wall_distance_sq(wall_mask)
        min_dist_sq = torch.where(slab_mask, wall_dist_sq, float("inf"))
        has_wall_owner = slab_mask & torch.isfinite(wall_dist_sq)
        voronoi_map = torch.where(has_wall_owner, self.wall_id, self.unowned_id)
        return slab_mask, min_dist_sq, voronoi_map

    def _wall_distance_sq(self, wall_mask: Tensor) -> Tensor:
        """Exact batched 2D squared Euclidean distance to nearest structural wall -> (K, H, W).

        Processes in chunks of `edt_chunk_size` along the batch dimension to cap peak memory.
        """
        num_slabs = wall_mask.shape[0]
        inf = torch.tensor(float("inf"), dtype=torch.float32, device=self.device)
        chunks: list[Tensor] = []

        for start in range(0, num_slabs, self.edt_chunk_size):
            end = min(start + self.edt_chunk_size, num_slabs)
            # 0.0 on wall cells, +inf elsewhere -> (chunk, 1, H, W)
            wall_cost = torch.where(wall_mask[start:end], 0.0, inf).unsqueeze(1)
            # Pass 1: exact min vertical squared distance per (y, x) -> (chunk, H, W)
            d1 = (wall_cost + self._dy_sq).amin(dim=2)
            # Pass 2: exact 2D min squared distance -> (chunk, H, W)
            d2 = (d1.unsqueeze(2) + self._dx_sq).amin(dim=3)
            chunks.append(d2)

        return torch.cat(chunks, dim=0)

    # ------------------------------------------------------------------
    # Subclass interface
    # ------------------------------------------------------------------

    @abstractmethod
    def compute_load_effects(self, geometry: Tensor, loading: Tensor, params: Tensor) -> LoadEffects:
        """Compute batched structural load effects (shear, moment, deflection)."""
