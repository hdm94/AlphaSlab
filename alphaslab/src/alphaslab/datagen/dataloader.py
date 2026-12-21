from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alphaslab.assets.slab import Slab
from alphaslab.data_models import CellType
from alphaslab.datagen.dataset import OnlineSlabDataset, SlabTorchDataset
from alphaslab.datagen.feasibility import FeasibilityChecker
from alphaslab.datagen.sampler import SamplerConfig
from alphaslab.datagen.store import SpecStore


def collate_slabs(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    canvas_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-sized grids (bottom/right) to `canvas_size` (or batch max) and stack.

    Returns geometry `(B, C, H, W)`, load `(B, H, W)`, params `(B, P)`. Padded cells are marked
    `CellType.VOID = 1.0` with zero load so padding only needs to happen once.
    """
    geoms, loads, params = zip(*batch, strict=True)
    max_h = max(g.shape[-2] for g in geoms)
    max_w = max(g.shape[-1] for g in geoms)

    if canvas_size is not None:
        target_h, target_w = canvas_size
        if max_h > target_h or max_w > target_w:
            raise ValueError(
                f"Slab spatial shape {(max_h, max_w)} exceeds target canvas_size {canvas_size}"
            )
    else:
        target_h, target_w = max_h, max_w

    void_ch = int(CellType.VOID)

    def pad_geom(g: torch.Tensor) -> torch.Tensor:
        h, w = g.shape[-2], g.shape[-1]
        pad_h, pad_w = target_h - h, target_w - w
        if pad_h == 0 and pad_w == 0:
            return g
        out = F.pad(g, (0, pad_w, 0, pad_h), value=0.0)
        if pad_h > 0:
            out[void_ch, h:, :] = 1.0
        if pad_w > 0:
            out[void_ch, :, w:] = 1.0
        return out

    def pad_load(lo: torch.Tensor) -> torch.Tensor:
        h, w = lo.shape[-2], lo.shape[-1]
        pad_h, pad_w = target_h - h, target_w - w
        if pad_h == 0 and pad_w == 0:
            return lo
        return F.pad(lo, (0, pad_w, 0, pad_h), value=0.0)

    return (
        torch.stack([pad_geom(g) for g in geoms]),
        torch.stack([pad_load(lo) for lo in loads]),
        torch.stack(params),
    )


def make_dataloader(
    store_path: str | Path,
    batch_size: int = 32,
    canvas_size: tuple[int, int] | None = None,
    shuffle: bool = True,
    num_workers: int = 0,
    **kwargs,
) -> DataLoader:
    """Create a DataLoader backed by a pre-generated `SpecStore` on disk."""
    dataset = SlabTorchDataset(SpecStore(store_path))
    collate_fn = partial(collate_slabs, canvas_size=canvas_size) if canvas_size is not None else collate_slabs
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        **kwargs,
    )


def make_online_dataloader(
    sampler_config: SamplerConfig | str | Path,
    batch_size: int = 32,
    canvas_size: tuple[int, int] | None = None,
    seed: int = 0,
    num_workers: int = 0,
    feasibility_fn: Callable[[Slab], bool] | None = FeasibilityChecker(),
    max_resample_attempts: int = 50,
    **kwargs,
) -> DataLoader:
    """Create an infinite streaming DataLoader generating fresh random slabs on the fly.

    By default filters out analytically unsolvable slabs via `FeasibilityChecker`.
    Pass `feasibility_fn=None` to disable filtering.
    """
    cfg = (
        sampler_config
        if isinstance(sampler_config, SamplerConfig)
        else SamplerConfig.from_yaml(sampler_config)
    )
    dataset = OnlineSlabDataset(
        cfg,
        seed=seed,
        feasibility_fn=feasibility_fn,
        max_resample_attempts=max_resample_attempts,
    )
    collate_fn = partial(collate_slabs, canvas_size=canvas_size) if canvas_size is not None else collate_slabs
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        **kwargs,
    )
