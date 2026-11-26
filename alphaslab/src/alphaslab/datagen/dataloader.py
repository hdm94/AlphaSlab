from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from alphaslab.datagen.dataset import SlabTorchDataset
from alphaslab.datagen.store import SpecStore


def collate_slabs(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-pad variable-sized grids to the largest in the batch (bottom/right) and stack.

    Returns geometry (B, C, H, W), load (B, H, W), params (B, P). Padding is VOID / zero load, so the
    geometry channels double as a validity mask.
    TODO: decide between per-batch padding and a fixed canvas size from config.
    """
    geoms, loads, params = zip(*batch, strict=True)
    max_h = max(g.shape[-2] for g in geoms)
    max_w = max(g.shape[-1] for g in geoms)

    def pad(t: torch.Tensor) -> torch.Tensor:
        return F.pad(t, (0, max_w - t.shape[-1], 0, max_h - t.shape[-2]))

    return (
        torch.stack([pad(g) for g in geoms]),
        torch.stack([pad(lo) for lo in loads]),
        torch.stack(params),
    )


def make_dataloader(
    store_path: str | Path,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    **kwargs,
) -> DataLoader:
    dataset = SlabTorchDataset(SpecStore(store_path))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_slabs,
        **kwargs,
    )
