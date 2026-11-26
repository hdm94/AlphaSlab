import numpy as np
import torch
from torch.utils.data import Dataset

from alphaslab.assets.slab import Slab
from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.store import SpecStore


class SlabSample:
    def __init__(self, slab: Slab):
        self.slab = slab

    def as_ml_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.slab.geometry.one_hot(),
            self.slab.loading.field,
            self.slab.params.to_feature_vector(),
        )


class SlabTorchDataset(Dataset):
    """Map-style dataset that rebuilds slabs lazily from stored specs."""

    def __init__(self, store: SpecStore, builder: SlabBuilder | None = None, transform=None):
        self.store = store
        self.builder = builder or SlabBuilder()
        self.transform = transform
        # TODO: optional LRU cache of built samples if building becomes a bottleneck

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = SlabSample(self.builder.build(self.store[idx]))
        if self.transform is not None:
            sample = self.transform(sample)

        geom, load, param_vec = sample.as_ml_tuple()
        return (
            torch.from_numpy(geom),
            torch.from_numpy(load),
            torch.from_numpy(param_vec),
        )
