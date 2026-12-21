from collections.abc import Callable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from alphaslab.assets.slab import Slab
from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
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


class OnlineSlabDataset(IterableDataset):
    """Infinite streaming dataset generating fresh `(geometry, loading, params)` slabs on the fly.

    Automatically splits RNG seeds across PyTorch DataLoader workers so `num_workers > 0`
    never produces duplicate slabs.
    """

    def __init__(
        self,
        sampler_config: SamplerConfig,
        seed: int = 0,
        builder: SlabBuilder | None = None,
        transform=None,
        feasibility_fn: Callable[[Slab], bool] | None = None,
        max_resample_attempts: int = 50,
    ) -> None:
        super().__init__()
        self.sampler_config = sampler_config
        self.seed = seed
        self.builder = builder or SlabBuilder()
        self.transform = transform
        self.feasibility_fn = feasibility_fn
        self.max_resample_attempts = max_resample_attempts

    def _next_feasible_slab(self, sampler: SlabSpecSampler) -> Slab:
        for _ in range(self.max_resample_attempts):
            slab = self.builder.build(sampler.sample())
            if self.feasibility_fn is None or self.feasibility_fn(slab):
                return slab
        raise RuntimeError(
            f"Failed to sample a feasible slab after {self.max_resample_attempts} attempts. "
            "Relax datagen parameter ranges or FeasibilityChecker constraints."
        )

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        worker = get_worker_info()
        worker_seed = self.seed if worker is None else self.seed + 10_007 * (worker.id + 1)
        sampler = SlabSpecSampler(self.sampler_config, seed=worker_seed)

        while True:
            sample = SlabSample(self._next_feasible_slab(sampler))
            if self.transform is not None:
                sample = self.transform(sample)

            geom, load, param_vec = sample.as_ml_tuple()
            yield (
                torch.from_numpy(geom),
                torch.from_numpy(load),
                torch.from_numpy(param_vec),
            )
