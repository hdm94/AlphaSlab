"""CPU-side generator and `.npz` cache for GPU-resident `SlabPool` tensors."""

from concurrent.futures import ProcessPoolExecutor
import logging
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from alphaslab.data_models import CellType
from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.feasibility import FeasibilityChecker
from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
from alphaslab_jax.types import SlabPool, pool_to_device

logger = logging.getLogger(__name__)


def _generate_chunk(
    args: tuple[dict, int, int, tuple[int, int], int, int, float, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker function generating `count` feasible slabs padded to `canvas_size`."""
    (
        cfg_dict,
        count,
        seed,
        canvas_size,
        max_columns,
        edge_dist_px,
        min_column_spacing,
        max_attempts_per_slab,
    ) = args
    cfg = SamplerConfig.model_validate(cfg_dict)
    sampler = SlabSpecSampler(cfg, seed=seed)
    builder = SlabBuilder()
    checker = FeasibilityChecker(
        max_columns=max_columns,
        edge_dist_px=edge_dist_px,
        min_column_spacing=min_column_spacing,
    )

    target_h, target_w = canvas_size
    void_val = int(CellType.VOID)

    geoms = np.full((count, target_h, target_w), void_val, dtype=np.uint8)
    loads = np.zeros((count, target_h, target_w), dtype=np.float32)
    params_list: list[np.ndarray] = []

    i = 0
    attempts = 0
    max_total_attempts = count * max_attempts_per_slab
    while i < count:
        if attempts >= max_total_attempts:
            raise RuntimeError(
                f"Failed to sample {count} feasible slabs within {max_total_attempts} attempts."
            )
        attempts += 1
        slab = builder.build(sampler.sample())
        if not checker(slab):
            continue

        mask = slab.geometry.mask
        h, w = mask.shape
        if h > target_h or w > target_w:
            raise ValueError(f"Slab shape {(h, w)} exceeds canvas_size {canvas_size}")

        geoms[i, :h, :w] = mask.astype(np.uint8)
        loads[i, :h, :w] = slab.loading.field.astype(np.float32)
        params_list.append(slab.params.to_feature_vector().astype(np.float32))
        i += 1

    return geoms, loads, np.stack(params_list, axis=0)


def build_slab_pool_numpy(
    sampler_config: SamplerConfig | str | Path,
    num_slabs: int,
    canvas_size: tuple[int, int] = (48, 48),
    seed: int = 0,
    max_columns: int = 20,
    edge_dist_px: int = 2,
    min_column_spacing: float = 1.0,
    num_workers: int = 0,
    max_attempts_per_slab: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `num_slabs` feasible slabs into compact NumPy arrays."""
    cfg = (
        sampler_config
        if isinstance(sampler_config, SamplerConfig)
        else SamplerConfig.from_yaml(sampler_config)
    )
    cfg_dict = cfg.model_dump()

    if num_workers <= 1 or num_slabs < 64:
        return _generate_chunk(
            (
                cfg_dict,
                num_slabs,
                seed,
                canvas_size,
                max_columns,
                edge_dist_px,
                min_column_spacing,
                max_attempts_per_slab,
            )
        )

    chunks = np.array_split(np.arange(num_slabs), num_workers)
    tasks = [
        (
            cfg_dict,
            len(ch),
            seed + 10_007 * (idx + 1),
            canvas_size,
            max_columns,
            edge_dist_px,
            min_column_spacing,
            max_attempts_per_slab,
        )
        for idx, ch in enumerate(chunks)
        if len(ch) > 0
    ]
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        results = list(ex.map(_generate_chunk, tasks))

    geoms = np.concatenate([r[0] for r in results], axis=0)
    loads = np.concatenate([r[1] for r in results], axis=0)
    params = np.concatenate([r[2] for r in results], axis=0)
    return geoms, loads, params


def build_or_load_slab_pool(
    sampler_config: SamplerConfig | str | Path,
    num_slabs: int,
    canvas_size: tuple[int, int] = (48, 48),
    seed: int = 0,
    cache_path: str | Path | None = None,
    max_columns: int = 20,
    edge_dist_px: int = 2,
    min_column_spacing: float = 1.0,
    num_workers: int = 0,
    to_device: bool = True,
) -> SlabPool:
    """Load a cached `.npz` `SlabPool` if present, otherwise generate, save, and transfer to device."""
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached SlabPool from %s", cache_path)
        data = np.load(cache_path)
        geoms, loads, params = data["geometry"], data["loading"], data["params"]
    else:
        logger.info(
            "Generating SlabPool: n=%d canvas=%s seed=%d workers=%d",
            num_slabs,
            canvas_size,
            seed,
            num_workers,
        )
        geoms, loads, params = build_slab_pool_numpy(
            sampler_config=sampler_config,
            num_slabs=num_slabs,
            canvas_size=canvas_size,
            seed=seed,
            max_columns=max_columns,
            edge_dist_px=edge_dist_px,
            min_column_spacing=min_column_spacing,
            num_workers=num_workers,
        )
        if cache_path is not None:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, geometry=geoms, loading=loads, params=params)
            logger.info("Saved SlabPool cache to %s", path)

    pool = SlabPool(
        geometry=jnp.asarray(geoms, dtype=jnp.uint8),
        loading=jnp.asarray(loads, dtype=jnp.float32),
        params=jnp.asarray(params, dtype=jnp.float32),
    )
    return pool_to_device(pool) if to_device else pool
