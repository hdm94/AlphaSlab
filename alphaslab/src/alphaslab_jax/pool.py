"""CPU-side generator and `.npz` cache for GPU-resident `SlabPool` tensors."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import multiprocessing
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from alphaslab.data_models import CellType
from alphaslab.datagen.builder import SlabBuilder
from alphaslab.datagen.feasibility import FeasibilityChecker
from alphaslab.datagen.sampler import SamplerConfig, SlabSpecSampler
from alphaslab_jax.types import SlabPool, pool_to_device

logger = logging.getLogger(__name__)


def _compute_wall_dist_sq(geom: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance [cells^2] to nearest `STRUCTURAL_WALL` cell (`+inf` if none)."""
    wall_mask = geom == int(CellType.STRUCTURAL_WALL)
    if not wall_mask.any():
        return np.full(geom.shape, np.inf, dtype=np.float32)
    dist = distance_transform_edt(~wall_mask)
    return (dist * dist).astype(np.float32)


def _compute_wall_dist_sq_batch(geoms: np.ndarray) -> np.ndarray:
    """Compute `wall_dist_sq` for a batch of `(N, H, W)` geometries on CPU with progress bar."""
    out = np.empty(geoms.shape, dtype=np.float32)
    for i in tqdm(range(geoms.shape[0]), desc="Precomputing wall EDT", unit="slab"):
        out[i] = _compute_wall_dist_sq(geoms[i])
    return out


def _generate_chunk(
    args: tuple[dict, int, int, tuple[int, int], int, int, float, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker function generating `count` feasible slabs padded to `canvas_size`."""
    import torch

    torch.set_num_threads(1)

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
    wall_dists = np.full((count, target_h, target_w), np.inf, dtype=np.float32)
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
        wall_dists[i] = _compute_wall_dist_sq(geoms[i])
        params_list.append(slab.params.to_feature_vector().astype(np.float32))
        i += 1

    return geoms, loads, np.stack(params_list, axis=0), wall_dists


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
    """Generate `num_slabs` feasible slabs into compact NumPy arrays with progress bar."""
    cfg = (
        sampler_config
        if isinstance(sampler_config, SamplerConfig)
        else SamplerConfig.from_yaml(sampler_config)
    )
    cfg_dict = cfg.model_dump()

    chunk_size = min(256, max(1, num_slabs // max(1, num_workers * 8))) if num_workers > 1 else 64
    sizes = [chunk_size] * (num_slabs // chunk_size)
    rem = num_slabs % chunk_size
    if rem > 0:
        sizes.append(rem)

    tasks = [
        (
            cfg_dict,
            sz,
            seed + 10_007 * (idx + 1),
            canvas_size,
            max_columns,
            edge_dist_px,
            min_column_spacing,
            max_attempts_per_slab,
        )
        for idx, sz in enumerate(sizes)
    ]

    results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if num_workers <= 1 or len(tasks) == 1:
        with tqdm(total=num_slabs, desc="Generating SlabPool", unit="slab") as pbar:
            for t in tasks:
                res = _generate_chunk(t)
                results.append(res)
                pbar.update(t[1])
    else:
        # Use `spawn` to avoid Linux `fork` deadlocks after importing JAX / PyTorch
        mp_ctx = multiprocessing.get_context("spawn")
        with (
            ProcessPoolExecutor(max_workers=num_workers, mp_context=mp_ctx) as ex,
            tqdm(total=num_slabs, desc="Generating SlabPool", unit="slab") as pbar,
        ):
            futures = [ex.submit(_generate_chunk, t) for t in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                pbar.update(res[0].shape[0])

    geoms = np.concatenate([r[0] for r in results], axis=0)
    loads = np.concatenate([r[1] for r in results], axis=0)
    params = np.concatenate([r[2] for r in results], axis=0)
    wall_dists = np.concatenate([r[3] for r in results], axis=0)
    return geoms, loads, params, wall_dists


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
    """Load a cached `.npz` `SlabPool` if present, otherwise generate, save, and transfer to device.

    Automatically upgrades older `.npz` caches lacking `wall_dist_sq` in place.
    """
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached SlabPool from %s", cache_path)
        data = np.load(cache_path)
        geoms, loads, params = data["geometry"], data["loading"], data["params"]
        if "wall_dist_sq" in data:
            wall_dists = data["wall_dist_sq"]
        else:
            logger.info("Cache missing wall_dist_sq; precomputing and upgrading %s", cache_path)
            wall_dists = _compute_wall_dist_sq_batch(geoms)
            np.savez(cache_path, geometry=geoms, loading=loads, params=params, wall_dist_sq=wall_dists)
    else:
        logger.info(
            "Generating SlabPool: n=%d canvas=%s seed=%d workers=%d",
            num_slabs,
            canvas_size,
            seed,
            num_workers,
        )
        geoms, loads, params, wall_dists = build_slab_pool_numpy(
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
            np.savez(path, geometry=geoms, loading=loads, params=params, wall_dist_sq=wall_dists)
            logger.info("Saved SlabPool cache to %s", path)

    pool = SlabPool(
        geometry=jnp.asarray(geoms, dtype=jnp.uint8),
        loading=jnp.asarray(loads, dtype=jnp.float32),
        params=jnp.asarray(params, dtype=jnp.float32),
        wall_dist_sq=jnp.asarray(wall_dists, dtype=jnp.float32),
    )
    return pool_to_device(pool) if to_device else pool
