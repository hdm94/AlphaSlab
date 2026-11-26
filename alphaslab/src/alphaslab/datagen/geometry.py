"""Geometry rendering, validation and sampling."""

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import binary_erosion, label

from alphaslab.datagen import slab_library
from alphaslab.datagen.specs import GeometryOp, GeometrySpec, PrimitiveSpec, ShapeKind
from alphaslab.env.env_utils import get_static_constraints

SHAPE_REGISTRY: dict[ShapeKind, Callable[..., np.ndarray]] = {
    "rectangle": slab_library.rectangle,
    "L": slab_library.L_shape,
    "T": slab_library.T_shape,
    "U": slab_library.U_shape,
    "opening": slab_library.opening,
}


# --- rendering ---


def subtract_rect(arr: np.ndarray, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Remove a rectangle from the slab (may touch the boundary)."""
    r, c = origin
    h, w = size
    arr[r : r + h, c : c + w] = 0
    return arr


def union_rect(arr: np.ndarray, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Add a rectangle to the slab. TODO: grow the canvas when the rectangle extends past it."""
    r, c = origin
    h, w = size
    arr[r : r + h, c : c + w] = 1
    return arr


def add_opening(arr: np.ndarray, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Cut an interior opening. Unlike ``subtract_rect`` the opening must not touch the slab boundary."""
    # TODO: assert the opening is fully surrounded by slab cells
    return subtract_rect(arr, origin, size)


_OPS: dict[str, Callable[[np.ndarray, tuple[int, int], tuple[int, int]], np.ndarray]] = {
    "subtract_rect": subtract_rect,
    "union_rect": union_rect,
    "add_opening": add_opening,
}


def render_geometry(spec: GeometrySpec) -> np.ndarray:
    """Build the binary slab mask (1=slab, 0=void) described by ``spec``."""
    arr = SHAPE_REGISTRY[spec.base.kind](**spec.base.args)
    for op in spec.ops:
        arr = _OPS[op.op](arr, op.origin, op.size)
    return arr


# --- validation ---


def validate_geometry(arr: np.ndarray, min_area: int, min_width: int, edge_dist_px: int = 2) -> list[str]:
    """Return a list of reasons the geometry is invalid (empty list == valid)."""
    errors = []

    if int(arr.sum()) < min_area:
        errors.append(f"area {int(arr.sum())} < min_area {min_area}")

    _, n_components = label(arr)
    if n_components != 1:
        errors.append(f"slab has {n_components} connected components")

    # Eroding by half the min width should not split the slab or delete any part of it entirely.
    # TODO: this is a coarse proxy for min member width - refine.
    if min_width > 1:
        eroded = binary_erosion(arr, iterations=min_width // 2)
        _, n_eroded = label(eroded)
        if n_eroded != n_components:
            errors.append(f"slab has members narrower than min_width {min_width}")

    if not get_static_constraints(arr, edge_dist_px=edge_dist_px).any():
        errors.append("no legal column positions after edge constraints")

    return errors


# --- sampling ---


class GeometrySamplerConfig(BaseModel):
    grid_scale: float = 0.5
    rows: tuple[int, int] = (16, 48)
    cols: tuple[int, int] = (16, 48)
    shape_weights: dict[ShapeKind, float] = Field(
        default_factory=lambda: {"rectangle": 1.0, "L": 1.0, "T": 1.0, "U": 1.0, "opening": 1.0}
    )
    max_ops: int = 2
    min_area: int = 64
    min_width: int = 4
    max_attempts: int = 100


class GeometrySampler:
    def __init__(self, config: GeometrySamplerConfig):
        self.config = config

    def sample(self, rng: np.random.Generator) -> GeometrySpec:
        """Rejection-sample a valid geometry spec."""
        cfg = self.config
        for _ in range(cfg.max_attempts):
            rows = int(rng.integers(cfg.rows[0], cfg.rows[1] + 1))
            cols = int(rng.integers(cfg.cols[0], cfg.cols[1] + 1))
            base = self._sample_primitive(rng, rows, cols)
            ops = self._sample_ops(rng, rows, cols)
            spec = GeometrySpec(grid_scale=cfg.grid_scale, base=base, ops=ops)

            if not validate_geometry(render_geometry(spec), cfg.min_area, cfg.min_width):
                return spec

        raise RuntimeError(f"failed to sample a valid geometry in {cfg.max_attempts} attempts")

    def _sample_primitive(self, rng: np.random.Generator, rows: int, cols: int) -> PrimitiveSpec:
        kinds = list(self.config.shape_weights)
        weights = np.array([self.config.shape_weights[k] for k in kinds], dtype=float)
        kind = kinds[rng.choice(len(kinds), p=weights / weights.sum())]

        def frac(n: int, lo: float = 0.25, hi: float = 0.6) -> int:
            return int(rng.integers(max(1, int(n * lo)), max(2, int(n * hi)) + 1))

        match kind:
            case "rectangle":
                args = {"rows": rows, "cols": cols}
            case "L":
                args = {"rows": rows, "cols": cols, "cutout_rows": frac(rows), "cutout_cols": frac(cols)}
            case "T":
                args = {"rows": rows, "cols": cols, "stem_width": frac(cols, 0.3, 0.6)}
            case "U":
                args = {"rows": rows, "cols": cols, "opening_width": frac(cols, 0.2, 0.5), "opening_depth": frac(rows)}
            case "opening":
                hole = (frac(rows, 0.1, 0.3), frac(cols, 0.1, 0.3))
                origin = (int(rng.integers(1, rows - hole[0])), int(rng.integers(1, cols - hole[1])))
                args = {"rows": rows, "cols": cols, "hole_origin": origin, "hole_size": hole}
            case _:
                raise ValueError(f"unknown shape kind {kind}")

        return PrimitiveSpec(kind=kind, args=args)

    def _sample_ops(self, rng: np.random.Generator, rows: int, cols: int) -> list[GeometryOp]:
        # TODO: sample union_rect / subtract_rect / add_opening ops with sensible sizes and placements
        return []
