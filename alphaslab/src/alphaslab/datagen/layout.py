"""Wall layout generation: structural walls around openings and rectilinear architectural (partition) walls.

Each strategy implements ``WallLayoutGenerator``: ``sample`` draws a small spec from the available floor
area, ``render`` turns that spec back into a boolean wall grid. ``render_layout`` combines the strategy
walls with the structural rings and labels the resulting regions (rooms).

All architectural walls are axis-aligned. Irregularity comes from recursive subdivision (``subdivide``):
each region draws its own target room size and is cut at an irregular position across its longer side,
often continuing a wall from a neighbouring room, and cuts stop at existing walls (T-junctions).
"""

from collections import deque
from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

from alphaslab.data_models import CellType
from alphaslab.datagen.specs import BSPLayout, CorridorLayout, EdgeSide, LayoutSpec, Split, Subdivision, WallLayout

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
SQUARE = np.ones((3, 3), dtype=bool)


# --- shared helpers ---


def draw_line_4conn(start: tuple[float, float], end: tuple[float, float]) -> list[tuple[int, int]]:
    """Cells on the segment start->end, 4-connected so a wall drawn along it has no diagonal gaps."""
    (r0, c0), (r1, c1) = start, end
    n = int(2 * max(abs(r1 - r0), abs(c1 - c0))) + 2
    rs = np.rint(np.linspace(r0, r1, n)).astype(int)
    cs = np.rint(np.linspace(c0, c1, n)).astype(int)

    cells = [(int(rs[0]), int(cs[0]))]
    for r, c in zip(rs[1:], cs[1:], strict=True):
        pr, pc = cells[-1]
        if (r, c) == (pr, pc):
            continue
        if r != pr and c != pc:
            cells.append((int(r), pc))
        cells.append((int(r), int(c)))
    return cells


def internal_voids(slab_mask: np.ndarray) -> np.ndarray:
    """Void cells in components that don't touch the array border (openings, not cut-outs)."""
    void_labels, _ = label(slab_mask == 0)
    border = np.unique(np.concatenate([void_labels[0], void_labels[-1], void_labels[:, 0], void_labels[:, -1]]))
    return (void_labels > 0) & ~np.isin(void_labels, border)


def structural_ring(slab_mask: np.ndarray, thickness: int) -> np.ndarray:
    """Slab cells within ``thickness`` cells (8-connected) of an internal opening."""
    return binary_dilation(internal_voids(slab_mask), structure=SQUARE, iterations=thickness) & (slab_mask > 0)


# --- rectilinear subdivision ---


class SubdivisionConfig(BaseModel):
    room_area_m2: tuple[float, float] = (8.0, 35.0)  # target room areas, drawn log-uniformly per region
    min_room_dim_m: float = 2.0
    align_prob: float = 0.5


def sample_subdivision(rng: np.random.Generator, cfg: SubdivisionConfig, grid_scale: float) -> Subdivision:
    return Subdivision(
        seed=int(rng.integers(2**31)),
        room_area=(cfg.room_area_m2[0] / grid_scale**2, cfg.room_area_m2[1] / grid_scale**2),
        min_room_dim=max(1, round(cfg.min_room_dim_m / grid_scale)),
        align_prob=cfg.align_prob,
    )


def _aligned_rows(region: np.ndarray, walls: np.ndarray, lo: int, hi: int) -> list[int]:
    """Rows in [lo, hi] where a horizontal wall from a neighbouring room meets this region's side wall.

    Cutting at one of these rows continues that wall straight through, as walls in real plans tend to line up.
    """
    rows, cols = walls.shape

    def horizontal_run(r: int, c: int) -> bool:
        return (
            0 <= c < cols
            and walls[r, c]
            and not (r > 0 and walls[r - 1, c])
            and not (r < rows - 1 and walls[r + 1, c])
        )

    aligned = []
    for r in range(lo, hi + 1):
        cs = np.flatnonzero(region[r])
        if len(cs) == 0:
            continue
        left, right = cs.min(), cs.max()
        if (left >= 1 and walls[r, left - 1] and horizontal_run(r, left - 2)) or (
            right + 1 < cols and walls[r, right + 1] and horizontal_run(r, right + 2)
        ):
            aligned.append(r)
    return aligned


def _choose_cut(
    rng: np.random.Generator, region: np.ndarray, walls: np.ndarray, min_dim: int, align_prob: float
) -> tuple[int, int] | None:
    """Pick (axis, index): axis 0 = horizontal wall along a row, 1 = vertical wall along a column."""
    rr, cc = np.nonzero(region)
    h, w = rr.max() - rr.min() + 1, cc.max() - cc.min() + 1
    # a wall at index p leaves [start, p-1] and [p+1, end]; both sides must be >= min_dim
    ranges = {0: (rr.min() + min_dim, rr.max() - min_dim), 1: (cc.min() + min_dim, cc.max() - min_dim)}
    valid = [axis for axis, (lo, hi) in ranges.items() if lo <= hi]
    if not valid:
        return None

    if len(valid) == 2:
        # prefer cutting across the longer side so rooms don't become corridors
        ratio = (h / w) ** 2
        axis = 0 if rng.random() < ratio / (1 + ratio) else 1
    else:
        axis = valid[0]
    lo, hi = ranges[axis]

    if rng.random() < align_prob:
        aligned = _aligned_rows(region, walls, lo, hi) if axis == 0 else _aligned_rows(region.T, walls.T, lo, hi)
        if aligned:
            return axis, int(rng.choice(aligned))
    return axis, int(round(lo + (hi - lo) * rng.beta(2.0, 2.0)))


def subdivide(
    walls: np.ndarray, available: np.ndarray, spec: Subdivision, protect: np.ndarray | None = None
) -> np.ndarray:
    """Recursively cut each region of ``available & ~walls`` until it is no bigger than its target room area.

    Regions that overlap ``protect`` (e.g. the corridor) are left whole.
    """
    rng = np.random.default_rng(spec.seed)
    walls = walls.copy()
    log_lo, log_hi = np.log(spec.room_area[0]), np.log(spec.room_area[1])

    pieces, n = label(available & ~walls)
    queue = deque(pieces == i for i in range(1, n + 1))
    while queue:
        region = queue.popleft()
        if protect is not None and (region & protect).any():
            continue
        if region.sum() <= np.exp(rng.uniform(log_lo, log_hi)):
            continue
        cut = _choose_cut(rng, region, walls, spec.min_room_dim, spec.align_prob)
        if cut is None:
            continue

        axis, index = cut
        line = np.zeros_like(region)
        if axis == 0:
            line[index, :] = True
        else:
            line[:, index] = True
        line &= region
        walls |= line

        sub, m = label(region & ~line)
        queue.extend(sub == i for i in range(1, m + 1))
    return walls


# --- strategies ---


class WallLayoutGenerator(Protocol):
    def eligible(self, available: np.ndarray, grid_scale: float) -> bool: ...

    def sample(self, rng: np.random.Generator, available: np.ndarray, grid_scale: float) -> WallLayout: ...

    def render(self, spec: WallLayout, available: np.ndarray) -> np.ndarray: ...


class BSPConfig(BaseModel):
    subdivision: SubdivisionConfig = Field(default_factory=SubdivisionConfig)


class BSPGenerator:
    """The whole floor plate recursively subdivided into rooms: irregular, rectilinear, T-junctioned."""

    def __init__(self, config: BSPConfig):
        self.config = config

    def eligible(self, available: np.ndarray, grid_scale: float) -> bool:
        return True

    def sample(self, rng: np.random.Generator, available: np.ndarray, grid_scale: float) -> BSPLayout:
        return BSPLayout(subdivision=sample_subdivision(rng, self.config.subdivision, grid_scale))

    def render(self, spec: BSPLayout, available: np.ndarray) -> np.ndarray:
        return subdivide(np.zeros(available.shape, dtype=bool), available > 0, spec.subdivision)


class CorridorConfig(BaseModel):
    corridor_width_m: tuple[float, float] = (1.5, 2.5)
    room_width_m: tuple[float, float] = (3.0, 6.0)  # spacing of splits along the corridor
    end_trim: tuple[float, float] = (0.0, 0.15)  # fraction of skeleton path removed at each end (corner branches)
    end_room_m: tuple[float, float] = (0.0, 5.0)  # setback of the corridor end from the slab edge; 0 = runs out
    spine_tolerance: float = 2.5  # skeleton simplification tolerance [cells]
    min_segment_m: float = 2.0  # shorter spine jogs are straightened out
    min_plate_depth_m: float = 10.0  # shallower floor plates can't fit rooms both sides; use another strategy
    subdivision: SubdivisionConfig | None = Field(
        default_factory=lambda: SubdivisionConfig(room_area_m2=(8.0, 30.0))
    )  # None = bays between splits are not subdivided further


class CorridorGenerator:
    """An axis-aligned corridor following the slab's shape, rooms off either side, deep bays subdivided."""

    def __init__(self, config: CorridorConfig):
        self.config = config

    def eligible(self, available: np.ndarray, grid_scale: float) -> bool:
        """Only plates deep enough for a double-loaded corridor (depth = twice the max inscribed radius)."""
        depth = 2 * distance_transform_edt(np.pad(available > 0, 1)).max() * grid_scale
        return depth >= self.config.min_plate_depth_m

    # sampling

    @staticmethod
    def _longest_skeleton_path(mask: np.ndarray) -> np.ndarray:
        """Approximate longest path through the 8-connected skeleton (double BFS)."""
        nodes = {tuple(p) for p in np.argwhere(skeletonize(mask > 0))}
        if not nodes:
            return np.argwhere(mask > 0)[:1]

        def bfs(start):
            parents, queue = {start: None}, deque([start])
            while queue:
                node = queue.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nxt = (node[0] + dr, node[1] + dc)
                        if nxt in nodes and nxt not in parents:
                            parents[nxt] = node
                            queue.append(nxt)
            return node, parents  # last popped node is the farthest

        far, _ = bfs(next(iter(nodes)))
        end, parents = bfs(far)
        path = [end]
        while parents[path[-1]] is not None:
            path.append(parents[path[-1]])
        return np.array(path)

    @staticmethod
    def _manhattanise(poly: np.ndarray, min_len: float) -> np.ndarray:
        """Turn a polyline into alternating horizontal/vertical segments.

        Each segment becomes vertical or horizontal by its dominant direction, at its mean coordinate.
        Consecutive same-direction segments are merged, and short jogs between them are removed.
        """
        segs = []  # [vertical, coord, length, start, end]
        for a, b in zip(poly[:-1], poly[1:], strict=True):
            d = b - a
            vertical = abs(d[0]) >= abs(d[1])
            length = float(abs(d[0]) if vertical else abs(d[1]))
            if length == 0:
                continue
            coord = (a[1] + b[1]) / 2 if vertical else (a[0] + b[0]) / 2
            segs.append([vertical, coord, length, a, b])

        def merge(s1, s2):
            total = s1[2] + s2[2]
            return [s1[0], (s1[1] * s1[2] + s2[1] * s2[2]) / max(total, 1e-9), total, s1[3], s2[4]]

        changed = True
        while changed and len(segs) > 1:
            changed = False
            for i in range(len(segs) - 1):
                if segs[i][0] == segs[i + 1][0]:
                    segs[i : i + 2] = [merge(segs[i], segs[i + 1])]
                    changed = True
                    break
            else:
                short = [i for i, s in enumerate(segs) if s[2] < min_len]
                if short:
                    i = short[0]
                    del segs[i]  # neighbours (if both exist) now share a direction and merge next pass
                    changed = True

        if not segs:
            return poly[:1]

        def endpoint(seg, point):
            return (point[0], seg[1]) if seg[0] else (seg[1], point[1])

        points = [endpoint(segs[0], segs[0][3])]
        for s1, s2 in zip(segs[:-1], segs[1:], strict=True):
            points.append((s2[1], s1[1]) if s1[0] else (s1[1], s2[1]))
        points.append(endpoint(segs[-1], segs[-1][4]))
        return np.rint(np.array(points, dtype=float))

    @staticmethod
    def _extend_to_edge(mask: np.ndarray, point: np.ndarray, direction: np.ndarray, setback: float) -> np.ndarray:
        """Move ``point`` along ``direction`` to the last available cell, then back by ``setback`` (not past start)."""
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            return np.rint(point)
        direction = direction / norm
        rows, cols = mask.shape
        travelled = 0.0
        max_travel = float(rows + cols)
        while travelled < max_travel:
            r, c = np.rint(point + (travelled + 0.5) * direction).astype(int)
            if not (0 <= r < rows and 0 <= c < cols and mask[r, c]):
                break
            travelled += 0.5
        return np.rint(point + max(travelled - setback, 0.0) * direction)

    def sample(self, rng: np.random.Generator, available: np.ndarray, grid_scale: float) -> CorridorLayout:
        cfg = self.config
        path = self._longest_skeleton_path(available)

        n = len(path)
        lo = int(n * rng.uniform(*cfg.end_trim))
        hi = n - int(n * rng.uniform(*cfg.end_trim))
        path = path[lo:hi] if hi - lo >= 2 else path
        poly = approximate_polygon(path.astype(float), tolerance=cfg.spine_tolerance)
        spine = self._manhattanise(poly, cfg.min_segment_m / grid_scale)

        if len(spine) < 2:
            # degenerate skeleton: run along the long axis through the centroid
            rr, cc = np.nonzero(available)
            r, c = rr.mean(), cc.mean()
            spine = np.array([[rr.min(), c], [rr.max(), c]] if np.ptp(rr) >= np.ptp(cc) else [[r, cc.min()], [r, cc.max()]])
            spine = np.rint(spine)

        # the medial axis stops short of the slab ends (e.g. by `cols` on a squat rectangle), so run
        # the corridor out towards the edge, leaving room for an end room or running out to the facade
        for end, prev in ((-1, -2), (0, 1)):
            spine[end] = self._extend_to_edge(
                available, spine[end], spine[end] - spine[prev], rng.uniform(*cfg.end_room_m) / grid_scale
            )

        width = max(1, round(rng.uniform(*cfg.corridor_width_m) / grid_scale))
        width += 1 - width % 2  # odd, so the corridor is centred on the spine
        length = float(np.sum(np.abs(np.diff(spine, axis=0)))) or 1.0

        splits = []
        for side in (-1, 1):
            pos = rng.uniform(*cfg.room_width_m) / grid_scale
            while pos < length:
                splits.append(Split(position=round(pos / length, 4), side=side))
                pos += rng.uniform(*cfg.room_width_m) / grid_scale

        return CorridorLayout(
            spine=[(int(r), int(c)) for r, c in spine],
            corridor_width=width,
            splits=splits,
            subdivision=sample_subdivision(rng, cfg.subdivision, grid_scale) if cfg.subdivision else None,
        )

    # rendering

    @staticmethod
    def _point_on_spine(spine: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        """Point at an arc-length fraction along the spine, and the unit tangent there."""
        seg = np.diff(spine, axis=0)
        seg_len = np.abs(seg).sum(axis=1)  # segments are axis-aligned
        target = fraction * seg_len.sum()
        i = min(int(np.searchsorted(np.cumsum(seg_len), target)), len(seg) - 1)
        t = (target - seg_len[:i].sum()) / max(seg_len[i], 1e-9)
        return np.rint(spine[i] + t * seg[i]), seg[i] / max(seg_len[i], 1e-9)

    def render(self, spec: CorridorLayout, available: np.ndarray) -> np.ndarray:
        floor = available > 0
        rows, cols = floor.shape
        walls = np.zeros_like(floor)
        spine = np.asarray(spec.spine, dtype=float)
        if len(spine) < 2:
            return walls

        spine_cells = np.zeros_like(floor)
        for a, b in zip(spine[:-1], spine[1:], strict=True):
            for r, c in draw_line_4conn(tuple(a), tuple(b)):
                if 0 <= r < rows and 0 <= c < cols:
                    spine_cells[r, c] = True

        corridor = spine_cells
        if spec.corridor_width > 1:
            corridor = binary_dilation(spine_cells, structure=SQUARE, iterations=spec.corridor_width // 2)
        corridor &= floor
        walls |= binary_dilation(corridor, structure=CROSS) & floor & ~corridor

        reach = float(rows + cols)
        for split in spec.splits:
            origin, tangent = self._point_on_spine(spine, split.position)
            normal = split.side * np.array([-tangent[1], tangent[0]])
            left_corridor, split_cells = False, []
            for r, c in draw_line_4conn(tuple(origin), tuple(origin + reach * normal)):
                inside = 0 <= r < rows and 0 <= c < cols
                if inside and corridor[r, c]:
                    if left_corridor:
                        break  # reached another leg of the corridor
                    continue
                left_corridor = True
                if not inside or not floor[r, c]:
                    break
                split_cells.append((r, c))
            if len(split_cells) >= 2:  # 1-cell stubs are artefacts of clipped corridor ends, not walls
                for r, c in split_cells:
                    walls[r, c] = True

        if spec.subdivision is not None:
            walls = subdivide(walls, floor, spec.subdivision, protect=corridor)
        return walls


class LayoutSamplerConfig(BaseModel):
    strategy_weights: dict[str, float] = Field(default_factory=lambda: {"bsp": 1.0, "corridor": 1.0})
    structural_wall_thickness: int = 1  # [cells]
    perimeter_wall_prob: float = 0.35
    max_perimeter_walls: int = 2
    min_region_area_m2: float = 2.0
    bsp: BSPConfig = Field(default_factory=BSPConfig)
    corridor: CorridorConfig = Field(default_factory=CorridorConfig)


def make_generators(config: LayoutSamplerConfig) -> dict[str, WallLayoutGenerator]:
    return {
        "bsp": BSPGenerator(config.bsp),
        "corridor": CorridorGenerator(config.corridor),
    }


# --- combined layout ---


def _merge_small_regions(cells: np.ndarray, min_area: int, max_sliver_width: int = 2) -> np.ndarray:
    """Remove regions smaller than ``min_area``, or no wider than ``max_sliver_width`` cells (slivers
    along facades and walls), by opening the wall to their largest neighbour.

    Only wall cells that border just the small region and that neighbour are opened, so other rooms
    never leak together. Small regions that can't be merged are absorbed into the wall.
    """
    while True:
        regions, n = label(cells == CellType.SLAB)
        areas = np.bincount(regions.ravel(), minlength=n + 1)
        small = [
            i
            for i in range(1, n + 1)
            if areas[i] < min_area or distance_transform_edt(np.pad(regions == i, 1)).max() <= max_sliver_width / 2
        ]
        if not small:
            return regions

        i = min(small, key=lambda k: areas[k])
        region = regions == i
        walls_around = binary_dilation(region, structure=CROSS) & (cells == CellType.ARCHITECTURAL_WALL)

        # which regions does each candidate wall cell touch?
        neighbours: dict[int, list[tuple[int, int]]] = {}
        for r, c in np.argwhere(walls_around):
            touching = {
                int(regions[rr, cc])
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                if 0 <= rr < cells.shape[0] and 0 <= cc < cells.shape[1] and regions[rr, cc] > 0
            }
            others = touching - {i}
            if len(others) == 1:
                neighbours.setdefault(others.pop(), []).append((r, c))

        if neighbours:
            target = max(neighbours, key=lambda k: areas[k])
            for r, c in neighbours[target]:
                cells[r, c] = CellType.SLAB
        else:
            cells[region] = CellType.ARCHITECTURAL_WALL


def _prune_dead_walls(cells: np.ndarray, regions: np.ndarray) -> bool:
    """Turn architectural wall cells that separate nothing back into floor. Returns True if any changed.

    A wall cell is dead if it touches exactly one room (4-neighbours) and at most one other wall cell:
    isolated dots, stubs ending in a room, and walls running along the facade. Pruning repeats until
    stable, so dead-end walls erode back to the junction where they start separating rooms.
    """
    rows, cols = cells.shape
    changed_any = False
    while True:
        changed = False
        for r, c in np.argwhere(cells == CellType.ARCHITECTURAL_WALL):
            rooms, n_walls = set(), 0
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if not (0 <= rr < rows and 0 <= cc < cols):
                    continue
                if regions[rr, cc] > 0:
                    rooms.add(int(regions[rr, cc]))
                elif cells[rr, cc] in (CellType.ARCHITECTURAL_WALL, CellType.STRUCTURAL_WALL):
                    n_walls += 1
            if len(rooms) == 1 and n_walls <= 1:
                cells[r, c] = CellType.SLAB
                regions[r, c] = rooms.pop()
                changed = True
        if not changed:
            return changed_any
        changed_any = True


def _perimeter_edge_walls(slab: np.ndarray, sides: list[EdgeSide]) -> np.ndarray:
    """Mark outermost slab cells along the requested edges as load-bearing structural walls."""
    rows, cols = slab.shape
    mask = np.zeros_like(slab, dtype=bool)
    for side in sides:
        if side == "top":
            mask[0, :] |= slab[0, :]
        elif side == "bottom":
            mask[rows - 1, :] |= slab[rows - 1, :]
        elif side == "left":
            mask[:, 0] |= slab[:, 0]
        elif side == "right":
            mask[:, cols - 1] |= slab[:, cols - 1]
    return mask


def render_layout(
    spec: LayoutSpec, slab_mask: np.ndarray, generators: dict[str, WallLayoutGenerator] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cells, regions)``: the CellType grid and a 1-based room label map (0 = not a room)."""
    generators = generators or make_generators(LayoutSamplerConfig())
    slab = slab_mask > 0
    cells = np.where(slab, CellType.SLAB, CellType.VOID).astype(np.int8)

    ring = structural_ring(slab_mask, spec.structural_wall_thickness)
    perim = _perimeter_edge_walls(slab, spec.structural_edge_sides)
    struct = ring | perim
    cells[struct] = CellType.STRUCTURAL_WALL

    walls = generators[spec.walls.strategy].render(spec.walls, slab & ~struct)
    cells[walls & (cells == CellType.SLAB)] = CellType.ARCHITECTURAL_WALL

    regions = _merge_small_regions(cells, spec.min_region_area)
    if _prune_dead_walls(cells, regions):
        regions, _ = label(cells == CellType.SLAB)  # contiguous labels again
    return cells, regions.astype(np.int32)


class LayoutSampler:
    def __init__(self, config: LayoutSamplerConfig):
        self.config = config
        self.generators = make_generators(config)

    def sample(self, rng: np.random.Generator, slab_mask: np.ndarray, grid_scale: float) -> LayoutSpec:
        cfg = self.config
        available = (slab_mask > 0) & ~structural_ring(slab_mask, cfg.structural_wall_thickness)
        names = [k for k, w in cfg.strategy_weights.items() if w > 0 and self.generators[k].eligible(available, grid_scale)]
        if not names:
            names = ["bsp"]  # always applicable
        weights = np.array([cfg.strategy_weights.get(k, 1.0) for k in names], dtype=float)
        strategy = names[rng.choice(len(names), p=weights / weights.sum())]

        edge_sides: list[EdgeSide] = []
        if cfg.perimeter_wall_prob > 0.0 and cfg.max_perimeter_walls > 0:
            all_sides: list[EdgeSide] = ["top", "bottom", "left", "right"]
            rng.shuffle(all_sides)
            for s in all_sides:
                if len(edge_sides) >= cfg.max_perimeter_walls:
                    break
                if rng.random() < cfg.perimeter_wall_prob:
                    edge_sides.append(s)

        return LayoutSpec(
            walls=self.generators[strategy].sample(rng, available, grid_scale),
            structural_wall_thickness=cfg.structural_wall_thickness,
            min_region_area=max(1, round(cfg.min_region_area_m2 / grid_scale**2)),
            structural_edge_sides=edge_sides,
        )
