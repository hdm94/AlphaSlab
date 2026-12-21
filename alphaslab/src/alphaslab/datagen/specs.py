"""Serialisable specifications for synthetic slabs.

A ``SlabSpec`` is the small, JSON-serialisable description of a sample. It is what gets written to
disk; the heavy arrays (geometry mask, load field) are rebuilt from it by ``SlabBuilder``.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from alphaslab.loads.ec1 import UseCategory

SPEC_VERSION = 2

ShapeKind = Literal["rectangle", "L", "T", "U", "opening", "chamfered", "curved", "stepped"]
OpKind = Literal["subtract_rect", "union_rect", "add_opening"]
EdgeSide = Literal["top", "bottom", "left", "right"]


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PrimitiveSpec(_Spec):
    """A base shape from ``slab_library`` and the kwargs to call it with."""

    kind: ShapeKind
    args: dict[str, int | str | tuple[int, int]]


class GeometryOp(_Spec):
    """A rectangular edit applied to the base shape. ``origin`` and ``size`` are (row, col) in cells."""

    op: OpKind
    origin: tuple[int, int]
    size: tuple[int, int]


class GeometrySpec(_Spec):
    grid_scale: float = Field(..., gt=0, description="Cell size in metres")
    base: PrimitiveSpec
    ops: list[GeometryOp] = Field(default_factory=list)


class Subdivision(_Spec):
    """Recursive rectilinear subdivision of regions into rooms. Cuts are drawn from ``seed`` at render time."""

    seed: int
    room_area: tuple[float, float] = Field(..., description="Range of target room areas [cells]")
    min_room_dim: int = Field(..., ge=1, description="Minimum room width [cells]")
    align_prob: float = Field(..., ge=0, le=1, description="Probability a cut continues a neighbouring wall")


class BSPLayout(_Spec):
    """The whole floor plate subdivided into rooms by recursive axis-aligned cuts."""

    strategy: Literal["bsp"] = "bsp"
    subdivision: Subdivision


class Split(_Spec):
    """A partition wall cast perpendicular from the corridor out to the slab edge."""

    position: float = Field(..., ge=0, le=1, description="Arc-length fraction along the spine")
    side: Literal[-1, 1]


class CorridorLayout(_Spec):
    """An axis-aligned corridor along a rectilinear spine, with rooms either side.

    Bays between splits that are larger than a room are further subdivided by ``subdivision``.
    """

    strategy: Literal["corridor"] = "corridor"
    spine: list[tuple[int, int]]  # rectilinear polyline vertices (row, col)
    corridor_width: int = Field(..., gt=0)
    splits: list[Split] = Field(default_factory=list)
    subdivision: Subdivision | None = None


WallLayout = Annotated[BSPLayout | CorridorLayout, Field(discriminator="strategy")]


class LayoutSpec(_Spec):
    walls: WallLayout
    structural_wall_thickness: int = Field(default=1, ge=1)
    min_region_area: int = Field(default=4, ge=1, description="Regions smaller than this [cells] are merged")
    structural_edge_sides: list[EdgeSide] = Field(
        default_factory=list,
        description="Outer slab edges carrying a load-bearing perimeter wall",
    )


class RegionLoad(_Spec):
    """Imposed load for the region containing ``anchor``."""

    anchor: tuple[int, int]  # (row, col)
    usage: UseCategory
    q_k: float = Field(..., ge=0, description="Characteristic imposed load [kN/m^2]")


class PatchLoad(_Spec):
    """Additional area load over a rectangular region [kN/m^2]."""

    origin: tuple[int, int]
    size: tuple[int, int]
    magnitude: float


class LineLoad(_Spec):
    """Line load between two cells, e.g. a partition wall [kN/m]."""

    start: tuple[int, int]
    end: tuple[int, int]
    magnitude: float


class LoadingSpec(_Spec):
    g_k: float = Field(..., ge=0, description="Characteristic superimposed dead load [kN/m^2]")
    regions: list[RegionLoad] = Field(default_factory=list)
    fallback_usage: UseCategory = UseCategory.C3
    partition_load: float = Field(default=0.0, ge=0, description="Partition self-weight [kN/m]")
    gamma_g: float = 1.35
    gamma_q: float = 1.5
    patches: list[PatchLoad] = Field(default_factory=list)
    lines: list[LineLoad] = Field(default_factory=list)


class ParamsSpec(_Spec):
    thickness: float = Field(..., gt=0, description="Slab thickness in metres")
    concrete_grade: str = Field(default="C30/37", pattern=r"^C\d+/\d+$")
    poissons_ratio: float = 0.2
    density: float = 2500.0
    f_yk: float = Field(default=500.0, gt=0, description="Reinforcement yield strength [MPa]")
    cover: float = Field(default=0.030, ge=0, description="Nominal concrete cover [m]")
    bar_dia: float = Field(default=0.016, gt=0, description="Reinforcement bar diameter [m]")
    bar_spacing: float = Field(default=0.150, gt=0, description="Reinforcement bar spacing [m]")


class SlabSpec(_Spec):
    id: int
    seed: int
    geometry: GeometrySpec
    layout: LayoutSpec
    loading: LoadingSpec
    params: ParamsSpec
    code: Literal["EC2"] = "EC2"
    version: int = SPEC_VERSION
