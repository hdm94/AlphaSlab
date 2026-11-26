"""Imposed loads on floors by category of use, EN 1991-1-1.

TODO: verify every value below against EN 1991-1-1:2002 Table 6.2 / 6.4 and the National Annex in use
(e.g. the UK NA changes several recommended values). Ranges and recommended values are transcribed from
the recommended values of the base Eurocode.
"""

from dataclasses import dataclass
from enum import StrEnum


class UseCategory(StrEnum):
    A_FLOOR = "A_floor"  # domestic and residential: floors
    A_STAIRS = "A_stairs"  # domestic and residential: stairs
    A_BALCONY = "A_balcony"  # domestic and residential: balconies
    B = "B"  # offices
    C1 = "C1"  # areas with tables (cafes, restaurants, classrooms)
    C2 = "C2"  # areas with fixed seats (theatres, lecture halls)
    C3 = "C3"  # areas without obstacles to moving people (circulation, lobbies)
    C4 = "C4"  # areas with possible physical activity (gyms, dance halls)
    C5 = "C5"  # areas susceptible to large crowds
    D1 = "D1"  # general retail shops
    D2 = "D2"  # department stores
    E1 = "E1"  # storage


@dataclass(frozen=True, slots=True)
class ImposedLoad:
    q_k_range: tuple[float, float]  # [kN/m^2]
    q_k_recommended: float  # [kN/m^2]
    description: str


IMPOSED_LOADS: dict[UseCategory, ImposedLoad] = {
    # EN 1991-1-1 Table 6.2
    UseCategory.A_FLOOR: ImposedLoad((1.5, 2.0), 2.0, "Domestic floors"),
    UseCategory.A_STAIRS: ImposedLoad((2.0, 4.0), 3.0, "Domestic stairs"),
    UseCategory.A_BALCONY: ImposedLoad((2.5, 4.0), 3.0, "Domestic balconies"),
    UseCategory.B: ImposedLoad((2.0, 3.0), 3.0, "Offices"),
    UseCategory.C1: ImposedLoad((2.0, 3.0), 3.0, "Areas with tables"),
    UseCategory.C2: ImposedLoad((3.0, 4.0), 4.0, "Areas with fixed seats"),
    UseCategory.C3: ImposedLoad((3.0, 5.0), 5.0, "Circulation / open areas"),
    UseCategory.C4: ImposedLoad((4.5, 5.0), 5.0, "Physical activity"),
    UseCategory.C5: ImposedLoad((5.0, 7.5), 5.0, "Large crowds"),
    UseCategory.D1: ImposedLoad((4.0, 5.0), 4.0, "General retail"),
    UseCategory.D2: ImposedLoad((4.0, 5.0), 5.0, "Department stores"),
    # EN 1991-1-1 Table 6.4
    UseCategory.E1: ImposedLoad((7.5, 7.5), 7.5, "Storage"),
}

# EN 1991-1-1 6.3.1.2(8): equivalent UDL for movable partitions, keyed by partition self-weight [kN/m].
# Kept for reference; the synthetic pipeline models partitions explicitly as line loads instead.
PARTITION_UDL: dict[float, float] = {1.0: 0.5, 2.0: 0.8, 3.0: 1.2}
