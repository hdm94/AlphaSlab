from dataclasses import dataclass
from typing import Self

# All units: N, mm  ->  stress in MPa = N/mm², matching every concrete code.

@dataclass(frozen=True, slots=True)
class Concrete:
    """Characteristic properties only. No resistances, no partial factors."""
    f_ck: float                      # char. cylinder strength [MPa]
    density: float = 25e-6           # [N/mm³]  (25 kN/m³ reinforced)
    E_cm: float | None = None        # secant modulus [MPa]; None -> code derives
    nu: float = 0.2                  # Poisson's ratio, uncracked
    aggregate_size: float = 20.0     # [mm]
    grade: str = "C30/37"            # label only

    @property
    def f_cm(self) -> float:         # mean strength
        return self.f_ck + 8.0

    @classmethod
    def ec2_grade(cls, grade: str) -> Self:
        f_ck = float(grade.removeprefix("C").split("/")[0])
        return cls(f_ck=f_ck, E_cm=22_000 * ((f_ck + 8) / 10) ** 0.3, grade=grade)


@dataclass(frozen=True, slots=True)
class Reinforcement:
    f_yk: float = 500.0              # char. yield strength [MPa]
    E_s: float = 200_000.0           # [MPa]
    eps_uk: float = 0.05             # char. strain at max force
    grade: str = "B500B"


@dataclass(frozen=True, slots=True)
class SlabSection:
    """Geometry + reinforcement layout. Separate from material, separate from code."""
    thickness: float                 # h [mm]
    cover: float = 30.0              # nominal cover [mm]
    bar_dia: float = 16.0            # [mm]
    bar_spacing: float = 150.0       # [mm]
    layers: int = 2                  # top + bottom

    @property
    def d(self) -> float:            # effective depth, both directions averaged
        return self.thickness - self.cover - 1.5 * self.bar_dia

    @property
    def rho_l(self) -> float:        # tension reinforcement ratio
        a_s = 0.25 * 3.14159 * self.bar_dia**2 * (1000 / self.bar_spacing)
        return a_s / (1000 * self.d)


@dataclass(frozen=True, slots=True)
class ColumnSection:
    """Parametric rectangular column cross section (dimensions in m, orientation in rad)."""

    c1: float = 0.4        # width [m]
    c2: float = 0.4        # depth [m]
    theta: float = 0.0     # orientation angle [rad]

    @property
    def perimeter(self) -> float:
        """Column perimeter u_0 [m]."""
        return 2.0 * (self.c1 + self.c2)

    @property
    def area(self) -> float:
        """Cross-sectional area [m^2]."""
        return self.c1 * self.c2

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.c1, self.c2, self.theta)