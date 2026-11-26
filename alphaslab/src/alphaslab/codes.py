from typing import Protocol
from dataclasses import dataclass

from alphaslab.assets.section_properties import Concrete, Reinforcement, SlabSection

class DesignCode(Protocol):

    def flexural_capacity(self, c: Concrete, r: Reinforcement, s: SlabSection) -> float:
        """m_Rd per unit width [N·mm/mm]"""

    def punching_capacity(self, c: Concrete, r: Reinforcement, s: SlabSection,
                          col_perimeter: float) -> float:
        """V_Rd,c [N]"""


@dataclass(frozen=True)
class Eurocode2(DesignCode):
    gamma_c: float = 1.5
    gamma_s: float = 1.15
    alpha_cc: float = 0.85
    C_Rd_c: float = 0.18            # = 0.18/gamma_c in the recommended form

    def flexural_capacity(self, c, r, s):
        f_cd = self.alpha_cc * c.f_ck / self.gamma_c
        f_yd = r.f_yk / self.gamma_s
        ...