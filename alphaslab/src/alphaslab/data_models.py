from enum import IntEnum

class CellType(IntEnum):
    VOID = 0
    SLAB = 1
    ARCHITECTURAL_WALL = 2
    STRUCTURAL_WALL = 3
    COLUMN = 4


class LoadEffects:

    def __init__(self,
                 shear,
                 moment,
                 deflection):
        
        self.shear = shear
        self.moment = moment
        self.deflection = deflection

    