from alphaslab.assets.section_properties import ColumnSection


class Column:
    loading: int = 0  # axial load in kN

    def __init__(
        self,
        col_id: int,
        centroid: tuple[int, int],
        section: ColumnSection | None = None,
    ) -> None:
        self.col_id = col_id
        self.x = centroid[0]
        self.y = centroid[1]
        self.section = section or ColumnSection()

    def to_dict(self):
        return {
            "col_id": int(self.col_id),
            "x": int(self.x),
            "y": int(self.y),
            "loading": self.loading,
            "c1": self.section.c1,
            "c2": self.section.c2,
            "theta": self.section.theta,
        }
