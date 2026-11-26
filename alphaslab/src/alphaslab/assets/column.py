class Column:
    loading: int = 0  # axial load in kN

    def __init__(self, col_id: int, centroid: tuple[int]) -> None:
        self.col_id = col_id
        self.x = centroid[0]
        self.y = centroid[1]

    def to_dict(self):
        return {"col_id": int(self.col_id), "x": int(self.x), "y": int(self.y), "loading": self.loading}
