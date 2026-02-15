from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from alphaslab.utils import Column, get_action_mask, get_static_constraints


class Slab:
    def __init__(self, slab_geometry: NDArray, column_spacing: int):
        """

        Args:
            slab_geometry (NDArray): binary array indicating geometry of slab. Extent of slab is denoted by 1s,
                with 0s elsewhere
            column_spacing (int): no. of pixels minimum proximity of columns
        """

        self.geometry = slab_geometry
        self.columns: list[Column] = []
        self.edge_mask = get_static_constraints(self.geometry, edge_dist_px=2)
        self.column_spacing = column_spacing

    def get_legal_actions(self) -> list[tuple[int, int]]:
        """
        Find the possible actions given state of the environment.
        """
        action_mask = get_action_mask(self.geometry, self.columns, self.column_spacing)

        if int(np.count_nonzero(action_mask)) == 0:
            return []

        rows, cols = np.where(action_mask == 1)
        return list(zip(cols, rows, strict=True))

    def add_column(self, action: tuple[int]):
        legal_actions = self.get_legal_actions()

        if action not in legal_actions:
            raise ValueError(f"action {action} is not a valid action")

        col_id = len(self.columns) + 1
        self.columns.append(Column(col_id=col_id, centroid=action))

    def _get_column_coordinates(self) -> list[tuple[int, int]]:
        """
        Parse Columns to list of coordinate tuples
        """
        return [(column.x, column.y) for column in self.columns]

    def render(self, border: int = 1, save_path: Path | None = None) -> None:  # noqa: PLR0912
        """Render the slab geometry and any placed columns."""
        display = np.pad(self.geometry, pad_width=border, mode="constant", constant_values=0).astype(np.int8)

        cmap = ListedColormap(["lightgrey", "lightblue"])
        rows, cols = display.shape

        _, ax = plt.subplots()
        ax.imshow(display, cmap=cmap, vmin=0, vmax=1, origin="upper")

        # Hatch void / border cells
        for r in range(rows):
            for c in range(cols):
                if display[r, c] == 0:
                    ax.add_patch(
                        Rectangle(
                            (c - 0.5, r - 0.5),
                            1,
                            1,
                            fill=False,
                            hatch="//",
                            edgecolor="grey",
                            linewidth=0,
                            zorder=1,
                        )
                    )

        # Slab perimeter outline
        for r in range(rows):
            for c in range(cols):
                if display[r, c] == 0:
                    continue
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    is_void = nr < 0 or nr >= rows or nc < 0 or nc >= cols or display[nr, nc] == 0
                    if not is_void:
                        continue
                    # Draw edge segment between slab cell and void neighbour
                    if dr == -1:
                        ax.plot([c - 0.5, c + 0.5], [r - 0.5, r - 0.5], color="black", linewidth=2, zorder=3)
                    elif dr == 1:
                        ax.plot([c - 0.5, c + 0.5], [r + 0.5, r + 0.5], color="black", linewidth=2, zorder=3)
                    elif dc == -1:
                        ax.plot([c - 0.5, c - 0.5], [r - 0.5, r + 0.5], color="black", linewidth=2, zorder=3)
                    else:
                        ax.plot([c + 0.5, c + 0.5], [r - 0.5, r + 0.5], color="black", linewidth=2, zorder=3)

        # Grid lines
        ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        ax.grid(which="minor", color="grey", linewidth=0.5)
        ax.tick_params(which="minor", size=0)

        # Draw columns as circles (offset by border)
        for x, y in self._get_column_coordinates():
            circle = plt.Circle(
                (x + border, y + border),
                0.4,
                color="red",
                linewidth=2,
                alpha=0.5,
                fill=True,
                zorder=4,
            )
            ax.add_patch(circle)

        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
