import numpy as np
import pytest

from alphaslab.assets.column import Column
from alphaslab.utils import get_action_mask, get_static_constraints


@pytest.fixture
def small_grid():
    return np.ones((6, 6), dtype=np.int8)


class TestGetActionMask:
    def test_no_columns_returns_slab_copy(self, small_grid):
        mask = get_action_mask(small_grid, [])
        np.testing.assert_array_equal(mask, small_grid)
        # Should be a copy, not the same object
        assert mask is not small_grid

    def test_void_cells_remain_zero(self):
        grid = np.ones((6, 6), dtype=np.int8)
        grid[0, :] = 0  # top row is void
        columns = [Column(col_id=0, centroid=(3, 3))]
        mask = get_action_mask(grid, columns, min_radius=1)
        assert np.all(mask[0, :] == 0)

    def test_column_position_excluded(self, small_grid):
        col = Column(col_id=0, centroid=(3, 3))
        mask = get_action_mask(small_grid, [col], min_radius=1)
        assert mask[3, 3] == 0

    def test_exclusion_zone_is_circular(self, small_grid):
        col = Column(col_id=0, centroid=(3, 3))
        mask = get_action_mask(small_grid, [col], min_radius=2)

        # Cells within radius should be excluded
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                y, x = 3 + dy, 3 + dx
                if dx**2 + dy**2 <= 4:  # within radius 2
                    assert mask[y, x] == 0, f"({y},{x}) should be excluded"
                else:
                    assert mask[y, x] == 1, f"({y},{x}) should be valid"

    def test_larger_radius_excludes_more(self, small_grid):
        col = Column(col_id=0, centroid=(3, 3))
        mask_small = get_action_mask(small_grid, [col], min_radius=1)
        mask_large = get_action_mask(small_grid, [col], min_radius=2)
        assert np.sum(mask_large) < np.sum(mask_small)

    def test_multiple_columns_exclude_independently(self, small_grid):
        col_a = Column(col_id=0, centroid=(1, 1))
        col_b = Column(col_id=1, centroid=(4, 4))
        mask = get_action_mask(small_grid, [col_a, col_b], min_radius=1)
        assert mask[1, 1] == 0
        assert mask[4, 4] == 0

    def test_column_near_edge_clamps_correctly(self):
        grid = np.ones((5, 5), dtype=np.int8)
        col = Column(col_id=0, centroid=(0, 0))
        # Should not raise, even though exclusion zone extends beyond grid
        mask = get_action_mask(grid, [col], min_radius=2)
        assert mask[0, 0] == 0
        assert mask.shape == (5, 5)

    def test_column_at_bottom_right_edge(self):
        grid = np.ones((5, 5), dtype=np.int8)
        col = Column(col_id=0, centroid=(4, 4))
        mask = get_action_mask(grid, [col], min_radius=2)
        assert mask[4, 4] == 0
        assert mask.shape == (5, 5)


class TestGetStaticConstraints:
    def test_erodes_slab_edges(self):
        grid = np.ones((8, 8), dtype=np.int8)
        result = get_static_constraints(grid, edge_dist_px=1)
        # Outer ring should be eroded to 0
        assert np.all(result[0, :] == 0)
        assert np.all(result[-1, :] == 0)
        assert np.all(result[:, 0] == 0)
        assert np.all(result[:, -1] == 0)
        # Interior should remain valid
        assert np.all(result[1:-1, 1:-1] == 1)

    def test_larger_erosion_removes_more(self):
        grid = np.ones((10, 10), dtype=np.int8)
        result_1 = get_static_constraints(grid, edge_dist_px=1)
        result_2 = get_static_constraints(grid, edge_dist_px=2)
        assert np.sum(result_2) < np.sum(result_1)

    def test_returns_int_array(self):
        grid = np.ones((6, 6), dtype=np.int8)
        result = get_static_constraints(grid, edge_dist_px=1)
        assert result.dtype == int

    def test_void_regions_stay_excluded(self):
        grid = np.ones((8, 8), dtype=np.int8)
        grid[3:5, 3:5] = 0  # interior void
        result = get_static_constraints(grid, edge_dist_px=1)
        # Void cells should remain 0
        assert np.all(result[3:5, 3:5] == 0)
