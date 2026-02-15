import numpy as np
import pytest

from alphaslab.assets.slab import Slab
from alphaslab.assets.slab_library import L_shape


@pytest.fixture
def l_shaped_slab():
    geometry = L_shape(rows=10, cols=10, cutout_cols=4, cutout_rows=4)
    return Slab(slab_geometry=geometry, column_spacing=2)


class TestSlab:
    def test_l_shape_geometry(self, l_shaped_slab):
        geo = l_shaped_slab.geometry
        assert geo.shape == (10, 10)
        # top-right 4x4 cutout should be zeros
        assert np.all(geo[:4, 6:] == 0)
        # rest should be ones
        assert np.all(geo[4:, :] == 1)
        assert np.all(geo[:4, :6] == 1)

    def test_add_column(self, l_shaped_slab):
        l_shaped_slab.add_column((2, 2))
        assert len(l_shaped_slab.columns) == 1
        assert l_shaped_slab.columns[0].x == 2
        assert l_shaped_slab.columns[0].y == 2

    def test_add_multiple_columns(self, l_shaped_slab):
        actions = [(2, 2), (2, 7), (8, 8)]
        for action in actions:
            l_shaped_slab.add_column(action)

        assert len(l_shaped_slab.columns) == 3
        assert (l_shaped_slab.columns[0].x, l_shaped_slab.columns[0].y) == (2, 2)
        assert (l_shaped_slab.columns[1].x, l_shaped_slab.columns[1].y) == (2, 7)
        assert (l_shaped_slab.columns[2].x, l_shaped_slab.columns[2].y) == (8, 8)

    def test_add_column_in_void_raises(self, l_shaped_slab):
        with pytest.raises(ValueError, match="not a valid action"):
            l_shaped_slab.add_column((8, 1))  # top-right cutout region

    def test_columns_respect_spacing(self, l_shaped_slab):
        l_shaped_slab.add_column((2, 2))
        with pytest.raises(ValueError, match="not a valid action"):
            l_shaped_slab.add_column((3, 2))  # within spacing radius
