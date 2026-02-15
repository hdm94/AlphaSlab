import numpy as np
import pytest

from alphaslab.assets.column import Column
from alphaslab.evaluators.base_evaluator import BaseEvaluator
from alphaslab.evaluators.voronoi_evaluator import VoronoiEvaluator
from alphaslab.assets.slab_library import L_shape


class TestBaseEvaluator:
    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            BaseEvaluator()

    def test_subclass_without_evaluate_raises(self):
        class IncompleteEvaluator(BaseEvaluator):
            pass

        with pytest.raises(TypeError):
            IncompleteEvaluator()


@pytest.fixture
def small_grid():
    return np.ones((6, 6), dtype=np.int8)


@pytest.fixture
def evaluator():
    return VoronoiEvaluator(
        shear_limit=500.0,
        bending_limit=500.0,
        moment_k=8.0,
        load_density=10.0,
        grid_scale=1.0,
    )


class TestVoronoiEvaluatorEmptyCases:
    def test_no_columns_returns_penalty(self, evaluator, small_grid):
        score = evaluator.evaluate(small_grid, [])
        assert score == -1000.0

    def test_no_columns_with_return_map(self, evaluator, small_grid):
        score, maps = evaluator.evaluate(small_grid, [], return_map=True)
        assert score == -1000.0
        assert maps["ownership"] is None
        assert maps["moment"] is None
        assert maps["shear"] is None


class TestVoronoiEvaluatorOwnership:
    def test_single_column_owns_entire_slab(self, evaluator, small_grid):
        columns = [Column(col_id=0, centroid=(3, 3))]
        _, maps = evaluator.evaluate(small_grid, columns, return_map=True)
        ownership = maps["ownership"]
        # Every slab pixel should be owned by column 0
        assert np.all(ownership == 0)

    def test_two_columns_split_ownership(self, evaluator):
        grid = np.ones((6, 10), dtype=np.int8)
        col_left = Column(col_id=0, centroid=(2, 3))
        col_right = Column(col_id=1, centroid=(7, 3))
        _, maps = evaluator.evaluate(grid, [col_left, col_right], return_map=True)
        ownership = maps["ownership"]

        left_count = np.sum(ownership == 0)
        right_count = np.sum(ownership == 1)
        total = grid.sum()

        assert left_count + right_count == total
        # Each column should own a meaningful share (at least 30%)
        assert left_count / total > 0.3
        assert right_count / total > 0.3

    def test_void_pixels_have_no_owner(self, evaluator):
        grid = L_shape(rows=8, cols=8, cutout_rows=4, cutout_cols=4)
        columns = [Column(col_id=0, centroid=(2, 5))]
        _, maps = evaluator.evaluate(grid, columns, return_map=True)
        ownership = maps["ownership"]

        # Void pixels (where grid == 0) should have ownership == -1
        void_mask = grid == 0
        assert np.all(ownership[void_mask] == -1)


class TestVoronoiEvaluatorShear:
    def test_within_shear_limit_scores_positive(self, small_grid):
        evaluator = VoronoiEvaluator(
            shear_limit=1000.0,
            bending_limit=1000.0,
            moment_k=8.0,
            load_density=10.0,
            grid_scale=1.0,
        )
        columns = [Column(col_id=0, centroid=(2, 2)), Column(col_id=1, centroid=(4, 4))]
        score = evaluator.evaluate(small_grid, columns)
        assert score > 0

    def test_exceeding_shear_limit_scores_negative(self, small_grid):
        evaluator = VoronoiEvaluator(
            shear_limit=1.0,  # impossibly low
            bending_limit=1000.0,
            moment_k=8.0,
            load_density=10.0,
            grid_scale=1.0,
        )
        columns = [Column(col_id=0, centroid=(3, 3))]
        score = evaluator.evaluate(small_grid, columns)
        assert score < 0

    def test_more_columns_reduces_shear(self, small_grid):
        # With 1 column and low shear limit, should fail
        tight_evaluator = VoronoiEvaluator(
            shear_limit=200.0,
            bending_limit=1000.0,
            moment_k=8.0,
            load_density=10.0,
            grid_scale=1.0,
        )
        one_col = [Column(col_id=0, centroid=(3, 3))]
        score_one = tight_evaluator.evaluate(small_grid, one_col)

        # With 4 columns, load is distributed — should score better
        four_cols = [
            Column(col_id=0, centroid=(1, 1)),
            Column(col_id=1, centroid=(1, 4)),
            Column(col_id=2, centroid=(4, 1)),
            Column(col_id=3, centroid=(4, 4)),
        ]
        score_four = tight_evaluator.evaluate(small_grid, four_cols)
        assert score_four > score_one


class TestVoronoiEvaluatorMoment:
    def test_moment_exceeds_limit_scores_negative(self, small_grid):
        evaluator = VoronoiEvaluator(
            shear_limit=1000.0,
            bending_limit=0.01,  # impossibly low
            moment_k=8.0,
            load_density=10.0,
            grid_scale=1.0,
        )
        columns = [Column(col_id=0, centroid=(3, 3))]
        score = evaluator.evaluate(small_grid, columns)
        assert score < 0

    def test_moment_within_limit_does_not_penalise(self, small_grid):
        evaluator = VoronoiEvaluator(
            shear_limit=1000.0,
            bending_limit=1000.0,
            moment_k=8.0,
            load_density=10.0,
            grid_scale=1.0,
        )
        columns = [Column(col_id=0, centroid=(2, 2)), Column(col_id=1, centroid=(4, 4))]
        score = evaluator.evaluate(small_grid, columns)
        assert score > 0


class TestVoronoiEvaluatorScoreIncentives:
    def test_fewer_columns_scores_higher_when_passing(self):
        grid = np.ones((10, 10), dtype=np.int8)
        evaluator = VoronoiEvaluator(
            shear_limit=5000.0,
            bending_limit=5000.0,
            moment_k=8.0,
            load_density=1.0,
            grid_scale=1.0,
        )
        two_cols = [
            Column(col_id=0, centroid=(3, 5)),
            Column(col_id=1, centroid=(7, 5)),
        ]
        four_cols = [
            Column(col_id=0, centroid=(2, 2)),
            Column(col_id=1, centroid=(2, 7)),
            Column(col_id=2, centroid=(7, 2)),
            Column(col_id=3, centroid=(7, 7)),
        ]
        score_two = evaluator.evaluate(grid, two_cols)
        score_four = evaluator.evaluate(grid, four_cols)
        assert score_two > score_four

    def test_balanced_shear_scores_higher(self):
        grid = np.ones((10, 10), dtype=np.int8)
        evaluator = VoronoiEvaluator(
            shear_limit=5000.0,
            bending_limit=5000.0,
            moment_k=8.0,
            load_density=1.0,
            grid_scale=1.0,
        )
        # Symmetric placement — balanced ownership
        symmetric = [
            Column(col_id=0, centroid=(2, 5)),
            Column(col_id=1, centroid=(7, 5)),
        ]
        # Asymmetric placement — one column takes most of the load
        asymmetric = [
            Column(col_id=0, centroid=(1, 1)),
            Column(col_id=1, centroid=(5, 5)),
        ]
        score_sym = evaluator.evaluate(grid, symmetric)
        score_asym = evaluator.evaluate(grid, asymmetric)
        assert score_sym > score_asym


class TestVoronoiEvaluatorReturnMap:
    def test_return_map_has_correct_keys_and_shapes(self, evaluator, small_grid):
        columns = [Column(col_id=0, centroid=(2, 2)), Column(col_id=1, centroid=(4, 4))]
        score, maps = evaluator.evaluate(small_grid, columns, return_map=True)

        assert isinstance(score, float)
        assert set(maps.keys()) == {"ownership", "moment", "shear"}
        for key in ("ownership", "moment", "shear"):
            assert maps[key].shape == small_grid.shape
