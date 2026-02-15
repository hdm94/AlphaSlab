import random

import numpy as np
import pytest

from alphaslab.assets.column import Column
from alphaslab.evaluators.base_evaluator import BaseEvaluator
from alphaslab.mcts import MCTSNode, generate_attention_heatmap


class FixedScoreEvaluator(BaseEvaluator):
    """Returns a fixed score regardless of input."""

    def __init__(self, score: float):
        self.score = score
        self.call_count = 0

    def evaluate(self, slab_mask: np.ndarray, columns: list[Column]) -> float:
        self.call_count += 1
        return self.score


class ThresholdEvaluator(BaseEvaluator):
    """Returns a positive score once enough columns are placed, negative otherwise."""

    def __init__(self, min_columns: int, success_score: float = 50.0, fail_score: float = -10.0):
        self.min_columns = min_columns
        self.success_score = success_score
        self.fail_score = fail_score

    def evaluate(self, slab_mask: np.ndarray, columns: list[Column]) -> float:
        if len(columns) >= self.min_columns:
            return self.success_score
        return self.fail_score


@pytest.fixture(autouse=True)
def seed_rng():
    random.seed(42)
    np.random.seed(42)


@pytest.fixture
def small_grid():
    return np.ones((5, 5), dtype=np.int8)


@pytest.fixture
def root_node(small_grid):
    evaluator = FixedScoreEvaluator(score=-10.0)
    return MCTSNode(
        columns=[],
        slab_geometry=small_grid,
        evaluator=evaluator,
        min_radius=1,
        max_children=8,
    )


class TestGetLegalActions:
    def test_returns_valid_positions(self, root_node):
        actions = root_node.get_legal_actions()
        assert len(actions) > 0
        for y, x in actions:
            assert 0 <= y < 5
            assert 0 <= x < 5

    def test_respects_max_children(self, small_grid):
        evaluator = FixedScoreEvaluator(score=-10.0)
        node = MCTSNode(
            columns=[],
            slab_geometry=small_grid,
            evaluator=evaluator,
            min_radius=1,
            max_children=3,
        )
        actions = node.get_legal_actions()
        assert len(actions) <= 3

    def test_caches_actions(self, root_node):
        first_call = root_node.get_legal_actions()
        second_call = root_node.get_legal_actions()
        assert first_call is second_call


class TestExpand:
    def test_creates_child(self, root_node):
        child = root_node.expand()
        assert child is not None
        assert len(root_node.children) == 1
        assert child.parent is root_node

    def test_child_has_one_more_column(self, root_node):
        child = root_node.expand()
        assert len(child.columns) == len(root_node.columns) + 1

    def test_multiple_expands_create_siblings(self, root_node):
        child1 = root_node.expand()
        child2 = root_node.expand()
        assert child1 is not child2
        assert len(root_node.children) == 2

    def test_expand_returns_none_when_no_actions(self, small_grid):
        evaluator = FixedScoreEvaluator(score=-10.0)
        # Fill the grid with columns so no legal actions remain
        columns = [Column(col_id=i, centroid=(x, y)) for i, (y, x) in enumerate(np.ndindex(5, 5))]
        node = MCTSNode(
            columns=columns,
            slab_geometry=small_grid,
            evaluator=evaluator,
            min_radius=1,
        )
        assert node.expand() is None


class TestBackpropagate:
    def test_updates_node(self, root_node):
        root_node.backpropagate(10.0)
        assert root_node.visits == 1
        assert root_node.value == 10.0

    def test_propagates_to_parent(self, root_node):
        child = root_node.expand()
        child.backpropagate(25.0)
        assert child.visits == 1
        assert child.value == 25.0
        assert root_node.visits == 1
        assert root_node.value == 25.0

    def test_propagates_through_chain(self, root_node):
        child = root_node.expand()
        grandchild = child.expand()
        grandchild.backpropagate(30.0)
        assert grandchild.visits == 1
        assert child.visits == 1
        assert root_node.visits == 1
        assert root_node.value == 30.0

    def test_accumulates_over_multiple_calls(self, root_node):
        root_node.backpropagate(10.0)
        root_node.backpropagate(20.0)
        assert root_node.visits == 2
        assert root_node.value == 30.0


class TestBestChild:
    def test_selects_highest_value_child(self, root_node):
        # Expand to create children
        child_a = root_node.expand()
        child_b = root_node.expand()

        # Give child_b a much higher score
        child_a.backpropagate(1.0)
        child_b.backpropagate(100.0)

        # With c_param=0 (pure exploitation), best_child should pick child_b
        best = root_node.best_child(c_param=0.0)
        assert best is child_b

    def test_exploration_can_favour_less_visited(self, root_node):
        child_a = root_node.expand()
        child_b = root_node.expand()

        # child_a: many visits, moderate value
        for _ in range(20):
            child_a.backpropagate(5.0)
        # child_b: one visit, low value — but high exploration bonus
        child_b.backpropagate(1.0)

        # With high c_param, the less-visited child_b should be preferred
        best = root_node.best_child(c_param=100.0)
        assert best is child_b


class TestRollout:
    def test_returns_early_on_positive_score(self, small_grid):
        evaluator = FixedScoreEvaluator(score=50.0)
        node = MCTSNode(
            columns=[],
            slab_geometry=small_grid,
            evaluator=evaluator,
            min_radius=1,
        )
        score = node.rollout(rollout_depth=10)
        assert score == 50.0

    def test_runs_to_depth_on_negative_score(self, small_grid):
        rollout_depth = 3
        evaluator = FixedScoreEvaluator(score=-5.0)
        node = MCTSNode(
            columns=[],
            slab_geometry=small_grid,
            evaluator=evaluator,
            min_radius=1,
        )
        score = node.rollout(rollout_depth=rollout_depth)
        assert score == -5.0
        # depth iterations + 1 final check
        assert evaluator.call_count == rollout_depth + 1

    def test_stops_when_threshold_met(self, small_grid):
        evaluator = ThresholdEvaluator(min_columns=2, success_score=99.0)
        node = MCTSNode(
            columns=[],
            slab_geometry=small_grid,
            evaluator=evaluator,
            min_radius=1,
        )
        score = node.rollout(rollout_depth=10)
        assert score == 99.0


class TestGenerateAttentionHeatmap:
    def test_empty_tree_returns_zeros(self, root_node):
        heatmap = generate_attention_heatmap(root_node, (5, 5))
        assert heatmap.shape == (5, 5)
        assert np.all(heatmap == 0)

    def test_heatmap_records_visits(self, root_node):
        child = root_node.expand()
        child.backpropagate(10.0)
        child.backpropagate(10.0)

        heatmap = generate_attention_heatmap(root_node, (5, 5))

        col = child.columns[-1]
        assert heatmap[col.y, col.x] == 2

    def test_heatmap_accumulates_across_branches(self, root_node):
        child_a = root_node.expand()
        child_b = root_node.expand()

        child_a.backpropagate(5.0)
        child_a.backpropagate(5.0)
        child_a.backpropagate(5.0)
        child_b.backpropagate(10.0)

        heatmap = generate_attention_heatmap(root_node, (5, 5))

        col_a = child_a.columns[-1]
        col_b = child_b.columns[-1]
        assert heatmap[col_a.y, col_a.x] == 3
        assert heatmap[col_b.y, col_b.x] == 1
