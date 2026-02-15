import random

import numpy as np

from alphaslab.evaluators.base_evaluator import BaseEvaluator
from alphaslab.utils import Column, get_action_mask


class MCTSNode:
    def __init__(
        self,
        columns: list[Column],
        slab_geometry: np.ndarray,
        evaluator: BaseEvaluator,
        min_radius: int = 3,
        parent=None,
        max_children: int = 8,
    ):
        self.columns = columns
        self.slab_mask = slab_geometry
        self.evaluator = evaluator
        self.min_radius = min_radius
        self.max_children = max_children
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self._untried_actions = None

    def get_legal_actions(self):
        if self._untried_actions is None:
            mask = get_action_mask(self.slab_mask, self.columns, min_radius=self.min_radius)
            all_actions = list(zip(*np.where(mask == 1), strict=True))
            random.shuffle(all_actions)  # nosec S311
            self._untried_actions = all_actions[: self.max_children]
        return self._untried_actions

    def expand(self):
        actions = self.get_legal_actions()

        if not actions:
            return None

        y, x = actions.pop()
        new_col = Column(col_id=len(self.columns), centroid=(x, y))
        new_cols = [*self.columns, new_col]

        child = MCTSNode(
            new_cols,
            self.slab_mask,
            self.evaluator,
            min_radius=self.min_radius,
            parent=self,
            max_children=self.max_children,
        )
        self.children.append(child)
        return child

    def rollout(self, rollout_depth: int):
        curr_cols = self.columns[:] if self.columns else []

        for _ in range(rollout_depth):
            score = self.evaluator.evaluate(self.slab_mask, curr_cols)

            # Found a valid state
            if score > 0:
                return score

            # Make a random move
            mask = get_action_mask(self.slab_mask, curr_cols, min_radius=self.min_radius)
            opts = list(zip(*np.where(mask == 1), strict=True))
            if not opts:
                break

            y, x = random.choice(opts)  # nosec S311  # noqa: S311
            curr_cols.append(Column(col_id=len(curr_cols), centroid=(x, y)))

        # Final check
        return self.evaluator.evaluate(self.slab_mask, curr_cols)

    def backpropagate(self, score: int):
        self.visits += 1
        self.value += score
        if self.parent:
            self.parent.backpropagate(score)

    def best_child(self, c_param=1.4):
        # implement UCT to select most promising child node
        choices = [(c.value / c.visits) + c_param * np.sqrt(2 * np.log(self.visits) / c.visits) for c in self.children]
        return self.children[np.argmax(choices)]


def generate_attention_heatmap(root_node: MCTSNode, grid_shape: tuple[int, int]) -> np.ndarray:
    """Recursively traverse the MCTS tree and accumulate visit counts
    for every column placement across all trajectories.
    """
    heatmap = np.zeros(grid_shape)
    _accumulate_visits(root_node, heatmap)
    return heatmap


def _accumulate_visits(node: MCTSNode, heatmap: np.ndarray) -> None:
    for child in node.children:
        placed_col = child.columns[-1]
        x, y = placed_col.x, placed_col.y
        heatmap[y, x] += child.visits
        _accumulate_visits(child, heatmap)
