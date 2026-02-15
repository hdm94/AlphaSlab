from abc import ABC, abstractmethod

import numpy as np

from alphaslab.utils import Column


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, slab_mask: np.ndarray, columns: list[Column]) -> float:
        pass
