from abc import ABC, abstractmethod

from torch import Tensor, nn

from alphaslab.env.vectorised_env import EnvObs


class BaseActorCritic(nn.Module, ABC):
    """CleanRL-compatible abstract base class for AlphaSlab actor-critic networks."""

    @abstractmethod
    def get_value(self, obs: EnvObs) -> Tensor:
        """Return state-value estimates `V(s)` of shape `(B,)`."""

    @abstractmethod
    def get_action_and_value(
        self,
        obs: EnvObs,
        action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample (or evaluate) masked spatial actions and return `(action, log_prob, entropy, value)`."""
