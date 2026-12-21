from enum import StrEnum
from typing import Any

from alphaslab.models.base import BaseActorCritic
from alphaslab.models.unet import UNetActorCritic


class ModelType(StrEnum):
    UNET = "unet"


_MODEL_REGISTRY: dict[str, type[BaseActorCritic]] = {
    ModelType.UNET.value: UNetActorCritic,
}


def register_model(name: str, model_cls: type[BaseActorCritic]) -> None:
    """Register a custom actor-critic class under `name` (case-insensitive)."""
    if not (isinstance(model_cls, type) and issubclass(model_cls, BaseActorCritic)):
        raise TypeError(f"{model_cls!r} must be a subclass of BaseActorCritic")
    _MODEL_REGISTRY[name.lower()] = model_cls


def get_model(model: ModelType | str, **kwargs: Any) -> BaseActorCritic:
    """Instantiate a registered actor-critic network by name."""
    key = model.value if isinstance(model, ModelType) else model.lower()
    model_cls = _MODEL_REGISTRY.get(key)
    if model_cls is None:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        raise ValueError(f"Unknown model {model!r}. Available models: {available}")
    return model_cls(**kwargs)


__all__ = [
    "BaseActorCritic",
    "ModelType",
    "UNetActorCritic",
    "get_model",
    "register_model",
]
