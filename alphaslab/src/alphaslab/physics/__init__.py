from enum import StrEnum
from typing import Any

from alphaslab.physics.base_engine import BaseEngine
from alphaslab.physics.voronoi_simulator import VoronoiEngine


class EngineType(StrEnum):
    VORONOI = "voronoi"


_ENGINE_REGISTRY: dict[EngineType, type[BaseEngine]] = {
    EngineType.VORONOI: VoronoiEngine,
}


def get_physics_engine(engine: EngineType | str, **kwargs: Any) -> BaseEngine:
    """Instantiate a physics engine by name."""
    try:
        key = EngineType(engine.lower()) if isinstance(engine, str) else engine
        engine_cls = _ENGINE_REGISTRY[key]
    except (ValueError, KeyError) as exc:
        available = ", ".join(e.value for e in _ENGINE_REGISTRY)
        raise ValueError(
            f"Unknown physics engine {engine!r}. Available engines: {available}"
        ) from exc

    return engine_cls(**kwargs)


__all__ = [
    "BaseEngine",
    "EngineType",
    "VoronoiEngine",
    "get_physics_engine",
]
