from enum import StrEnum
from typing import Any

from alphaslab.design_codes.base import (
    BaseDesignCode,
    DesignCapacities,
    TributaryLimits,
    VerificationResult,
)
from alphaslab.design_codes.eurocode2 import Eurocode2


class DesignCodeType(StrEnum):
    EC2 = "ec2"


_CODE_REGISTRY: dict[str, type[BaseDesignCode]] = {
    DesignCodeType.EC2.value: Eurocode2,
}


def register_design_code(name: str, code_cls: type[BaseDesignCode]) -> None:
    """Register a custom design code class under `name` (case-insensitive)."""
    if not (isinstance(code_cls, type) and issubclass(code_cls, BaseDesignCode)):
        raise TypeError(f"{code_cls!r} must be a subclass of BaseDesignCode")
    _CODE_REGISTRY[name.lower()] = code_cls


def get_design_code(code: DesignCodeType | str, **kwargs: Any) -> BaseDesignCode:
    """Instantiate a registered design code by name (case-insensitive)."""
    key = code.value if isinstance(code, DesignCodeType) else code.lower()
    code_cls = _CODE_REGISTRY.get(key)
    if code_cls is None:
        available = ", ".join(sorted(_CODE_REGISTRY))
        raise ValueError(f"Unknown design code {code!r}. Available codes: {available}")
    return code_cls(**kwargs)


__all__ = [
    "BaseDesignCode",
    "DesignCapacities",
    "DesignCodeType",
    "Eurocode2",
    "TributaryLimits",
    "VerificationResult",
    "get_design_code",
    "register_design_code",
]
