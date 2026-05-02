from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from omegaconf import DictConfig, OmegaConf
from torch import nn

T = TypeVar("T")


@dataclass
class Registry:
    """Simple name -> factory registry used across models and datasets."""

    name: str
    _map: dict[str, Callable[..., Any]] = field(default_factory=dict)

    def register(self, name: str | None = None) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            key = name or cls.__name__
            if key in self._map:
                raise KeyError(f"{self.name}: duplicate registration for {key}")
            self._map[key] = cls
            return cls

        return deco

    def register_fn(self, key: str, fn: Callable[..., Any]) -> None:
        self._map[key] = fn

    def get(self, key: str) -> Callable[..., Any]:
        if key not in self._map:
            raise KeyError(f"{self.name}: unknown key {key}. Known: {sorted(self._map)}")
        return self._map[key]

    def build(self, key: str, *args: Any, **kwargs: Any) -> Any:
        return self.get(key)(*args, **kwargs)


MODEL_REGISTRY = Registry("models")


def build_model_from_cfg(cfg: DictConfig) -> nn.Module:
    """Instantiate a registered model from an OmegaConf node."""
    name = OmegaConf.select(cfg, "model.name") or "valuagent"
    cls = MODEL_REGISTRY.get(str(name))
    return cls(cfg)  # type: ignore[misc]
