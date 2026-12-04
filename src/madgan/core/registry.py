"""Open decorator-based component registries."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")


class Registry:
    """Named registry mapping string identifiers to classes or builder callables."""

    def __init__(self, name: str) -> None:
        self.name = str(name)
        self._items: dict[str, Any] = {}

    def register(self, name: str, *, override: bool = False) -> Callable[[T], T]:
        """Register a class or factory function under ``name``."""
        key = str(name)

        def _decorator(obj: T) -> T:
            if not override and key in self._items:
                raise ValueError(
                    f"Duplicate entry {key!r} in registry {self.name!r}. "
                    "Pass override=True to replace."
                )
            self._items[key] = obj
            return obj

        return _decorator

    def get(self, name: str) -> Any:
        """Retrieve the registered target for ``name``."""
        key = str(name)
        if key not in self._items:
            raise KeyError(
                f"Unknown {self.name} {key!r}. Available: {self.list()}"
            )
        return self._items[key]

    def build(self, cfg_or_name: str | dict[str, Any], **kwargs: Any) -> Any:
        """Instantiate a registered item from a string name or config dict with ``'type'``."""
        if isinstance(cfg_or_name, str):
            target = self.get(cfg_or_name)
            return target(**kwargs)
        if isinstance(cfg_or_name, dict):
            if "type" not in cfg_or_name:
                raise KeyError(f"Config dict for {self.name!r} registry must include 'type'.")
            params = {k: v for k, v in cfg_or_name.items() if k != "type"}
            params.update(kwargs)
            target = self.get(str(cfg_or_name["type"]))
            return target(**params)
        raise TypeError(
            f"Registry.build expects str or dict, got {type(cfg_or_name).__name__}"
        )

    def list(self) -> list[str]:
        return sorted(self._items.keys())

    def keys(self) -> list[str]:
        return self.list()

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._items

    def __getitem__(self, name: str) -> Any:
        return self.get(name)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Registry(name={self.name!r}, items={self.list()})"


MODELS = Registry("models")
HEADS = Registry("heads")
LOSSES = Registry("losses")
OPTIMIZERS = Registry("optimizers")
SCHEDULERS = Registry("schedulers")
METRICS = Registry("metrics")
CALLBACKS = Registry("callbacks")

__all__ = [
    "CALLBACKS",
    "HEADS",
    "LOSSES",
    "METRICS",
    "MODELS",
    "OPTIMIZERS",
    "Registry",
    "SCHEDULERS",
]
