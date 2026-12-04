"""Keras-style config serialization and scikit-learn-style parameter inspection/cloning."""

from __future__ import annotations

import copy
import importlib
import inspect
from typing import Any, TypeVar

T = TypeVar("T")

_CLASS_TAG = "__madgan_class__"
_CONFIG_TAG = "config"


def _serialize_value(value: Any) -> Any:
    if isinstance(value, SerializableMixin):
        cls = type(value)
        return {
            _CLASS_TAG: f"{cls.__module__}.{cls.__qualname__}",
            _CONFIG_TAG: value.get_config(),
        }
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return copy.deepcopy(value)


def _import_class(qualpath: str) -> type[Any]:
    if "." not in qualpath:
        raise ImportError(f"Invalid serialized class path: {qualpath!r}")
    module_name, _, class_name = qualpath.rpartition(".")
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in class_name.split("."):
        obj = getattr(obj, part)
    return obj


def _deserialize_value(value: Any) -> Any:
    if isinstance(value, dict):
        if _CLASS_TAG in value and _CONFIG_TAG in value:
            cls = _import_class(str(value[_CLASS_TAG]))
            cfg = value[_CONFIG_TAG]
            if hasattr(cls, "from_config"):
                return cls.from_config(cfg)
            return cls(**_deserialize_value(cfg))
        return {k: _deserialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_value(item) for item in value]
    return copy.deepcopy(value)


class SerializableMixin:
    """Provides ``get_config``/``from_config`` and ``get_params``/``set_params``."""

    @classmethod
    def _init_param_names(cls) -> list[str]:
        sig = inspect.signature(cls.__init__)
        names: list[str] = []
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            names.append(name)
        return names

    def get_config(self) -> dict[str, Any]:
        """Return a JSON-serializable hyperparameter dictionary for this object."""
        config: dict[str, Any] = {}
        for name in self._init_param_names():
            if not hasattr(self, name):
                raise AttributeError(
                    f"{type(self).__name__} must store constructor parameter {name!r} as a public attribute."
                )
            config[name] = _serialize_value(getattr(self, name))
        return config

    @classmethod
    def from_config(cls: type[T], config: dict[str, Any]) -> T:
        """Reconstruct an instance from a ``get_config()`` dictionary."""
        kwargs = {k: _deserialize_value(v) for k, v in config.items()}
        return cls(**kwargs)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters (with ``sub__param`` keys when ``deep=True``)."""
        params: dict[str, Any] = {}
        for name in self._init_param_names():
            val = getattr(self, name)
            params[name] = val
            if deep and isinstance(val, SerializableMixin):
                for sub_key, sub_val in val.get_params(deep=True).items():
                    params[f"{name}__{sub_key}"] = sub_val
        return params

    def set_params(self, **params: Any) -> SerializableMixin:
        """Update constructor parameters (supporting ``sub__param`` delegation)."""
        if not params:
            return self
        valid_params = self.get_params(deep=False)
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            if "__" in key:
                sub_name, sub_param = key.split("__", 1)
                if sub_name not in valid_params:
                    raise ValueError(
                        f"Invalid parameter {key!r} for {type(self).__name__}."
                    )
                nested.setdefault(sub_name, {})[sub_param] = value
            else:
                if key not in valid_params:
                    raise ValueError(
                        f"Invalid parameter {key!r} for {type(self).__name__}. "
                        f"Valid parameters: {sorted(valid_params.keys())}"
                    )
                setattr(self, key, value)
        for sub_name, sub_params in nested.items():
            sub_obj = getattr(self, sub_name)
            if not isinstance(sub_obj, SerializableMixin):
                raise ValueError(
                    f"Cannot set nested parameter on non-serializable attribute {sub_name!r}."
                )
            sub_obj.set_params(**sub_params)
        return self


def clone(obj: T) -> T:
    """Return a fresh unfitted copy of a ``SerializableMixin`` (or deepcopy fallback)."""
    if isinstance(obj, SerializableMixin):
        return type(obj).from_config(copy.deepcopy(obj.get_config()))
    return copy.deepcopy(obj)


__all__ = ["SerializableMixin", "clone"]
