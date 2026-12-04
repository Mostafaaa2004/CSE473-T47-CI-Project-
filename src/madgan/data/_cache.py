"""Autoreload-safe in-memory session cache for loaded dataset archives."""

from __future__ import annotations

import sys
from typing import Any

_mod = sys.modules.get(__name__)
_SESSION_NPZ_CACHE: dict[tuple[str, int, int], dict[str, Any]] = (
    getattr(_mod, "_SESSION_NPZ_CACHE", {}) if _mod is not None else {}
)


def clear_session_cache() -> None:
    """Clear all cached in-RAM dataset archives."""
    _SESSION_NPZ_CACHE.clear()


__all__ = ["_SESSION_NPZ_CACHE", "clear_session_cache"]
