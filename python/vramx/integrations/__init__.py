"""Third-party ecosystem integrations for VRAMX-AI."""

from __future__ import annotations

from typing import Any

__all__ = ["huggingface"]


def __getattr__(name: str) -> Any:
    if name == "huggingface":
        from . import huggingface

        return huggingface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
