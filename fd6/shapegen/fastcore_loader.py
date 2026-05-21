from __future__ import annotations

import importlib


def _build_hint() -> str:
    return "Build it with `python -m fd6.build_fastcore --release` before generating shapes."


def load_fastcore():
    """Load the native fastcore extension or raise a clear diagnostic."""

    try:
        return importlib.import_module("fd6._fd6_fastcore")
    except ImportError as exc:  # pragma: no cover - exercised in manual/dev flows
        raise RuntimeError(
            "FD6 fastcore is not built or failed to load. "
            f"{_build_hint()} Original error: {exc}"
        ) from exc
