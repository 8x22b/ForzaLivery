from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence


RUNTIME_MODULES: tuple[str, ...] = (
    "numpy",
    "numpy._core._exceptions",
    "PySide6",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
)

BUILD_MODULES: tuple[str, ...] = RUNTIME_MODULES + (
    "PySide6.QtPrintSupport",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
)


def missing_modules(modules: Sequence[str]) -> list[str]:
    missing: list[str] = []
    for module in modules:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError:
            missing.append(module)
    return missing


def ensure_modules(modules: Sequence[str], *, context: str) -> None:
    missing = missing_modules(modules)
    if not missing:
        return
    joined = ", ".join(missing)
    raise RuntimeError(
        f"Missing required Python modules for {context}: {joined}. "
        "Install project dependencies with `python -m pip install -r requirements.txt`."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate FD6 runtime/build Python dependencies.")
    parser.add_argument(
        "--build",
        action="store_true",
        help="check the full module set required for packaging FD6.exe",
    )
    args = parser.parse_args(argv)

    if args.build:
        ensure_modules(BUILD_MODULES, context="building FD6.exe")
    else:
        ensure_modules(RUNTIME_MODULES, context="running FD6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
