from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fd6.build_fastcore import build_fastcore
from fd6.preflight import BUILD_MODULES, ensure_modules


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "FD64FH6354221"
ENTRYPOINT = r"fd6\__main__.py"

DATA_FILES: tuple[tuple[str, str], ...] = (
    (r"fd6\settings\profiles", r"fd6\settings\profiles"),
    (r"fd6\inject\patterns", r"fd6\inject\patterns"),
    ("SplashScreen.mp4", "."),
    ("Song1OpenSource.mp3", "."),
    ("Song2OpenSource.mp3", "."),
    ("Song3OpenSource.mp3", "."),
    (r"tools\fd6_128.png", "tools"),
    ("AppIconTransparent.png", "."),
    ("BlossomParticle.png", "."),
    ("fonts", "fonts"),
    ("Pink.png", "."),
    ("Yellow.png", "."),
    ("Purple.png", "."),
    ("Green.png", "."),
    ("Blue.png", "."),
    ("Orange.png", "."),
)

HIDDEN_IMPORTS: tuple[str, ...] = (
    "fd6.gui.music",
    "fd6.gui.particles",
    "fd6.gui.fonts",
    "fd6.gui.image_search",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPrintSupport",
    "fd6.inject.cli",
    "fd6.inject.discovery",
    "fd6.inject.patterns_io",
    "fd6.inject.win_process",
    "fd6.inject.fh6_injector",
    "fd6.inject.game_profiles",
    "fd6.inject.rtti_locator",
    "fd6.gui.inject_worker",
    "fd6.gui.inject_dialog",
    "fd6.gui.splash",
    "fd6.gui.brand_banner",
    "fd6.gui.themes",
    "fd6._fd6_fastcore",
    "fd6.shapegen.render",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "numpy._core._exceptions",
)

COLLECT_SUBMODULES: tuple[str, ...] = (
    "PySide6.QtWebEngineCore",
    "numpy._core",
)

COLLECT_DATA: tuple[str, ...] = ("PySide6",)
COLLECT_BINARIES: tuple[str, ...] = ("PySide6",)


def pyinstaller_args() -> list[str]:
    args = [
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        r"tools\fd6.ico",
    ]
    for src, destination in DATA_FILES:
        args.extend(["--add-data", f"{src};{destination}"])
    for module in HIDDEN_IMPORTS:
        args.extend(["--hidden-import", module])
    for package in COLLECT_SUBMODULES:
        args.extend(["--collect-submodules", package])
    for package in COLLECT_DATA:
        args.extend(["--collect-data", package])
    for package in COLLECT_BINARIES:
        args.extend(["--collect-binaries", package])
    args.extend(["-p", ".", ENTRYPOINT])
    return args


def build_exe() -> int:
    ensure_modules(BUILD_MODULES, context="building FD6.exe")
    build_fastcore(release=True)
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", *pyinstaller_args()],
        cwd=REPO_ROOT,
        check=True,
    )
    return 0


def main() -> int:
    return build_exe()


if __name__ == "__main__":
    raise SystemExit(main())
