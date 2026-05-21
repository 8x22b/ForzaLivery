from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = REPO_ROOT / "native" / "fd6_fastcore"


def built_module_path() -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        suffix = ".pyd" if sys.platform == "win32" else ".so"
    return REPO_ROOT / "fd6" / f"_fd6_fastcore{suffix}"


def _find_cargo_artifact(mode: str) -> Path:
    out_dir = CRATE_DIR / "target" / mode
    patterns = (
        "_fd6_fastcore*.dll",
        "_fd6_fastcore*.pyd",
        "lib_fd6_fastcore*.so",
        "lib_fd6_fastcore*.dylib",
    )
    for pattern in patterns:
        matches = sorted(out_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find built fastcore artifact in {out_dir}")


def _cleanup_old_artifacts(destination: Path) -> None:
    for candidate in destination.parent.glob("_fd6_fastcore*"):
        if candidate == destination:
            continue
        if candidate.is_file():
            candidate.unlink()


def _latest_source_mtime() -> float:
    latest = 0.0
    for path in CRATE_DIR.rglob("*"):
        if path.is_file():
            latest = max(latest, path.stat().st_mtime)
    return latest


def build_fastcore(*, release: bool = True, if_missing: bool = False) -> Path:
    destination = built_module_path()
    if if_missing and destination.exists() and destination.stat().st_mtime >= _latest_source_mtime():
        return destination

    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        str(CRATE_DIR / "Cargo.toml"),
    ]
    if release:
        cmd.append("--release")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    artifact = _find_cargo_artifact("release" if release else "debug")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _cleanup_old_artifacts(destination)
    shutil.copy2(artifact, destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the FD6 native fastcore extension.")
    parser.add_argument("--release", action="store_true", help="build the optimized release artifact")
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="skip cargo build when the extension is already present",
    )
    args = parser.parse_args(argv)

    path = build_fastcore(release=args.release, if_missing=args.if_missing)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
