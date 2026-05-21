from __future__ import annotations

from pathlib import Path

from fd6 import build_exe


def _value_after(args: list[str], flag: str) -> list[str]:
    values: list[str] = []
    for index, item in enumerate(args):
        if item == flag:
            values.append(args[index + 1])
    return values


def test_pyinstaller_args_include_numpy_core_collection() -> None:
    args = build_exe.pyinstaller_args()
    assert "numpy._core" in _value_after(args, "--collect-submodules")
    assert "numpy._core._exceptions" in _value_after(args, "--hidden-import")


def test_pyinstaller_args_keep_expected_entrypoint_and_name() -> None:
    args = build_exe.pyinstaller_args()
    assert build_exe.APP_NAME in _value_after(args, "--name")
    assert args[-1] == build_exe.ENTRYPOINT


def test_build_exe_runs_preflight_fastcore_and_pyinstaller(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(build_exe, "REPO_ROOT", tmp_path)

    def fake_ensure(modules, *, context):
        calls.append(("ensure", (tuple(modules), context)))

    def fake_build_fastcore(*, release: bool, if_missing: bool = False):
        calls.append(("fastcore", (release, if_missing)))
        return tmp_path / "_fd6_fastcore.pyd"

    def fake_run(command, *, cwd, check):
        calls.append(("subprocess", (tuple(command), cwd, check)))
        return None

    monkeypatch.setattr(build_exe, "ensure_modules", fake_ensure)
    monkeypatch.setattr(build_exe, "build_fastcore", fake_build_fastcore)
    monkeypatch.setattr(build_exe.subprocess, "run", fake_run)

    assert build_exe.build_exe() == 0
    assert calls[0] == ("ensure", (build_exe.BUILD_MODULES, "building FD6.exe"))
    assert calls[1] == ("fastcore", (True, False))
    command, cwd, check = calls[2][1]
    assert command[:3] == (build_exe.sys.executable, "-m", "PyInstaller")
    assert cwd == tmp_path
    assert check is True
