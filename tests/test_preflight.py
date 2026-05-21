from __future__ import annotations

import pytest

from fd6 import preflight


def test_missing_modules_reports_only_unavailable(monkeypatch: pytest.MonkeyPatch):
    missing = {"PySide6.QtMultimedia", "PySide6.QtWebEngineCore"}

    def fake_import(name: str):
        if name in missing:
            raise ModuleNotFoundError(name)
        return object()

    monkeypatch.setattr(preflight.importlib, "import_module", fake_import)
    result = preflight.missing_modules(
        ["PySide6", "PySide6.QtMultimedia", "PySide6.QtWebEngineCore", "PySide6.QtWidgets"]
    )
    assert result == ["PySide6.QtMultimedia", "PySide6.QtWebEngineCore"]


def test_ensure_modules_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(preflight, "missing_modules", lambda modules: ["PySide6", "PySide6.QtCore"])
    with pytest.raises(RuntimeError) as excinfo:
        preflight.ensure_modules(preflight.RUNTIME_MODULES, context="running FD6")
    message = str(excinfo.value)
    assert "running FD6" in message
    assert "PySide6, PySide6.QtCore" in message
    assert "requirements.txt" in message


def test_main_uses_build_module_set(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, object] = {}

    def fake_ensure(modules, *, context):
        seen["modules"] = tuple(modules)
        seen["context"] = context

    monkeypatch.setattr(preflight, "ensure_modules", fake_ensure)
    assert preflight.main(["--build"]) == 0
    assert seen["modules"] == preflight.BUILD_MODULES
    assert seen["context"] == "building FD6.exe"


def test_main_uses_runtime_module_set(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, object] = {}

    def fake_ensure(modules, *, context):
        seen["modules"] = tuple(modules)
        seen["context"] = context

    monkeypatch.setattr(preflight, "ensure_modules", fake_ensure)
    assert preflight.main([]) == 0
    assert seen["modules"] == preflight.RUNTIME_MODULES
    assert seen["context"] == "running FD6"
