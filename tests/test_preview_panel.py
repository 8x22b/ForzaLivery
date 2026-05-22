from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from fd6.gui.preview_panel import PreviewPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_preview_progress_shows_eta(monkeypatch) -> None:
    app = _app()
    panel = PreviewPanel()
    try:
        panel._progress_started_at = 100.0
        monkeypatch.setattr("fd6.gui.preview_panel.time.monotonic", lambda: 130.0)

        panel.on_progress(10, 40, 2.5)

        assert panel.progress.value() == 25
        assert "ETA 1m 30s" in panel.status_label.text()
    finally:
        panel.deleteLater()
        app.processEvents()


def test_eta_format_handles_hours() -> None:
    assert PreviewPanel._format_eta(3661) == "1h 01m"


def test_preview_eta_uses_slower_recent_speed(monkeypatch) -> None:
    app = _app()
    panel = PreviewPanel()
    try:
        panel._progress_started_at = 100.0
        panel._progress_samples = [(100.0, 0), (110.0, 20)]
        monkeypatch.setattr("fd6.gui.preview_panel.time.monotonic", lambda: 130.0)

        panel.on_progress(30, 60, 2.5)

        assert "ETA 1m 00s" in panel.status_label.text()
    finally:
        panel.deleteLater()
        app.processEvents()
