from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from fd6.gui.settings_panel import SettingsPanel


def test_add_white_background_is_off_by_default() -> None:
    app = QApplication.instance() or QApplication([])
    panel = SettingsPanel()
    try:
        assert panel.sticker_mode_cb.isChecked() is False
    finally:
        panel.deleteLater()
        app.processEvents()


def test_gpu_backend_is_selected_by_default() -> None:
    app = QApplication.instance() or QApplication([])
    panel = SettingsPanel()
    try:
        assert panel.build_profile().compute_backend == "gpu"
    finally:
        panel.deleteLater()
        app.processEvents()
