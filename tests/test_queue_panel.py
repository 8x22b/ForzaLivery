from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from fd6.gui.queue_panel import QueuePanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_queue_clear_keeps_running_item() -> None:
    app = _app()
    panel = QueuePanel()
    try:
        running = Path("running.png")
        queued = Path("queued.png")
        done = Path("done.png")
        panel.add(running)
        panel.add(queued)
        panel.add(done)
        panel.set_status(running, "running")
        panel.set_status(done, "done")

        panel.clear(keep_running=True)

        assert [item.path for item in panel._items] == [running]
        assert panel.list.count() == 1
    finally:
        panel.deleteLater()
        app.processEvents()


def test_queue_requeue_reuses_existing_done_item() -> None:
    app = _app()
    panel = QueuePanel()
    try:
        path = Path("image.png")
        panel.add(path)
        panel.set_status(path, "done")

        assert panel.requeue(path) is True

        assert panel.pop_next_queued() == path
        assert len(panel._items) == 1
    finally:
        panel.deleteLater()
        app.processEvents()
