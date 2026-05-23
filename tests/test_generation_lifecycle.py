from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fd6.gui.main_window import MainWindow


class _FakeQueue:
    def __init__(self) -> None:
        self.added: list[Path] = []
        self.statuses: list[tuple[Path, str]] = []
        self.cleared: list[bool] = []
        self.requeued: list[Path] = []
        self.next_items: list[Path | None] = []

    def add(self, path: Path) -> None:
        self.added.append(path)

    def set_status(self, path: Path, status: str) -> None:
        self.statuses.append((path, status))

    def clear(self, *, keep_running: bool = True) -> None:
        self.cleared.append(keep_running)

    def pop_next_queued(self) -> Path | None:
        if self.next_items:
            return self.next_items.pop(0)
        return None

    def requeue(self, path: Path) -> bool:
        self.requeued.append(path)
        self.next_items.append(path)
        return True


class _FakePreview:
    def __init__(self) -> None:
        self.queued: tuple[Path, int] | None = None

    def set_queued_source(self, path: Path, queued_count: int = 1) -> None:
        self.queued = (path, queued_count)


class _FakeStatusBar:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def showMessage(self, message: str, *_args) -> None:
        self.messages.append(message)


class _FakeUpload:
    def __init__(self) -> None:
        self.ready: Path | None = None

    def mark_json_ready(self, path: Path) -> None:
        self.ready = path


def test_files_selected_only_queues_images() -> None:
    starts: list[bool] = []
    window = SimpleNamespace(
        queue=_FakeQueue(),
        preview=_FakePreview(),
        statusBar=lambda: _FakeStatusBar(),
        _start_next=lambda: starts.append(True),
    )
    paths = [Path("first.png"), Path("second.png")]

    MainWindow._on_files_selected(window, paths)

    assert window.queue.cleared == [True]
    assert window.queue.added == paths
    assert window.preview.queued == (paths[0], 2)
    assert window._last_source_path == paths[0]
    assert starts == []


def test_start_requeues_last_source_when_queue_is_empty() -> None:
    queue = _FakeQueue()
    source = Path("same-image.png")
    window = SimpleNamespace(
        queue=queue,
        _last_source_path=source,
    )

    assert MainWindow._take_next_generation_path(window) == source
    assert queue.requeued == [source]


def test_auto_start_does_not_requeue_last_source_when_queue_is_empty() -> None:
    queue = _FakeQueue()
    status = _FakeStatusBar()
    window = SimpleNamespace(
        _worker=None,
        queue=queue,
        _last_source_path=Path("same-image.png"),
        statusBar=lambda: status,
    )

    MainWindow._start_next(window, manual=False)

    assert queue.requeued == []
    assert status.messages == ["Nothing queued."]


def test_stopped_generation_does_not_start_next_item() -> None:
    starts: list[bool] = []
    current = Path("current.png")
    status = _FakeStatusBar()
    window = SimpleNamespace(
        _stop_requested=True,
        _current_path=current,
        queue=_FakeQueue(),
        upload=_FakeUpload(),
        statusBar=lambda: status,
        _teardown_thread=lambda: None,
        _start_next=lambda: starts.append(True),
    )

    MainWindow._on_finished(window, "current.json")

    assert window.queue.statuses == [(current, "stopped")]
    assert window.upload.ready == Path("current.json")
    assert starts == []
    assert window._stop_requested is False
