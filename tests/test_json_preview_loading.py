from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fd6.gui.main_window import MainWindow
from fd6.shapegen.shapes import Triangle


class _FakeStatusBar:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def showMessage(self, message: str, *_args) -> None:
        self.messages.append(message)


class _FakeSourceView:
    def __init__(self) -> None:
        self.cleared = 0

    def clear_image(self) -> None:
        self.cleared += 1


class _FakePreviewView:
    def __init__(self) -> None:
        self.images: list[np.ndarray] = []

    def set_numpy(self, image: np.ndarray) -> None:
        self.images.append(image)


class _FakeLabel:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = text


class _FakeProgress:
    def __init__(self) -> None:
        self.value = None

    def setValue(self, value: int) -> None:
        self.value = value


class _FakeToggle:
    def __init__(self, checked: bool) -> None:
        self._checked = checked

    def isChecked(self) -> bool:
        return self._checked


def test_json_preview_uses_forza_normalized_render(monkeypatch, tmp_path) -> None:
    shape = Triangle(color=(255, 0, 0, 255), x1=4, y1=3, x2=20, y2=7, x3=6, y3=22)
    doc = SimpleNamespace(
        image_size=(32, 32),
        sticker_mode=False,
        materialize_shapes=lambda: [shape],
    )
    captured = {}

    def _fake_render(shapes, width, height, **kwargs):
        captured["shapes"] = list(shapes)
        captured["width"] = width
        captured["height"] = height
        captured["kwargs"] = dict(kwargs)
        return np.zeros((height, width, 3), dtype=np.uint8)

    monkeypatch.setattr("fd6.io.exporter.load_json", lambda _path: doc)
    monkeypatch.setattr("fd6.inject.preview_render.render_forza_preview", _fake_render)

    status = _FakeStatusBar()
    window = SimpleNamespace(
        settings_panel=SimpleNamespace(sticker_mode_cb=_FakeToggle(True)),
        preview=SimpleNamespace(
            source_view=_FakeSourceView(),
            preview_view=_FakePreviewView(),
            status_label=_FakeLabel(),
            progress=_FakeProgress(),
        ),
        statusBar=lambda: status,
        _loaded_json_path=None,
    )

    json_path = tmp_path / "example.json"
    json_path.write_text("{}", encoding="utf-8")

    MainWindow._on_json_loaded_for_preview(window, json_path)

    assert captured["shapes"] == [shape]
    assert captured["width"] == 32
    assert captured["height"] == 32
    assert captured["kwargs"]["background"] == (255, 255, 255)
    assert captured["kwargs"]["transparent_bg"] is False
    assert window.preview.source_view.cleared == 1
    assert window.preview.preview_view.images
    assert window.preview.progress.value == 100
    assert window._loaded_json_path == json_path
