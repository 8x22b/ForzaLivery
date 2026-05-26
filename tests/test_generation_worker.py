from __future__ import annotations

import json

import numpy as np
from PIL import Image

from fd6.inject.preview_render import render_forza_preview
from fd6.shapegen.engine_types import EngineEvent
from fd6.shapegen.profile import Profile
from fd6.shapegen.shapes import RotatedRectangle, Triangle
from fd6.shapegen.worker import GenerationWorker


class _FakeEngine:
    def __init__(self, *_args, **_kwargs) -> None:
        self.shapes = []
        self.backend = "gpu"

    def request_stop(self) -> None:
        pass

    def run(self):
        canvas = np.zeros((2, 2, 4), dtype=np.uint8)
        canvas[:, :, 0] = 255
        canvas[:, :, 3] = 128
        yield EngineEvent(kind="done", shape_count=0, canvas=canvas)


def test_generation_worker_saves_final_png_preview(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "source.png"
    output_dir = tmp_path / "out"
    Image.new("RGB", (2, 2), (10, 20, 30)).save(image_path)
    monkeypatch.setattr("fd6.shapegen.worker.Engine", _FakeEngine)
    finished: list[str] = []
    previews: list[np.ndarray] = []
    backends: list[str] = []
    worker = GenerationWorker(
        image_path,
        Profile(name="test", stop_at=1, max_resolution=2),
        output_dir=output_dir,
    )
    worker.finished.connect(finished.append)
    worker.preview.connect(previews.append)
    worker.backend_ready.connect(backends.append)

    worker.run()

    assert finished == [str(output_dir / "source.json")]
    assert backends == ["gpu"]
    assert previews and previews[0].shape == (2, 2, 3)
    assert np.all(previews[0] == 255)
    preview_path = output_dir / "source.png"
    assert preview_path.exists()
    saved = Image.open(preview_path)
    assert saved.mode == "RGB"
    assert saved.size == (2, 2)


def test_generation_worker_applies_anime_layer_order_to_saved_json(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "source.png"
    output_dir = tmp_path / "out"
    Image.new("RGB", (8, 8), (40, 40, 40)).save(image_path)
    red = RotatedRectangle(color=(210, 10, 20, 220), x=4, y=4, hw=3, hh=1, angle=0)
    black = RotatedRectangle(color=(5, 5, 5, 255), x=4, y=4, hw=2, hh=1, angle=0)

    class _LayeredFakeEngine:
        backend = "gpu"

        def __init__(self, *_args, **_kwargs) -> None:
            self.shapes = [black, red]

        def request_stop(self) -> None:
            pass

        def run(self):
            canvas = np.zeros((8, 8, 3), dtype=np.uint8)
            yield EngineEvent(kind="done", shape_count=2, canvas=canvas)

    monkeypatch.setattr("fd6.shapegen.worker.Engine", _LayeredFakeEngine)
    worker = GenerationWorker(
        image_path,
        Profile(name="anime", stop_at=2, max_resolution=8, layer_ordering="anime"),
        output_dir=output_dir,
    )

    worker.run()

    data = json.loads((output_dir / "source.json").read_text(encoding="utf-8"))
    assert [shape["color"][:3] for shape in data["shapes"]] == [[210, 10, 20], [5, 5, 5]]


def test_generation_worker_final_preview_matches_exported_shapes(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "source.png"
    output_dir = tmp_path / "out"
    Image.new("RGB", (8, 8), (12, 18, 24)).save(image_path)
    shape = RotatedRectangle(color=(200, 120, 40, 255), x=4, y=4, hw=2, hh=1, angle=0)

    class _PreviewFakeEngine:
        backend = "gpu"

        def __init__(self, *_args, **_kwargs) -> None:
            self.shapes = [shape]

        def request_stop(self) -> None:
            pass

        def run(self):
            canvas = np.zeros((8, 8, 3), dtype=np.uint8)
            canvas[:, :, 1] = 255
            yield EngineEvent(kind="done", shape_count=1, canvas=canvas)

    monkeypatch.setattr("fd6.shapegen.worker.Engine", _PreviewFakeEngine)
    previews: list[np.ndarray] = []
    worker = GenerationWorker(
        image_path,
        Profile(name="test", stop_at=1, max_resolution=8),
        output_dir=output_dir,
    )
    worker.preview.connect(previews.append)

    worker.run()

    assert previews
    expected = render_forza_preview([shape], 8, 8, background=(255, 255, 255))
    np.testing.assert_array_equal(previews[-1], expected)


def test_generation_worker_final_preview_uses_transparent_render_for_stickers(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "source.png"
    output_dir = tmp_path / "out"
    Image.new("RGBA", (8, 8), (12, 18, 24, 0)).save(image_path)
    shape = RotatedRectangle(color=(50, 150, 220, 180), x=4, y=4, hw=2, hh=1, angle=0)

    class _StickerFakeEngine:
        backend = "gpu"

        def __init__(self, *_args, **_kwargs) -> None:
            self.shapes = [shape]

        def request_stop(self) -> None:
            pass

        def run(self):
            canvas = np.zeros((8, 8, 4), dtype=np.uint8)
            canvas[:, :, 0] = 255
            canvas[:, :, 3] = 255
            yield EngineEvent(kind="done", shape_count=1, canvas=canvas)

    monkeypatch.setattr("fd6.shapegen.worker.Engine", _StickerFakeEngine)
    previews: list[np.ndarray] = []
    worker = GenerationWorker(
        image_path,
        Profile(name="sticker", stop_at=1, max_resolution=8),
        output_dir=output_dir,
        sticker_mode=True,
    )
    worker.preview.connect(previews.append)

    worker.run()

    assert previews
    expected = render_forza_preview([shape], 8, 8, transparent_bg=True)
    np.testing.assert_array_equal(previews[-1], expected)


def test_generation_worker_final_preview_normalizes_triangle_for_forza(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / "source.png"
    output_dir = tmp_path / "out"
    Image.new("RGB", (32, 32), (12, 18, 24)).save(image_path)
    shape = Triangle(
        color=(200, 120, 40, 255),
        x1=6,
        y1=5,
        x2=24,
        y2=10,
        x3=8,
        y3=25,
    )

    class _TrianglePreviewFakeEngine:
        backend = "gpu"

        def __init__(self, *_args, **_kwargs) -> None:
            self.shapes = [shape]

        def request_stop(self) -> None:
            pass

        def run(self):
            canvas = np.zeros((32, 32, 3), dtype=np.uint8)
            yield EngineEvent(kind="done", shape_count=1, canvas=canvas)

    monkeypatch.setattr("fd6.shapegen.worker.Engine", _TrianglePreviewFakeEngine)
    previews: list[np.ndarray] = []
    worker = GenerationWorker(
        image_path,
        Profile(name="test", stop_at=1, max_resolution=32),
        output_dir=output_dir,
    )
    worker.preview.connect(previews.append)

    worker.run()

    assert previews
    expected = render_forza_preview([shape], 32, 32, background=(255, 255, 255))
    np.testing.assert_array_equal(previews[-1], expected)
