from __future__ import annotations

import numpy as np
from PIL import Image

from fd6.shapegen.engine_types import EngineEvent
from fd6.shapegen.profile import Profile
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
    assert previews and previews[0].shape == (2, 2, 4)
    preview_path = output_dir / "source.png"
    assert preview_path.exists()
    saved = Image.open(preview_path)
    assert saved.mode == "RGBA"
    assert saved.size == (2, 2)
