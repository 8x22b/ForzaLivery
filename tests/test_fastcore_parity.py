from __future__ import annotations

import numpy as np
import pytest

from fd6.shapegen.engine import Engine, EngineConfig
from fd6.shapegen.fastcore_loader import load_fastcore
from fd6.shapegen.profile import Profile
from fd6.shapegen.scoring import precompute_canvas_error, score_shape
from fd6.shapegen.shapes import (
    Circle,
    Ellipse,
    GradientSquare,
    GradientTriangle,
    Rectangle,
    RotatedEllipse,
    RotatedRectangle,
    Triangle,
)


def _make_target(size: int = 48) -> np.ndarray:
    arr = np.full((size, size, 3), 210, dtype=np.uint8)
    arr[8:40, 10:38] = (25, 80, 235)
    arr[18:30, 18:30] = (230, 60, 40)
    return arr


def _make_core(target: np.ndarray, alpha_mask: np.ndarray | None = None):
    module = load_fastcore()
    if alpha_mask is not None:
        mask3 = (alpha_mask > 0)[:, :, None]
        masked_target = target.astype(np.uint8) * mask3.astype(np.uint8)
        initial = np.full(target.shape, 40, dtype=np.uint8)
        alpha_bytes = alpha_mask.astype(np.uint8).tobytes()
    else:
        masked_target = target.astype(np.uint8)
        avg = masked_target.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        initial = np.tile(avg, (target.shape[0], target.shape[1], 1)).astype(np.uint8)
        alpha_bytes = None
    core = module.FastCoreEngine(
        masked_target.tobytes(),
        target.shape[1],
        target.shape[0],
        initial.tobytes(),
        1,
        alpha_bytes,
    )
    return core, masked_target, initial


@pytest.mark.parametrize(
    "shape",
    [
        Circle(color=(0, 0, 0, 128), x=18.0, y=20.0, r=6.0),
        Ellipse(color=(0, 0, 0, 128), x=24.0, y=18.0, rx=8.0, ry=5.0),
        RotatedEllipse(color=(0, 0, 0, 128), x=24.0, y=22.0, rx=8.0, ry=4.0, angle=30.0),
        Rectangle(color=(0, 0, 0, 128), x=18.0, y=18.0, hw=6.0, hh=4.0),
        RotatedRectangle(color=(0, 0, 0, 128), x=30.0, y=26.0, hw=7.0, hh=3.0, angle=25.0),
        Triangle(color=(0, 0, 0, 128), x1=10.0, y1=12.0, x2=22.0, y2=14.0, x3=16.0, y3=28.0),
        GradientSquare(color=(0, 0, 0, 255), x=20.0, y=24.0, hw=8.0, hh=7.0, angle=15.0),
        GradientTriangle(color=(0, 0, 0, 255), x=24.0, y=20.0, hw=9.0, hh=6.0, angle=35.0),
    ],
)
def test_fastcore_matches_legacy_scoring(shape):
    target = _make_target()
    core, masked_target, initial = _make_core(target)
    full_sq, norm = precompute_canvas_error(initial, masked_target, None)
    legacy_rms, legacy_color = score_shape(
        shape,
        initial,
        masked_target,
        None,
        canvas_full_sq=full_sq,
        canvas_norm=norm,
    )
    native = core.evaluate_shape(shape.to_json())

    legacy_sq = legacy_rms**2 * norm
    legacy_improvement = full_sq - legacy_sq
    assert native["rms"] == pytest.approx(legacy_rms, rel=5e-4, abs=1e-3)
    assert native["improvement"] == pytest.approx(legacy_improvement, rel=3e-3, abs=4000.0)
    assert native["pixel_count"] > 0
    for native_chan, legacy_chan in zip(native["color"], legacy_color):
        assert native_chan == pytest.approx(legacy_chan, abs=1)


def test_fastcore_rejects_shape_that_bleeds_outside_sticker_mask():
    target = _make_target(32)
    alpha_mask = np.zeros((32, 32), dtype=np.uint8)
    alpha_mask[:, :16] = 255
    core, _masked_target, _initial = _make_core(target, alpha_mask=alpha_mask)
    shape = Circle(color=(0, 0, 0, 128), x=15.0, y=16.0, r=8.0)
    with pytest.raises(ValueError):
        core.evaluate_shape(shape.to_json())


def test_fastcore_line_search_exports_forza_rectangle():
    target = np.full((40, 40, 3), 230, dtype=np.uint8)
    target[19:21, 5:35] = 10
    core, _masked_target, _initial = _make_core(target)

    record = core.step(["line"], 80, 20, 123, 12, 0.95, True, 1.0, 0.0, [128, 255])

    assert record is not None
    assert record["type"] == "rotated_rectangle"
    assert record["hh"] <= 8.0
    assert record["color"][3] in (128, 255)


def test_engine_stops_early_when_residual_is_saturated():
    target = np.full((24, 24, 3), 64, dtype=np.uint8)
    profile = Profile(
        name="saturated",
        compute_backend="cpu",
        stop_at=100,
        random_samples=20,
        mutated_samples=10,
        preview_every=10,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["circle", "ellipse", "triangle"],
    )
    engine = Engine(target, EngineConfig(profile=profile, seed=7))
    done = None
    for event in engine.run():
        if event.kind == "done":
            done = event
    assert done is not None
    assert done.message
    assert len(engine.shapes) == 0
