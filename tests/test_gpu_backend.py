from __future__ import annotations

import numpy as np

from fd6.shapegen.engine import Engine, EngineConfig
from fd6.shapegen.fastcore_loader import load_fastcore
from fd6.shapegen.profile import Profile


def _make_target(size: int = 32) -> np.ndarray:
    arr = np.full((size, size, 3), 220, dtype=np.uint8)
    arr[10:24, 8:22] = (30, 60, 230)
    return arr


def test_fastcore_cpu_backend_name_is_stable() -> None:
    module = load_fastcore()
    target = _make_target()
    avg = target.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    initial = np.tile(avg, (target.shape[0], target.shape[1], 1)).astype(np.uint8)
    core = module.FastCoreEngine(
        target.tobytes(),
        target.shape[1],
        target.shape[0],
        initial.tobytes(),
        1,
        None,
        "cpu",
    )
    assert core.backend_name() == "cpu"


def test_engine_runs_with_gpu_backend_request() -> None:
    target = _make_target()
    profile = Profile(
        name="gpu-proto",
        compute_backend="gpu",
        stop_at=4,
        random_samples=20,
        mutated_samples=6,
        preview_every=4,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["rotated_ellipse", "circle", "triangle"],
    )
    engine = Engine(target, EngineConfig(profile=profile, seed=123))
    assert engine.backend in {"cpu", "gpu"}
    done = None
    for event in engine.run():
        if event.kind == "done":
            done = event
    assert done is not None
    assert len(engine.shapes) <= profile.stop_at
