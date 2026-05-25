from __future__ import annotations

import numpy as np
import pytest

from fd6.shapegen.engine import Engine, EngineConfig
from fd6.shapegen.fastcore_loader import load_fastcore
from fd6.shapegen.profile import Profile


def _make_target(size: int = 32) -> np.ndarray:
    arr = np.full((size, size, 3), 220, dtype=np.uint8)
    arr[10:24, 8:22] = (30, 60, 230)
    return arr


def _run_engine(
    profile: Profile,
    target: np.ndarray | None = None,
    alpha_mask: np.ndarray | None = None,
    seed: int = 123,
) -> tuple[Engine, object]:
    engine_target = target if target is not None else _make_target()
    engine = Engine(engine_target, EngineConfig(profile=profile, seed=seed), alpha_mask)
    done = None
    for event in engine.run():
        if event.kind == "done":
            done = event
    assert done is not None
    return engine, done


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
    engine, done = _run_engine(profile)
    assert engine.backend in {"cpu", "gpu"}
    assert len(engine.shapes) <= profile.stop_at
    assert done.rms <= engine.start_rms


def test_gpu_backend_matches_cpu_rms_on_deterministic_target() -> None:
    cpu_profile = Profile(
        name="cpu-check",
        compute_backend="cpu",
        stop_at=6,
        random_samples=24,
        mutated_samples=8,
        preview_every=6,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["rotated_ellipse", "circle", "triangle"],
    )
    gpu_profile = Profile(
        name="gpu-check",
        compute_backend="gpu",
        stop_at=6,
        random_samples=24,
        mutated_samples=8,
        preview_every=6,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["rotated_ellipse", "circle", "triangle"],
    )
    target = _make_target(40)

    cpu_engine, cpu_done = _run_engine(cpu_profile, target=target)
    gpu_engine, gpu_done = _run_engine(gpu_profile, target=target)

    assert gpu_engine.backend in {"cpu", "gpu"}
    assert len(cpu_engine.shapes) == len(gpu_engine.shapes)
    assert gpu_done.rms == pytest.approx(cpu_done.rms, abs=1e-6)


def test_gpu_backend_matches_cpu_with_edge_purity_penalty() -> None:
    cpu_profile = Profile(
        name="cpu-edge-purity",
        compute_backend="cpu",
        stop_at=6,
        random_samples=24,
        mutated_samples=8,
        preview_every=6,
        save_at=[],
        save_every=0,
        max_threads=1,
        edge_purity_penalty=1.1,
        shape_types=["rotated_rectangle", "triangle"],
    )
    gpu_profile = Profile(
        name="gpu-edge-purity",
        compute_backend="gpu",
        stop_at=6,
        random_samples=24,
        mutated_samples=8,
        preview_every=6,
        save_at=[],
        save_every=0,
        max_threads=1,
        edge_purity_penalty=1.1,
        shape_types=["rotated_rectangle", "triangle"],
    )
    target = _make_target(40)

    cpu_engine, cpu_done = _run_engine(cpu_profile, target=target)
    gpu_engine, gpu_done = _run_engine(gpu_profile, target=target)

    assert gpu_engine.backend in {"cpu", "gpu"}
    assert len(cpu_engine.shapes) == len(gpu_engine.shapes)
    assert gpu_done.rms == pytest.approx(cpu_done.rms, abs=1e-6)


def test_gpu_backend_handles_alpha_mask_generation() -> None:
    target = _make_target(48)
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[8:40, 12:36] = 255
    profile = Profile(
        name="gpu-sticker",
        compute_backend="gpu",
        stop_at=5,
        random_samples=30,
        mutated_samples=10,
        preview_every=5,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["rotated_ellipse", "circle", "triangle"],
    )

    engine, done = _run_engine(profile, target=target, alpha_mask=mask)

    assert engine.backend in {"cpu", "gpu"}
    assert len(engine.shapes) <= profile.stop_at
    assert done.rms <= engine.start_rms


def test_gpu_backend_handles_variable_alpha_line_search() -> None:
    target = np.full((40, 40, 3), 230, dtype=np.uint8)
    target[19:21, 5:35] = 5
    profile = Profile(
        name="gpu-lines",
        compute_backend="gpu",
        stop_at=3,
        random_samples=80,
        mutated_samples=20,
        alpha_values=[96, 255],
        detail_phases=True,
        detail_boost=1.2,
        local_refine_samples=12,
        overpaint_penalty=2.2,
        preview_every=3,
        save_at=[],
        save_every=0,
        max_threads=1,
        shape_types=["line"],
    )

    engine, done = _run_engine(profile, target=target)

    assert engine.backend in {"cpu", "gpu"}
    assert done.rms <= engine.start_rms
    assert engine.shapes
    assert {shape.color[3] for shape in engine.shapes}.issubset({96, 255})
    assert {shape.type_name for shape in engine.shapes} == {"rotated_rectangle"}


def test_gpu_backend_handles_gradient_shapes_generation() -> None:
    target = np.full((40, 40, 3), 30, dtype=np.uint8)
    target[8:32, 10:30] = np.linspace(
        np.array([220, 220, 220], dtype=np.float32),
        np.array([40, 40, 40], dtype=np.float32),
        24,
        dtype=np.float32,
    )[:, None, :]
    profile = Profile(
        name="gpu-gradients",
        compute_backend="gpu",
        stop_at=4,
        random_samples=24,
        mutated_samples=8,
        preview_every=4,
        save_at=[],
        save_every=0,
        max_threads=1,
        alpha_values=[96, 160, 255],
        shape_types=["gradient_square", "gradient_triangle"],
    )

    engine, done = _run_engine(profile, target=target)

    assert engine.backend in {"cpu", "gpu"}
    assert done.rms <= engine.start_rms
    assert engine.shapes
    assert {shape.color[3] for shape in engine.shapes} == {255}
    assert {shape.type_name for shape in engine.shapes}.issubset(
        {"gradient_square", "gradient_triangle"}
    )
