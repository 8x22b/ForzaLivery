from __future__ import annotations

import pytest

from fd6.shapegen.profile import Profile, load_profile


def test_profile_roundtrip_preserves_compute_backend() -> None:
    profile = Profile(name="gpu", compute_backend="gpu", stop_at=42, shape_types=["circle"])
    loaded = load_profile("gpu", profile.to_ini())
    assert loaded.compute_backend == "gpu"
    assert loaded.stop_at == 42
    assert loaded.shape_types == ["circle"]


def test_load_profile_rejects_unknown_compute_backend() -> None:
    with pytest.raises(ValueError):
        load_profile("bad", "[profile]\ncomputeBackend=magic\n")


def test_load_profile_normalizes_auto_backend_to_cpu() -> None:
    loaded = load_profile("legacy", "[profile]\ncomputeBackend=auto\n")
    assert loaded.compute_backend == "cpu"
