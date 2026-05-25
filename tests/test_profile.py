from __future__ import annotations

import pytest

from fd6.shapegen.profile import Profile, list_bundled_profiles, load_profile, load_profile_from_file


def test_profile_roundtrip_preserves_compute_backend() -> None:
    profile = Profile(
        name="gpu",
        compute_backend="gpu",
        stop_at=42,
        shape_types=["circle"],
        alpha_values=[96, 180, 255],
        detail_phases=True,
        detail_boost=1.4,
        layer_ordering="anime",
        local_refine_samples=120,
        overpaint_penalty=2.5,
        edge_purity_penalty=1.3,
    )
    loaded = load_profile("gpu", profile.to_ini())
    assert loaded.compute_backend == "gpu"
    assert loaded.stop_at == 42
    assert loaded.shape_types == ["circle"]
    assert loaded.alpha_values == [96, 180, 255]
    assert loaded.detail_phases is True
    assert loaded.detail_boost == 1.4
    assert loaded.layer_ordering == "anime"
    assert loaded.local_refine_samples == 120
    assert loaded.overpaint_penalty == 2.5
    assert loaded.edge_purity_penalty == 1.3


def test_load_profile_rejects_unknown_compute_backend() -> None:
    with pytest.raises(ValueError):
        load_profile("bad", "[profile]\ncomputeBackend=magic\n")


def test_load_profile_normalizes_auto_backend_to_cpu() -> None:
    loaded = load_profile("legacy", "[profile]\ncomputeBackend=auto\n")
    assert loaded.compute_backend == "cpu"


def test_load_profile_defaults_to_gpu_backend() -> None:
    loaded = load_profile("minimal", "[profile]\nstopAt=1500\n")

    assert loaded.compute_backend == "gpu"
    assert loaded.alpha_values == [128]
    assert loaded.detail_phases is False
    assert loaded.detail_boost == 0.0
    assert loaded.layer_ordering == "none"
    assert loaded.local_refine_samples == 0
    assert loaded.overpaint_penalty == 1.0
    assert loaded.edge_purity_penalty == 0.0


def test_load_profile_rejects_invalid_alpha_values() -> None:
    with pytest.raises(ValueError):
        load_profile("bad-alpha", "[profile]\nalphaValues=0,128\n")


def test_load_profile_rejects_unknown_layer_ordering() -> None:
    with pytest.raises(ValueError):
        load_profile("bad-layering", "[profile]\nlayerOrdering=depth_magic\n")


def test_bundled_1500_quality_presets_load() -> None:
    presets = {
        path.stem: load_profile_from_file(path)
        for path in list_bundled_profiles()
        if path.stem.startswith("1500_")
    }

    assert set(presets) == {
        "1500_anime_quality",
        "1500_logo_clean",
        "1500_photo_quality",
        "1500_sharp_detail",
    }
    assert all(profile.stop_at == 1500 for profile in presets.values())
    assert all(profile.compute_backend == "gpu" for profile in presets.values())
    assert all(profile.random_samples >= 3500 for profile in presets.values())
    assert all(profile.mutated_samples >= 800 for profile in presets.values())
    assert presets["1500_photo_quality"].shape_types == [
        "rotated_ellipse",
        "ellipse",
        "circle",
    ]
    assert presets["1500_anime_quality"].random_samples >= 10000
    assert presets["1500_anime_quality"].mutated_samples >= 2500
    assert presets["1500_anime_quality"].preview_every >= 10
    assert presets["1500_anime_quality"].alpha_values == [128, 180, 220, 255]
    assert presets["1500_anime_quality"].detail_phases is True
    assert 1.0 <= presets["1500_anime_quality"].detail_boost <= 1.8
    assert presets["1500_anime_quality"].layer_ordering == "none"
    assert presets["1500_anime_quality"].local_refine_samples >= 800
    assert 1.0 < presets["1500_anime_quality"].overpaint_penalty <= 2.0
    assert presets["1500_anime_quality"].edge_purity_penalty > 0.0
    assert presets["1500_anime_quality"].shape_types.count("line") >= 2
    assert {"rotated_ellipse", "rotated_rectangle", "line"}.issubset(
        presets["1500_anime_quality"].shape_types
    )
    assert "triangle" in presets["1500_anime_quality"].shape_types
    assert "circle" not in presets["1500_anime_quality"].shape_types
    assert "ellipse" not in presets["1500_anime_quality"].shape_types
    assert "rotated_rectangle" in presets["1500_sharp_detail"].shape_types
    assert "triangle" in presets["1500_sharp_detail"].shape_types
    assert "triangle" in presets["1500_logo_clean"].shape_types
    allowed_forza_shape_types = {
        "rotated_rectangle",
        "rectangle",
        "line",
        "triangle",
        "rotated_ellipse",
        "ellipse",
        "circle",
    }
    for profile in presets.values():
        assert set(profile.shape_types).issubset(allowed_forza_shape_types)
