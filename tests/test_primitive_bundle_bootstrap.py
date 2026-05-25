from __future__ import annotations

import struct
from types import SimpleNamespace

from fd6.inject import fh6_injector
from fd6.inject.game_profiles import default_profile
from fd6.inject.primitive_bundles import PrimitiveBundle


def _ellipse_bundle(pointer_value: int = 0x8877665544332211) -> PrimitiveBundle:
    return PrimitiveBundle(
        family="ellipse",
        shape_id=102,
        fields=(
            (0x38, bytes.fromhex("0102030405060708")),
            (0x48, bytes.fromhex("1112131415161718")),
            (0x58, bytes([0x24])),
            (0x60, bytes.fromhex("2122232425262728")),
            (0x6C, bytes([0x42])),
            (0xA8, struct.pack("<Q", pointer_value)),
        ),
    )


def _gradient_square_bundle(pointer_value: int = 0x1122334455667788) -> PrimitiveBundle:
    return PrimitiveBundle(
        family="gradient_square",
        shape_id=213,
        fields=(
            (0x58, bytes([0x08])),
            (0x60, bytes.fromhex("2122232425262728")),
            (0x6C, bytes([0x03])),
            (0xA8, struct.pack("<Q", pointer_value)),
        ),
    )


def _triangle_bundle(pointer_value: int = 0x99AABBCCDDEEFF00) -> PrimitiveBundle:
    return PrimitiveBundle(
        family="triangle",
        shape_id=103,
        fields=(
            (0x38, bytes.fromhex("0102030405060708")),
            (0x48, bytes.fromhex("1112131415161718")),
            (0x58, bytes([0x08])),
            (0x60, bytes.fromhex("2122232425262728")),
            (0x6C, bytes([0x03])),
            (0xA8, struct.pack("<Q", pointer_value)),
        ),
    )


def test_resolve_primitive_bundles_uses_process_cache(monkeypatch) -> None:
    pid = 4242
    profile = default_profile()
    bundle = _ellipse_bundle()
    monkeypatch.setattr(
        fh6_injector,
        "_PRIMITIVE_BUNDLE_CACHE",
        {(pid, profile.key): {"ellipse": bundle}},
    )

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        SimpleNamespace(),
        pid,
        profile,
        [],
        {},
        ["rotated_ellipse"],
    )

    assert resolved["ellipse"] == bundle


def test_resolve_primitive_bundles_prefers_live_group_bundle_over_cache(monkeypatch) -> None:
    pid = 4343
    profile = default_profile()
    cached_bundle = _ellipse_bundle(pointer_value=0x1111111111111111)
    live_bundle = _ellipse_bundle(pointer_value=0x2222222222222222)
    monkeypatch.setattr(
        fh6_injector,
        "_PRIMITIVE_BUNDLE_CACHE",
        {(pid, profile.key): {"ellipse": cached_bundle}},
    )

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        SimpleNamespace(),
        pid,
        profile,
        [],
        {"ellipse": live_bundle},
        ["rotated_ellipse"],
    )

    assert resolved["ellipse"] == live_bundle


def test_resolve_primitive_bundles_uses_process_cache_for_gradient_square(monkeypatch) -> None:
    pid = 5252
    profile = default_profile()
    bundle = _gradient_square_bundle()
    monkeypatch.setattr(
        fh6_injector,
        "_PRIMITIVE_BUNDLE_CACHE",
        {(pid, profile.key): {"gradient_square": bundle}},
    )

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        SimpleNamespace(),
        pid,
        profile,
        [],
        {},
        ["gradient_square"],
    )

    assert resolved["gradient_square"] == bundle


def test_resolve_primitive_bundles_uses_process_cache_for_triangle(monkeypatch) -> None:
    pid = 6262
    profile = default_profile()
    bundle = _triangle_bundle()
    monkeypatch.setattr(
        fh6_injector,
        "_PRIMITIVE_BUNDLE_CACHE",
        {(pid, profile.key): {"triangle": bundle}},
    )

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        SimpleNamespace(),
        pid,
        profile,
        [],
        {},
        ["triangle"],
    )

    assert resolved["triangle"] == bundle


def test_cache_primitive_bundles_overwrites_older_family_snapshot(monkeypatch) -> None:
    pid = 7373
    profile = default_profile()
    old_bundle = _triangle_bundle(pointer_value=0x0101010101010101)
    new_bundle = _triangle_bundle(pointer_value=0x0202020202020202)
    monkeypatch.setattr(
        fh6_injector,
        "_PRIMITIVE_BUNDLE_CACHE",
        {(pid, profile.key): {"triangle": old_bundle}},
    )

    fh6_injector._cache_primitive_bundles(pid, profile, {"triangle": new_bundle})

    assert fh6_injector._PRIMITIVE_BUNDLE_CACHE[(pid, profile.key)]["triangle"] == new_bundle


def test_resolve_primitive_bundles_does_not_mutate_when_cache_missing(monkeypatch) -> None:
    profile = default_profile()
    monkeypatch.setattr(fh6_injector, "_PRIMITIVE_BUNDLE_CACHE", {})

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        SimpleNamespace(),
        9999,
        profile,
        [],
        {},
        ["rotated_ellipse"],
    )

    assert resolved == {}
