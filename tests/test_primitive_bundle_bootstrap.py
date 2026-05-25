from __future__ import annotations

import struct
from types import SimpleNamespace

from fd6.inject import fh6_injector
from fd6.inject.game_profiles import default_profile
from fd6.inject.primitive_bundles import PrimitiveBundle, bundle_pointer_value
from fd6.inject.win_process import MEM_PRIVATE, PAGE_READWRITE, MemoryRegion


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


def _layer_bytes(
    *,
    shape_id: int,
    pointer_value: int,
    field38: bytes,
    field48: bytes,
    field58: int = 0x24,
    field60: bytes = bytes.fromhex("2122232425262728"),
    field6c: int = 0x42,
) -> bytes:
    data = bytearray(0xB0)
    struct.pack_into("<2f", data, 0x18, 0.0, 0.0)
    struct.pack_into("<2f", data, 0x28, 0.5, 0.5)
    struct.pack_into("<f", data, 0x50, 0.0)
    data[0x74:0x78] = bytes([255, 255, 255, 255])
    data[0x78] = 0
    data[0x7A] = shape_id
    data[0x38:0x40] = field38
    data[0x48:0x50] = field48
    data[0x58] = field58
    data[0x60:0x68] = field60
    data[0x6C] = field6c
    data[0xA8:0xB0] = struct.pack("<Q", pointer_value)
    return bytes(data)


class FakeDiscoveryProcess:
    def __init__(self, region_base: int, region_data: bytes) -> None:
        self.region_base = region_base
        self.region_data = bytearray(region_data)

    def try_read(self, addr: int, size: int) -> bytes | None:
        offset = addr - self.region_base
        if offset < 0 or offset + size > len(self.region_data):
            return None
        return bytes(self.region_data[offset:offset + size])

    def enumerate_regions(self) -> list[MemoryRegion]:
        return [
            MemoryRegion(
                base=self.region_base,
                size=len(self.region_data),
                protect=PAGE_READWRITE,
                type=MEM_PRIVATE,
            )
        ]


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


def test_resolve_primitive_bundles_discovers_real_ellipse_and_skips_square_pointer(monkeypatch) -> None:
    profile = default_profile()
    region_base = 0x100000000
    region = bytearray(0x800)
    wrong_pointer = 0x2222333344445555
    good_pointer = 0x777788889999AAAA
    square_addr = region_base + 0x100
    wrong_addr = region_base + 0x200
    good_addr = region_base + 0x300

    square_layer = _layer_bytes(
        shape_id=101,
        pointer_value=wrong_pointer,
        field38=bytes.fromhex("aaaaaaaaaaaaaaaa"),
        field48=bytes.fromhex("bbbbbbbbbbbbbbbb"),
    )
    wrong_ellipse = _layer_bytes(
        shape_id=102,
        pointer_value=wrong_pointer,
        field38=bytes.fromhex("cccccccccccccccc"),
        field48=bytes.fromhex("dddddddddddddddd"),
    )
    good_ellipse = _layer_bytes(
        shape_id=102,
        pointer_value=good_pointer,
        field38=bytes.fromhex("0102030405060708"),
        field48=bytes.fromhex("1112131415161718"),
    )

    region[square_addr - region_base:square_addr - region_base + len(square_layer)] = square_layer
    region[wrong_addr - region_base:wrong_addr - region_base + len(wrong_ellipse)] = wrong_ellipse
    region[good_addr - region_base:good_addr - region_base + len(good_ellipse)] = good_ellipse

    proc = FakeDiscoveryProcess(region_base, bytes(region))
    monkeypatch.setattr(fh6_injector, "_PRIMITIVE_BUNDLE_CACHE", {})
    monkeypatch.setattr(fh6_injector, "_score_layer", lambda *_args: 5)

    resolved = fh6_injector._resolve_primitive_bundles_for_inject(
        proc,
        9999,
        profile,
        [square_addr],
        {},
        ["rotated_ellipse"],
    )

    assert "ellipse" in resolved
    assert bundle_pointer_value(resolved["ellipse"]) == good_pointer
