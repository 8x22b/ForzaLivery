from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest

from fd6.inject import VinylGroupHandle
from fd6.inject.export_shapes import (
    FORZA_SUPPORTED_SHAPE_TYPES,
    fit_shape_into_forza_canvas,
    forza_shape_id,
    is_forza_ellipse_shape,
    normalize_forza_shape_dict,
    shape_fits_forza_canvas,
    transform_forza_position,
)
from fd6.inject.fh6_injector import (
    FH6Injector,
    LAYER_COLOR_OFF,
    LAYER_MASK_OFF,
    LAYER_POS_OFF,
    LAYER_ROT_OFF,
    LAYER_SCALE_OFF,
    LAYER_SHAPE_ID_OFF,
    _shape_scale,
)
from fd6.inject.primitive_bundles import PrimitiveBundle


class FakeWriterProcess:
    def __init__(self) -> None:
        self.writes: list[tuple[int, bytes]] = []

    def write(self, addr: int, data: bytes) -> None:
        self.writes.append((addr, data))


def _ellipse_bundle() -> dict[str, PrimitiveBundle]:
    return {
        "ellipse": PrimitiveBundle(
            family="ellipse",
            shape_id=102,
            fields=(
                (0x38, bytes.fromhex("0102030405060708")),
                (0x48, bytes.fromhex("1112131415161718")),
                (0x58, bytes([0x24])),
                (0x60, bytes.fromhex("2122232425262728")),
                (0x6C, bytes([0x42])),
                (0xA8, bytes.fromhex("3132333435363738")),
            ),
        )
    }


def _gradient_square_bundle() -> dict[str, PrimitiveBundle]:
    return {
        "gradient_square": PrimitiveBundle(
            family="gradient_square",
            shape_id=213,
            fields=(
                (0x58, bytes([0x08])),
                (0x60, bytes.fromhex("2122232425262728")),
                (0x6C, bytes([0x03])),
                (0xA8, bytes.fromhex("3132333435363738")),
            ),
        )
    }


def _triangle_bundle() -> dict[str, PrimitiveBundle]:
    return {
        "triangle": PrimitiveBundle(
            family="triangle",
            shape_id=103,
            fields=(
                (0x38, bytes.fromhex("0102030405060708")),
                (0x48, bytes.fromhex("1112131415161718")),
                (0x58, bytes([0x08])),
                (0x60, bytes.fromhex("2122232425262728")),
                (0x6C, bytes([0x03])),
                (0xA8, bytes.fromhex("3132333435363738")),
            ),
        )
    }


def test_normalize_forza_shape_dict_converts_triangle_to_forza_primitive() -> None:
    normalized = normalize_forza_shape_dict(
        {
            "type": "triangle",
            "x1": 0.0,
            "y1": 0.0,
            "x2": 0.0,
            "y2": 10.0,
            "x3": 20.0,
            "y3": 5.0,
            "color": [1, 2, 3, 128],
        }
    )

    assert normalized["type"] == "triangle"
    assert normalized["x"] == pytest.approx(10.0)
    assert normalized["y"] == pytest.approx(5.0)
    assert normalized["hw"] == pytest.approx(10.0)
    assert normalized["hh"] == pytest.approx(5.0)
    assert normalized["angle"] == pytest.approx(0.0)
    assert normalized["color"] == [1, 2, 3, 128]


def test_normalize_forza_shape_dict_accepts_supported_types() -> None:
    for type_name in FORZA_SUPPORTED_SHAPE_TYPES:
        shape_dict = {"type": type_name, "x": 10, "y": 20}
        if type_name == "triangle":
            shape_dict = {
                "type": "triangle",
                "x1": 0.0,
                "y1": 0.0,
                "x2": 0.0,
                "y2": 10.0,
                "x3": 20.0,
                "y3": 5.0,
            }
        normalized = normalize_forza_shape_dict(shape_dict)

        assert normalized["type"] == type_name


def test_transform_forza_position_centers_and_inverts_y() -> None:
    pos = transform_forza_position({"x": 75.0, "y": 40.0}, image_size=(100, 60), coord_scale=2.0)

    assert pos == (50.0, -20.0)


def test_transform_forza_position_without_image_size_keeps_origin_based_x() -> None:
    pos = transform_forza_position({"x": 12.5, "y": 8.0}, image_size=None, coord_scale=1.5)

    assert pos == (18.75, -12.0)


def test_shape_fits_forza_canvas_rejects_spilling_rotated_ellipse() -> None:
    assert shape_fits_forza_canvas(
        {"type": "rotated_ellipse", "x": 5.0, "y": 25.0, "rx": 8.0, "ry": 8.0},
        image_size=(100, 100),
    ) is False


def test_shape_fits_forza_canvas_accepts_centered_triangle() -> None:
    assert shape_fits_forza_canvas(
        {"type": "triangle", "x": 40.0, "y": 40.0, "hw": 10.0, "hh": 8.0, "angle": 0.0},
        image_size=(100, 100),
    ) is True


def test_fit_shape_into_forza_canvas_shifts_spilling_rotated_ellipse() -> None:
    fitted, changed = fit_shape_into_forza_canvas(
        {"type": "rotated_ellipse", "x": 5.0, "y": 25.0, "rx": 8.0, "ry": 8.0, "color": [1, 2, 3, 255]},
        image_size=(100, 100),
    )

    assert changed is True
    assert shape_fits_forza_canvas(fitted, (100, 100)) is True
    assert fitted["x"] > 5.0
    assert fitted["rx"] == pytest.approx(8.0)
    assert fitted["ry"] == pytest.approx(8.0)


def test_fit_shape_into_forza_canvas_shrinks_oversized_rectangle() -> None:
    fitted, changed = fit_shape_into_forza_canvas(
        {
            "type": "rotated_rectangle",
            "x": 50.0,
            "y": 50.0,
            "hw": 120.0,
            "hh": 80.0,
            "angle": 30.0,
            "color": [1, 2, 3, 255],
        },
        image_size=(100, 100),
    )

    assert changed is True
    assert shape_fits_forza_canvas(fitted, (100, 100)) is True
    assert fitted["hw"] < 120.0
    assert fitted["hh"] < 80.0


def test_shape_scale_respects_coord_scale() -> None:
    sx, sy = _shape_scale({"type": "rotated_rectangle", "hw": 10.0, "hh": 4.0}, 2.0, coord_scale=1.5)

    assert sx == 7.5
    assert sy == 3.0


def test_shape_scale_maps_radius_directly_to_forza_scale() -> None:
    sx, sy = _shape_scale({"type": "rotated_ellipse", "rx": 7.0, "ry": 3.0}, 7.0, coord_scale=1.0)

    assert sx == 1.0
    assert sy == pytest.approx(3.0 / 7.0)


def test_is_forza_ellipse_shape_matches_export_semantics() -> None:
    assert is_forza_ellipse_shape("circle") is True
    assert is_forza_ellipse_shape("rotated_ellipse") is True
    assert is_forza_ellipse_shape("rotated_rectangle") is False


def test_forza_shape_id_maps_gradient_primitives() -> None:
    assert forza_shape_id("triangle", ellipse_shape_id=102, other_shape_id=101) == 103
    assert forza_shape_id("gradient_square", ellipse_shape_id=102, other_shape_id=101) == 213
    assert forza_shape_id("gradient_triangle", ellipse_shape_id=102, other_shape_id=101) == 221
    assert forza_shape_id("rotated_rectangle", ellipse_shape_id=102, other_shape_id=101) == 101


def test_inject_writes_triangle_as_forza_primitive(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x1000_0000], "primitive_bundles": _triangle_bundle()})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [{"type": "triangle", "x1": 0, "y1": 0, "x2": 0, "y2": 10, "x3": 20, "y3": 5, "color": [1, 2, 3, 255]}],
        handle,
    )

    assert result.success is True
    writes = {addr - 0x1000_0000: data for addr, data in proc.writes}
    assert writes[0x38] == bytes.fromhex("0102030405060708")
    assert writes[0x48] == bytes.fromhex("1112131415161718")
    assert writes[0x58] == bytes([0x08])
    assert writes[0x60] == bytes.fromhex("2122232425262728")
    assert writes[0x6C] == bytes([0x03])
    assert writes[0xA8] == bytes.fromhex("3132333435363738")
    assert struct.unpack("<2f", writes[LAYER_POS_OFF]) == pytest.approx((10.0, -5.0))
    assert struct.unpack("<2f", writes[LAYER_SCALE_OFF]) == pytest.approx((10.0 / 127.0, 5.0 / 127.0))
    assert writes[LAYER_SHAPE_ID_OFF] == bytes([103])


def test_inject_writes_centered_position_and_scaled_geometry(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x2000_0000]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "rotated_rectangle",
                "x": 75.0,
                "y": 40.0,
                "hw": 10.0,
                "hh": 4.0,
                "angle": 30.0,
                "color": [10, 20, 30, 40],
            }
        ],
        handle,
        image_size=(100, 60),
        coord_scale=2.0,
    )

    assert result.success is True
    writes = {addr - 0x2000_0000: data for addr, data in proc.writes}
    assert struct.unpack("<2f", writes[LAYER_POS_OFF]) == (50.0, -20.0)
    assert struct.unpack("<2f", writes[LAYER_SCALE_OFF]) == pytest.approx((20.0 / 127.0, 8.0 / 127.0))
    assert struct.unpack("<f", writes[LAYER_ROT_OFF])[0] == 330.0
    assert writes[LAYER_COLOR_OFF] == bytes([10, 20, 30, 40])
    assert writes[LAYER_SHAPE_ID_OFF] == bytes([101])
    assert writes[LAYER_MASK_OFF] == bytes([0])


def test_inject_writes_gradient_triangle_shape_id(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3000_0000]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "gradient_triangle",
                "x": 50.0,
                "y": 50.0,
                "hw": 8.0,
                "hh": 8.0,
                "angle": 0.0,
                "color": [255, 255, 255, 255],
            }
        ],
        handle,
        image_size=(100, 100),
        coord_scale=1.0,
    )

    assert result.success is True
    writes = {addr - 0x3000_0000: data for addr, data in proc.writes}
    assert writes[LAYER_SHAPE_ID_OFF] == bytes([221])


def test_inject_writes_gradient_square_bundle_fields(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(
        meta={"layer_addrs": [0x3050_0000], "primitive_bundles": _gradient_square_bundle()}
    )
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "gradient_square",
                "x": 50.0,
                "y": 50.0,
                "hw": 8.0,
                "hh": 8.0,
                "angle": 0.0,
                "color": [255, 255, 255, 255],
            }
        ],
        handle,
        image_size=(100, 100),
        coord_scale=1.0,
    )

    assert result.success is True
    writes = {addr - 0x3050_0000: data for addr, data in proc.writes}
    assert writes[0x58] == bytes([0x08])
    assert writes[0x60] == bytes.fromhex("2122232425262728")
    assert writes[0x6C] == bytes([0x03])
    assert writes[0xA8] == bytes.fromhex("3132333435363738")
    assert writes[LAYER_SHAPE_ID_OFF] == bytes([213])


def test_inject_preserves_alpha_channel(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3100_0000], "primitive_bundles": _ellipse_bundle()})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "rotated_ellipse",
                "x": 10.0,
                "y": 12.0,
                "rx": 5.0,
                "ry": 4.0,
                "angle": 0.0,
                "color": [255, 255, 255, 128],
            }
        ],
        handle,
        image_size=(20, 20),
        coord_scale=1.0,
    )

    assert result.success is True
    writes = {addr - 0x3100_0000: data for addr, data in proc.writes}
    assert writes[LAYER_COLOR_OFF] == bytes([255, 255, 255, 128])


def test_inject_rejects_ellipse_without_reference_bundle(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3200_0000]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "rotated_ellipse",
                "x": 10.0,
                "y": 12.0,
                "rx": 5.0,
                "ry": 4.0,
                "angle": 0.0,
                "color": [255, 255, 255, 128],
            }
        ],
        handle,
        image_size=(20, 20),
        coord_scale=1.0,
    )

    assert result.success is False
    assert "primitive references" in result.message
    assert "498 squares + 1 triangle + 1 circle" in result.message


def test_inject_rejects_triangle_without_reference_bundle(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3250_0000]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [{"type": "triangle", "x1": 0, "y1": 0, "x2": 0, "y2": 10, "x3": 20, "y3": 5, "color": [1, 2, 3, 255]}],
        handle,
    )

    assert result.success is False
    assert "primitive references" in result.message
    assert "498 squares + 1 triangle + 1 circle" in result.message


def test_inject_rejects_gradient_square_without_reference_bundle(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3300_0000]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "gradient_square",
                "x": 10.0,
                "y": 12.0,
                "hw": 5.0,
                "hh": 4.0,
                "angle": 0.0,
                "color": [255, 255, 255, 128],
            }
        ],
        handle,
        image_size=(20, 20),
        coord_scale=1.0,
    )

    assert result.success is False
    assert "primitive references" in result.message
    assert "498 squares + 1 triangle + 1 circle" in result.message


def test_inject_autofits_off_canvas_shapes(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x3310_0000], "primitive_bundles": _ellipse_bundle()})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "rotated_ellipse",
                "x": 4.0,
                "y": 20.0,
                "rx": 10.0,
                "ry": 8.0,
                "angle": 0.0,
                "color": [255, 255, 255, 128],
            }
        ],
        handle,
        image_size=(100, 100),
        coord_scale=1.0,
    )

    assert result.success is True
    assert "Auto-fitted 1 shape(s) to the Forza canvas" in result.message
    writes = {addr - 0x3310_0000: data for addr, data in proc.writes}
    fitted_pos = struct.unpack("<2f", writes[LAYER_POS_OFF])
    assert fitted_pos[0] > -46.0


def test_inject_writes_shapes_in_layer_order(monkeypatch) -> None:
    profile = SimpleNamespace(
        scale_divisor_ellipse=63.0,
        scale_divisor_other=127.0,
        shape_id_ellipse=102,
        shape_id_other=101,
    )
    injector = FH6Injector(pid=1234, profile=profile)
    proc = FakeWriterProcess()
    injector._proc = proc
    handle = VinylGroupHandle(meta={"layer_addrs": [0x4000_0000, 0x4000_0100]})
    monkeypatch.setattr("fd6.inject.fh6_injector._score_layer", lambda *_args: 5)

    result = injector.inject(
        [
            {
                "type": "rotated_rectangle",
                "x": 10.0,
                "y": 10.0,
                "hw": 4.0,
                "hh": 2.0,
                "angle": 0.0,
                "color": [10, 20, 30, 40],
            },
            {
                "type": "rotated_rectangle",
                "x": 20.0,
                "y": 20.0,
                "hw": 5.0,
                "hh": 3.0,
                "angle": 15.0,
                "color": [50, 60, 70, 80],
            },
        ],
        handle,
        image_size=(100, 100),
        coord_scale=1.0,
    )

    assert result.success is True
    color_writes = [
        (addr, data)
        for addr, data in proc.writes
        if addr in (0x4000_0000 + LAYER_COLOR_OFF, 0x4000_0100 + LAYER_COLOR_OFF)
    ]
    assert color_writes == [
        (0x4000_0000 + LAYER_COLOR_OFF, bytes([10, 20, 30, 40])),
        (0x4000_0100 + LAYER_COLOR_OFF, bytes([50, 60, 70, 80])),
    ]
