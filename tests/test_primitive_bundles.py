from __future__ import annotations

from fd6.inject.primitive_bundles import (
    ELLIPSE_BUNDLE_FAMILY,
    TRIANGLE_BUNDLE_FAMILY,
    GRADIENT_SQUARE_BUNDLE_FAMILY,
    PrimitiveBundle,
    bundle_family_for_shape_id,
    bundle_family_for_shape_type,
    capture_primitive_bundle,
    capture_primitive_bundles_from_layers,
    missing_bundle_families_for_shapes,
    primitive_bundle_fields_for_shape_type,
)


def _layer_bytes(shape_id: int) -> bytes:
    data = bytearray(0xB0)
    data[0x7A] = shape_id
    data[0x38:0x40] = bytes.fromhex("0102030405060708")
    data[0x48:0x50] = bytes.fromhex("1112131415161718")
    data[0x58] = 0x24
    data[0x60:0x68] = bytes.fromhex("2122232425262728")
    data[0x6C] = 0x42
    data[0xA8:0xB0] = bytes.fromhex("3132333435363738")
    return bytes(data)


def test_bundle_family_for_shape_type_maps_ellipse_variants() -> None:
    assert bundle_family_for_shape_type("circle") == ELLIPSE_BUNDLE_FAMILY
    assert bundle_family_for_shape_type("ellipse") == ELLIPSE_BUNDLE_FAMILY
    assert bundle_family_for_shape_type("rotated_ellipse") == ELLIPSE_BUNDLE_FAMILY
    assert bundle_family_for_shape_type("triangle") == TRIANGLE_BUNDLE_FAMILY
    assert bundle_family_for_shape_type("gradient_square") == GRADIENT_SQUARE_BUNDLE_FAMILY
    assert bundle_family_for_shape_type("rotated_rectangle") is None


def test_bundle_family_for_shape_id_maps_ellipse() -> None:
    assert bundle_family_for_shape_id(102) == ELLIPSE_BUNDLE_FAMILY
    assert bundle_family_for_shape_id(103) == TRIANGLE_BUNDLE_FAMILY
    assert bundle_family_for_shape_id(213) == GRADIENT_SQUARE_BUNDLE_FAMILY
    assert bundle_family_for_shape_id(101) is None


def test_capture_primitive_bundle_extracts_configured_ranges() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(102), 102)

    assert bundle == PrimitiveBundle(
        family=ELLIPSE_BUNDLE_FAMILY,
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


def test_capture_gradient_square_bundle_extracts_gradient_specific_ranges() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(213), 213)

    assert bundle == PrimitiveBundle(
        family=GRADIENT_SQUARE_BUNDLE_FAMILY,
        shape_id=213,
        fields=(
            (0x58, bytes([0x24])),
            (0x60, bytes.fromhex("2122232425262728")),
            (0x6C, bytes([0x42])),
            (0xA8, bytes.fromhex("3132333435363738")),
        ),
    )


def test_capture_triangle_bundle_extracts_triangle_specific_ranges() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(103), 103)

    assert bundle == PrimitiveBundle(
        family=TRIANGLE_BUNDLE_FAMILY,
        shape_id=103,
        fields=(
            (0x38, bytes.fromhex("0102030405060708")),
            (0x48, bytes.fromhex("1112131415161718")),
            (0x58, bytes([0x24])),
            (0x60, bytes.fromhex("2122232425262728")),
            (0x6C, bytes([0x42])),
            (0xA8, bytes.fromhex("3132333435363738")),
        ),
    )


def test_capture_primitive_bundles_from_layers_uses_first_matching_reference() -> None:
    first = _layer_bytes(102)
    second = bytearray(_layer_bytes(102))
    second[0x58] = 0x99

    bundles = capture_primitive_bundles_from_layers(
        [
            (101, _layer_bytes(101)),
            (102, first),
            (102, bytes(second)),
        ]
    )

    assert bundles[ELLIPSE_BUNDLE_FAMILY].fields[2] == (0x58, bytes([0x24]))


def test_primitive_bundle_fields_for_shape_type_returns_ellipse_fields() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(102), 102)
    bundles = {ELLIPSE_BUNDLE_FAMILY: bundle}

    assert primitive_bundle_fields_for_shape_type(bundles, "rotated_ellipse") == bundle.fields
    assert primitive_bundle_fields_for_shape_type(bundles, "rotated_rectangle") == ()


def test_primitive_bundle_fields_for_shape_type_returns_gradient_square_fields() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(213), 213)
    bundles = {GRADIENT_SQUARE_BUNDLE_FAMILY: bundle}

    assert primitive_bundle_fields_for_shape_type(bundles, "gradient_square") == bundle.fields


def test_primitive_bundle_fields_for_shape_type_returns_triangle_fields() -> None:
    bundle = capture_primitive_bundle(_layer_bytes(103), 103)
    bundles = {TRIANGLE_BUNDLE_FAMILY: bundle}

    assert primitive_bundle_fields_for_shape_type(bundles, "triangle") == bundle.fields


def test_missing_bundle_families_for_shapes_reports_ellipse_requirements() -> None:
    missing = missing_bundle_families_for_shapes({}, ["rotated_rectangle", "rotated_ellipse"])

    assert missing == {ELLIPSE_BUNDLE_FAMILY}


def test_missing_bundle_families_for_shapes_reports_gradient_square_requirements() -> None:
    missing = missing_bundle_families_for_shapes({}, ["gradient_square"])

    assert missing == {GRADIENT_SQUARE_BUNDLE_FAMILY}


def test_missing_bundle_families_for_shapes_reports_triangle_requirements() -> None:
    missing = missing_bundle_families_for_shapes({}, ["triangle"])

    assert missing == {TRIANGLE_BUNDLE_FAMILY}
