from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import struct


ELLIPSE_BUNDLE_FAMILY = "ellipse"
TRIANGLE_BUNDLE_FAMILY = "triangle"
GRADIENT_SQUARE_BUNDLE_FAMILY = "gradient_square"

_ELLIPSE_SHAPE_TYPES = frozenset({"circle", "ellipse", "rotated_ellipse"})
_ELLIPSE_SHAPE_IDS = frozenset({102})
_ELLIPSE_BUNDLE_OFFSETS = (
    (0x38, 8),
    (0x48, 8),
    (0x58, 1),
    (0x60, 8),
    (0x6C, 1),
    (0xA8, 8),
)

_TRIANGLE_SHAPE_TYPES = frozenset({"triangle"})
_TRIANGLE_SHAPE_IDS = frozenset({103})
_TRIANGLE_BUNDLE_OFFSETS = (
    (0x38, 8),
    (0x48, 8),
    (0x58, 1),
    (0x60, 8),
    (0x6C, 1),
    (0xA8, 8),
)

_GRADIENT_SQUARE_SHAPE_TYPES = frozenset({"gradient_square"})
_GRADIENT_SQUARE_SHAPE_IDS = frozenset({213})
_GRADIENT_SQUARE_BUNDLE_OFFSETS = (
    (0x58, 1),
    (0x60, 8),
    (0x6C, 1),
    (0xA8, 8),
)


@dataclass(frozen=True)
class PrimitiveBundle:
    family: str
    shape_id: int
    fields: tuple[tuple[int, bytes], ...]


def bundle_family_for_shape_type(type_name: str) -> str | None:
    if type_name in _ELLIPSE_SHAPE_TYPES:
        return ELLIPSE_BUNDLE_FAMILY
    if type_name in _TRIANGLE_SHAPE_TYPES:
        return TRIANGLE_BUNDLE_FAMILY
    if type_name in _GRADIENT_SQUARE_SHAPE_TYPES:
        return GRADIENT_SQUARE_BUNDLE_FAMILY
    return None


def bundle_family_for_shape_id(shape_id: int) -> str | None:
    if shape_id in _ELLIPSE_SHAPE_IDS:
        return ELLIPSE_BUNDLE_FAMILY
    if shape_id in _TRIANGLE_SHAPE_IDS:
        return TRIANGLE_BUNDLE_FAMILY
    if shape_id in _GRADIENT_SQUARE_SHAPE_IDS:
        return GRADIENT_SQUARE_BUNDLE_FAMILY
    return None


def candidate_shape_ids_for_families(families: Sequence[str]) -> set[int]:
    shape_ids: set[int] = set()
    for family in families:
        if family == ELLIPSE_BUNDLE_FAMILY:
            shape_ids.update(_ELLIPSE_SHAPE_IDS)
        elif family == TRIANGLE_BUNDLE_FAMILY:
            shape_ids.update(_TRIANGLE_SHAPE_IDS)
        elif family == GRADIENT_SQUARE_BUNDLE_FAMILY:
            shape_ids.update(_GRADIENT_SQUARE_SHAPE_IDS)
    return shape_ids


def capture_primitive_bundle(layer_data: bytes, shape_id: int) -> PrimitiveBundle | None:
    family = bundle_family_for_shape_id(shape_id)
    if family is None:
        return None
    offsets = _bundle_offsets_for_family(family)
    fields = tuple((offset, layer_data[offset:offset + size]) for offset, size in offsets)
    return PrimitiveBundle(family=family, shape_id=shape_id, fields=fields)


def bundle_pointer_value(bundle: PrimitiveBundle) -> int:
    for offset, raw in bundle.fields:
        if offset == 0xA8 and len(raw) == 8:
            return struct.unpack("<Q", raw)[0]
    return 0


def bundle_pointer_value_from_layer(layer_data: bytes) -> int:
    raw = layer_data[0xA8:0xB0]
    if len(raw) != 8:
        return 0
    return struct.unpack("<Q", raw)[0]


def capture_primitive_bundles_from_layers(
    layer_windows: Sequence[tuple[int, bytes]],
) -> dict[str, PrimitiveBundle]:
    bundles: dict[str, PrimitiveBundle] = {}
    for shape_id, layer_data in layer_windows:
        bundle = capture_primitive_bundle(layer_data, shape_id)
        if bundle is None:
            continue
        bundles.setdefault(bundle.family, bundle)
    return bundles


def primitive_bundle_fields_for_shape_type(
    bundles: Mapping[str, PrimitiveBundle],
    type_name: str,
) -> tuple[tuple[int, bytes], ...]:
    family = bundle_family_for_shape_type(type_name)
    if family is None:
        return ()
    bundle = bundles.get(family)
    if bundle is None:
        return ()
    return bundle.fields


def missing_bundle_families_for_shapes(
    bundles: Mapping[str, PrimitiveBundle],
    shape_types: Sequence[str],
) -> set[str]:
    missing: set[str] = set()
    for type_name in shape_types:
        family = bundle_family_for_shape_type(type_name)
        if family is None:
            continue
        if family not in bundles:
            missing.add(family)
    return missing


def _bundle_offsets_for_family(family: str) -> tuple[tuple[int, int], ...]:
    if family == ELLIPSE_BUNDLE_FAMILY:
        return _ELLIPSE_BUNDLE_OFFSETS
    if family == TRIANGLE_BUNDLE_FAMILY:
        return _TRIANGLE_BUNDLE_OFFSETS
    if family == GRADIENT_SQUARE_BUNDLE_FAMILY:
        return _GRADIENT_SQUARE_BUNDLE_OFFSETS
    raise ValueError(f"Unsupported primitive bundle family: {family}")
