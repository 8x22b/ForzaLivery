from __future__ import annotations

from collections.abc import Mapping


FORZA_SUPPORTED_SHAPE_TYPES = frozenset(
    {
        "circle",
        "ellipse",
        "rotated_ellipse",
        "rectangle",
        "rotated_rectangle",
        "gradient_square",
        "gradient_triangle",
    }
)

FORZA_ELLIPSE_TYPES = frozenset({"circle", "ellipse", "rotated_ellipse"})
FORZA_SHAPE_IDS = {
    "circle": 102,
    "ellipse": 102,
    "rotated_ellipse": 102,
    "rectangle": 101,
    "rotated_rectangle": 101,
    "gradient_square": 213,
    "gradient_triangle": 221,
}


def normalize_forza_shape_dict(shape_dict: Mapping[str, object]) -> dict[str, object]:
    """Validate and clone a shape dict for Forza injection.

    The live injector can only encode center/scale/rotation-based solids. Shapes
    such as triangles may preview correctly in FD6 but cannot be represented by
    the current LiveryGroup layer writer, so we reject them up front instead of
    emitting corrupted geometry in-game.
    """

    type_name = str(shape_dict.get("type", "rotated_ellipse"))
    if type_name not in FORZA_SUPPORTED_SHAPE_TYPES:
        supported = ", ".join(sorted(FORZA_SUPPORTED_SHAPE_TYPES))
        raise ValueError(
            f"Unsupported shape type for Forza injection: {type_name!r}. "
            f"Supported types: {supported}."
        )
    normalized = dict(shape_dict)
    normalized["type"] = type_name
    return normalized


def is_forza_ellipse_shape(type_name: str) -> bool:
    return type_name in FORZA_ELLIPSE_TYPES


def forza_shape_id(type_name: str, ellipse_shape_id: int, other_shape_id: int) -> int:
    mapped_shape_id = FORZA_SHAPE_IDS.get(type_name)
    if mapped_shape_id is not None:
        return mapped_shape_id
    if is_forza_ellipse_shape(type_name):
        return ellipse_shape_id
    return other_shape_id


def transform_forza_position(
    shape_dict: Mapping[str, object],
    image_size: tuple[int, int] | None,
    coord_scale: float,
) -> tuple[float, float]:
    """Map FD6 image-space center coordinates to Forza layer-space coordinates."""

    x = float(shape_dict.get("x", 0.0))
    y = float(shape_dict.get("y", 0.0))
    if image_size is not None:
        width, height = image_size
        x -= width / 2.0
        y -= height / 2.0
    return x * coord_scale, -(y * coord_scale)
