from __future__ import annotations

from collections.abc import Mapping


FORZA_SUPPORTED_SHAPE_TYPES = frozenset(
    {
        "circle",
        "ellipse",
        "rotated_ellipse",
        "rectangle",
        "rotated_rectangle",
        "triangle",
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
    "triangle": 103,
    "gradient_square": 213,
    "gradient_triangle": 221,
}


def normalize_forza_shape_dict(shape_dict: Mapping[str, object]) -> dict[str, object]:
    """Validate and clone a shape dict for Forza injection.

    The live injector can only encode center/scale/rotation-based primitives.
    Most FD6 shapes already use that representation directly. Arbitrary FD6
    triangles are approximated to the native Forza triangle primitive so the
    export path stays usable in-game.
    """

    type_name = str(shape_dict.get("type", "rotated_ellipse"))
    if type_name not in FORZA_SUPPORTED_SHAPE_TYPES:
        supported = ", ".join(sorted(FORZA_SUPPORTED_SHAPE_TYPES))
        raise ValueError(
            f"Unsupported shape type for Forza injection: {type_name!r}. "
            f"Supported types: {supported}."
        )
    normalized = dict(shape_dict)
    if type_name == "triangle":
        normalized = _normalize_triangle_primitive(shape_dict)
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


def _normalize_triangle_primitive(shape_dict: Mapping[str, object]) -> dict[str, object]:
    x1 = float(shape_dict["x1"])
    y1 = float(shape_dict["y1"])
    x2 = float(shape_dict["x2"])
    y2 = float(shape_dict["y2"])
    x3 = float(shape_dict["x3"])
    y3 = float(shape_dict["y3"])
    color = list(shape_dict.get("color", [255, 255, 255, 255]))

    vertices = ((x1, y1), (x2, y2), (x3, y3))
    tip, base_a, base_b = _pick_triangle_tip(vertices)
    base_mid = ((base_a[0] + base_b[0]) * 0.5, (base_a[1] + base_b[1]) * 0.5)
    axis_x = tip[0] - base_mid[0]
    axis_y = tip[1] - base_mid[1]
    axis_len = (axis_x * axis_x + axis_y * axis_y) ** 0.5
    if axis_len <= 1e-6:
        raise ValueError("triangle is degenerate and cannot be exported to Forza")

    axis_unit = (axis_x / axis_len, axis_y / axis_len)
    perp_unit = (-axis_unit[1], axis_unit[0])
    hh = max(
        0.5,
        (
            abs((base_a[0] - base_mid[0]) * perp_unit[0] + (base_a[1] - base_mid[1]) * perp_unit[1])
            + abs((base_b[0] - base_mid[0]) * perp_unit[0] + (base_b[1] - base_mid[1]) * perp_unit[1])
        )
        * 0.5,
    )
    hw = max(0.5, axis_len * 0.5)
    center_x = (tip[0] + base_mid[0]) * 0.5
    center_y = (tip[1] + base_mid[1]) * 0.5
    angle = _triangle_angle_degrees(axis_x, axis_y)
    return {
        "type": "triangle",
        "x": center_x,
        "y": center_y,
        "hw": hw,
        "hh": hh,
        "angle": angle,
        "color": color,
    }


def _pick_triangle_tip(
    vertices: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    best: tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    for tip_index in range(3):
        tip = vertices[tip_index]
        base = [vertices[index] for index in range(3) if index != tip_index]
        dist_a = _distance(tip, base[0])
        dist_b = _distance(tip, base[1])
        score = abs(dist_a - dist_b)
        candidate = (score, tip, base[0], base[1])
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best[1], best[2], best[3]


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) ** 0.5


def _triangle_angle_degrees(dx: float, dy: float) -> float:
    import math

    return math.degrees(math.atan2(dy, dx)) % 360.0
