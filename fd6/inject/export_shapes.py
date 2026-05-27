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
FORZA_CANVAS_EPSILON = 1e-6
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


def shape_fits_forza_canvas(
    shape_dict: Mapping[str, object],
    image_size: tuple[int, int] | None,
) -> bool:
    if image_size is None:
        return True
    width, height = image_size
    x0, y0, x1, y1 = _shape_raw_bounds(shape_dict)
    return (
        x0 >= -FORZA_CANVAS_EPSILON
        and y0 >= -FORZA_CANVAS_EPSILON
        and x1 <= float(width) + FORZA_CANVAS_EPSILON
        and y1 <= float(height) + FORZA_CANVAS_EPSILON
    )


def fit_shape_into_forza_canvas(
    shape_dict: Mapping[str, object],
    image_size: tuple[int, int] | None,
) -> tuple[dict[str, object], bool]:
    """Return a shape dict adjusted to stay inside the Forza canvas.

    The Forza injector cannot rely on preview-time clipping. When a shape
    extends beyond the game canvas, the in-game result diverges from FD6's
    preview. To keep injection usable for older JSON files and borderline
    candidates, we conservatively shrink oversized shapes and clamp their
    center position fully inside the canvas.
    """

    normalized = dict(shape_dict)
    if image_size is None:
        return normalized, False

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid Forza canvas size: {image_size!r}")

    changed = False
    for _attempt in range(4):
        if shape_fits_forza_canvas(normalized, image_size):
            break
        normalized, shrunk = _shrink_shape_to_canvas(normalized, width, height)
        changed = changed or shrunk
        normalized, shifted = _shift_shape_inside_canvas(normalized, width, height)
        changed = changed or shifted
    return normalized, changed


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


def _shrink_shape_to_canvas(
    shape_dict: dict[str, object],
    width: int,
    height: int,
) -> tuple[dict[str, object], bool]:
    x0, y0, x1, y1 = _shape_raw_bounds(shape_dict)
    span_x = max(0.0, (x1 - x0) - 1.0)
    span_y = max(0.0, (y1 - y0) - 1.0)
    available_x = max(0.0, float(width) - 1.0)
    available_y = max(0.0, float(height) - 1.0)
    scale_x = 1.0 if span_x == 0.0 else available_x / span_x
    scale_y = 1.0 if span_y == 0.0 else available_y / span_y
    scale = min(1.0, scale_x, scale_y)
    if scale >= 1.0:
        return shape_dict, False

    resized = dict(shape_dict)
    type_name = str(resized.get("type", "rotated_ellipse"))
    if type_name == "circle":
        resized["r"] = max(0.5, float(resized.get("r", 0.0)) * scale)
        return resized, True
    if type_name in {"ellipse", "rotated_ellipse"}:
        resized["rx"] = max(0.5, float(resized.get("rx", resized.get("r", 0.0))) * scale)
        resized["ry"] = max(0.5, float(resized.get("ry", resized.get("r", 0.0))) * scale)
        resized.pop("r", None)
        return resized, True
    if type_name in {"rectangle", "rotated_rectangle", "triangle", "gradient_square", "gradient_triangle"}:
        resized["hw"] = max(0.5, float(resized.get("hw", 0.0)) * scale)
        resized["hh"] = max(0.5, float(resized.get("hh", resized.get("hw", 0.0))) * scale)
        return resized, True
    raise ValueError(f"Unsupported shape type for Forza shrink: {type_name!r}")


def _shift_shape_inside_canvas(
    shape_dict: dict[str, object],
    width: int,
    height: int,
) -> tuple[dict[str, object], bool]:
    x0, y0, x1, y1 = _shape_raw_bounds(shape_dict)
    center_x = float(shape_dict.get("x", 0.0))
    center_y = float(shape_dict.get("y", 0.0))
    left_margin = max(0.0, center_x - x0)
    right_margin = max(0.0, x1 - center_x)
    top_margin = max(0.0, center_y - y0)
    bottom_margin = max(0.0, y1 - center_y)

    min_x = left_margin
    max_x = float(width) - right_margin
    min_y = top_margin
    max_y = float(height) - bottom_margin
    if max_x < min_x:
        target_x = (min_x + max_x) * 0.5
    else:
        target_x = min(max(center_x, min_x), max_x)
    if max_y < min_y:
        target_y = (min_y + max_y) * 0.5
    else:
        target_y = min(max(center_y, min_y), max_y)
    if target_x == center_x and target_y == center_y:
        return shape_dict, False

    shifted = dict(shape_dict)
    shifted["x"] = target_x
    shifted["y"] = target_y
    return shifted, True


def _shape_raw_bounds(shape_dict: Mapping[str, object]) -> tuple[float, float, float, float]:
    type_name = str(shape_dict.get("type", "rotated_ellipse"))
    if type_name == "circle":
        x = float(shape_dict.get("x", 0.0))
        y = float(shape_dict.get("y", 0.0))
        r = float(shape_dict.get("r", 0.0))
        return x - r, y - r, x + r + 1.0, y + r + 1.0
    if type_name in {"ellipse", "rotated_ellipse"}:
        x = float(shape_dict.get("x", 0.0))
        y = float(shape_dict.get("y", 0.0))
        rx = float(shape_dict.get("rx", shape_dict.get("r", 0.0)))
        ry = float(shape_dict.get("ry", shape_dict.get("r", 0.0)))
        radius = max(rx, ry) if type_name == "rotated_ellipse" else None
        if radius is not None:
            return x - radius, y - radius, x + radius + 1.0, y + radius + 1.0
        return x - rx, y - ry, x + rx + 1.0, y + ry + 1.0
    if type_name in {"rectangle", "rotated_rectangle", "triangle", "gradient_square", "gradient_triangle"}:
        x = float(shape_dict.get("x", 0.0))
        y = float(shape_dict.get("y", 0.0))
        hw = float(shape_dict.get("hw", 0.0))
        hh = float(shape_dict.get("hh", 0.0))
        if type_name == "rectangle":
            return x - hw, y - hh, x + hw + 1.0, y + hh + 1.0
        radius = (hw * hw + hh * hh) ** 0.5
        return x - radius, y - radius, x + radius + 1.0, y + radius + 1.0
    raise ValueError(f"Unsupported shape type for Forza bounds check: {type_name!r}")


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
