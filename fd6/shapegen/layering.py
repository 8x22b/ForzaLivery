from __future__ import annotations

from math import pi

from fd6.shapegen.shapes import Circle, Ellipse, Rectangle, RotatedEllipse, RotatedRectangle, Shape, Triangle


def order_shapes_for_output(
    shapes: list[Shape],
    width: int,
    height: int,
    mode: str = "none",
) -> list[Shape]:
    if mode != "anime":
        return list(shapes)
    image_area = max(1.0, float(width * height))
    return [
        shape
        for _priority, _index, shape in sorted(
            (_anime_layer_priority(shape, image_area), index, shape)
            for index, shape in enumerate(shapes)
        )
    ]


def _anime_layer_priority(shape: Shape, image_area: float) -> float:
    r, g, b, alpha = _shape_rgba(shape)
    max_chan = max(r, g, b)
    min_chan = min(r, g, b)
    luma = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    saturation = 0.0 if max_chan <= 0 else (max_chan - min_chan) / max_chan
    ink_score = (1.0 - luma) * (1.0 - saturation)
    thin_score = _thin_score(shape)
    small_score = _small_score(shape, image_area)
    alpha_score = alpha / 255.0
    return 1.65 * ink_score + 1.1 * thin_score + 0.35 * small_score + 0.15 * alpha_score


def _shape_rgba(shape: Shape) -> tuple[float, float, float, float]:
    color = shape.color
    alpha = color[3] if len(color) >= 4 else 255
    return float(color[0]), float(color[1]), float(color[2]), float(alpha)


def _thin_score(shape: Shape) -> float:
    dims = _shape_dimensions(shape)
    if dims is None:
        return 0.0
    short, long = sorted(dims)
    if long <= 0.0:
        return 0.0
    ratio = short / long
    return max(0.0, min(1.0, (0.24 - ratio) / 0.24))


def _small_score(shape: Shape, image_area: float) -> float:
    area = _shape_area(shape)
    if area is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - area / (image_area * 0.08)))


def _shape_dimensions(shape: Shape) -> tuple[float, float] | None:
    if isinstance(shape, Circle):
        return shape.r, shape.r
    if isinstance(shape, (Ellipse, RotatedEllipse)):
        return shape.rx, shape.ry
    if isinstance(shape, (Rectangle, RotatedRectangle)):
        return shape.hw, shape.hh
    return None


def _shape_area(shape: Shape) -> float | None:
    if isinstance(shape, Circle):
        return pi * shape.r * shape.r
    if isinstance(shape, (Ellipse, RotatedEllipse)):
        return pi * shape.rx * shape.ry
    if isinstance(shape, (Rectangle, RotatedRectangle)):
        return 4.0 * shape.hw * shape.hh
    if isinstance(shape, Triangle):
        return abs(
            (shape.x1 * (shape.y2 - shape.y3)
            + shape.x2 * (shape.y3 - shape.y1)
            + shape.x3 * (shape.y1 - shape.y2))
            * 0.5
        )
    return None
