from __future__ import annotations

from collections.abc import Mapping, Sequence

from fd6.inject.export_shapes import fit_shape_into_forza_canvas, normalize_forza_shape_dict
from fd6.shapegen.render import render_shapes
from fd6.shapegen.shapes import Shape, shape_from_json


def render_forza_preview(
    shapes: Sequence[Shape | Mapping[str, object]],
    width: int,
    height: int,
    *,
    background=(255, 255, 255),
    transparent_bg: bool = False,
):
    normalized_shapes = [
        shape_from_json(
            fit_shape_into_forza_canvas(
                normalize_forza_shape_dict(_shape_to_dict(shape)),
                (width, height),
            )[0]
        )
        for shape in shapes
    ]
    return render_shapes(
        normalized_shapes,
        width,
        height,
        background=background,
        transparent_bg=transparent_bg,
    )


def _shape_to_dict(shape: Shape | Mapping[str, object]) -> dict[str, object]:
    if hasattr(shape, "to_json"):
        return shape.to_json()
    if isinstance(shape, Mapping):
        return dict(shape)
    raise TypeError(f"Unsupported preview shape type: {type(shape)!r}")
