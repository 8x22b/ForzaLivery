from __future__ import annotations

import numpy as np

from fd6.inject.export_shapes import normalize_forza_shape_dict
from fd6.inject.preview_render import render_forza_preview
from fd6.shapegen.shapes import Triangle, shape_from_json
from fd6.shapegen.render import render_shapes


def test_triangle_from_json_accepts_forza_primitive_form() -> None:
    shape = Triangle.from_json(
        {
            "type": "triangle",
            "x": 20.0,
            "y": 20.0,
            "hw": 8.0,
            "hh": 6.0,
            "angle": 30.0,
            "color": [255, 255, 255, 255],
        }
    )

    bbox = shape.bbox(64, 64)
    assert bbox[2] > bbox[0]
    assert bbox[3] > bbox[1]


def test_render_forza_preview_matches_normalized_triangle_render() -> None:
    raw_triangle = {
        "type": "triangle",
        "x1": 10.0,
        "y1": 8.0,
        "x2": 26.0,
        "y2": 14.0,
        "x3": 13.0,
        "y3": 30.0,
        "color": [220, 40, 50, 200],
    }

    normalized = normalize_forza_shape_dict(raw_triangle)
    expected = render_shapes(
        [shape_from_json(normalized)],
        40,
        40,
        background=(255, 255, 255),
    )

    actual = render_forza_preview([raw_triangle], 40, 40, background=(255, 255, 255))

    np.testing.assert_array_equal(actual, expected)


def test_render_forza_preview_autofits_off_canvas_shapes() -> None:
    off_canvas_circle = {
        "type": "circle",
        "x": 2.0,
        "y": 20.0,
        "r": 6.0,
        "color": [50, 60, 70, 255],
    }

    actual = render_forza_preview([off_canvas_circle], 40, 40, background=(255, 255, 255))

    non_background = np.argwhere(np.any(actual[:, :, :3] != 255, axis=2))
    assert non_background.size > 0
    assert non_background[:, 1].min() >= 0
