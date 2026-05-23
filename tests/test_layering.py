from __future__ import annotations

from fd6.shapegen.layering import order_shapes_for_output
from fd6.shapegen.shapes import RotatedRectangle


def test_anime_layer_order_puts_dark_ink_after_saturated_color() -> None:
    red_collar = RotatedRectangle(color=(210, 10, 20, 220), x=20, y=20, hw=18, hh=5, angle=15)
    black_hair = RotatedRectangle(color=(5, 5, 5, 255), x=21, y=20, hw=15, hh=4, angle=15)

    ordered = order_shapes_for_output([black_hair, red_collar], 64, 64, "anime")

    assert ordered == [red_collar, black_hair]


def test_anime_layer_order_keeps_thin_lines_late() -> None:
    skin_patch = RotatedRectangle(color=(238, 211, 188, 220), x=20, y=20, hw=22, hh=14, angle=0)
    fold_line = RotatedRectangle(color=(28, 24, 22, 255), x=20, y=20, hw=16, hh=0.8, angle=8)

    ordered = order_shapes_for_output([fold_line, skin_patch], 64, 64, "anime")

    assert ordered == [skin_patch, fold_line]


def test_none_layer_order_preserves_generation_order() -> None:
    first = RotatedRectangle(color=(5, 5, 5, 255), x=20, y=20, hw=15, hh=4, angle=15)
    second = RotatedRectangle(color=(210, 10, 20, 220), x=20, y=20, hw=18, hh=5, angle=15)

    ordered = order_shapes_for_output([first, second], 64, 64, "none")

    assert ordered == [first, second]
