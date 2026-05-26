from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

import numpy as np

from fd6.shapegen.shapes.base import Shape, _clip_bbox, _clamp, _register


@dataclass
class Triangle(Shape):
    type_name = "triangle"

    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    x3: float = 0.0
    y3: float = 0.0

    def bbox(self, w: int, h: int) -> tuple[int, int, int, int]:
        xs = (self.x1, self.x2, self.x3)
        ys = (self.y1, self.y2, self.y3)
        return _clip_bbox(min(xs), min(ys), max(xs) + 1, max(ys) + 1, w, h)

    def rasterize_mask(self, w: int, h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        bbox = self.bbox(w, h)
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return np.zeros((0, 0), dtype=np.uint8), bbox
        ys = np.arange(y0, y1, dtype=np.float32)
        xs = np.arange(x0, x1, dtype=np.float32)
        xg, yg = np.meshgrid(xs, ys)
        # Barycentric sign-of-edge test
        def edge(ax, ay, bx, by, px, py):
            return (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        d1 = edge(self.x1, self.y1, self.x2, self.y2, xg, yg)
        d2 = edge(self.x2, self.y2, self.x3, self.y3, xg, yg)
        d3 = edge(self.x3, self.y3, self.x1, self.y1, xg, yg)
        has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        mask = ~(has_neg & has_pos)
        return (mask.astype(np.uint8) * 255), bbox

    def mutate(self, rng: random.Random, w: int, h: int) -> "Triangle":
        from copy import copy as shallow_copy
        new = shallow_copy(self)
        vertex = rng.randint(0, 2)
        dx, dy = rng.gauss(0, 16), rng.gauss(0, 16)
        if vertex == 0:
            new.x1 = _clamp(new.x1 + dx, 0, w - 1)
            new.y1 = _clamp(new.y1 + dy, 0, h - 1)
        elif vertex == 1:
            new.x2 = _clamp(new.x2 + dx, 0, w - 1)
            new.y2 = _clamp(new.y2 + dy, 0, h - 1)
        else:
            new.x3 = _clamp(new.x3 + dx, 0, w - 1)
            new.y3 = _clamp(new.y3 + dy, 0, h - 1)
        return new

    def to_json(self) -> dict:
        return {
            "type": self.type_name,
            "x1": round(self.x1, 3), "y1": round(self.y1, 3),
            "x2": round(self.x2, 3), "y2": round(self.y2, 3),
            "x3": round(self.x3, 3), "y3": round(self.y3, 3),
            "color": list(self.color),
        }

    @classmethod
    def from_json(cls, data: dict) -> "Triangle":
        if {"x", "y", "hw", "hh"}.issubset(data):
            return _triangle_from_forza_primitive(
                color=tuple(data["color"]),
                center_x=float(data["x"]),
                center_y=float(data["y"]),
                hw=float(data["hw"]),
                hh=float(data["hh"]),
                angle=float(data.get("angle", 0.0)),
            )
        return cls(
            color=tuple(data["color"]),
            x1=float(data["x1"]), y1=float(data["y1"]),
            x2=float(data["x2"]), y2=float(data["y2"]),
            x3=float(data["x3"]), y3=float(data["y3"]),
        )

    @classmethod
    def random(cls, rng: random.Random, w: int, h: int) -> "Triangle":
        cx, cy = rng.uniform(0, w - 1), rng.uniform(0, h - 1)
        spread = max(4, min(w, h) / 8)
        return cls(
            color=(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), 128),
            x1=_clamp(cx + rng.gauss(0, spread), 0, w - 1),
            y1=_clamp(cy + rng.gauss(0, spread), 0, h - 1),
            x2=_clamp(cx + rng.gauss(0, spread), 0, w - 1),
            y2=_clamp(cy + rng.gauss(0, spread), 0, h - 1),
            x3=_clamp(cx + rng.gauss(0, spread), 0, w - 1),
            y3=_clamp(cy + rng.gauss(0, spread), 0, h - 1),
        )


def _triangle_from_forza_primitive(
    *,
    color: tuple[int, int, int, int],
    center_x: float,
    center_y: float,
    hw: float,
    hh: float,
    angle: float,
) -> Triangle:
    vertices = (
        _rotate_vertex(center_x, center_y, hw, 0.0, angle),
        _rotate_vertex(center_x, center_y, -hw, -hh, angle),
        _rotate_vertex(center_x, center_y, -hw, hh, angle),
    )
    return Triangle(
        color=color,
        x1=vertices[0][0],
        y1=vertices[0][1],
        x2=vertices[1][0],
        y2=vertices[1][1],
        x3=vertices[2][0],
        y3=vertices[2][1],
    )


def _rotate_vertex(
    center_x: float,
    center_y: float,
    local_x: float,
    local_y: float,
    angle: float,
) -> tuple[float, float]:
    radians = math.radians(angle)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    return (
        center_x + local_x * cos_a - local_y * sin_a,
        center_y + local_x * sin_a + local_y * cos_a,
    )


_register(Triangle)
