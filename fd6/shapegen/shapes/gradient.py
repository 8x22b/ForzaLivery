from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np

from fd6.shapegen.shapes.base import Shape, _clip_bbox, _clamp, _register


@dataclass
class GradientSquare(Shape):
    type_name = "gradient_square"

    x: float = 0.0
    y: float = 0.0
    hw: float = 1.0
    hh: float = 1.0
    angle: float = 0.0

    def bbox(self, w: int, h: int) -> tuple[int, int, int, int]:
        radius = math.hypot(self.hw, self.hh)
        return _clip_bbox(self.x - radius, self.y - radius, self.x + radius + 1, self.y + radius + 1, w, h)

    def rasterize_mask(self, w: int, h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        bbox = self.bbox(w, h)
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return np.zeros((0, 0), dtype=np.uint8), bbox
        xr, yr = _rotated_local_grid(x0, y0, x1, y1, self.x, self.y, self.angle)
        inside = (np.abs(xr) <= self.hw) & (np.abs(yr) <= self.hh)
        alpha = 1.0 - np.clip((yr + self.hh) / max(2.0 * self.hh, 1e-6), 0.0, 1.0)
        mask = np.where(inside, np.round(alpha * 255.0), 0.0)
        return mask.astype(np.uint8), bbox

    def mutate(self, rng: random.Random, w: int, h: int) -> "GradientSquare":
        from copy import copy as shallow_copy

        new = shallow_copy(self)
        which = rng.randint(0, 2)
        if which == 0:
            new.x = _clamp(new.x + rng.gauss(0, 16), 0, w - 1)
            new.y = _clamp(new.y + rng.gauss(0, 16), 0, h - 1)
        elif which == 1:
            new.hw = _clamp(new.hw + rng.gauss(0, 16), 1, w)
            new.hh = _clamp(new.hh + rng.gauss(0, 16), 1, h)
        else:
            new.angle = (new.angle + rng.gauss(0, 25)) % 360.0
        return new

    def to_json(self) -> dict:
        return {
            "type": self.type_name,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "hw": round(self.hw, 3),
            "hh": round(self.hh, 3),
            "angle": round(self.angle, 3),
            "color": list(self.color),
        }

    @classmethod
    def from_json(cls, data: dict) -> "GradientSquare":
        return cls(
            color=tuple(data["color"]),
            x=float(data["x"]),
            y=float(data["y"]),
            hw=float(data["hw"]),
            hh=float(data["hh"]),
            angle=float(data.get("angle", 0.0)),
        )

    @classmethod
    def random(cls, rng: random.Random, w: int, h: int) -> "GradientSquare":
        return cls(
            color=(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), 255),
            x=rng.uniform(0, w - 1),
            y=rng.uniform(0, h - 1),
            hw=rng.uniform(1, max(2, w / 8)),
            hh=rng.uniform(1, max(2, h / 8)),
            angle=rng.uniform(0, 360),
        )


@dataclass
class GradientTriangle(Shape):
    type_name = "gradient_triangle"

    x: float = 0.0
    y: float = 0.0
    hw: float = 1.0
    hh: float = 1.0
    angle: float = 0.0

    def bbox(self, w: int, h: int) -> tuple[int, int, int, int]:
        radius = math.hypot(self.hw, self.hh)
        return _clip_bbox(self.x - radius, self.y - radius, self.x + radius + 1, self.y + radius + 1, w, h)

    def rasterize_mask(self, w: int, h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        bbox = self.bbox(w, h)
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return np.zeros((0, 0), dtype=np.uint8), bbox
        xr, yr = _rotated_local_grid(x0, y0, x1, y1, self.x, self.y, self.angle)
        x_left = -self.hw
        x_right = self.hw
        span = np.clip((xr - x_left) / max(x_right - x_left, 1e-6), 0.0, 1.0)
        half_height = self.hh * (1.0 - span)
        inside = (xr >= x_left) & (xr <= x_right) & (np.abs(yr) <= half_height)
        alpha = span
        mask = np.where(inside, np.round(alpha * 255.0), 0.0)
        return mask.astype(np.uint8), bbox

    def mutate(self, rng: random.Random, w: int, h: int) -> "GradientTriangle":
        from copy import copy as shallow_copy

        new = shallow_copy(self)
        which = rng.randint(0, 2)
        if which == 0:
            new.x = _clamp(new.x + rng.gauss(0, 16), 0, w - 1)
            new.y = _clamp(new.y + rng.gauss(0, 16), 0, h - 1)
        elif which == 1:
            new.hw = _clamp(new.hw + rng.gauss(0, 16), 1, w)
            new.hh = _clamp(new.hh + rng.gauss(0, 16), 1, h)
        else:
            new.angle = (new.angle + rng.gauss(0, 25)) % 360.0
        return new

    def to_json(self) -> dict:
        return {
            "type": self.type_name,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "hw": round(self.hw, 3),
            "hh": round(self.hh, 3),
            "angle": round(self.angle, 3),
            "color": list(self.color),
        }

    @classmethod
    def from_json(cls, data: dict) -> "GradientTriangle":
        return cls(
            color=tuple(data["color"]),
            x=float(data["x"]),
            y=float(data["y"]),
            hw=float(data["hw"]),
            hh=float(data["hh"]),
            angle=float(data.get("angle", 0.0)),
        )

    @classmethod
    def random(cls, rng: random.Random, w: int, h: int) -> "GradientTriangle":
        return cls(
            color=(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), 255),
            x=rng.uniform(0, w - 1),
            y=rng.uniform(0, h - 1),
            hw=rng.uniform(1, max(2, w / 8)),
            hh=rng.uniform(1, max(2, h / 8)),
            angle=rng.uniform(0, 360),
        )


def _rotated_local_grid(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    center_x: float,
    center_y: float,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    ys = np.arange(y0, y1, dtype=np.float32) - center_y
    xs = np.arange(x0, x1, dtype=np.float32) - center_x
    xg, yg = np.meshgrid(xs, ys)
    xr = cos_a * xg + sin_a * yg
    yr = -sin_a * xg + cos_a * yg
    return xr, yr


_register(GradientSquare)
_register(GradientTriangle)
