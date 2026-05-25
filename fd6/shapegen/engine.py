from __future__ import annotations

import random
import time
from typing import Iterable

import numpy as np

from fd6.shapegen.engine_types import EngineConfig, EngineEvent
from fd6.shapegen.fastcore_loader import load_fastcore
from fd6.shapegen.shapes import Shape, shape_from_json


MAX_CONSECUTIVE_SKIPS = 20


class Engine:
    """Image -> shapes generator backed by the native fastcore extension."""

    def __init__(
        self,
        target_rgb: np.ndarray,
        config: EngineConfig,
        alpha_mask: np.ndarray | None = None,
    ) -> None:
        if target_rgb.ndim != 3 or target_rgb.shape[2] != 3:
            raise ValueError("target_rgb must be HxWx3 RGB uint8")

        self.config = config
        self.profile = config.profile
        self.target = target_rgb.astype(np.uint8)
        self.h, self.w = self.target.shape[:2]
        self.alpha_mask = alpha_mask.astype(np.uint8) if alpha_mask is not None else None
        if self.alpha_mask is not None:
            mask3 = (self.alpha_mask > 0)[:, :, None]
            self.target = self.target * mask3.astype(np.uint8)
            initial_canvas = np.full((self.h, self.w, 3), 40, dtype=np.uint8)
        else:
            avg = self.target.reshape(-1, 3).mean(axis=0).astype(np.uint8)
            initial_canvas = np.tile(avg, (self.h, self.w, 1)).astype(np.uint8)

        self.shapes: list[Shape] = []
        self._stop = False
        self._pause = False
        self._canvas_dirty = False
        seed = config.seed or (int(time.time() * 1000) & 0xFFFFFFFF)
        self.rng = random.Random(seed)

        fastcore = load_fastcore()
        alpha_bytes = self.alpha_mask.tobytes() if self.alpha_mask is not None else None
        max_threads = max(0, int(self.profile.max_threads))
        self._core = fastcore.FastCoreEngine(
            self.target.tobytes(),
            self.w,
            self.h,
            initial_canvas.tobytes(),
            max_threads,
            alpha_bytes,
            getattr(self.profile, "compute_backend", "cpu"),
        )
        self.backend = str(self._core.backend_name())
        self.canvas = initial_canvas
        self.rms = float(self._core.current_rms())
        self.start_rms = self.rms

    def request_stop(self) -> None:
        self._stop = True

    def set_pause(self, paused: bool) -> None:
        self._pause = paused

    def _refresh_canvas(self) -> np.ndarray:
        if not self._canvas_dirty:
            return self.canvas
        data = self._core.canvas_bytes()
        canvas = np.frombuffer(data, dtype=np.uint8).reshape((self.h, self.w, 3)).copy()
        self.canvas = canvas
        self._canvas_dirty = False
        return canvas

    def _preview_canvas(self) -> np.ndarray:
        canvas = self._refresh_canvas()
        if self.alpha_mask is not None:
            return np.dstack([canvas, self.alpha_mask]).copy()
        return canvas.copy()

    def seed_shapes(self, shapes: list[Shape]) -> None:
        """Resume mode: replay shapes onto the canvas before generation starts."""

        for shape in shapes:
            result = self._core.commit_shape(shape.to_json(), False)
            self.rms = float(result["rms"])
            self.shapes.append(shape)
            self._canvas_dirty = True
        self._refresh_canvas()

    def _step(self, types: list[str]) -> dict | None:
        progress = len(self.shapes) / max(1, self.profile.stop_at - 1)
        record = self._core.step(
            types,
            max(1, int(self.profile.random_samples)),
            max(1, int(self.profile.mutated_samples)),
            self.rng.randint(0, 2**31 - 1),
            max(0, int(self.profile.local_refine_samples)),
            float(progress),
            bool(self.profile.detail_phases),
            float(self.profile.overpaint_penalty),
            float(self.profile.detail_boost),
            [int(value) for value in self.profile.alpha_values],
            float(self.profile.edge_purity_penalty),
        )
        if record is None:
            return None
        self.rms = float(record["rms"])
        self._canvas_dirty = True
        self.shapes.append(shape_from_json(record))
        return record

    def _saturation_message(self) -> str:
        base = (
            f"Stopped early at {len(self.shapes)} shapes - the residual error is saturated "
            f"after {MAX_CONSECUTIVE_SKIPS} consecutive non-improving searches."
        )
        if self.alpha_mask is not None:
            return (
                base
                + " Try increasing 'Random samples' or enabling smaller shape types "
                "to fit the opaque region more precisely."
            )
        return base + " Try increasing 'Random samples' or using additional shape types."

    def run(self) -> Iterable[EngineEvent]:
        types = [t for t in self.profile.shape_types if t] or ["rotated_ellipse"]
        save_at = set(self.profile.save_at)
        try:
            consecutive_skips = 0
            while len(self.shapes) < self.profile.stop_at and not self._stop:
                while self._pause and not self._stop:
                    time.sleep(0.05)

                record = self._step(types)
                if record is None:
                    consecutive_skips += 1
                    if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                        yield EngineEvent(
                            kind="done",
                            shape_count=len(self.shapes),
                            rms=self.rms,
                            canvas=self._preview_canvas(),
                            message=self._saturation_message(),
                        )
                        return
                    continue

                consecutive_skips = 0
                count = len(self.shapes)
                yield EngineEvent(kind="shape_committed", shape_count=count, rms=self.rms)

                if self.profile.preview_every and count % self.profile.preview_every == 0:
                    yield EngineEvent(
                        kind="preview",
                        shape_count=count,
                        rms=self.rms,
                        canvas=self._preview_canvas(),
                    )

                if count in save_at or (self.profile.save_every and count % self.profile.save_every == 0):
                    yield EngineEvent(kind="checkpoint", shape_count=count, rms=self.rms)

            yield EngineEvent(
                kind="done",
                shape_count=len(self.shapes),
                rms=self.rms,
                canvas=self._preview_canvas(),
            )
        except Exception as exc:
            yield EngineEvent(kind="error", message=f"{type(exc).__name__}: {exc}")
