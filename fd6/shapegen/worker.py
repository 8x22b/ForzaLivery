from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QThread, Signal

from fd6.inject.preview_render import render_forza_preview
from fd6.shapegen.alpha_mask import clean_sticker_alpha_mask
from fd6.shapegen.engine import Engine, EngineConfig
from fd6.shapegen.layering import order_shapes_for_output
from fd6.shapegen.profile import Profile
from fd6.io.exporter import save_json
from fd6.io.json_schema import FD6Document


class GenerationWorker(QObject):
    """Wraps Engine.run() in a QThread-friendly object. Emits Qt signals for the GUI."""

    progress = Signal(int, int, float)  # shape_count, total, rms
    preview = Signal(object)            # np.ndarray (H,W,3) uint8
    backend_ready = Signal(str)         # "gpu" or "cpu" after fastcore initializes
    finished = Signal(str)              # final json output path
    error = Signal(str)
    checkpoint_written = Signal(str)    # checkpoint json path

    def __init__(self, image_path: Path, profile: Profile, output_dir: Path | None = None, sticker_mode: bool = False) -> None:
        super().__init__()
        self.image_path = Path(image_path)
        self.profile = profile
        self.output_dir = Path(output_dir) if output_dir else self.image_path.parent / self.image_path.stem
        self.sticker_mode = sticker_mode  # When True, keep source alpha and skip transparent areas
        self._engine: Engine | None = None
        self._paused = False
        self._stop_requested = False

    @staticmethod
    def _save_preview_png(canvas: np.ndarray, path: Path) -> None:
        if canvas.ndim != 3 or canvas.shape[2] not in (3, 4):
            raise ValueError("preview canvas must be HxWx3 or HxWx4 uint8")
        arr = canvas.astype(np.uint8, copy=False)
        Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB").save(path)

    def _output_shapes(self, width: int, height: int):
        if self._engine is None:
            return []
        return order_shapes_for_output(
            self._engine.shapes,
            width,
            height,
            getattr(self.profile, "layer_ordering", "none"),
        )

    def _output_preview(self, target: np.ndarray) -> np.ndarray | None:
        if self._engine is None:
            return None
        shapes = self._output_shapes(target.shape[1], target.shape[0])
        # Always re-render the final preview from the exported shape list instead
        # of showing the native engine canvas. This keeps the finished preview,
        # saved PNG, and Upload JSON path in sync even when fastcore uses
        # internal-only primitives (for example line candidates that export as
        # rotated rectangles) or a different working background.
        if self.sticker_mode:
            return render_forza_preview(
                shapes,
                target.shape[1],
                target.shape[0],
                transparent_bg=True,
            )
        return render_forza_preview(
            shapes,
            target.shape[1],
            target.shape[0],
            background=(255, 255, 255),
        )

    def stop(self) -> None:
        self._stop_requested = True
        if self._engine:
            self._engine.request_stop()

    def set_pause(self, paused: bool) -> None:
        self._paused = paused
        if self._engine:
            self._engine.set_pause(paused)

    def run(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            img = Image.open(self.image_path)
            alpha_mask: np.ndarray | None = None  # None = full opacity (treat all pixels equally)
            has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
            if has_alpha:
                rgba = img.convert("RGBA")
                if self.sticker_mode:
                    # Keep transparency: extract alpha mask, use RGB channels as target
                    # (transparent areas keep whatever RGB they had — we ignore them via the mask)
                    arr_rgba = np.asarray(rgba, dtype=np.uint8)
                    img = Image.fromarray(arr_rgba[:, :, :3], "RGB")
                    alpha_mask = clean_sticker_alpha_mask(arr_rgba[:, :, 3].copy())
                else:
                    # Default: composite onto white to avoid leaking under-transparent RGB junk
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[3])
                    img = bg
            else:
                img = img.convert("RGB")
            # When "Add white background" mode is active (sticker_mode False), also
            # pad non-square images to a square white canvas. This makes the FH6
            # vinyl-group canvas (which is square) fill cleanly with white outside
            # the original image rect, instead of leaving transparent strips.
            if not self.sticker_mode and img.size[0] != img.size[1]:
                side = max(img.size)
                square = Image.new("RGB", (side, side), (255, 255, 255))
                offset = ((side - img.size[0]) // 2, (side - img.size[1]) // 2)
                square.paste(img, offset)
                img = square
            # Downscale to profile.max_resolution along the longer side.
            mr = self.profile.max_resolution
            if max(img.size) > mr:
                scale = mr / max(img.size)
                new_size = (max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale)))
                img = img.resize(new_size, Image.LANCZOS)
                if alpha_mask is not None:
                    am_img = Image.fromarray(alpha_mask, "L").resize(new_size, Image.LANCZOS)
                    alpha_mask = np.asarray(am_img, dtype=np.uint8)
            target = np.asarray(img, dtype=np.uint8)

            self._engine = Engine(target, EngineConfig(profile=self.profile), alpha_mask=alpha_mask)
            self.backend_ready.emit(str(getattr(self._engine, "backend", "cpu")))
            if self._stop_requested:
                self._engine.request_stop()
            stem = self.image_path.stem
            final_path = self.output_dir / f"{stem}.json"
            preview_path = self.output_dir / f"{stem}.png"

            for event in self._engine.run():
                if event.kind == "shape_committed":
                    self.progress.emit(event.shape_count, self.profile.stop_at, event.rms)
                elif event.kind == "preview" and event.canvas is not None:
                    self.preview.emit(event.canvas)
                elif event.kind == "checkpoint":
                    cp_path = self.output_dir / f"{stem}_{event.shape_count}.json"
                    output_shapes = self._output_shapes(target.shape[1], target.shape[0])
                    doc = FD6Document.from_engine(
                        source_image=self.image_path.name,
                        image_size=(target.shape[1], target.shape[0]),
                        shapes=output_shapes,
                        profile_name=self.profile.name,
                        sticker_mode=self.sticker_mode,
                    )
                    save_json(doc, cp_path)
                    self.checkpoint_written.emit(str(cp_path))
                elif event.kind == "error":
                    self.error.emit(event.message)
                    return
                elif event.kind == "done":
                    preview_canvas = self._output_preview(target)
                    if preview_canvas is not None:
                        self.preview.emit(preview_canvas)
                        self._save_preview_png(preview_canvas, preview_path)
                    output_shapes = self._output_shapes(target.shape[1], target.shape[0])
                    doc = FD6Document.from_engine(
                        source_image=self.image_path.name,
                        image_size=(target.shape[1], target.shape[0]),
                        shapes=output_shapes,
                        profile_name=self.profile.name,
                        sticker_mode=self.sticker_mode,
                    )
                    save_json(doc, final_path)
                    self.finished.emit(str(final_path))
                    return
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")
