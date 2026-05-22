from __future__ import annotations

from pathlib import Path
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget, QSplitter
)

from fd6.gui.widgets import ImageView


class PreviewPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal, self)
        self.source_view = ImageView("Source", self)
        self.preview_view = ImageView("Preview", self)
        splitter.addWidget(self.source_view)
        splitter.addWidget(self.preview_view)
        splitter.setSizes([500, 500])
        layout.addWidget(splitter, stretch=1)

        info_row = QHBoxLayout()
        self.status_label = QLabel("Idle.", self)
        self.status_label.setStyleSheet("color: #aaa;")
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        info_row.addWidget(self.status_label, stretch=1)
        info_row.addWidget(self.progress, stretch=2)
        layout.addLayout(info_row)
        self._progress_started_at: float | None = None
        self._progress_samples: list[tuple[float, int]] = []

    @staticmethod
    def _format_eta(seconds: float) -> str:
        seconds = max(0, int(round(seconds)))
        if seconds < 60:
            return f"{seconds}s"
        minutes, seconds = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes}m {seconds:02d}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"

    def _estimate_eta(self, count: int, total: int, now: float) -> float | None:
        if count <= 0:
            return None
        if self._progress_started_at is None:
            return None
        remaining = max(0, total - count)
        if remaining == 0:
            return 0.0

        rates: list[float] = []
        elapsed = now - self._progress_started_at
        if elapsed > 0:
            rates.append(count / elapsed)
        for sample_time, sample_count in reversed(self._progress_samples[:-1]):
            delta_count = count - sample_count
            delta_time = now - sample_time
            if delta_count > 0 and delta_time > 0:
                rates.append(delta_count / delta_time)
                break
        rates = [rate for rate in rates if rate > 0]
        if not rates:
            return None
        return remaining / min(rates)

    def set_source(self, path: str | Path) -> None:
        self.source_view.set_path(str(path))
        self.preview_view.clear_image()
        self.progress.setValue(0)
        self._progress_started_at = time.monotonic()
        self._progress_samples = []
        self.status_label.setText(
            "Idle — give the FD6 engine a moment to start. "
            "First-shape startup can take anywhere from a few seconds to several "
            "minutes depending on profile (random/mutated samples) and image size."
        )

    def set_queued_source(self, path: str | Path, queued_count: int = 1) -> None:
        self.source_view.set_path(str(path))
        self.preview_view.clear_image()
        self.progress.setValue(0)
        self._progress_started_at = None
        self._progress_samples = []
        suffix = "image" if queued_count == 1 else "images"
        self.status_label.setText(f"Queued {queued_count} {suffix}. Click Start to generate.")

    def on_progress(self, count: int, total: int, rms: float) -> None:
        pct = int(round(100 * count / max(1, total)))
        self.progress.setValue(min(100, pct))
        now = time.monotonic()
        if self._progress_started_at is None:
            self._progress_started_at = now
        self._progress_samples.append((now, count))
        self._progress_samples = self._progress_samples[-20:]
        eta_text = "calculating"
        remaining = self._estimate_eta(count, total, now)
        if remaining is not None:
            eta_text = self._format_eta(remaining)
        self.status_label.setText(f"Shape {count}/{total}   RMS={rms:.2f}   ETA {eta_text}")

    def on_preview(self, arr) -> None:
        self.preview_view.set_numpy(arr)

    def reset(self) -> None:
        self.progress.setValue(0)
        self._progress_started_at = None
        self._progress_samples = []
        self.status_label.setText("Idle.")
        self.source_view.clear_image()
        self.preview_view.clear_image()
