from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fd6.shapegen.profile import Profile


@dataclass
class EngineConfig:
    profile: Profile
    seed: int = 0  # 0 -> time-based


@dataclass
class EngineEvent:
    """Event emitted at preview/save points. The worker translates these into Qt signals."""

    kind: str  # "shape_committed" | "checkpoint" | "preview" | "done" | "error"
    shape_count: int = 0
    rms: float = 0.0
    canvas: np.ndarray | None = None  # uint8 (H, W, 3/4); only set for preview/done
    message: str = ""
