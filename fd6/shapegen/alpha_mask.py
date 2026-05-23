from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def clean_sticker_alpha_mask(alpha: np.ndarray, threshold: int = 96) -> np.ndarray:
    """Remove low-confidence background-removal fringe from sticker alpha masks."""

    if alpha.ndim != 2:
        raise ValueError("alpha mask must be a 2D uint8 array")
    threshold = int(np.clip(threshold, 1, 255))
    binary = np.where(alpha.astype(np.uint8, copy=False) >= threshold, 255, 0).astype(np.uint8)
    image = Image.fromarray(binary, "L")
    eroded = image.filter(ImageFilter.MinFilter(3))
    return np.asarray(eroded, dtype=np.uint8)
