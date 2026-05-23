from __future__ import annotations

import numpy as np
import pytest

from fd6.shapegen.alpha_mask import clean_sticker_alpha_mask


def test_clean_sticker_alpha_mask_drops_low_alpha_fringe() -> None:
    alpha = np.zeros((7, 7), dtype=np.uint8)
    alpha[1:6, 1:6] = 80
    alpha[2:5, 2:5] = 255

    cleaned = clean_sticker_alpha_mask(alpha, threshold=96)

    assert cleaned[1, 1] == 0
    assert cleaned[3, 3] == 255


def test_clean_sticker_alpha_mask_removes_single_pixel_specks() -> None:
    alpha = np.zeros((7, 7), dtype=np.uint8)
    alpha[1, 1] = 255
    alpha[2:5, 2:5] = 255

    cleaned = clean_sticker_alpha_mask(alpha, threshold=96)

    assert cleaned[1, 1] == 0
    assert cleaned[3, 3] == 255


def test_clean_sticker_alpha_mask_erodes_outer_fringe_by_one_pixel() -> None:
    alpha = np.zeros((5, 5), dtype=np.uint8)
    alpha[1:4, 1:4] = 255

    cleaned = clean_sticker_alpha_mask(alpha, threshold=96)

    assert cleaned[1, 2] == 0
    assert cleaned[2, 1] == 0
    assert cleaned[2, 2] == 255


def test_clean_sticker_alpha_mask_rejects_non_2d_input() -> None:
    with pytest.raises(ValueError):
        clean_sticker_alpha_mask(np.zeros((2, 2, 1), dtype=np.uint8))
