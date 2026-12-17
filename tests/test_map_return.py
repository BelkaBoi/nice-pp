"""地图返海的场景识别回归。"""

from unittest.mock import MagicMock

import cv2
import numpy as np

from src.navigation.map_return import is_star_sea_island


def test_orange_bazaar_exit_icon_is_not_star_sea_home():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[17:63, 847:890] = cv2.cvtColor(np.uint8([[[20, 200, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
    runtime = MagicMock()
    runtime.find_text.return_value = None

    assert not is_star_sea_island(frame, runtime=runtime)


def test_star_sea_island_requires_visible_home_text():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    runtime = MagicMock()
    runtime.find_text.return_value = object()

    assert is_star_sea_island(frame, runtime=runtime)
    runtime.find_text.assert_called_once_with(
        ("回家", "Home", "Return Home", "Go Home"), roi=(820, 5, 160, 80), frame=frame, exact=True,
    )
