"""寻路进度只依据场景几何位移，避免水面、泡沫与光照动画掩盖卡阻。"""

import cv2
import numpy as np
import pytest

from src.navigation.beacon_nav import _scene_motion


def _textured_scene():
    gray = np.random.default_rng(7).integers(40, 180, (720, 1280), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_water_and_foam_animation_is_not_forward_progress():
    before = _textured_scene()
    before[440:700] = (160, 130, 25)
    after = before.copy()
    for y in range(445, 690, 32):
        before[y:y + 7] = (210, 220, 220)
        after[y + 11:y + 18] = (210, 220, 220)
    assert _scene_motion(before, after) < 1.0


@pytest.mark.parametrize(("dx", "dy"), [(0, 9), (-7, 0), (4, 9)])
def test_scene_translation_is_measured_as_geometric_progress(dx, dy):
    before = _textured_scene()
    after = cv2.warpAffine(before, np.float32([[1, 0, dx], [0, 1, dy]]), (1280, 720))
    assert _scene_motion(before, after) == pytest.approx(float(np.hypot(dx, dy)), abs=0.5)


def test_missing_or_textureless_scene_is_not_confident_stall_evidence():
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    assert _scene_motion(None, frame) > 2.2
    assert _scene_motion(frame, frame) > 2.2


def test_fixed_action_hud_does_not_turn_moving_beach_into_stall():
    before = np.full((720, 1280, 3), 130, dtype=np.uint8)
    after = before.copy()
    texture = _textured_scene()
    # 低纹理沙滩上，固定的餐食和工具 HUD 比实际场景更容易提供角点。
    before[510:620, 1010:1220] = texture[510:620, 1010:1220]
    after[510:620, 1010:1220] = before[510:620, 1010:1220]
    before[270:390, 860:970] = texture[270:390, 860:970]
    after[270:390, 868:978] = texture[270:390, 860:970]
    assert _scene_motion(before, after) == pytest.approx(8.0, abs=0.5)


def test_action_hud_alone_is_not_confident_stall_evidence():
    frame = np.full((720, 1280, 3), 130, dtype=np.uint8)
    frame[510:620, 1010:1220] = _textured_scene()[510:620, 1010:1220]
    assert _scene_motion(frame, frame) > 2.2
