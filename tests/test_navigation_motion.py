"""寻路进度只依据场景几何位移，避免水面、泡沫与光照动画掩盖卡阻。"""

import cv2
import numpy as np
import pytest

from src.navigation.beacon_nav import _scene_motion
from src.tasks._coastal_fishing_engine import _rigid_forward_progress
from src.vision.coastal_vision import coastal_forward_progress, coastal_forward_translation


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


def test_low_confidence_apparent_forward_shift_from_camera_yaw_is_rejected():
    """复现低纹理兜底漏洞：残余转镜让窄条出现 >20px“前向”，置信度却很低。"""
    before = _textured_scene()
    after = cv2.warpAffine(before, cv2.getRotationMatrix2D((640, 420), 10, 1), (1280, 720))
    response, apparent_dy = coastal_forward_progress(before, after, ocean_side="left")
    assert response < 0.4
    assert apparent_dy >= 20
    _resp, dy, dx, gap = coastal_forward_translation(before, after, ocean_side="left")
    assert not _rigid_forward_progress(dy, dx, gap, 5.0)


@pytest.mark.parametrize(("dx", "dy"), [(0, 30), (0, 90)])
def test_rigid_translation_proves_forward_progress(dx, dy):
    before = _textured_scene()
    after = cv2.warpAffine(before, np.float32([[1, 0, dx], [0, 1, dy]]), (1280, 720))
    _resp, measured_dy, measured_dx, gap = coastal_forward_translation(before, after, ocean_side="left")
    assert measured_dy == pytest.approx(dy, abs=1.0)
    assert measured_dx == pytest.approx(dx, abs=1.0)
    assert _rigid_forward_progress(measured_dy, measured_dx, gap, 5.0)


def _partially_textured_scene(textured_x0: int, textured_x1: int):
    """只有指定横向范围内的干岸有纹理，其余为低纹理平坦区域的 1280x720 画面。"""
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    frame[130:580, textured_x0:textured_x1] = _textured_scene()[130:580, textured_x0:textured_x1]
    return frame


def test_single_textured_window_is_not_forward_evidence():
    """仅一个竖窗有纹理时无法区分整体平移与局部动画，不得伪造刚性前行证据。"""
    before = _partially_textured_scene(700, 760)
    after = cv2.warpAffine(before, np.float32([[1, 0, 0], [0, 1, 30]]), (1280, 720))
    response, dy, _dx, gap = coastal_forward_translation(before, after, ocean_side="left")
    assert (response, dy, gap) == (0.0, 0.0, 0.0)
    assert not _rigid_forward_progress(dy, _dx, gap, 5.0)


def test_textureless_window_does_not_skew_consistent_translation():
    """两个一致竖窗足以证明刚性前行，第三个无纹理窗不能以零位移拉大极差。"""
    before = _partially_textured_scene(700, 840)
    after = cv2.warpAffine(before, np.float32([[1, 0, 0], [0, 1, 30]]), (1280, 720))
    response, dy, dx, gap = coastal_forward_translation(before, after, ocean_side="left")
    assert response > 0.4
    assert dy == pytest.approx(30.0, abs=1.0)
    assert _rigid_forward_progress(dy, dx, gap, 5.0)


@pytest.mark.parametrize(
    ("dy", "dx", "scene_motion"),
    [
        (3.0, 30.0, 5.0),   # 纯横滑：纵向位移近零
        (30.0, 30.0, 5.0),  # 斜向滑步：横向位移不小于前向位移
        (45.0, 1.0, 0.4),   # 只有浪花/浅水动画，干岸景物不动
        (19.0, 0.0, 5.0),   # 低于最小前向位移
        (60.0, 2.0, 5.0),   # 多窗纵向位移极差过大 -> 残余转镜
    ],
)
def test_rigid_gate_rejects_slip_and_rotation(dy, dx, scene_motion):
    gap = 60.0 if dy == 60.0 else 2.0
    assert not _rigid_forward_progress(dy, dx, gap, scene_motion)
