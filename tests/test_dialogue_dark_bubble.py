"""每日播报深色气泡与进游推进的离线回归测试（零真实截屏/输入副作用）。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from src.tasks.LauncherTask import LauncherTask
from src.vision.dialogue_pickup_vision import (
    ARROW_ROI,
    BUBBLE_INTERIOR_ROI,
    QUOTE_ROI,
    DialogueDetector,
    DialogueHit,
)

_DARK_BUBBLE_BGR = (57, 76, 82)


def _frame(fill: tuple[int, int, int]) -> np.ndarray:
    return np.full((720, 1280, 3), fill, dtype=np.uint8)


def _paste(frame: np.ndarray, item: tuple[str, np.ndarray, np.ndarray], roi: tuple[int, int, int, int]) -> None:
    """把带 alpha 的视觉模板贴到 ROI 中心，用于构造确定性的合成帧。"""
    _, bgr, alpha = item
    rx, ry, rw, rh = roi
    h, w = bgr.shape[:2]
    x = rx + (rw - w) // 2
    y = ry + (rh - h) // 2
    patch = frame[y : y + h, x : x + w]
    mask = (alpha.astype(np.float32) / 255.0)[..., None]
    patch[:] = (bgr.astype(np.float32) * mask + patch.astype(np.float32) * (1.0 - mask)).astype(np.uint8)


def _template(detector: DialogueDetector, name: str) -> tuple[str, np.ndarray, np.ndarray]:
    for item in (*detector._arrow_templates, detector._quote_template):
        if item is not None and item[0] == name:
            return item
    raise AssertionError(f"缺少视觉模板 {name}")


def _add_bubble_text(frame: np.ndarray) -> None:
    """在气泡内加入深色文字像素，满足奶油体的墨迹比例下限。"""
    x, y, _, _ = BUBBLE_INTERIOR_ROI
    for offset in range(0, 120, 6):
        frame[y + 40 + offset // 6, x + 60 + offset : x + 96 + offset] = (40, 48, 52)


def test_dark_broadcast_bubble_with_continue_icon_is_detected():
    """每日播报是深色底奶油字气泡，必须靠继续图标识别为可推进对话。"""
    detector = DialogueDetector()
    frame = _frame(_DARK_BUBBLE_BGR)
    _paste(frame, _template(detector, "continue_cream.png"), ARROW_ROI)

    hit = detector.detect(frame, include_waiting=True)

    assert hit is not None
    assert hit.kind == "teardrop"
    assert detector._has_cream_bubble_body(frame) is False


def test_dark_frame_without_continue_icon_is_not_dialogue():
    """深色世界背景本身不能当成对话，避免误按交互键。"""
    detector = DialogueDetector()
    assert detector.detect(_frame(_DARK_BUBBLE_BGR), include_waiting=True) is None
    assert detector.detect(_frame((0, 0, 0)), include_waiting=True) is None


def test_cream_dialogue_path_still_requires_quote_watermark():
    """奶油气泡原有链路（引号门控 + 继续图标）不得被深色回退放宽。"""
    detector = DialogueDetector()
    cream = (212, 234, 236)
    only_arrow = _frame(cream)
    _add_bubble_text(only_arrow)
    _paste(only_arrow, _template(detector, "continue_cream.png"), ARROW_ROI)
    assert detector.detect(only_arrow) is None

    full = _frame(cream)
    _add_bubble_text(full)
    _paste(full, _template(detector, "bubble_quote.png"), QUOTE_ROI)
    _paste(full, _template(detector, "continue_cream.png"), ARROW_ROI)
    hit = detector.detect(full)
    assert hit is not None and hit.kind == "teardrop"


def test_launcher_intro_dialogue_accepts_only_continue_markers():
    """进游阶段只会按交互键推进，分支选项与等待动画都不得触发按键。"""
    task = object.__new__(LauncherTask)
    task._intro_dialogue_detector = SimpleNamespace(ready=True, detect=lambda _f: DialogueHit("choice", "choice_1", 1.0, 1.0))
    assert task._has_intro_dialogue(np.zeros((720, 1280, 3), dtype=np.uint8)) is False

    task._intro_dialogue_detector = SimpleNamespace(ready=True, detect=lambda _f: DialogueHit("waiting", "dots", 1.0, 1.0))
    assert task._has_intro_dialogue(np.zeros((720, 1280, 3), dtype=np.uint8)) is False

    task._intro_dialogue_detector = SimpleNamespace(ready=True, detect=lambda _f: None)
    assert task._has_intro_dialogue(np.zeros((720, 1280, 3), dtype=np.uint8)) is False

    task._intro_dialogue_detector = SimpleNamespace(
        ready=True, detect=lambda _f: DialogueHit("teardrop", "continue_cream.png", 1.0, 1.0)
    )
    assert task._has_intro_dialogue(np.zeros((720, 1280, 3), dtype=np.uint8)) is True


def test_launcher_intro_dialogue_is_noop_without_templates():
    """模板缺失时不得抛异常，也不得盲目按键。"""
    task = object.__new__(LauncherTask)
    task._intro_dialogue_detector = SimpleNamespace(ready=False, detect=MagicMock(side_effect=AssertionError("不应调用")))
    assert task._has_intro_dialogue(np.zeros((720, 1280, 3), dtype=np.uint8)) is False
