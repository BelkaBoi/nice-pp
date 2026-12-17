"""万象收藏礼盒角标检测与领取核实的离线回归测试（零真实点击/截屏副作用）。"""

from __future__ import annotations

from unittest.mock import MagicMock

import cv2
import numpy as np

from src.tasks.ClaimTasks import _load_bgr
from src.vision.claim_assist import (
    ENCYCLOPEDIA_CONTENT_GIFT_ROI,
    ENCYCLOPEDIA_MILESTONE_GIFT_ROI,
    ENCYCLOPEDIA_TOP_PILL_ROI,
    claim_encyclopedia_category_page,
    find_gift_badges_roi,
)

_BG = (190, 195, 200)


def _frame() -> np.ndarray:
    return np.full((720, 1280, 3), _BG, dtype=np.uint8)


def _badge_tpl() -> np.ndarray:
    tpl = _load_bgr("ui", "gift_badge.png")
    assert tpl is not None
    return tpl


def _paste_center(frame: np.ndarray, tpl: np.ndarray, cx: int, cy: int) -> None:
    h, w = tpl.shape[:2]
    frame[cy - h // 2 : cy - h // 2 + h, cx - w // 2 : cx - w // 2 + w] = tpl


class _FrameSource:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame


class _FakeRuntime:
    """只提供 claim_assist 需要的读取接口，不触碰任何真实桌面资源。"""

    stopped = False

    def __init__(self) -> None:
        self.find_text = MagicMock(return_value=None)
        self.log = MagicMock()


def _run_category_page(source: _FrameSource, runtime: _FakeRuntime, clicks: list[tuple[int, int]]):
    return claim_encyclopedia_category_page(
        runtime,
        _badge_tpl(),
        return_to_main=False,
        capture_fn=lambda: source.frame,
        click_fn=lambda x, y, _d: clicks.append((x, y)) or True,
        scroll_fn=lambda *a, **k: False,
        swipe_fn=lambda *a, **k: False,
        is_stopped=lambda: False,
    )


def test_scaled_gift_badge_needs_multi_scale_matching():
    """服饰页套装礼盒约 47px，单尺度会漏检，半分辨率等效尺度必须能命中。"""
    tpl = _badge_tpl()
    frame = _frame()
    frame[300:340, 600:640] = cv2.resize(tpl, (40, 40), interpolation=cv2.INTER_CUBIC)

    assert find_gift_badges_roi(frame, tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, scale_factors=(1,)) == []
    hits = find_gift_badges_roi(frame, tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, scale_factors=(1, 2))
    assert len(hits) == 1
    assert abs(hits[0][0] - 620) <= 2 and abs(hits[0][1] - 320) <= 2


def test_plain_orange_blob_is_not_a_gift_badge():
    """纯橙色色块不是礼盒角标，两种尺度都不得命中。"""
    tpl = _badge_tpl()
    frame = _frame()
    frame[300:340, 600:640] = (0, 140, 255)

    assert find_gift_badges_roi(frame, tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, scale_factors=(1, 2)) == []


def test_content_badge_claimed_only_after_it_disappears():
    """点击后角标消失才计为领取，避免"点过即报完成"。"""
    tpl = _badge_tpl()
    frame = _frame()
    _paste_center(frame, tpl, 600, 300)
    source = _FrameSource(frame)
    clicks: list[tuple[int, int]] = []
    claimed = _run_category_page(source, _FakeRuntime(), clicks)
    assert claimed == 0
    assert clicks, "应当至少尝试点击一次角标"

    frame2 = _frame()
    _paste_center(frame2, tpl, 600, 300)
    source2 = _FrameSource(frame2)
    clicks2: list[tuple[int, int]] = []

    def _click(x: int, y: int, _d: float) -> bool:
        clicks2.append((x, y))
        source2.frame = _frame()
        return True

    claimed2 = claim_encyclopedia_category_page(
        _FakeRuntime(),
        tpl,
        return_to_main=False,
        capture_fn=lambda: source2.frame,
        click_fn=_click,
        scroll_fn=lambda *a, **k: False,
        swipe_fn=lambda *a, **k: False,
        is_stopped=lambda: False,
    )
    assert claimed2 == 1


def _in_roi(pt: tuple[int, int], roi: tuple[int, int, int, int]) -> bool:
    return roi[0] <= pt[0] < roi[0] + roi[2] and roi[1] <= pt[1] < roi[1] + roi[3]


def test_milestone_gift_is_not_treated_as_tab_badge():
    """页签栏左端的里程碑礼盒入口不能被当成"选中页签带角标"。"""
    tpl = _badge_tpl()
    frame = _frame()
    _paste_center(frame, tpl, 450, 27)
    assert _in_roi((450, 27), ENCYCLOPEDIA_MILESTONE_GIFT_ROI)
    assert _in_roi((450, 27), ENCYCLOPEDIA_TOP_PILL_ROI)

    clicks: list[tuple[int, int]] = []
    _run_category_page(_FrameSource(frame), _FakeRuntime(), clicks)

    assert clicks == [(450, 27)]


def test_other_top_tab_badge_still_switches_tab():
    """里程碑区以外的顶部角标仍按原逻辑切页签，过滤不能误伤正常页签。"""
    tpl = _badge_tpl()
    frame = _frame()
    _paste_center(frame, tpl, 600, 27)
    assert not _in_roi((600, 27), ENCYCLOPEDIA_MILESTONE_GIFT_ROI)
    assert _in_roi((600, 27), ENCYCLOPEDIA_TOP_PILL_ROI)

    clicks: list[tuple[int, int]] = []
    _run_category_page(_FrameSource(frame), _FakeRuntime(), clicks)

    assert clicks == [(582, 47)]
