"""《星布谷地》足迹手册与万象收藏零 OCR 橙色礼盒角标扫描及通用领奖循环。

同时服务于独立日常领奖任务（``src/tasks/ClaimTasks.py``）与常驻辅助（``src/tasks/ResidentAssistTask.py``），
全部输入经 ``PPRuntime`` 透明适配 ChildSession 与普通桌面后台模式。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.runtime.pp_runtime import find_text_multiline
from src.runtime.task_clock import task_time
from src.vision.paths import vision_path

# 足迹手册（1280×720）校准 ROI
FOOTPRINTS_HEADER_ROI = (30, 15, 260, 75)
FOOTPRINTS_HEADER_KEYWORDS = (
    "足迹手册",
    "络米足迹",
    "常驻",
    "Loomix Footprints",
    "Footprints",
    "Ongoing",
    "Permanent",
)
FOOTPRINTS_TOP_TABS_ROI = (25, 10, 425, 68)
FOOTPRINTS_DAILY_TAB_BADGE_ROI = (260, 0, 220, 68)
FOOTPRINTS_DAILY_HINT_ROI = (20, 175, 920, 115)
FOOTPRINTS_DAILY_ANIM_ROI = (40, 180, 1180, 460)
FOOTPRINTS_DAILY_REWARD_ROI = (860, 400, 400, 240)
FOOTPRINTS_HUD_ENTRY_ROI = (900, 0, 380, 100)
FOOTPRINTS_SIDEBAR_ROI = (40, 68, 105, 632)
FOOTPRINTS_CARDS_ROI = (140, 100, 1030, 610)
FOOTPRINTS_JUMP_UP_ROI = (1135, 145, 115, 105)
FOOTPRINTS_JUMP_UP_PT = (1191, 191)
FOOTPRINTS_JUMP_DOWN_ROI = (1135, 590, 115, 115)
FOOTPRINTS_JUMP_DOWN_PT = (1191, 650)
FOOTPRINTS_SCROLL_PT = (640, 380)
FOOTPRINTS_SCROLL_WHEEL_DELTA = -120
FOOTPRINTS_SCROLL_WHEEL_STEPS = 4
FOOTPRINTS_SCROLL_START = (640, 540)
FOOTPRINTS_SCROLL_END = (640, 240)
FOOTPRINTS_SCROLL_DURATION_MS = 160
FOOTPRINTS_SCROLL_END_HOLD_MS = 300
FOOTPRINTS_SCROLL_POST_DELAY = 0.25

# 万象收藏（1280×720）校准 ROI
ENCYCLOPEDIA_HEADER_ROI = (20, 15, 220, 75)
ENCYCLOPEDIA_MAIN_BADGE_ROI = (10, 80, 1250, 620)
ENCYCLOPEDIA_MAIN_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("植物", 584, 238),
    ("杂物", 1014, 244),
    ("家具", 258, 478),
    ("服饰", 872, 399),
    ("生物", 598, 535),
    ("菜肴", 995, 577),
    ("当前收藏值", 147, 655),
)
ENCYCLOPEDIA_TOP_PILL_ROI = (340, 6, 600, 76)
# 页签栏左端的里程碑礼盒入口；实测中心 (450,27)，右侧第一个页签图标自 x≈476 起，故右界取 482 避免吞掉页签角标
ENCYCLOPEDIA_MILESTONE_GIFT_ROI = (424, 2, 58, 66)
ENCYCLOPEDIA_MILESTONE_BAR_ROI = (280, 608, 940, 98)
ENCYCLOPEDIA_CAPSULE_ROI = (50, 605, 280, 95)
ENCYCLOPEDIA_CAPSULE_PT = (180, 656)
ENCYCLOPEDIA_GROUP_GIFT_ROI = (1110, 82, 85, 535)
ENCYCLOPEDIA_CONTENT_GIFT_ROI = (60, 82, 1165, 526)
ENCYCLOPEDIA_SCROLL_DIFF_ROI = (60, 85, 1160, 520)
ENCYCLOPEDIA_SCROLL_PT = (640, 380)
ENCYCLOPEDIA_SCROLL_WHEEL_DELTA = -120
ENCYCLOPEDIA_SCROLL_WHEEL_STEPS = 5
ENCYCLOPEDIA_SCROLL_START = (640, 540)
ENCYCLOPEDIA_SCROLL_END = (640, 180)
ENCYCLOPEDIA_SCROLL_POST_DELAY = 0.25
ENCYCLOPEDIA_MAX_SCROLL_STEPS = 16
ENCYCLOPEDIA_RETURN_PT = (1222, 40)
ENCYCLOPEDIA_CATEGORY_HEADER_ROI = (70, 15, 220, 75)
ENCYCLOPEDIA_HEADER_KEYWORDS = (
    "万象收藏",
    "Omnidex",
    "Collection Score",
    "Omnidex Score",
    "Folio Score",
)
ENCYCLOPEDIA_VALUE_HEADER_KEYWORDS = (
    "万象收藏值",
    "收藏值",
    "Collection Score",
    "Omnidex Score",
    "Folio Score",
)
ENCYCLOPEDIA_PROGRESS_KEYWORDS = (
    "收集度",
    "Collection Progress",
    "Collection Rate",
    "Completion",
    "Progress",
)
ENCYCLOPEDIA_CATEGORY_KEYWORDS = (
    "生物",
    "植物",
    "杂物",
    "家具",
    "服饰",
    "菜肴",
    "Creatures",
    "Plants",
    "Items",
    "Miscellaneous",
    "Misc",
    "Furniture",
    "Clothing",
    "Outfits",
    "Dishes",
)
FOOTPRINTS_DAILY_HINT_KEYWORDS = (
    "每日足迹行为",
    "今日已走过星球",
    "Daily Footprints",
    "Footprints Today",
    "Today's Footprints",
    "Footprints walked today",
)
CLAIM_ACTION_KEYWORDS = ("领取", "Claim")

REWARD_POPUP_PROMPT_KEYWORDS = (
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击继续",
    "Click anywhere to continue",
    "Tap anywhere to continue",
    "Click to continue",
    "Tap to continue",
    "Click the screen to continue",
    "Tap the screen to continue",
)
REWARD_POPUP_TITLE_KEYWORDS = (
    "获得物品",
    "恭喜获得",
    "Item Obtained",
    "Obtained Item",
    "Reward Obtained",
    "Congratulations",
)
REWARD_POPUP_PROMPT_ROI = (420, 560, 440, 150)
REWARD_POPUP_TITLE_ROI = (480, 110, 320, 95)

BADGE_SCAN_ROI = (10, 0, 1250, 706)
_ORANGE_BADGE_LOWER = np.array([2, 130, 160], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)
_ORANGE_JUMP_LOWER = np.array([3, 150, 180], dtype=np.uint8)
_ORANGE_JUMP_UPPER = np.array([16, 255, 255], dtype=np.uint8)


def _point_in_roi(pt: tuple[int, int], roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    return rx <= pt[0] < rx + rw and ry <= pt[1] < ry + rh


def filter_badges_in_roi(
    badges: list[tuple[int, int]],
    roi: tuple[int, int, int, int],
    *,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    matched = [pt for pt in badges if _point_in_roi(pt, roi)]
    if prioritize_sub_x is not None:
        matched.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        matched.sort(key=lambda pt: (pt[0], pt[1]))
    return matched


def find_gift_badges_roi(
    frame: np.ndarray | None,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float = 0.76,
    prioritize_sub_x: int | None = None,
    scale_factors: tuple[int, ...] = (1, 2),
) -> list[tuple[int, int]]:
    """在指定 ROI 内去重检测橙色礼盒角标中心点。

    ``scale_factors`` 中的 ``2`` 表示把 ROI 裁剪按半分辨率再匹配一次，等效于 2 倍尺度模板。
    服饰页套装礼盒实测约 47px，单尺度最高仅 0.60；半分辨率可得 0.84，
    而同页装饰性橙色图标在两种尺度下均不超过 0.53，因此不会引入误命中。
    """
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    half = crop[::2, ::2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    if int(cv2.countNonZero(cv2.inRange(hsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER))) < 14:
        return []

    raw_hits: list[tuple[float, int, int]] = []
    for factor in scale_factors:
        factor = int(factor)
        if factor <= 0:
            continue
        image = crop if factor == 1 else half
        if factor > 1 and factor != 2:
            image = crop[::factor, ::factor]
        if image.shape[0] < th or image.shape[1] < tw:
            continue
        res = cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)
        if ys.size == 0:
            continue
        raw_hits.extend(
            (float(res[y, x]), rx + int(x) * factor + (tw * factor) // 2, ry + int(y) * factor + (th * factor) // 2)
            for y, x in zip(ys, xs)
        )
    if not raw_hits:
        return []
    raw_hits.sort(reverse=True)
    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    if prioritize_sub_x is not None:
        deduped.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def has_orange_jump_btn(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> bool:
    """检测足迹手册右侧悬浮橙色快捷跳转箭头。"""
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _ORANGE_JUMP_LOWER, _ORANGE_JUMP_UPPER)
    return int(cv2.countNonZero(mask)) >= 220


def frame_changed(prev: np.ndarray | None, curr: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


def encyclopedia_main_target(bx: int, by: int) -> tuple[str, int, int]:
    """将万象收藏主桌面的橙色角标映射回父分类按钮中心（避免直接点击角标失效）。"""
    best: tuple[float, str, int, int] | None = None
    for name, cx, cy in ENCYCLOPEDIA_MAIN_TARGETS:
        if cx <= bx + 18 and cy >= by - 18:
            dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
            if dist <= 150.0 and (best is None or dist < best[0]):
                best = (dist, name, cx, cy)
    if best is not None:
        return (best[1], best[2], best[3])
    return ("分类", max(40, bx - 46), min(680, by + 30))


def is_encyclopedia_bar_expanded(frame: np.ndarray | None) -> bool:
    if frame is None or frame.ndim != 3 or frame.shape[0] < 688 or frame.shape[1] < 1160:
        return False
    hsv = cv2.cvtColor(frame[640:688, 380:1160], cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2] < 95)) >= 0.55


def is_encyclopedia_top_tab_selected(frame: np.ndarray | None, tab_x: int) -> bool:
    if frame is None or frame.ndim != 3 or frame.shape[0] < 63:
        return False
    x1 = max(0, tab_x - 14)
    x2 = min(frame.shape[1], tab_x + 14)
    patch = frame[45:63, x1:x2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 180)
    return float(np.mean(mask)) >= 0.18


class CollectionAssistVision:
    """足迹手册与万象收藏的零 OCR 礼盒角标预筛视觉器。"""

    def __init__(self, image_root: Path | None = None) -> None:
        self._image_root = vision_path("ui") if image_root is None else Path(image_root)
        self._badge_tpl = self._load_bgr("gift_badge.png")

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._badge_tpl is not None

    @property
    def badge_template(self) -> np.ndarray | None:
        return self._badge_tpl

    def scan_gift_badges(self, frame: np.ndarray | None, *, threshold: float = 0.76) -> list[tuple[int, int]]:
        return find_gift_badges_roi(frame, self._badge_tpl, BADGE_SCAN_ROI, threshold=threshold)

    def has_footprints_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        if has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI) or has_orange_jump_btn(
            frame, FOOTPRINTS_JUMP_DOWN_ROI
        ):
            return True
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, FOOTPRINTS_SIDEBAR_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_TAB_BADGE_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_REWARD_ROI)
        )

    def has_encyclopedia_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MAIN_BADGE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_TOP_PILL_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MILESTONE_BAR_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_CAPSULE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_CONTENT_GIFT_ROI)
        )

    @staticmethod
    def header_signature(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (32, 12), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 4.0


def has_reward_popup(runtime: Any, frame: np.ndarray | None, *, include_title: bool = True) -> bool:
    if frame is None:
        return False
    if runtime.find_text(REWARD_POPUP_PROMPT_KEYWORDS, roi=REWARD_POPUP_PROMPT_ROI, frame=frame) is not None:
        return True
    return bool(include_title and runtime.find_text(REWARD_POPUP_TITLE_KEYWORDS, roi=REWARD_POPUP_TITLE_ROI, frame=frame) is not None)


def dismiss_reward_popup(
    runtime: Any,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame, include_title=False):
            clk(640, 675, 0.55)
            dismissed = True
            continue
        if find_text_multiline(runtime, screen_anchor, roi=anchor_roi, frame=frame) is not None:
            return dismissed
        clk(640, 675, 0.55)
        dismissed = True
    return dismissed


def dismiss_encyclopedia_reward(
    runtime: Any,
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame):
            clk(640, 675, 0.65)
            dismissed = True
            continue
        break
    return dismissed


def wait_daily_orbit_badge(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    max_wait: float = 4.5,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[np.ndarray | None, list[tuple[int, int]]]:
    cap = capture_fn or runtime.capture
    slp = sleep_fn or (lambda s: (runtime.sleep(s), True)[1])
    now = now_fn or task_time.monotonic
    stopped = is_stopped or (lambda: runtime.stopped)

    deadline = now() + max_wait
    prev_frame: np.ndarray | None = None
    quiet_polls = 0
    frame = cap()
    while not stopped() and frame is not None:
        badges = find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if badges:
            return (frame, badges)
        tab_has_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        animating = prev_frame is None or frame_changed(prev_frame, frame, FOOTPRINTS_DAILY_ANIM_ROI)
        if tab_has_badge or animating:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 2:
                return (frame, [])
        if now() >= deadline:
            if tab_has_badge:
                runtime.log("The Daily tab shows a claimable badge, but no reward bubble appeared on the right within the wait time.", detail=True)
            return (frame, [])
        prev_frame = frame
        if slp(0.35) is False:
            return (frame, [])
        frame = cap()
    return (frame, [])


def claim_footprints_daily_orbit(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    only_if_badged: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    frame = cap()
    if frame is None:
        return 0
    daily_tab = runtime.find_text(("每日", "Daily"), roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
    if daily_tab is None:
        return 0

    on_daily = (
        runtime.find_text(FOOTPRINTS_DAILY_HINT_KEYWORDS, roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if only_if_badged and not on_daily:
        has_tab_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        if not has_tab_badge:
            return 0

    if not on_daily:
        x, y, w, h = daily_tab.box
        clk(x + w // 2, y + h // 2, 0.75)

    claimed_daily = 0
    stall_count = 0
    for round_idx in range(15):
        if stopped():
            break
        wait_sec = 4.8 if round_idx == 0 else 2.4
        frame, badges = wait_daily_orbit_badge(
            runtime,
            badge_tpl,
            max_wait=wait_sec,
            capture_fn=cap,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )
        if frame is None or not badges:
            break
        bx, by = badges[0]
        click_x = max(860, bx - 44)
        click_y = min(680, by + 36)
        clk(click_x, click_y, 0.8)
        dismissed = dismiss_reward_popup(
            runtime,
            FOOTPRINTS_HEADER_KEYWORDS,
            FOOTPRINTS_HEADER_ROI,
            capture_fn=cap,
            click_fn=clk,
            is_stopped=stopped,
        )
        after_frame = cap()
        if after_frame is None:
            break
        after_badges = find_gift_badges_roi(after_frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if dismissed or not after_badges or frame_changed(frame, after_frame, FOOTPRINTS_DAILY_REWARD_ROI):
            claimed_daily += 1
            stall_count = 0
        else:
            stall_count += 1
            if stall_count >= 2:
                break
    return claimed_daily


def claim_footprints_current_page(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """在已打开的足迹手册页面中领取常驻里程碑与每日绕圈奖励。"""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed_perm = 0
    claimed_daily = 0

    frame = cap()
    if frame is None:
        return (0, 0)
    on_daily_initially = (
        runtime.find_text(FOOTPRINTS_DAILY_HINT_KEYWORDS, roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if on_daily_initially:
        if resident_mode:
            claimed_daily += claim_footprints_daily_orbit(
                runtime,
                badge_tpl,
                only_if_badged=False,
                capture_fn=cap,
                click_fn=clk,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                is_stopped=stopped,
            )
            return (claimed_perm, claimed_daily)
        perm_tab = runtime.find_text(("常驻", "Ongoing", "Permanent"), roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
        if perm_tab is not None:
            x, y, w, h = perm_tab.box
            clk(x + w // 2, y + h // 2, 0.7)

    consecutive_jumps = 0
    scroll_steps = 0
    just_scrolled = False
    last_jump_frame: np.ndarray | None = None
    last_scroll_frame: np.ndarray | None = None
    tried_badges: list[tuple[int, int]] = []

    for _ in range(max_rounds):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if resident_mode and runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is None:
            if has_reward_popup(runtime, frame):
                dismiss_reward_popup(
                    runtime,
                    FOOTPRINTS_HEADER_KEYWORDS,
                    FOOTPRINTS_HEADER_ROI,
                    capture_fn=cap,
                    click_fn=clk,
                    is_stopped=stopped,
                )
                continue
            break

        hit = runtime.find_text(CLAIM_ACTION_KEYWORDS, roi=FOOTPRINTS_CARDS_ROI, frame=frame, exact=True)
        if hit is not None:
            x, y, w, h = hit.box
            clk(x + w // 2, y + h // 2, 0.75)
            dismiss_reward_popup(
                runtime,
                FOOTPRINTS_HEADER_KEYWORDS,
                FOOTPRINTS_HEADER_ROI,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
            claimed_perm += 1
            consecutive_jumps = 0
            scroll_steps = 0
            just_scrolled = False
            last_jump_frame = None
            last_scroll_frame = None
            tried_badges.clear()
            continue

        has_up = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI)
        has_down = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_DOWN_ROI)
        jump_stalled = last_jump_frame is not None and not frame_changed(
            last_jump_frame, frame, FOOTPRINTS_CARDS_ROI
        )
        if (has_up or has_down) and consecutive_jumps < 5 and not jump_stalled:
            if just_scrolled and has_up:
                pt = FOOTPRINTS_JUMP_UP_PT
            elif has_down:
                pt = FOOTPRINTS_JUMP_DOWN_PT
            else:
                pt = FOOTPRINTS_JUMP_UP_PT
            last_jump_frame = frame
            clk(pt[0], pt[1], 0.75)
            consecutive_jumps += 1
            just_scrolled = False
            scroll_steps = 0
            last_scroll_frame = None
            continue

        badges = find_gift_badges_roi(
            frame, badge_tpl, FOOTPRINTS_SIDEBAR_ROI, threshold=0.78, prioritize_sub_x=102
        )
        if not badges and not (has_up or has_down):
            break

        can_scroll = scroll_steps < 5 and frame_changed(last_scroll_frame, frame, FOOTPRINTS_CARDS_ROI)
        if can_scroll:
            last_scroll_frame = frame
            scrolled = False
            if scr is not None:
                scrolled = bool(
                    scr(
                        FOOTPRINTS_SCROLL_PT[0],
                        FOOTPRINTS_SCROLL_PT[1],
                        FOOTPRINTS_SCROLL_WHEEL_DELTA,
                        FOOTPRINTS_SCROLL_WHEEL_STEPS,
                        FOOTPRINTS_SCROLL_POST_DELAY,
                    )
                )
            if not scrolled:
                swp(
                    FOOTPRINTS_SCROLL_START[0],
                    FOOTPRINTS_SCROLL_START[1],
                    FOOTPRINTS_SCROLL_END[0],
                    FOOTPRINTS_SCROLL_END[1],
                    FOOTPRINTS_SCROLL_DURATION_MS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            scroll_steps += 1
            just_scrolled = True
            last_jump_frame = None
            continue

        next_badge: tuple[int, int] | None = None
        for cand in badges:
            if all(abs(cand[0] - tb[0]) > 14 or abs(cand[1] - tb[1]) > 14 for tb in tried_badges):
                next_badge = cand
                break
        if next_badge is None:
            break

        bx, by = next_badge
        tried_badges.append((bx, by))
        consecutive_jumps = 0
        scroll_steps = 0
        just_scrolled = False
        last_jump_frame = None
        last_scroll_frame = None
        clk(max(30, bx - 32), min(690, by + 20), 0.75)

    if not stopped():
        claimed_daily += claim_footprints_daily_orbit(
            runtime,
            badge_tpl,
            only_if_badged=resident_mode,
            capture_fn=cap,
            click_fn=clk,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )

    return (claimed_perm, claimed_daily)


def is_encyclopedia_main_header(runtime: Any, frame: np.ndarray | None) -> bool:
    if frame is None:
        return False
    hit = runtime.find_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    text = str(getattr(hit, "text", "") or "").casefold()
    return not any(kw.casefold() in text for kw in ENCYCLOPEDIA_VALUE_HEADER_KEYWORDS)


def is_encyclopedia_value_header(runtime: Any, frame: np.ndarray | None) -> bool:
    if frame is None:
        return False
    hit = runtime.find_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    text = str(getattr(hit, "text", "") or "").casefold()
    return any(kw.casefold() in text for kw in ENCYCLOPEDIA_VALUE_HEADER_KEYWORDS)


def claim_encyclopedia_collection_value_page(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    for _ in range(8):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        hit = runtime.find_text(
            ("一键领取", "全部领取", "领取全部", "领取奖励", "领取", "Claim All", "Claim Rewards", "Claim"),
            roi=(100, 90, 1080, 600),
            frame=frame,
            exact=True,
        )
        if hit is not None:
            x, y, w, h = hit.box
            clk(x + w // 2, y + h // 2, 0.75)
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            claimed += 1
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, (80, 90, 1120, 600), threshold=0.76)
        if badges:
            bx, by = badges[0]
            clk(max(60, bx - 24), min(685, by + 20), 0.75)
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            claimed += 1
            continue
        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.75)
    return claimed


def claim_encyclopedia_category_page(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    tried_tabs: list[int] = []
    tried_content_badges: list[tuple[int, int]] = []
    tried_milestone_gifts: list[tuple[int, int]] = []
    expanded_bar_this_tab = False
    scroll_steps = 0
    last_scroll_frame: np.ndarray | None = None

    for _ in range(50):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        if has_reward_popup(runtime, frame):
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            continue

        bar_expanded = is_encyclopedia_bar_expanded(frame)
        if bar_expanded:
            bar_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MILESTONE_BAR_ROI, threshold=0.76)
            if bar_badges:
                bx, by = bar_badges[0]
                clk(max(80, bx - 24), min(690, by + 20), 0.8)
                dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
                claimed += 1
                continue
        else:
            capsule_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_CAPSULE_ROI, threshold=0.76)
            if capsule_badges:
                expanded_bar_this_tab = True
                clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue

        content_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, threshold=0.76)
        untried_content = next(
            (
                pt
                for pt in content_badges
                if all(abs(pt[0] - tb[0]) > 14 or abs(pt[1] - tb[1]) > 14 for tb in tried_content_badges)
            ),
            None,
        )
        if untried_content is not None:
            bx, by = untried_content
            tried_content_badges.append(untried_content)
            clk(max(70, bx - 16), min(605, by + 16), 0.8)
            dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            if not dismissed:
                post_frame = cap()
                claim_btn = (
                    runtime.find_text(
                        ("一键领取", "领取奖励", "领取", "Claim All", "Claim Rewards", "Claim"),
                        roi=(100, 90, 1080, 600),
                        frame=post_frame,
                        exact=True,
                    )
                    if post_frame is not None
                    else None
                )
                if claim_btn is not None:
                    cx, cy, cw, ch = claim_btn.box
                    clk(cx + cw // 2, cy + ch // 2, 0.8)
                    dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            # 只有角标确实消失才计为领取，避免"点过即报完成"掩盖漏领
            verify_frame = cap()
            still_badged = verify_frame is not None and any(
                abs(pt[0] - bx) <= 16 and abs(pt[1] - by) <= 16
                for pt in find_gift_badges_roi(verify_frame, badge_tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, threshold=0.76)
            )
            if still_badged:
                log_fn = getattr(runtime, "log", None)
                if callable(log_fn):
                    log_fn(f"Encyclopedia gift badge ({bx},{by}) did not disappear after clicking; not counted as claimed.", detail=True)
            else:
                claimed += 1
            continue

        # 页签栏左端是里程碑礼盒入口而非页签角标，需单独打开后再走里程碑领奖分支
        milestone_gifts = [
            pt
            for pt in find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MILESTONE_GIFT_ROI, threshold=0.76)
            if all(abs(pt[0] - tb[0]) > 14 or abs(pt[1] - tb[1]) > 14 for tb in tried_milestone_gifts)
        ]
        if milestone_gifts:
            mx, my = milestone_gifts[0]
            tried_milestone_gifts.append(milestone_gifts[0])
            clk(mx, my, 0.8)
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            continue

        top_badges = [
            pt
            for pt in find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_TOP_PILL_ROI, threshold=0.76)
            if not _point_in_roi(pt, ENCYCLOPEDIA_MILESTONE_GIFT_ROI)
        ]
        selected_has_badge = False
        next_tab: tuple[int, int] | None = None
        for bx, by in top_badges:
            tab_x = max(360, bx - 18)
            tab_y = max(44, min(62, by + 20))
            if is_encyclopedia_top_tab_selected(frame, tab_x):
                selected_has_badge = True
                continue
            if all(abs(tab_x - tx) > 22 for tx in tried_tabs):
                next_tab = (tab_x, tab_y)
                break

        if selected_has_badge:
            if (
                not bar_expanded
                and not expanded_bar_this_tab
                and runtime.find_text(ENCYCLOPEDIA_PROGRESS_KEYWORDS, roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            ):
                expanded_bar_this_tab = True
                clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue
            if scroll_steps < ENCYCLOPEDIA_MAX_SCROLL_STEPS and frame_changed(
                last_scroll_frame, frame, ENCYCLOPEDIA_SCROLL_DIFF_ROI
            ):
                last_scroll_frame = frame
                scrolled = False
                if scr is not None:
                    scrolled = bool(
                        scr(
                            ENCYCLOPEDIA_SCROLL_PT[0],
                            ENCYCLOPEDIA_SCROLL_PT[1],
                            ENCYCLOPEDIA_SCROLL_WHEEL_DELTA,
                            ENCYCLOPEDIA_SCROLL_WHEEL_STEPS,
                            ENCYCLOPEDIA_SCROLL_POST_DELAY,
                        )
                    )
                if not scrolled:
                    swp(
                        ENCYCLOPEDIA_SCROLL_START[0],
                        ENCYCLOPEDIA_SCROLL_START[1],
                        ENCYCLOPEDIA_SCROLL_END[0],
                        ENCYCLOPEDIA_SCROLL_END[1],
                        FOOTPRINTS_SCROLL_DURATION_MS,
                        ENCYCLOPEDIA_SCROLL_POST_DELAY,
                    )
                scroll_steps += 1
                tried_content_badges.clear()
                continue

        if next_tab is not None:
            tried_tabs.append(next_tab[0])
            tried_content_badges.clear()
            expanded_bar_this_tab = False
            scroll_steps = 0
            last_scroll_frame = None
            clk(next_tab[0], next_tab[1], 0.85)
            continue

        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8)
    return claimed


def claim_encyclopedia_main_page(
    runtime: Any,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """在万象收藏主桌面按橙色角标依次进入分类与收藏值子页完成全部领取。"""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    tried_main_targets: set[str] = set()
    for _ in range(8):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if not is_encyclopedia_main_header(runtime, frame):
            if resident_mode:
                break
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8)
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MAIN_BADGE_ROI, threshold=0.76)
        next_target: tuple[str, int, int] | None = None
        for bx, by in badges:
            name, tx, ty = encyclopedia_main_target(bx, by)
            key = f"{name}:{tx // 20}:{ty // 20}"
            if key not in tried_main_targets:
                tried_main_targets.add(key)
                next_target = (name, tx, ty)
                break
        if next_target is None:
            break

        name, tx, ty = next_target
        clk(tx, ty, 0.95)
        if name == "当前收藏值":
            claimed += claim_encyclopedia_collection_value_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
        else:
            claimed += claim_encyclopedia_category_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                scroll_fn=scroll_fn,
                swipe_fn=swipe_fn,
                is_stopped=stopped,
            )
    return claimed
