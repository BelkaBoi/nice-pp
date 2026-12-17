"""《星布谷地》零饥饿 / 低体力提示检测与防过饱安全进食（`Z`）模块。

在 1280×720 画面下通过零 OCR 快速视觉检验：
1. 识别右下角亮橙色空心饥饿值 `"0"` 或顶部「没有力气…」深色横幅提示；
2. 确认 `[Z]` 快捷餐食按键可见且槽位已配置真实食物（排除空叉勺占位图）；
3. ``perform_safe_eat`` 耐心等待进食动画并拦截/取消「现在似乎还不是很饿」确认弹窗，杜绝连按浪费食物。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.runtime.task_clock import task_time
from src.vision.paths import vision_path

FOOD_Z_ROI = (1072, 588, 42, 34)
HUNGER_ZERO_ROI = (1006, 560, 38, 32)
FOOD_SLOT_ROI = (1066, 554, 52, 46)
LOW_STAMINA_STRIP_ROI = (585, 168, 110, 34)
LOW_STAMINA_TOAST_ROI = (380, 148, 520, 74)
OVEREAT_BUBBLE_ROI = (360, 535, 560, 145)
OVEREAT_CHOICE_ROI = (820, 260, 420, 250)

OVEREAT_CANCEL_KEYWORDS = ("取消", "Cancel")
OVEREAT_CONTINUE_KEYWORDS = (
    "继续食用",
    "确定食用",
    "确认食用",
    "Continue Eating",
    "Confirm Eating",
    "Eat Anyway",
    "Yes, eat",
)
OVEREAT_CONFIRM_KEYWORDS = (
    "还不是很饿",
    "不是很饿",
    "似乎还是很饱",
    "还是很饱",
    "即便再吃",
    "需要吃饭吗",
    "无法恢复",
    "无法完全恢复",
    "不会恢复",
    "溢出",
    "继续食用",
    "确定食用",
    "是否食用",
    "确认食用",
    "饱食度已满",
    "体力已满",
    "力气已满",
    "Not hungry yet",
    "not hungry",
    "still full",
    "already full",
    "even if you eat",
    "do you want to eat",
    "will not recover",
    "cannot recover",
    "can't recover",
    "no recovery",
    "overflow",
    "Continue Eating",
    "Confirm Eating",
    "Eat Anyway",
    "Are you sure",
    "Hunger is full",
    "Stamina is full",
    "Energy is full",
)
LOW_STAMINA_KEYWORDS = (
    "没有力气",
    "无法使用工具",
    "食用食物",
    "体力不足",
    "饱食度不足",
    "No stamina",
    "Out of stamina",
    "Not enough stamina",
    "No energy",
    "Out of energy",
    "Too tired",
    "Unable to use tool",
    "Cannot use tool",
    "Eat food",
    "Stamina depleted",
    "Low stamina",
    "Hungry",
)

EAT_SETTLE_TIMEOUT_S = 4.2
OVEREAT_TOAST_COOLDOWN_S = 1.2
EAT_POLL_INTERVAL_S = 0.45

Z_KEY_CC_THRESHOLD = 0.80
Z_KEY_SQ_THRESHOLD = 0.78
ZERO_MASK_CC_THRESHOLD = 0.76
EMPTY_SLOT_GRAY_CC_THRESHOLD = 0.78
LOW_STAMINA_TOAST_CC_THRESHOLD = 0.78


def _text_has_keyword(text: Any, keywords: Iterable[str]) -> bool:
    low = str(text or "").casefold()
    if not low:
        return False
    compact = re.sub(r"\s+", "", low)
    return any(
        kw.casefold() in low or re.sub(r"\s+", "", kw.casefold()) in compact
        for kw in keywords
    )


def is_overeat_confirm_texts(texts: Iterable[str]) -> bool:
    """判断 OCR 文本是否命中「还不是很饿 / 饱食度已满」进食二次确认提示。"""
    lines = [str(t).strip() for t in texts if isinstance(t, str) and t.strip()]
    if not lines:
        return False
    return _text_has_keyword(" ".join(lines), OVEREAT_CONFIRM_KEYWORDS)


def _detect_overeat_confirm(runtime: Any, image: np.ndarray) -> tuple[bool, Any | None]:
    choice_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=image)
    choice_texts = [getattr(h, "text", "") for h in choice_hits]
    has_continue_choice = any(_text_has_keyword(t, OVEREAT_CONTINUE_KEYWORDS) for t in choice_texts)
    cancel_hit = next(
        (
            h
            for h in choice_hits
            if _text_has_keyword(getattr(h, "text", ""), OVEREAT_CANCEL_KEYWORDS) and getattr(h, "box", None)
        ),
        None,
    )

    confirmed = has_continue_choice
    if not confirmed:
        bubble_hits = runtime.ocr(roi=OVEREAT_BUBBLE_ROI, frame=image)
        bubble_texts = [getattr(h, "text", "") for h in bubble_hits]
        confirmed = is_overeat_confirm_texts((*choice_texts, *bubble_texts))
        if confirmed and cancel_hit is None:
            cancel_hit = next(
                (
                    h
                    for h in bubble_hits
                    if _text_has_keyword(getattr(h, "text", ""), OVEREAT_CANCEL_KEYWORDS)
                    and getattr(h, "box", None)
                ),
                None,
            )
    return (confirmed, cancel_hit)


def dismiss_overeat_confirm(runtime: Any, frame: np.ndarray | None = None) -> bool:
    """检测并取消过饱进食确认弹窗，不消耗食物。"""
    image = runtime.capture() if frame is None else frame
    if image is None:
        return False

    confirmed, cancel_hit = _detect_overeat_confirm(runtime, image)
    if not confirmed:
        return False

    # 底部对话气泡淡入可能比右侧选项胶囊早约 0.4s，短暂重抓一次以优先点中「取消」按钮
    if cancel_hit is None and not getattr(runtime, "stopped", False):
        sleep_fn = getattr(runtime, "sleep", None)
        capture_fn = getattr(runtime, "capture", None)
        if callable(sleep_fn) and callable(capture_fn):
            sleep_fn(0.4)
            if not getattr(runtime, "stopped", False):
                refreshed = capture_fn()
                if refreshed is not None:
                    retry_hits = runtime.ocr(roi=OVEREAT_CHOICE_ROI, frame=refreshed)
                    cancel_hit = next(
                        (
                            h
                            for h in retry_hits
                            if _text_has_keyword(getattr(h, "text", ""), OVEREAT_CANCEL_KEYWORDS)
                            and getattr(h, "box", None)
                        ),
                        None,
                    )

    if cancel_hit is not None:
        if runtime.click_box(cancel_hit.box, post_delay=0.35) is False:
            return False
        runtime.log("Detected the 'Not hungry yet' eating confirmation; cancelled automatically.", detail=True)
        return True
    if runtime.press_key("esc", post_delay=0.35) is False:
        return False
    runtime.log("Detected the 'Not hungry yet' eating confirmation; cancelled with Esc.", detail=True)
    return True


@dataclass(frozen=True)
class FoodStatus:
    """快捷餐食槽位与饥饿状态检测结果。"""

    hud_visible: bool
    hunger_zero: bool
    food_configured: bool
    zero_score: float = 0.0
    empty_score: float = 0.0
    low_stamina_toast: bool = False
    toast_score: float = 0.0

    @property
    def should_eat(self) -> bool:
        return self.hud_visible and (self.hunger_zero or self.low_stamina_toast) and self.food_configured


def perform_safe_eat(
    runtime: Any,
    food_vision: FoodVision,
    ref_frame: np.ndarray | None,
    *,
    max_attempts: int = 2,
    settle_timeout_s: float = EAT_SETTLE_TIMEOUT_S,
    poll_interval_s: float = EAT_POLL_INTERVAL_S,
    stamina_toast_active_fn: Callable[[np.ndarray], bool] | None = None,
    idle_hud_ready_fn: Callable[[np.ndarray], bool] | None = None,
    pre_eat_ready_fn: Callable[[np.ndarray], bool] | None = None,
    pre_eat_timeout_s: float = 2.6,
    pre_eat_settle_s: float = 0.0,
) -> tuple[bool, int, np.ndarray | None]:
    """安全触发便携餐食（`food` 逻辑键，默认 `Z`）并等待动画完成，防止连按弹出过饱框。"""
    latest = ref_frame
    ref_st = food_vision.inspect(ref_frame, runtime=runtime) if ref_frame is not None else None
    started_from_toast = bool(
        stamina_toast_active_fn is not None
        or (ref_st is not None and getattr(ref_st, "low_stamina_toast", False) and not ref_st.hunger_zero)
    )

    def _is_gameplay_hud_visible(img: np.ndarray | None, *, z_hud_visible: bool | None = None) -> bool:
        if img is None:
            return False
        if idle_hud_ready_fn is not None:
            return bool(idle_hud_ready_fn(img))
        return food_vision.is_hud_visible(img) if z_hud_visible is None else z_hud_visible

    def _is_recovered(img: np.ndarray, st: FoodStatus, *, hud_visible: bool | None = None) -> bool:
        hud_ok = _is_gameplay_hud_visible(img) if hud_visible is None else hud_visible
        # 鱼竿图标在餐食栏隐藏时仍可见，此时无法判断体力是否恢复。
        if not hud_ok or st.hunger_zero or not food_vision.is_hud_visible(img):
            return False
        if started_from_toast and getattr(st, "low_stamina_toast", False):
            return False
        return not (stamina_toast_active_fn is not None and bool(stamina_toast_active_fn(img)))

    def _after_overeat_dismiss() -> tuple[bool, int, np.ndarray | None] | None:
        nonlocal latest
        latest = runtime.capture()
        if latest is None:
            return (False, 0, None)
        hud_ok = _is_gameplay_hud_visible(latest)
        st_after = food_vision.inspect(latest, runtime=runtime)
        if _is_recovered(latest, st_after, hud_visible=hud_ok):
            return (True, 0, latest)
        if st_after.hunger_zero:
            return None

        fade_step_s = max(0.15, min(0.4, float(poll_interval_s)))
        max_polls = max(1, round(OVEREAT_TOAST_COOLDOWN_S / fade_step_s))
        fade_deadline = task_time.monotonic() + OVEREAT_TOAST_COOLDOWN_S
        for _ in range(max_polls):
            if runtime.stopped:
                return (False, 0, latest)
            rem = fade_deadline - task_time.monotonic()
            if rem <= 0:
                break
            runtime.sleep(min(fade_step_s, rem))
            if runtime.stopped:
                return (False, 0, latest)
            polled = runtime.capture()
            if polled is None:
                return (False, 0, None)
            latest = polled
            polled_hud = _is_gameplay_hud_visible(latest)
            polled_st = food_vision.inspect(latest, runtime=runtime)
            if _is_recovered(latest, polled_st, hud_visible=polled_hud):
                return (True, 0, latest)
            if polled_st.hunger_zero:
                return None

        if started_from_toast:
            return (False, 0, latest)
        if idle_hud_ready_fn is None and not _detect_overeat_confirm(runtime, latest)[0]:
            return (True, 0, latest)
        return (False, 0, latest)

    if (
        (latest is not None and not food_vision.is_hud_visible(latest) and not _is_gameplay_hud_visible(latest))
        and (dismiss_overeat_confirm(runtime, latest))
    ):
        settled = _after_overeat_dismiss()
        if settled is not None:
            return settled

    def _wait_pre_eat_ready(attempt_idx: int) -> tuple[bool, int, np.ndarray | None] | None:
        nonlocal latest
        assert pre_eat_ready_fn is not None
        if latest is None:
            latest = runtime.capture()
            if latest is None:
                return (False, 0, None)
        step_s = max(0.10, min(0.20, float(poll_interval_s)))
        pre_deadline = task_time.monotonic() + max(0.0, float(pre_eat_timeout_s))
        while not runtime.stopped:
            if bool(pre_eat_ready_fn(latest)):
                st_pre = food_vision.inspect(latest, runtime=runtime)
                if st_pre.hud_visible and not st_pre.food_configured:
                    return (False, 0, latest)
                if attempt_idx == 1 and float(pre_eat_settle_s) > 0.0:
                    runtime.sleep(float(pre_eat_settle_s))
                    if runtime.stopped:
                        return (False, 0, latest)
                    rechk = runtime.capture()
                    if rechk is None:
                        return (False, 0, None)
                    latest = rechk
                    if bool(pre_eat_ready_fn(latest)):
                        st_re = food_vision.inspect(latest, runtime=runtime)
                        if st_re.hud_visible and not st_re.food_configured:
                            return (False, 0, latest)
                        return None
                else:
                    return None
            else:
                if (
                    not food_vision.is_hud_visible(latest)
                    and not _is_gameplay_hud_visible(latest)
                    and dismiss_overeat_confirm(runtime, latest)
                ):
                    settled_pre = _after_overeat_dismiss()
                    if settled_pre is not None:
                        return settled_pre
                    if latest is None:
                        return (False, 0, None)
                    continue
            rem = pre_deadline - task_time.monotonic()
            if rem <= 0.0:
                break
            runtime.sleep(min(step_s, rem))
            if runtime.stopped:
                return (False, 0, latest)
            nxt = runtime.capture()
            if nxt is None:
                return (False, 0, None)
            latest = nxt
        if not runtime.stopped:
            log_fn = getattr(runtime, "log", None)
            if callable(log_fn):
                log_fn("Timed out waiting for an idle main HUD before eating; skipping Z this time.", detail=True)
        return (False, 0, latest)

    for attempt_idx in range(1, max(1, int(max_attempts)) + 1):
        if runtime.stopped:
            return (False, 0, latest)
        if pre_eat_ready_fn is not None:
            early = _wait_pre_eat_ready(attempt_idx)
            if early is not None:
                return early
        press_at = task_time.monotonic()
        if not runtime.press_key("food", post_delay=0.0):
            return (False, 0, latest)
        deadline = task_time.monotonic() + max(0.5, float(settle_timeout_s))
        saw_modal = False
        saw_eat_anim = False
        toast_wait_polls = 0
        max_toast_wait_polls = max(1, math.ceil(0.9 / max(0.15, float(poll_interval_s))))
        while not runtime.stopped:
            remaining = deadline - task_time.monotonic()
            sleep_s = min(max(0.15, float(poll_interval_s)), max(0.0, remaining))
            if sleep_s > 0:
                runtime.sleep(sleep_s)
            if runtime.stopped:
                return (False, 0, latest)
            latest = runtime.capture()
            z_hud_up = food_vision.is_hud_visible(latest)
            hud_up = _is_gameplay_hud_visible(latest, z_hud_visible=z_hud_up)
            st = food_vision.inspect(latest, runtime=runtime)
            if (
                (not hud_up)
                or (not z_hud_up)
                or (ref_st is not None and bool(ref_st.hunger_zero) != bool(st.hunger_zero))
            ):
                saw_eat_anim = True
            if _is_recovered(latest, st, hud_visible=hud_up):
                now_poll = task_time.monotonic()
                if (
                    started_from_toast
                    and pre_eat_ready_fn is not None
                    and (not saw_eat_anim)
                    and toast_wait_polls < max_toast_wait_polls
                    and (now_poll - press_at) < 0.9
                    and now_poll < deadline
                ):
                    toast_wait_polls += 1
                    continue
                return (True, 1, latest)
            if not z_hud_up and not hud_up and dismiss_overeat_confirm(runtime, latest):
                saw_modal = True
                settled = _after_overeat_dismiss()
                if settled is not None:
                    return settled
                break
            if task_time.monotonic() >= deadline:
                break
        if saw_modal:
            continue
        if latest is not None and dismiss_overeat_confirm(runtime, latest):
            settled = _after_overeat_dismiss()
            if settled is not None:
                return settled
        if latest is not None:
            st_retry = food_vision.inspect(latest, runtime=runtime)
            if st_retry.hud_visible and not st_retry.food_configured:
                return (False, 0, latest)
    return (False, 0, latest)


class FoodVision:
    """零 OCR 双轨饥饿与便携餐食检测器（<0.2ms）。"""

    def __init__(self, image_root: Path | None = None) -> None:
        self._image_root = vision_path("exploration") if image_root is None else Path(image_root)
        self._z_tpl = self._load_bgr("food_z_key.png")
        self._empty_gray = self._load_gray("food_empty.png")
        self._zero_mask = self._load_gray("food_zero_mask.png")
        self._no_stamina_gray = self._load_gray("food_no_stamina.png")

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    def _load_gray(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 2 else None

    @property
    def ready(self) -> bool:
        return self._z_tpl is not None and self._empty_gray is not None and self._zero_mask is not None

    @property
    def toast_ready(self) -> bool:
        return self._no_stamina_gray is not None

    def _match_low_stamina_toast(self, frame: np.ndarray) -> float:
        if self._no_stamina_gray is None:
            return 0.0
        sx, sy, sw, sh = LOW_STAMINA_STRIP_ROI
        strip = frame[sy : sy + sh, sx : sx + sw]
        b = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        r = strip[:, :, 2].astype(np.int16)
        dark = (b < 118) & (g < 118) & (r < 122) & (np.abs(r - b) < 35)
        if float(dark.mean()) < 0.45:
            return 0.0

        rx, ry, rw, rh = LOW_STAMINA_TOAST_ROI
        crop_gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        th, tw = self._no_stamina_gray.shape[:2]
        if crop_gray.shape[0] < th or crop_gray.shape[1] < tw:
            return 0.0
        res = cv2.matchTemplate(crop_gray, self._no_stamina_gray, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        if score < LOW_STAMINA_TOAST_CC_THRESHOLD:
            return score
        lx, ly = int(max_loc[0]), int(max_loc[1])
        patch = crop_gray[ly : ly + th, lx : lx + tw]
        margin = np.concatenate([patch[:3, :].ravel(), patch[-3:, :].ravel()])
        if float(np.median(margin)) > 115.0:
            return 0.0
        if float(np.percentile(patch, 96) - np.percentile(patch, 15)) < 65.0:
            return 0.0
        return score

    def _match_hunger_zero(self, frame: np.ndarray) -> float:
        if self._zero_mask is None:
            return 0.0
        rx, ry, rw, rh = HUNGER_ZERO_ROI
        roi = frame[ry : ry + rh, rx : rx + rw]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 4)
            & (hsv[:, :, 0] <= 22)
            & (hsv[:, :, 1] >= 135)
            & (hsv[:, :, 2] >= 135)
        )
        px_count = int(np.count_nonzero(orange))
        if px_count < 45 or px_count > 135:
            return 0.0
        ys, xs = np.nonzero(orange)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (7 <= bw <= 16 and 11 <= bh <= 21):
            return 0.0
        cx0 = x0 + max(1, bw // 3)
        cx1 = x1 - max(1, bw // 3) + 1
        cy0 = y0 + max(2, bh // 3)
        cy1 = y1 - max(2, bh // 3) + 1
        if cx1 > cx0 and cy1 > cy0 and float(np.mean(orange[cy0:cy1, cx0:cx1])) > 0.35:
            return 0.0
        mask_u8 = orange.astype(np.uint8) * 255
        if mask_u8.shape[0] < self._zero_mask.shape[0] or mask_u8.shape[1] < self._zero_mask.shape[1]:
            return 0.0
        res = cv2.matchTemplate(mask_u8, self._zero_mask, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
        return float(cv2.minMaxLoc(res)[1])

    def is_hud_visible(self, frame: np.ndarray | None) -> bool:
        """检测右下角 `[Z]` 便携餐食图标是否可见。"""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        return self._has_z_keycap(frame)

    def _has_z_keycap(self, frame: np.ndarray) -> bool:
        if self._z_tpl is None:
            return False
        rx, ry, rw, rh = FOOD_Z_ROI
        crop = frame[ry : ry + rh, rx : rx + rw]
        th, tw = self._z_tpl.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return False
        cc_map = cv2.matchTemplate(crop, self._z_tpl, cv2.TM_CCOEFF_NORMED)
        _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
        if float(cc_val) < Z_KEY_CC_THRESHOLD:
            return False
        lx, ly = int(cc_loc[0]), int(cc_loc[1])
        patch = crop[ly : ly + th, lx : lx + tw]
        sq_score = 1.0 - float(cv2.matchTemplate(patch, self._z_tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return sq_score >= Z_KEY_SQ_THRESHOLD

    def _empty_slot_score(self, frame: np.ndarray) -> float:
        if self._empty_gray is None:
            return 0.0
        rx, ry, rw, rh = FOOD_SLOT_ROI
        crop_gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        th, tw = self._empty_gray.shape[:2]
        if crop_gray.shape[0] < th or crop_gray.shape[1] < tw:
            return 0.0
        res = cv2.matchTemplate(crop_gray, self._empty_gray, cv2.TM_CCOEFF_NORMED)
        res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
        return float(cv2.minMaxLoc(res)[1])

    @staticmethod
    def _has_low_stamina_strip(frame: np.ndarray) -> bool:
        sx, sy, sw, sh = LOW_STAMINA_STRIP_ROI
        strip = frame[sy : sy + sh, sx : sx + sw]
        b = strip[:, :, 0].astype(np.int16)
        g = strip[:, :, 1].astype(np.int16)
        r = strip[:, :, 2].astype(np.int16)
        dark = (b < 118) & (g < 118) & (r < 122) & (np.abs(r - b) < 35)
        return float(dark.mean()) >= 0.45

    @staticmethod
    def _ocr_low_stamina_toast(runtime: Any | None, frame: np.ndarray) -> bool:
        ocr_fn = getattr(runtime, "ocr", None) if runtime is not None else None
        if not callable(ocr_fn) or not FoodVision._has_low_stamina_strip(frame):
            return False
        hits = []
        for roi in (LOW_STAMINA_TOAST_ROI, LOW_STAMINA_STRIP_ROI):
            hits.extend(ocr_fn(roi=roi, frame=frame) or ())
        texts = [getattr(hit, "text", "") for hit in hits if isinstance(getattr(hit, "text", ""), str)]
        joined = " ".join(texts).casefold()
        return any(kw.casefold() in joined for kw in LOW_STAMINA_KEYWORDS)

    def inspect(self, frame: np.ndarray | None, runtime: Any | None = None) -> FoodStatus:
        """检查是否出现零饥饿或低体力提示，并核实餐食槽位已装配食物。"""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280 or not self.ready:
            return FoodStatus(False, False, False)

        zero_score = self._match_hunger_zero(frame)
        hunger_zero = zero_score >= ZERO_MASK_CC_THRESHOLD
        toast_score = 0.0
        low_stamina_toast = False
        if not hunger_zero:
            toast_score = self._match_low_stamina_toast(frame)
            low_stamina_toast = toast_score >= LOW_STAMINA_TOAST_CC_THRESHOLD
            if not low_stamina_toast and self._ocr_low_stamina_toast(runtime, frame):
                low_stamina_toast = True
                toast_score = 1.0
        if not hunger_zero and not low_stamina_toast:
            return FoodStatus(False, False, False, zero_score=zero_score, toast_score=toast_score)

        if not self._has_z_keycap(frame):
            return FoodStatus(
                False,
                hunger_zero,
                False,
                zero_score=zero_score,
                low_stamina_toast=low_stamina_toast,
                toast_score=toast_score,
            )

        empty_score = self._empty_slot_score(frame)
        configured = empty_score < EMPTY_SLOT_GRAY_CC_THRESHOLD
        return FoodStatus(
            hud_visible=True,
            hunger_zero=hunger_zero,
            food_configured=configured,
            zero_score=zero_score,
            empty_score=empty_score,
            low_stamina_toast=low_stamina_toast,
            toast_score=toast_score,
        )
