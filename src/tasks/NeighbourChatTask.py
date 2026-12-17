"""《星布谷地》友邻循环闲聊任务（三模式后台兼容）。

反复与友邻打开对话菜单并选择「聊一聊 / Chat」，自动推进气泡直到本轮结束，
再按间隔继续下一轮；支持地图追踪走到指定友邻、轮数上限与缺少聊天选项时安全停机。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from qfluentwidgets import FluentIcon

from src.navigation.beacon_nav import BeaconNavigator, start_map_tracking
from src.runtime.pp_runtime import OCRHit, PPRuntime
from src.runtime.task_clock import bind_task_clock, task_time
from src.tasks.BasePPTask import BasePPTask
from src.vision.dialogue_pickup_vision import DialogueDetector

GROUP_LIFE = "Life & Navigation"

CHOICE_ROI = (780, 60, 475, 455)
INTERACT_F_ROI = (830, 340, 50, 180)
INTERACT_F_REL = "exploration/interact_f.png"
INTERACT_F_THRESHOLD = 0.84
BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
MIN_CREAM_BUBBLE_RATIO = 0.55

# 只保留短词根：游戏会改写聊天/告别措辞，按词根匹配才能覆盖新句子。
CHAT_OPTION_KEYWORDS: tuple[str, ...] = (
    "聊",
    "chat",
    "talk",
    "conversation",
    "catch up",
    "speak",
    "got a sec",
    "got a min",
    "got a moment",
    "got time",
    "have a sec",
    "have a min",
    "have a moment",
    "have time",
    "free to chat",
    "free to talk",
    "up for a chat",
    "up for a talk",
    "wanna chat",
    "wanna talk",
)
CLOSING_CHOICE_KEYWORDS: tuple[str, ...] = (
    "没什么事",
    "有其他的事",
    "下次",
    "先不了",
    "没事",
    "再见",
    "拜拜",
    "回头见",
    "先走了",
    "bye",
    "cya",
    "seeya",
    "seeyou",
    "later",
    "goodnight",
    "good night",
    "farewell",
    "nothing",
    "anything else",
    "allgood",
    "thatsall",
    "done",
    "get back",
    "take care",
    "next time",
    "not now",
    "no thanks",
    "gotta go",
    "got to go",
    "gotta run",
    "have to go",
    "head out",
    "heading out",
    "im off",
    "leave",
)
# 只点击明确像「还有别的事」的二级菜单入口，避免 OCR 残字把传送/送礼选项当成普通分支。
SUBMENU_OPEN_KEYWORDS: tuple[str, ...] = (
    "somethin",  # 同时覆盖 something 及 OCR 截断的 somethin
    "something different",
    "other things",
    "other stuff",
    "别的事",
    "其他事",
    "其它事",
    "还有别的",
)
# 除聊天与收尾外的选项默认视为危险动作：宁可停机也不误触送礼、换装或传送。
UNSAFE_CHOICE_KEYWORDS: tuple[str, ...] = (
    "送礼",
    "赠礼",
    "送礼物",
    "送份礼物",
    "赠送礼物",
    "Give Gift",
    "Send Gift",
    "Give a gift",
    "Send a gift",
    "Gift",
    "友邻服饰",
    "换装",
    "Neighbor Outfit",
    "Neighbor Clothing",
    "Outfit",
    "Suggest Outfit",
    "Dress Up",
    "Change Outfit",
    "搬家",
    "定居",
    "Move",
    "Settle Down",
    "Settle",
    "邀请入住",
    "Invite to Stay",
    "Invite to Live",
    "一起散步",
    "邀你同行",
    "Take a Walk",
    "Walk Together",
    "Walk with Me",
    "合影",
    "Take a Photo",
    "Photo",
    "星海",
    "星空街市",
    "街市",
    "返回星球",
    "逛街",
    "商店",
    "购买",
    "出售",
    "兑换",
    "starsea",
    "galacti",
    "bazaar",
    "Return to Planet",
    "Back to Planet",
    "Stroll Around",
    "Browse",
    "Shop",
    "Store",
    "Buy",
    "Purchase",
    "Sell",
    "Exchange",
    "Redeem",
    "继续食用",
    "确定食用",
    "确认食用",
    "Continue Eating",
    "Confirm Eating",
    "Eat Anyway",
)

POLL_SLEEP = 0.08
ADVANCE_COOLDOWN = 0.24
UNCLASSIFIED_MENU_TIMEOUT = 2.0
MENU_SETTLE_SEC = 0.45
CHAT_CLICK_SETTLE = 0.9
MAX_CHAT_START_CLICKS = 3
CHOICE_CLICK_COOLDOWN = 0.4
MAX_PRE_CHAT_MENU_CLICKS = 2
CHAT_CYCLE_TIMEOUT = 60.0
PROMPT_WAIT_SEC = 0.15
PROMPT_WAIT_POLLS = 12

_CHOICE_NORM_RE = re.compile(r"[\s·•:：，,。.!！?？~～'’\"]+")

_STOP_REASON_LABELS: dict[str, str] = {
    "max_rounds_reached": "Max rounds reached",
    "stopped": "Stopped by user",
    "chat_unavailable": "Chat option unavailable",
    "chat_start_timeout": "Chat did not start",
    "no_neighbour_prompt": "No Neighbour in range",
    "navigation_failed": "Navigation failed",
    "no_frame": "No game frame",
}


@dataclass(frozen=True)
class NeighbourChatResult:
    """循环闲聊的执行结果。"""

    completed_rounds: int
    stop_reason: str
    succeeded: bool


def _normalize_choice_text(text: str) -> str:
    return _CHOICE_NORM_RE.sub("", str(text or "")).casefold()


def _contains_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    norm = _normalize_choice_text(text)
    if not norm:
        return False
    return any(_normalize_choice_text(kw) in norm for kw in keywords)


def _is_closing_option(text: str) -> bool:
    return _contains_keyword(text, CLOSING_CHOICE_KEYWORDS)


def _is_chat_option(text: str) -> bool:
    if _is_closing_option(text):
        return False
    return _contains_keyword(text, CHAT_OPTION_KEYWORDS)


def _is_submenu_open_option(text: str) -> bool:
    if _is_closing_option(text) or _is_unsafe_option(text):
        return False
    return _contains_keyword(text, SUBMENU_OPEN_KEYWORDS)


def _is_unsafe_option(text: str) -> bool:
    return _contains_keyword(text, UNSAFE_CHOICE_KEYWORDS)


def _group_choice_hits(
    hits: list[OCRHit],
    choice_boxes: tuple[tuple[int, int, int, int], ...],
) -> list[OCRHit]:
    """按选项胶囊框合并多行 OCR 碎片，避免长选项被拆成无法匹配关键词的残句。"""
    boxes = [tuple(int(v) for v in box) for box in choice_boxes if box and len(box) == 4]
    if not boxes:
        return hits
    groups: list[list[OCRHit]] = [[] for _ in boxes]
    for hit in hits:
        box = getattr(hit, "box", None)
        if not box or len(box) != 4:
            continue
        cx = float(box[0]) + float(box[2]) / 2.0
        cy = float(box[1]) + float(box[3]) / 2.0
        for index, (px, py, pw, ph) in enumerate(boxes):
            if px - 8 <= cx <= px + pw + 8 and py - 8 <= cy <= py + ph + 8:
                groups[index].append(hit)
                break
    grouped: list[OCRHit] = []
    for pill_box, group in zip(boxes, groups):
        pieces = [h for h in group if str(getattr(h, "text", "") or "").strip()]
        if not pieces:
            continue
        pieces.sort(key=lambda h: (h.box[1], h.box[0]))
        text = " ".join(str(h.text).strip() for h in pieces)
        score = min(float(getattr(h, "score", 1.0) or 1.0) for h in pieces)
        grouped.append(OCRHit(text, pill_box, score))
    return grouped or hits


def _classify_choice_hits(
    hits: list[OCRHit],
) -> tuple[OCRHit | None, OCRHit | None, list[OCRHit]]:
    """把右侧菜单 OCR 命中分为聊天项、收尾项与可安全点击的普通对话分支。"""
    chat: OCRHit | None = None
    closing: OCRHit | None = None
    others: list[OCRHit] = []
    for hit in sorted(hits, key=lambda h: (h.box[1], h.box[0])):
        text = str(getattr(hit, "text", "") or "")
        if not text.strip():
            continue
        if _is_chat_option(text):
            if chat is None:
                chat = hit
        elif _is_closing_option(text):
            if closing is None:
                closing = hit
        elif not _is_unsafe_option(text):
            others.append(hit)
    return chat, closing, others


def _safe_capture(runtime: Any) -> np.ndarray | None:
    frame = runtime.capture(stop_on_bad_frame=False)
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        return None
    if int(frame.max()) == 0:
        return None
    return frame


def _has_cream_bubble(frame: np.ndarray | None) -> bool:
    if frame is None or not hasattr(frame, "shape") or frame.ndim != 3:
        return False
    if frame.shape[0] < 720 or frame.shape[1] < 1280:
        return False
    rx, ry, rw, rh = BUBBLE_INTERIOR_ROI
    roi = frame[ry : ry + rh, rx : rx + rw]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cream = (r >= 220) & (g >= 210) & (b >= 175) & (r >= b)
    return float(np.mean(cream)) >= MIN_CREAM_BUBBLE_RATIO


def _bubble_sig(frame: np.ndarray) -> np.ndarray | None:
    if frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
        return None
    gray = cv2.cvtColor(frame[540:668, 370:900], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.int16)


def _choice_menu_sig(frame: np.ndarray) -> np.ndarray | None:
    rx, ry, rw, rh = CHOICE_ROI
    if frame.ndim != 3 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return None
    gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)


def _sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
    if prev is None or curr is None:
        return True
    return float(np.abs(prev - curr).mean()) >= 3.5


def _find_interact_prompt(
    runtime: Any,
    frame: np.ndarray,
    neighbor_name: str,
) -> tuple[int, int, int, int] | None:
    box = runtime.find_template(
        INTERACT_F_REL,
        roi=INTERACT_F_ROI,
        threshold=INTERACT_F_THRESHOLD,
        frame=frame,
    )
    if box is None:
        return None
    if not neighbor_name:
        return box
    _, by, _, bh = box
    key_y = int(by) + int(bh) // 2
    pill_roi = (862, max(0, key_y - 24), 250, 48)
    if runtime.find_text((neighbor_name,), roi=pill_roi, frame=frame) is not None:
        return box
    return None


def _dialogue_visible(frame: np.ndarray, detector: Any) -> bool:
    if (
        detector is not None
        and getattr(detector, "ready", False)
        and detector.detect(frame, include_waiting=True) is not None
    ):
        return True
    return _has_cream_bubble(frame)


def _ensure_near_neighbour(runtime: Any, neighbor_name: str, timeout_s: float) -> tuple[bool, str]:
    frame = _safe_capture(runtime)
    if frame is None:
        return False, "no_frame"
    if _find_interact_prompt(runtime, frame, neighbor_name) is not None:
        return True, ""
    if not neighbor_name:
        runtime.log(
            "No Neighbour interaction prompt [F] is visible; stand in front of a Neighbour "
            "or set a Neighbour Name for map navigation."
        )
        return False, "no_neighbour_prompt"
    runtime.log(
        f"Neighbour '{neighbor_name}' is not in interaction range; tracking on the map and navigating..."
    )
    if not start_map_tracking(runtime, neighbor_name, category="Neighbors"):
        runtime.log(f"Could not start map tracking for Neighbour '{neighbor_name}'.")
        return False, "navigation_failed"
    if not BeaconNavigator(runtime).navigate_to(neighbor_name, timeout_s=timeout_s):
        runtime.log(f"Could not reach Neighbour '{neighbor_name}' within the time limit.")
        return False, "navigation_failed"
    return True, ""


def _advance_dialogue(runtime: Any, stall_count: int) -> int:
    if stall_count >= 2:
        runtime.click(640, 620, post_delay=0.12)
        return 0
    runtime.press_key("interact", post_delay=0.12)
    return stall_count


def _dismiss_dialogue(runtime: Any, detector: Any, *, timeout_s: float = 4.0) -> None:
    """选择告别项后继续推进告别台词，直到对话真正关闭；按键无效时回退点击气泡。"""
    started_at = task_time.monotonic()
    detector_ready = bool(detector is not None and getattr(detector, "ready", False))
    last_sig: np.ndarray | None = None
    stall_count = 0
    while task_time.monotonic() - started_at < timeout_s:
        if runtime.stopped:
            return
        frame = _safe_capture(runtime)
        if frame is None or not _dialogue_visible(frame, detector):
            return
        hit = detector.detect(frame, include_waiting=True) if detector_ready else None
        if hit is not None and getattr(hit, "kind", "") == "choice":
            # 告别项点击生效前菜单仍在屏幕上，先等它消失，避免误触默认选项。
            runtime.sleep(0.12)
            continue
        sig = _bubble_sig(frame)
        if last_sig is not None and not _sig_changed(last_sig, sig):
            stall_count += 1
        else:
            stall_count = 0
        stall_count = _advance_dialogue(runtime, stall_count)
        last_sig = sig
        runtime.sleep(0.20)


def _run_chat_cycle(
    runtime: Any,
    detector: Any,
    *,
    cycle_timeout: float = CHAT_CYCLE_TIMEOUT,
) -> str:
    """处理一轮已打开的友邻对话/菜单，直到本轮聊天结束或安全退出。"""
    started_at = task_time.monotonic()
    clicked_chat = False
    chat_click_attempts = 0
    chat_clicked_at = -10.0
    chat_menu_sig: np.ndarray | None = None
    content_seen = False
    last_advance_at = -10.0
    last_advance_sig: np.ndarray | None = None
    stall_count = 0
    last_choice_click_at = -10.0
    menu_wait_since: float | None = None
    pre_chat_menu_clicks = 0
    last_menu_texts: list[str] = []
    last_menu_sig: np.ndarray | None = None
    menu_seen_at = -10.0

    while True:
        if runtime.stopped:
            return "stopped"
        now = task_time.monotonic()
        if now - started_at >= cycle_timeout:
            return "chatted" if clicked_chat and content_seen else "chat_start_timeout"

        frame = _safe_capture(runtime)
        if frame is None:
            return "no_frame"

        detector_ready = bool(detector is not None and getattr(detector, "ready", False))
        hit = detector.detect(frame, include_waiting=True) if detector_ready else None
        bubble_visible = _has_cream_bubble(frame)
        if hit is None and not bubble_visible:
            return "chatted" if clicked_chat else "dialogue_closed"

        is_choice_menu = hit is not None and getattr(hit, "kind", "") == "choice"
        menu_hits: list[OCRHit] = []
        if is_choice_menu or (hit is None and not detector_ready and bubble_visible):
            menu_hits = list(runtime.ocr(roi=CHOICE_ROI, frame=frame) or [])
            if is_choice_menu:
                pills = tuple(getattr(hit, "choice_boxes", ()) or ())
                menu_hits = _group_choice_hits(menu_hits, pills)
            else:
                # 无检测器时只认关键词选项，避免把背景文字当成对话分支点击
                menu_hits = [
                    h for h in menu_hits if _is_chat_option(h.text) or _is_closing_option(h.text)
                ]

        if is_choice_menu or (menu_hits and hit is None):
            menu_sig = _choice_menu_sig(frame)
            if last_menu_sig is None or _sig_changed(last_menu_sig, menu_sig):
                last_menu_sig = menu_sig
                menu_seen_at = now
            if now - menu_seen_at < MENU_SETTLE_SEC:
                runtime.sleep(POLL_SLEEP)
                continue
            if is_choice_menu and not menu_hits:
                if menu_wait_since is None:
                    menu_wait_since = now
                elif now - menu_wait_since >= UNCLASSIFIED_MENU_TIMEOUT:
                    runtime.log("[Spam Chat] Choice menu OCR returned no text.")
                    return "chatted" if clicked_chat else "chat_option_missing"
                runtime.sleep(POLL_SLEEP)
                continue
            last_menu_texts = [str(getattr(h, "text", "") or "") for h in menu_hits]
            chat_opt, close_opt, other_opts = _classify_choice_hits(menu_hits)
            if (
                chat_opt is None
                and not clicked_chat
                and is_choice_menu
                and len(menu_hits) == 2
                and close_opt is not None
                and len(other_opts) == 1
            ):
                # 两选项告别菜单里的唯一安全项就是继续聊天的入口（措辞会变）。
                chat_opt = other_opts[0]
                other_opts = []

            if chat_opt is not None:
                menu_wait_since = None
                if not clicked_chat:
                    runtime.log(f"[Spam Chat] Selecting chat option: {chat_opt.text!r}")
                    runtime.click_box(chat_opt.box, post_delay=0.3)
                    clicked_chat = True
                    chat_click_attempts = 1
                    chat_clicked_at = task_time.monotonic()
                    chat_menu_sig = menu_sig
                    continue
                same_menu = (
                    menu_sig is not None
                    and chat_menu_sig is not None
                    and not _sig_changed(menu_sig, chat_menu_sig)
                )
                if not content_seen:
                    # 聊天还没真正打开时绝不能点告别项；菜单停留多一秒就继续点聊天入口或重试。
                    if same_menu and (task_time.monotonic() - chat_clicked_at) < CHAT_CLICK_SETTLE:
                        runtime.sleep(POLL_SLEEP)
                        continue
                    if chat_click_attempts < MAX_CHAT_START_CLICKS:
                        runtime.click_box(chat_opt.box, post_delay=0.3)
                        chat_click_attempts += 1
                        chat_clicked_at = task_time.monotonic()
                        chat_menu_sig = menu_sig
                        continue
                    return "chat_start_timeout"
                if same_menu and (task_time.monotonic() - chat_clicked_at) < CHAT_CLICK_SETTLE:
                    runtime.sleep(POLL_SLEEP)
                    continue
                # 已经出现过聊天内容且回到友邻菜单：点收尾项退出并计一轮
                if close_opt is not None:
                    runtime.log(f"[Spam Chat] Selecting closing option: {close_opt.text!r}")
                    runtime.click_box(close_opt.box, post_delay=0.25)
                    _dismiss_dialogue(runtime, detector)
                return "chatted"

            submenu_opts = [h for h in other_opts if _is_submenu_open_option(h.text)]
            if not clicked_chat and submenu_opts and pre_chat_menu_clicks < MAX_PRE_CHAT_MENU_CLICKS:
                # 英文/部分语种把「聊一聊」藏在「其实还有别的事」二级菜单里。
                if task_time.monotonic() - last_choice_click_at >= CHOICE_CLICK_COOLDOWN:
                    runtime.log(f"[Spam Chat] Opening submenu option: {submenu_opts[0].text!r}")
                    runtime.click_box(submenu_opts[0].box, post_delay=0.3)
                    pre_chat_menu_clicks += 1
                    last_choice_click_at = task_time.monotonic()
                    menu_wait_since = None
                runtime.sleep(POLL_SLEEP)
                continue

            if close_opt is not None:
                runtime.log(
                    f"[Spam Chat] Selecting closing option: {close_opt.text!r}; menu={last_menu_texts!r}"
                )
                runtime.click_box(close_opt.box, post_delay=0.25)
                _dismiss_dialogue(runtime, detector)
                return "chatted" if clicked_chat else "chat_option_missing"

            if clicked_chat and is_choice_menu and other_opts:
                if task_time.monotonic() - last_choice_click_at >= CHOICE_CLICK_COOLDOWN:
                    runtime.click_box(other_opts[0].box, post_delay=0.2)
                    last_choice_click_at = task_time.monotonic()
                    content_seen = True
                else:
                    runtime.sleep(POLL_SLEEP)
                continue

            if not clicked_chat:
                if menu_wait_since is None:
                    menu_wait_since = now
                elif now - menu_wait_since >= UNCLASSIFIED_MENU_TIMEOUT:
                    runtime.log(f"[Spam Chat] Menu without chat option: {last_menu_texts!r}")
                    return "chat_option_missing"
                runtime.sleep(0.12)
                continue

            if task_time.monotonic() - last_advance_at < ADVANCE_COOLDOWN:
                runtime.sleep(POLL_SLEEP)
                continue
            runtime.press_key("interact", post_delay=0.12)
            last_advance_at = task_time.monotonic()
            continue

        menu_wait_since = None
        last_menu_sig = None
        menu_seen_at = -10.0
        kind = str(getattr(hit, "kind", "") or "") if hit is not None else ""
        if kind == "waiting":
            runtime.sleep(0.1)
            continue

        if now - last_advance_at < ADVANCE_COOLDOWN:
            runtime.sleep(0.05)
            continue

        sig = _bubble_sig(frame)
        if last_advance_sig is not None and not _sig_changed(last_advance_sig, sig):
            stall_count += 1
        else:
            stall_count = 0
        if clicked_chat:
            content_seen = True

        stall_count = _advance_dialogue(runtime, stall_count)
        last_advance_sig = sig
        last_advance_at = task_time.monotonic()


def run_neighbour_chat(
    runtime: Any,
    *,
    neighbour_name: str = "",
    max_rounds: int = 0,
    delay_between_chats: float = 1.5,
    stop_if_chat_missing: bool = True,
    navigation_timeout: float = 70.0,
    max_failures: int = 3,
    detector: Any | None = None,
    on_chat_completed: Callable[[int], None] | None = None,
) -> NeighbourChatResult:
    """反复与友邻聊天，直到用户停止、达到轮数上限或聊天选项不可用。"""
    name = str(neighbour_name or "").strip()
    max_rounds = max(0, int(max_rounds))
    delay = max(0.0, float(delay_between_chats))
    max_failures = max(1, int(max_failures))
    runtime.log("Starting Spam Chat with Neighbours...")

    ok, reason = _ensure_near_neighbour(runtime, name, max(15.0, float(navigation_timeout)))
    if not ok:
        return NeighbourChatResult(0, reason, False)

    if detector is None:
        detector = DialogueDetector()

    completed = 0
    failed_attempts = 0
    while not runtime.stopped:
        if max_rounds > 0 and completed >= max_rounds:
            runtime.log(f"[Spam Chat with Neighbours] Reached the configured limit of {max_rounds} chats.")
            return NeighbourChatResult(completed, "max_rounds_reached", True)

        frame = _safe_capture(runtime)
        if frame is None:
            return NeighbourChatResult(completed, "no_frame", False)

        if not _dialogue_visible(frame, detector):
            prompt = _find_interact_prompt(runtime, frame, name)
            if prompt is None:
                failed_attempts += 1
                runtime.log(
                    f"No Neighbour interaction prompt [F] visible (attempt {failed_attempts}/{max_failures})."
                )
                if stop_if_chat_missing and failed_attempts >= max_failures:
                    return NeighbourChatResult(completed, "no_neighbour_prompt", False)
                runtime.sleep(max(0.5, delay))
                continue

            runtime.press_key("interact", post_delay=0.5)
            opened = False
            for _ in range(PROMPT_WAIT_POLLS):
                if runtime.stopped:
                    return NeighbourChatResult(completed, "stopped", False)
                frame = _safe_capture(runtime)
                if frame is None:
                    break
                if _dialogue_visible(frame, detector):
                    opened = True
                    break
                runtime.sleep(PROMPT_WAIT_SEC)
            if not opened:
                failed_attempts += 1
                runtime.log(
                    f"Interact did not open a Neighbour dialogue (attempt {failed_attempts}/{max_failures})."
                )
                if stop_if_chat_missing and failed_attempts >= max_failures:
                    return NeighbourChatResult(completed, "chat_unavailable", False)
                runtime.sleep(max(0.5, delay))
                continue

        outcome = _run_chat_cycle(runtime, detector)
        if outcome == "stopped":
            return NeighbourChatResult(completed, "stopped", False)
        if outcome == "no_frame":
            return NeighbourChatResult(completed, "no_frame", False)
        if outcome == "chatted":
            completed += 1
            failed_attempts = 0
            if callable(on_chat_completed):
                on_chat_completed(completed)
            runtime.log(f"[Spam Chat with Neighbours] Chat #{completed} finished.")
            if max_rounds > 0 and completed >= max_rounds:
                runtime.log(f"[Spam Chat with Neighbours] Reached the configured limit of {max_rounds} chats.")
                return NeighbourChatResult(completed, "max_rounds_reached", True)
            runtime.sleep(delay)
            continue

        failed_attempts += 1
        runtime.log(
            f"No Chat option available on this Neighbour (reason: {outcome}, "
            f"attempt {failed_attempts}/{max_failures})."
        )
        if stop_if_chat_missing and failed_attempts >= max_failures:
            return NeighbourChatResult(completed, "chat_unavailable", False)
        runtime.sleep(max(0.5, delay))

    return NeighbourChatResult(completed, "stopped", False)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class NeighbourChatTask(BasePPTask):
    """独立任务：循环与友邻聊天。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Spam Chat with Neighbours"
        self.description = (
            "Repeatedly opens the Neighbour chat menu and chooses Chat, advancing every dialogue line; "
            "keeps going until stopped, until the configured round limit is reached, or until Chat is no longer offered"
        )
        self.group_name = GROUP_LIFE
        self.group_icon = FluentIcon.GLOBE
        self.icon = FluentIcon.CHAT
        self.default_config.update(
            {
                "Neighbour Name": "",
                "Navigation Timeout (sec)": 70,
                "Max Chat Rounds": 0,
                "Delay Between Chats (sec)": 1.5,
                "Stop If Chat Option Missing": True,
            }
        )
        self.config_description.update(
            {
                "Neighbour Name": "Leave empty to chat with the Neighbour currently in front of you; enter a Neighbour name to walk there via map tracking first",
                "Navigation Timeout (sec)": "Maximum wait for reaching the named Neighbour when map navigation is needed (seconds)",
                "Max Chat Rounds": "0 keeps chatting until you stop the task; set a positive number to stop after that many chats",
                "Delay Between Chats (sec)": "Pause between finishing one chat and starting the next",
                "Stop If Chat Option Missing": "Stop safely after repeated failures when the Neighbour menu does not offer Chat (for example when a chat limit is reached)",
            }
        )
        self.config_type["Neighbour Name"] = {"type": "line_edit"}
        self.config_type["Navigation Timeout (sec)"] = {"min": 15, "max": 600}
        self.config_type["Max Chat Rounds"] = {"min": 0, "max": 100000}
        self.config_type["Delay Between Chats (sec)"] = {"min": 0, "max": 60}

    def run(self) -> bool:
        neighbor_name = str(self.config.get("Neighbour Name") or "").strip()
        navigation_timeout = _as_float(self.config.get("Navigation Timeout (sec)"), 70.0)
        max_rounds = _as_int(self.config.get("Max Chat Rounds"), 0)
        delay = _as_float(self.config.get("Delay Between Chats (sec)"), 1.5)
        stop_if_missing = bool(self.config.get("Stop If Chat Option Missing", True))

        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                self.info_set("Chats Completed", 0)
                self.info_set("Status", "Chatting")
                result = run_neighbour_chat(
                    runtime,
                    neighbour_name=neighbor_name,
                    max_rounds=max_rounds,
                    delay_between_chats=delay,
                    stop_if_chat_missing=stop_if_missing,
                    navigation_timeout=navigation_timeout,
                    on_chat_completed=lambda count: self.info_set("Chats Completed", count),
                )
                self.info_set("Chats Completed", result.completed_rounds)
                self.info_set(
                    "Stop Reason",
                    _STOP_REASON_LABELS.get(result.stop_reason, result.stop_reason),
                )
                self.info_set("Status", "Completed" if result.succeeded else "Stopped")
                return result.succeeded
            finally:
                runtime.release()
