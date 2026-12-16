"""《星布谷地》日常领奖与兑换码独立任务集（三模式后台兼容）。

包含 6 个独立任务（同时为 ``DailyTask`` 提供可复用的底层执行函数）：
- ``ClaimMailTask``：手机 → 飞件箱 → 日常飞件 / 系统飞件一键领取（可选删除已读）
- ``ClaimEventsTask``：活动中心 → 树下七日七盏茶签到与其他活动安全领奖（绝不误点购买/前往）
- ``ClaimFootprintsTask``：足迹手册 → 常驻里程碑 + 每日绕圈奖励
- ``ClaimEncyclopediaTask``：万象收藏 → 主桌面分类 + 子标签 + 收集度里程碑 + 收藏值奖励
- ``ClaimBazaarDailyTask``：星空街市 → 街市导览 → 每日交游领奖（在本星时自动寻路找艾莎莎尼传送）
- ``RedeemCodesTask``：设置 → 账号 → 前往兑换（内置公测码 + 自定义码 + 已兑换自动去重；
  ChildSession 宿主模式使用直通文本输入，绝不触碰宿主机剪贴板）
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import time as wall_time
from ctypes import wintypes
from typing import Any

import cv2
import numpy as np
from qfluentwidgets import FluentIcon

from src.core.account_state import load_account_state, save_account_state
from src.runtime.pp_runtime import PPRuntime, find_text_multiline
from src.runtime.task_clock import bind_task_clock, task_time
from src.tasks.BasePPTask import BasePPTask
from src.vision.claim_assist import (
    ENCYCLOPEDIA_CAPSULE_ROI,
    ENCYCLOPEDIA_CATEGORY_KEYWORDS,
    ENCYCLOPEDIA_HEADER_KEYWORDS,
    ENCYCLOPEDIA_HEADER_ROI,
    ENCYCLOPEDIA_MAIN_BADGE_ROI,
    ENCYCLOPEDIA_PROGRESS_KEYWORDS,
    ENCYCLOPEDIA_RETURN_PT,
    FOOTPRINTS_HEADER_KEYWORDS,
    FOOTPRINTS_HEADER_ROI,
    FOOTPRINTS_HUD_ENTRY_ROI,
    claim_encyclopedia_category_page,
    claim_encyclopedia_collection_value_page,
    claim_footprints_current_page,
    dismiss_reward_popup,
    encyclopedia_main_target,
    find_gift_badges_roi,
    is_encyclopedia_bar_expanded,
    is_encyclopedia_main_header,
    is_encyclopedia_value_header,
)
from src.vision.paths import data_path, vision_path

GROUP_DAILY = "Daily Claims"

PHONE_APPS_ROI = (90, 140, 410, 440)
PHONE_DOCK_ROI = (100, 570, 390, 90)
PHONE_MAIL_FALLBACK = (368, 615)

# 手机主屏应用区：覆盖左右两列，避免足迹应用位于右列时被旧的左条 ROI 漏检
PHONE_HOME_ROI = (60, 100, 1160, 520)
FOOTPRINTS_PHONE_KEYWORDS = (
    "络米足迹",
    "足迹",
    "Loomix Footprints",
    "Loomi Footprints",
    "Footprints",
)

CLOSE_X_ROI = (1150, 0, 130, 100)
CLOSE_X_FALLBACK = (1222, 40)

MAIL_TABS_ROI = (20, 55, 470, 75)
MAIL_DAILY_TAB_FALLBACK = (145, 92)
MAIL_SYS_TAB_FALLBACK = (335, 92)
MAIL_CLAIM_ALL_ROI = (210, 620, 240, 80)
MAIL_CLAIM_ALL_FALLBACK = (326, 661)
MAIL_DELETE_READ_ROI = (20, 620, 220, 80)
MAIL_DELETE_READ_FALLBACK = (125, 661)

EVENTS_HEADER_ROI = (30, 15, 240, 85)
EVENTS_PILLS_ROI = (25, 130, 250, 460)
EVENTS_CONTENT_ROI = (280, 100, 980, 600)
EVENTS_CAT_POINTS = ((75, 108), (152, 108))
SEVEN_TEA_CARDS = (
    (826, 488),
    (945, 488),
    (1064, 488),
    (826, 628),
    (945, 628),
    (1064, 628),
    (1182, 558),
)

BAZAAR_HEADER_ROI = (20, 15, 260, 75)
BAZAAR_CAP_ROI = (750, 15, 340, 65)
BAZAAR_CARDS_ROI = (160, 320, 960, 330)
BAZAAR_TAB_DAILY = (145, 215)

PHONE_SETTINGS_FALLBACK = (163, 615)
SETTINGS_HEADER_ROI = (40, 15, 200, 85)
SETTINGS_TOP_PILL_ROI = (485, 10, 315, 75)
SETTINGS_ACCOUNT_FALLBACK = (751, 44)
REDEEM_GO_ROI = (960, 180, 240, 90)
REDEEM_GO_FALLBACK = (1084, 220)
REDEEM_MODAL_TITLE_ROI = (480, 185, 320, 60)
REDEEM_INLINE_ERR_ROI = (450, 248, 380, 62)
REDEEM_INPUT_PT = (580, 322)
REDEEM_CLEAR_PT = (737, 319)
REDEEM_PASTE_PT = (793, 322)
REDEEM_SUBMIT_ROI = (520, 410, 240, 85)
REDEEM_SUBMIT_FALLBACK = (639, 449)
REDEEM_RESULT_TEXT_ROI = (410, 250, 460, 150)
REDEEM_CONFIRM_ROI = (520, 420, 240, 85)
REDEEM_CONFIRM_FALLBACK = (639, 458)
REDEEM_MODAL_CLOSE_PT = (859, 212)

PHONE_APP_KEYWORDS = (
    "奇物商城",
    "星海唤舟",
    "络米足迹",
    "万象收藏",
    "星订单",
    "小栖地",
    "Curio Emporium",
    "Starsea Call",
    "Loomix Footprints",
    "Footprints",
    "Omnidex",
    "StarDash",
    "Cozy",
    "Haven",
)
MAIN_HUD_KEYWORDS = (
    "星湾",
    "络米足迹",
    "背包",
    "街市导览",
    "Star Bay",
    "Loomix Footprints",
    "Footprints",
    "Backpack",
    "Bag",
    "Inventory",
    "Bazaar Guide",
)
SAFE_CLAIM_KEYWORDS = (
    "一键领取",
    "全部领取",
    "领取全部",
    "领取奖励",
    "领奖",
    "签到",
    "领取",
    "Claim All",
    "Claim Rewards",
    "Claim Reward",
    "Claim",
    "Check In",
    "Check-In",
    "Sign In",
)
FORBIDDEN_BUTTON_KEYWORDS = (
    "购买",
    "充值",
    "前往",
    "去完成",
    "解锁",
    "兑换",
    "抽取",
    "祈愿",
    "Purchase",
    "Buy",
    "Top Up",
    "Go Now",
    "Go To",
    "Go Complete",
    "Unlock",
    "Redeem",
    "Draw",
    "Wish",
)
EVENT_HEADER_KEYWORDS = ("活动中心", "Event Center")
MAIL_HEADER_KEYWORDS = (
    "飞件箱",
    "日常飞件",
    "系统飞件",
    "PuffPost",
    "Mailbox",
    "Daily Mail",
    "System Mail",
    "Mail",
)
MAIL_DAILY_TAB_KEYWORDS = ("日常飞件", "Daily", "Daily Mail")
MAIL_SYS_TAB_KEYWORDS = ("系统飞件", "System", "System Mail")
MAIL_CLAIM_ALL_KEYWORDS = ("领取全部", "一键领取", "Claim All", "Claim")
MAIL_DELETE_READ_KEYWORDS = ("删除已读", "Delete Read")
CONFIRM_KEYWORDS = ("确认", "确定", "Confirm", "OK")
REDEEM_MODAL_TITLE_KEYWORDS = (
    "请输入兑换码",
    "输入兑换码",
    "Enter Redemption Code",
    "Enter Redeem Code",
    "Redemption Code",
    "Redeem Code",
)
REDEEM_GO_KEYWORDS = ("前往兑换", "Redeem", "Redemption Code", "Redeem Code")
SETTINGS_HEADER_KEYWORDS = ("设置", "Settings")
REDEEM_RESULT_TITLE_KEYWORDS = (
    "兑换提示",
    "确认",
    "Redemption Result",
    "Redeem Result",
    "Redemption",
    "Notice",
    "Confirm",
)
REDEEM_SUCCESS_HINTS = ("成功", "success", "successfully", "succeeded", "redeemed")
BAZAAR_GUIDE_KEYWORDS = ("街市导览", "每日交游", "Bazaar Guide", "Daily Mingle", "Daily Social")
BAZAAR_DAILY_TAB_KEYWORDS = ("每日交游", "Daily Mingle", "Daily Social")
BAZAAR_CAP_KEYWORDS = ("上限", "Limit", "Max")
CLAIM_BUTTON_KEYWORDS = ("领取", "Claim")

REDEEM_NON_TERMINAL_HINTS = (
    "频繁",
    "冷却",
    "网络",
    "服务器",
    "连接",
    "超时",
    "繁忙",
    "重试",
    "稍后再试",
    "稍候再试",
    "系统错误",
    "系统繁忙",
    "系统异常",
    "系统维护",
    "未开启",
    "尚未",
    "暂未",
    "未成功",
    "不成功",
    "too frequent",
    "frequent",
    "cooldown",
    "network",
    "server",
    "connection",
    "timeout",
    "timed out",
    "busy",
    "try again",
    "later",
    "system error",
    "system maintenance",
    "maintenance",
    "not yet",
    "not open",
    "not available",
    "unsuccessful",
    "failed",
    "failure",
    "unable",
)
REDEEM_DEFINITE_TERMINAL_KEYWORDS = (
    "兑换成功",
    "已被使用",
    "已使用",
    "已兑换",
    "已领取",
    "已被领完",
    "已领完",
    "已用完",
    "重复兑换",
    "过期",
    "失效",
    "不存在",
    "上限",
    "兑换码错误",
    "格式错误",
    "输入错误",
    "有误",
    "不匹配",
    "redeemed successfully",
    "redemption successful",
    "successfully redeemed",
    "code redeemed",
    "already used",
    "used",
    "already redeemed",
    "already claimed",
    "already received",
    "fully claimed",
    "out of stock",
    "no longer available",
    "repeated redemption",
    "duplicate redemption",
    "duplicate",
    "expired",
    "invalid",
    "not found",
    "does not exist",
    "redemption code error",
    "invalid code",
    "incorrect code",
    "wrong code",
    "format error",
    "mismatch",
    "limit reached",
)
REDEEM_FALLBACK_TERMINAL_KEYWORDS = ("成功", "重复", "无效", "success", "redeemed", "invalid", "duplicate")


def _load_bgr(*parts: str) -> np.ndarray | None:
    path = vision_path(*parts)
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _safe_capture(runtime: PPRuntime) -> np.ndarray | None:
    """无可用游戏画面时返回 ``None``，取消信号与内部异常仍交由任务执行器处理。"""
    frame = runtime.capture(stop_on_bad_frame=False)
    if frame is None or not hasattr(frame, "shape") or frame.size == 0:
        return None
    # 全黑空占位帧视作未获取到真实游戏画面
    if int(frame.max()) == 0:
        return None
    return frame


def _match_template_center(
    frame: np.ndarray | None,
    template: np.ndarray | None,
    roi: tuple[int, int, int, int],
    threshold: float = 0.78,
) -> tuple[int, int] | None:
    if frame is None or template is None or frame.ndim != 3:
        return None
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return None
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = template.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None
    return (rx + int(max_loc[0]) + tw // 2, ry + int(max_loc[1]) + th // 2)


def _is_main_hud(runtime: PPRuntime, frame: np.ndarray | None) -> bool:
    if frame is None:
        return False
    tool_tpl = _load_bgr("fishing", "tool_tab.png")
    if _match_template_center(frame, tool_tpl, (1175, 570, 90, 60), threshold=0.75) is not None:
        return True
    return runtime.find_text(MAIN_HUD_KEYWORDS, roi=(950, 0, 330, 120), frame=frame) is not None


def _is_phone_open(runtime: PPRuntime, frame: np.ndarray | None) -> bool:
    if frame is None:
        return False
    mail_tpl = _load_bgr("ui", "phone_mail.png")
    if _match_template_center(frame, mail_tpl, PHONE_DOCK_ROI, threshold=0.78) is not None:
        return True
    gear_tpl = _load_bgr("ui", "phone_settings.png")
    if _match_template_center(frame, gear_tpl, PHONE_DOCK_ROI, threshold=0.78) is not None:
        return True
    return runtime.find_text(PHONE_APP_KEYWORDS, roi=PHONE_APPS_ROI, frame=frame, exact=True) is not None


def _ensure_phone_open(runtime: PPRuntime) -> bool:
    """确保游戏内手机菜单处于打开状态（后台先尝试零切焦 Esc，必要时走空闲礼让焦脉冲）。"""
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = _safe_capture(runtime)
        if frame is None:
            return False
        if _is_phone_open(runtime, frame):
            return True
        if _is_main_hud(runtime, frame):
            if not runtime._use_background_input():
                runtime.press_key("phone", post_delay=0.8)
            elif attempt == 0:
                runtime.press_key("phone", post_delay=0.35, allow_brief_focus=False)
            else:
                runtime.press_key("phone", post_delay=0.8, allow_brief_focus=True)
            continue
        close_tpl = _load_bgr("ui", "close_x.png")
        pt = _match_template_center(frame, close_tpl, CLOSE_X_ROI, threshold=0.78)
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.7)
        else:
            runtime.press_key("phone", post_delay=0.7, allow_brief_focus=(attempt >= 1))
    return _is_phone_open(runtime, _safe_capture(runtime))


def _click_phone_footprints_app(runtime: PPRuntime) -> bool:
    """在手机主屏找到并点击「络米足迹」应用，返回是否确认进入了足迹页面。

    依次扫描完整主屏与底部 Dock，每次点击后验证足迹页头；绝不盲点未确认的
    应用图标，防止误触购买/导航应用。
    """
    rois = (PHONE_HOME_ROI, PHONE_APPS_ROI, PHONE_DOCK_ROI)
    for _ in range(4):
        if runtime.stopped:
            return False
        frame = _safe_capture(runtime)
        if frame is None:
            return False
        if runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None:
            return True
        if not _is_phone_open(runtime, frame):
            runtime.sleep(0.5)
            continue
        for roi in rois:
            if runtime.stopped:
                return False
            hit = runtime.click_text(FOOTPRINTS_PHONE_KEYWORDS, roi=roi, post_delay=1.0)
            if hit is None:
                continue
            if runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5) is not None:
                return True
            break
        runtime.sleep(0.6)
    frame = _safe_capture(runtime)
    return frame is not None and runtime.find_text(
        FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame
    ) is not None


def _return_to_main_hud(runtime: PPRuntime) -> bool:
    """逐层关闭打开的界面并返回大世界主 HUD。"""
    close_tpl = _load_bgr("ui", "close_x.png")
    for _ in range(4):
        if runtime.stopped:
            return False
        frame = _safe_capture(runtime)
        if frame is None:
            return False
        if _is_main_hud(runtime, frame):
            return True
        if _is_phone_open(runtime, frame):
            if runtime._use_background_input():
                runtime.click(58, 128, post_delay=0.65)
            else:
                runtime.press_key("phone", post_delay=0.65)
            continue
        pt = _match_template_center(frame, close_tpl, CLOSE_X_ROI, threshold=0.78)
        if pt is not None:
            runtime.click(pt[0], pt[1], post_delay=0.65)
        else:
            runtime.press_key("phone", post_delay=0.65)
    return _is_main_hud(runtime, _safe_capture(runtime))


def _finish_phone_subpage(runtime: PPRuntime) -> bool:
    """领奖任务完成后统一返回大世界，不把手机页残留给下一项任务。"""
    returned = _return_to_main_hud(runtime)
    if not returned and not runtime.stopped:
        runtime.log("Could not confirm return to the overworld; task cleanup incomplete.")
    return returned


def _wait_for_multiline_text(
    runtime: PPRuntime,
    patterns: tuple[str, ...],
    roi: tuple[int, int, int, int],
    *,
    timeout: float,
) -> bool:
    deadline = task_time.monotonic() + max(0.1, float(timeout))
    while not runtime.stopped:
        frame = _safe_capture(runtime)
        if frame is not None and find_text_multiline(runtime, patterns, roi=roi, frame=frame) is not None:
            return True
        if task_time.monotonic() >= deadline:
            return False
        runtime.sleep(0.4)
    return False


def _is_card_claimed(frame: np.ndarray, cx: int, cy: int) -> bool:
    """树下七日七盏茶中已签卡片呈橄榄金色，未签卡片呈亮奶油色。"""
    patch = frame[max(0, cy - 42) : min(720, cy - 12), max(0, cx - 35) : min(1280, cx + 35)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    olive_ratio = float(np.mean((hsv[:, :, 1] >= 65) & (hsv[:, :, 2] <= 205)))
    return olive_ratio >= 0.45


def _has_red_dot(frame: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    patch = frame[ry : ry + rh, rx : rx + rw]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 145, 165], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([165, 145, 165], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(mask1, mask2))) >= 24


# ==================== 剪贴板与兑换码工具 ====================


def _get_clipboard_text() -> str | None:
    if os.name != "nt":
        return None
    cf_unicodetext = 13
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalSize.restype = ctypes.c_size_t
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    if not user32.IsClipboardFormatAvailable(cf_unicodetext):
        return None
    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        wall_time.sleep(0.05)
    else:
        return None
    try:
        hmem = user32.GetClipboardData(cf_unicodetext)
        if not hmem:
            return None
        byte_len = int(kernel32.GlobalSize(hmem))
        if byte_len <= 0:
            return None
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            return None
        try:
            raw = ctypes.wstring_at(ptr, byte_len // 2)
            nul = raw.find("\0")
            return raw[:nul] if nul >= 0 else raw
        finally:
            kernel32.GlobalUnlock(hmem)
    finally:
        user32.CloseClipboard()


def _set_clipboard_text(text: str) -> bool:
    if os.name != "nt":
        return False
    cf_unicodetext = 13
    gmem_moveable = 0x0002
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.restype = wintypes.HGLOBAL

    encoded = (text + "\0").encode("utf-16-le")
    for _ in range(5):
        if user32.OpenClipboard(None):
            break
        wall_time.sleep(0.05)
    else:
        return False

    hmem = None
    try:
        user32.EmptyClipboard()
        hmem = kernel32.GlobalAlloc(gmem_moveable, len(encoded))
        if not hmem:
            return False
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            kernel32.GlobalFree(hmem)
            return False
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(hmem)
        if not user32.SetClipboardData(cf_unicodetext, hmem):
            kernel32.GlobalFree(hmem)
            return False
        hmem = None
        return True
    finally:
        user32.CloseClipboard()


def parse_redeem_codes(raw: str) -> list[str]:
    """拆分换行/逗号/空格分隔的兑换码并保序去重。"""
    tokens = re.split(r"[\s,，;；|、]+", str(raw or "").strip())
    seen: set[str] = set()
    codes: list[str] = []
    for tok in tokens:
        code = tok.strip()
        if not code or code in seen:
            continue
        seen.add(code)
        codes.append(code)
    return codes


def load_builtin_redeem_codes() -> list[str]:
    """读取 ``assets/data/redeem_codes.json`` 内置公测兑换码表。"""
    path = data_path("redeem_codes.json")
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    raw = data.get("codes") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    return parse_redeem_codes(" ".join(str(x) for x in raw if x))


def load_done_redeem_codes() -> set[str]:
    state = load_account_state()
    uid = str(state.get("current_uid") or "default")
    bucket = state.get("accounts", {}).get(uid, {}) if isinstance(state.get("accounts"), dict) else {}
    done = bucket.get("redeemed_codes", []) if isinstance(bucket, dict) else []
    return {str(c).strip() for c in done if str(c).strip()}


def mark_redeem_code_done(code: str) -> None:
    state = load_account_state()
    uid = str(state.get("current_uid") or "default")
    accounts = state.setdefault("accounts", {})
    if not isinstance(accounts, dict):
        accounts = {}
        state["accounts"] = accounts
    bucket = accounts.setdefault(uid, {})
    if not isinstance(bucket, dict):
        bucket = {}
        accounts[uid] = bucket
    done = bucket.setdefault("redeemed_codes", [])
    if not isinstance(done, list):
        done = []
        bucket["redeemed_codes"] = done
    if code not in done:
        done.append(code)
    save_account_state(state)


def is_terminal_redeem_message(msg_text: str) -> bool:
    """判定兑换返回提示是否为终态（成功/已使用/过期/无效），瞬时网络或冷却提示返回 False。"""
    text = str(msg_text or "").strip().casefold()
    if not text:
        return False
    if any(kw.casefold() in text for kw in ("未开启", "尚未开启", "暂未开启", "not yet open", "not open", "not available")):
        return False
    if any(kw.casefold() in text for kw in REDEEM_DEFINITE_TERMINAL_KEYWORDS):
        return True
    if any(kw.casefold() in text for kw in REDEEM_NON_TERMINAL_HINTS):
        return False
    return any(kw.casefold() in text for kw in REDEEM_FALLBACK_TERMINAL_KEYWORDS)


def _has_redeem_inline_error(frame: np.ndarray) -> bool:
    rx, ry, rw, rh = REDEEM_INLINE_ERR_ROI
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 100, 140], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 100, 140], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(m1, m2))) >= 300


def _wait_redeem_submit_ready(runtime: PPRuntime, timeout: float = 7.5) -> bool:
    deadline = task_time.monotonic() + max(0.5, float(timeout))
    while not runtime.stopped:
        frame = _safe_capture(runtime)
        if frame is None:
            return False
        hits = runtime.ocr(roi=REDEEM_SUBMIT_ROI, frame=frame)
        text = "".join(h.text.strip() for h in hits)
        low = text.casefold()
        is_redeem = "兑换" in text or "redeem" in low or "confirm" in low
        if is_redeem and not any(ch in text for ch in ("(", "（", "s", "S", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")):
            return True
        if task_time.monotonic() >= deadline:
            return False
        runtime.sleep(0.4)
    return False


# ==================== 核心可复用业务流程 ====================


def run_claim_mail(runtime: PPRuntime, *, delete_read: bool = False) -> bool:
    """领取飞件箱（日常飞件 + 系统飞件，可选删除已读）。"""
    mail_tpl = _load_bgr("ui", "phone_mail.png")
    runtime.log("Starting Claim Mailbox...")
    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Claim Mailbox.")
        return False

    in_mail = runtime.find_text(MAIL_HEADER_KEYWORDS, roi=(20, 15, 480, 120), frame=frame) is not None
    if not in_mail:
        if not _ensure_phone_open(runtime):
            runtime.log("Could not open the phone UI; skipping Claim Mailbox.")
            return False
        frame = _safe_capture(runtime)
        mail_pt = _match_template_center(frame, mail_tpl, PHONE_DOCK_ROI, threshold=0.74) or PHONE_MAIL_FALLBACK
        runtime.click(mail_pt[0], mail_pt[1], post_delay=0.9)
        if runtime.wait_for_text(MAIL_HEADER_KEYWORDS, roi=(20, 15, 480, 120), timeout=4.0) is None:
            runtime.log("Mailbox UI not detected; returned safely.")
            _finish_phone_subpage(runtime)
            return False

    claimed_tabs: list[str] = []
    for tab_name, tab_keywords, tab_fallback in (
        ("Daily Mail", MAIL_DAILY_TAB_KEYWORDS, MAIL_DAILY_TAB_FALLBACK),
        ("System Mail", MAIL_SYS_TAB_KEYWORDS, MAIL_SYS_TAB_FALLBACK),
    ):
        if runtime.stopped:
            return False
        if runtime.click_text(tab_keywords, roi=MAIL_TABS_ROI, post_delay=0.6) is None:
            runtime.click(tab_fallback[0], tab_fallback[1], post_delay=0.6)
        if runtime.click_text(MAIL_CLAIM_ALL_KEYWORDS, roi=MAIL_CLAIM_ALL_ROI, post_delay=0.8) is None:
            runtime.click(MAIL_CLAIM_ALL_FALLBACK[0], MAIL_CLAIM_ALL_FALLBACK[1], post_delay=0.8)
        dismiss_reward_popup(runtime, MAIL_HEADER_KEYWORDS, (20, 15, 480, 120))
        claimed_tabs.append(tab_name)

        if delete_read:
            if runtime.click_text(MAIL_DELETE_READ_KEYWORDS, roi=MAIL_DELETE_READ_ROI, post_delay=0.6) is None:
                runtime.click(MAIL_DELETE_READ_FALLBACK[0], MAIL_DELETE_READ_FALLBACK[1], post_delay=0.6)
            runtime.click_text(CONFIRM_KEYWORDS, roi=(380, 320, 520, 260), post_delay=0.5)

    returned = _finish_phone_subpage(runtime)
    suffix = " (and deleting read mail)" if delete_read else ""
    runtime.log(f"[Claim Mailbox] Done: processed {' / '.join(claimed_tabs)}{suffix}.")
    return returned


def _claim_safe_event_buttons(runtime: PPRuntime) -> int:
    claimed = 0
    for _ in range(6):
        if runtime.stopped:
            break
        frame = _safe_capture(runtime)
        if frame is None:
            break
        hits = runtime.ocr(roi=EVENTS_CONTENT_ROI, frame=frame)
        target = None
        for hit in hits:
            text = hit.text.strip()
            low = text.casefold()
            if any(bad.casefold() in low for bad in FORBIDDEN_BUTTON_KEYWORDS):
                continue
            for kw in SAFE_CLAIM_KEYWORDS:
                k = kw.casefold()
                short_enough = len(low) <= max(6, len(k) + 6)
                if low == k or (short_enough and k in low):
                    target = hit
                    break
            if target is not None:
                break
        if target is None:
            break
        runtime.click_box(target.box, post_delay=0.8)
        dismiss_reward_popup(runtime, EVENT_HEADER_KEYWORDS, EVENTS_HEADER_ROI)
        claimed += 1
    return claimed


def _handle_seven_tea(runtime: PPRuntime) -> int:
    frame = _safe_capture(runtime)
    if frame is None:
        return 0
    clicked = 0
    for cx, cy in SEVEN_TEA_CARDS:
        if runtime.stopped:
            break
        if _is_card_claimed(frame, cx, cy):
            continue
        runtime.click(cx, cy, post_delay=0.75)
        if dismiss_reward_popup(runtime, EVENT_HEADER_KEYWORDS, EVENTS_HEADER_ROI):
            clicked += 1
        break
    return clicked


def run_claim_events(runtime: PPRuntime) -> bool:
    """活动中心签到与安全领奖（树下七日七盏茶 + 红点活动安全领取）。"""
    runtime.log("Starting Event Center Check-In & Rewards...")
    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Event Center.")
        return False

    in_events = runtime.find_text(EVENT_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, frame=frame) is not None
    if not in_events:
        opened_via_shortcut = False
        if not runtime._use_background_input() and _is_main_hud(runtime, frame):
            runtime.press_key("events", post_delay=1.0)
            opened_via_shortcut = runtime.wait_for_text(EVENT_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, timeout=2.5) is not None
        if not opened_via_shortcut:
            if not _ensure_phone_open(runtime):
                runtime.log("Could not open the phone UI; skipping Event Center.")
                return False
            if runtime.click_text(EVENT_HEADER_KEYWORDS, roi=PHONE_APPS_ROI, post_delay=1.0) is None:
                runtime.log("Event Center not found in the phone UI; returned safely.")
                _finish_phone_subpage(runtime)
                return False
            if runtime.wait_for_text(EVENT_HEADER_KEYWORDS, roi=EVENTS_HEADER_ROI, timeout=4.5) is None:
                runtime.log("Could not enter Event Center; returned safely.")
                _finish_phone_subpage(runtime)
                return False

    total_claimed = 0
    visited_labels: set[str] = set()
    for cat_idx, (cat_x, cat_y) in enumerate(EVENTS_CAT_POINTS):
        if runtime.stopped:
            return False
        if cat_idx > 0:
            runtime.click(cat_x, cat_y, post_delay=0.65)
        frame = _safe_capture(runtime)
        if frame is None:
            break
        pill_hits = runtime.ocr(roi=EVENTS_PILLS_ROI, frame=frame)
        pill_rows: list[tuple[str, tuple[int, int, int, int]]] = []
        for hit in sorted(pill_hits, key=lambda h: h.box[1]):
            txt = hit.text.strip()
            if len(txt) < 2 or txt in visited_labels:
                continue
            if pill_rows and abs(hit.box[1] - pill_rows[-1][1][1]) < 24:
                continue
            pill_rows.append((txt, hit.box))

        for label, box in pill_rows:
            if runtime.stopped:
                return False
            visited_labels.add(label)
            px, py, pw, ph = box
            pill_roi = (max(0, px - 25), max(0, py - 22), min(250, pw + 75), min(70, ph + 36))
            low_label = label.casefold()
            is_seven_tea = any(
                kw.casefold() in low_label for kw in ("七日", "七盏茶", "Seven Cups", "Seven-Day", "7-Day", "Tea Beneath")
            )
            should_visit = (
                is_seven_tea
                or any(
                    kw.casefold() in low_label
                    for kw in ("成长礼", "签到", "Growth", "Check-In", "Check In", "Sign In")
                )
                or _has_red_dot(frame, pill_roi)
            )
            if not should_visit:
                continue
            runtime.click_box(box, post_delay=0.75)
            if is_seven_tea:
                total_claimed += _handle_seven_tea(runtime)
            total_claimed += _claim_safe_event_buttons(runtime)
            frame = _safe_capture(runtime)
            if frame is None:
                break

    returned = _finish_phone_subpage(runtime)
    runtime.log(f"[Event Center Check-In & Rewards] Done: safe claim/check-in actions triggered {total_claimed} times.")
    return returned


def run_claim_footprints(runtime: PPRuntime) -> bool:
    """打开足迹手册并领取常驻里程碑与每日星球绕圈奖励。"""
    badge_tpl = _load_bgr("ui", "gift_badge.png")
    runtime.log("Starting Claim Loomi Footprints...")
    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Claim Loomi Footprints.")
        return False

    in_fp = runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None
    if not in_fp:
        opened_via_shortcut = False
        if _is_main_hud(runtime, frame):
            if not runtime._use_background_input():
                runtime.press_key("footprints", post_delay=0.9)
                opened_via_shortcut = (
                    runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0) is not None
                )
            if (not opened_via_shortcut) and (
                runtime.click_text(("络米足迹", "Loomix Footprints", "Footprints"), roi=FOOTPRINTS_HUD_ENTRY_ROI, post_delay=1.0) is not None
            ):
                opened_via_shortcut = (
                    runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
                    is not None
                )
        if not opened_via_shortcut and _ensure_phone_open(runtime) and not _click_phone_footprints_app(runtime):
            runtime.log("Loomi Footprints app not found on the phone home; returned safely.")
            _finish_phone_subpage(runtime)
            return False
        if runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=4.0) is None:
            runtime.log("Could not open Loomi Footprints; returned safely.")
            _finish_phone_subpage(runtime)
            return False

    claimed_perm, claimed_daily = claim_footprints_current_page(
        runtime,
        badge_tpl,
        resident_mode=False,
    )
    returned = _finish_phone_subpage(runtime)
    if claimed_daily > 0:
        runtime.log(
            f"[Claim Loomi Footprints] Done: claimed {claimed_perm + claimed_daily} rewards"
            f" (Permanent {claimed_perm}, Daily laps {claimed_daily})."
        )
    else:
        runtime.log(f"[Claim Loomi Footprints] Done: claimed {claimed_perm} Footprint rewards.")
    return returned


def run_claim_encyclopedia(runtime: PPRuntime) -> bool:
    """打开万象收藏并按橙色角标依次领取各分类、子标签与收藏值里程碑奖励。"""
    badge_tpl = _load_bgr("ui", "gift_badge.png")
    runtime.log("Starting Claim Encyclopedia...")
    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Claim Encyclopedia.")
        return False

    claimed = 0
    in_main = is_encyclopedia_main_header(runtime, frame)
    in_value_page = not in_main and is_encyclopedia_value_header(runtime, frame)
    in_category = (
        not in_main
        and not in_value_page
        and runtime.find_text(ENCYCLOPEDIA_CATEGORY_KEYWORDS, roi=(70, 15, 220, 75), frame=frame) is not None
        and (
            is_encyclopedia_bar_expanded(frame)
            or runtime.find_text(ENCYCLOPEDIA_PROGRESS_KEYWORDS, roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
        )
    )

    if in_value_page:
        claimed += claim_encyclopedia_collection_value_page(runtime, badge_tpl, return_to_main=True)
        in_main = is_encyclopedia_main_header(runtime, _safe_capture(runtime))
    elif in_category:
        claimed += claim_encyclopedia_category_page(runtime, badge_tpl, return_to_main=True)
        in_main = is_encyclopedia_main_header(runtime, _safe_capture(runtime))

    if not in_main:
        if not _ensure_phone_open(runtime):
            runtime.log("Could not open the phone UI; skipping Claim Encyclopedia.")
            return False
        if runtime.click_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=PHONE_APPS_ROI, post_delay=1.0) is None:
            runtime.log("Encyclopedia not found in the phone UI; returned safely.")
            _finish_phone_subpage(runtime)
            return False
        if runtime.wait_for_text(ENCYCLOPEDIA_HEADER_KEYWORDS, roi=ENCYCLOPEDIA_HEADER_ROI, timeout=4.5) is None:
            runtime.log("Could not enter the Encyclopedia; returned safely.")
            _finish_phone_subpage(runtime)
            return False

    tried_main_targets: set[str] = set()
    for _ in range(8):
        if runtime.stopped:
            return False
        frame = _safe_capture(runtime)
        if frame is None:
            break
        if not is_encyclopedia_main_header(runtime, frame):
            runtime.click(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], post_delay=0.8)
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
        runtime.click(tx, ty, post_delay=0.95)
        if name == "当前收藏值":
            claimed += claim_encyclopedia_collection_value_page(runtime, badge_tpl, return_to_main=True)
        else:
            claimed += claim_encyclopedia_category_page(runtime, badge_tpl, return_to_main=True)

    returned = _finish_phone_subpage(runtime)
    runtime.log(f"[Claim Encyclopedia] Done: claimed {claimed} collection rewards.")
    return returned


def run_claim_bazaar_daily(runtime: PPRuntime) -> bool:
    """领取星空街市「街市导览 → 每日交游」已完成奖励（在本星时自动寻路传送）。"""
    runtime.log("Starting Galactic Bazaar · Daily Social...")
    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Galactic Bazaar Daily Social.")
        return False

    guide_roi = (20, 15, 420, 260)
    in_guide = find_text_multiline(runtime, BAZAAR_GUIDE_KEYWORDS, roi=guide_roi, frame=frame) is not None
    if not in_guide:
        if _is_phone_open(runtime, frame):
            _return_to_main_hud(runtime)
            frame = _safe_capture(runtime)
            if frame is None:
                return False
        from src.navigation.beacon_nav import is_in_bazaar, travel_to_bazaar

        in_bazaar = is_in_bazaar(runtime, frame)
        if not in_bazaar and travel_to_bazaar(runtime):
            frame = _safe_capture(runtime)
            in_bazaar = frame is not None and is_in_bazaar(runtime, frame)
        if in_bazaar:
            if runtime._use_background_input():
                runtime.press_key("f5", post_delay=0.35, allow_brief_focus=False)
                if find_text_multiline(runtime, BAZAAR_GUIDE_KEYWORDS, roi=guide_roi) is None:
                    runtime.press_key("f5", post_delay=0.85, allow_brief_focus=True)
            else:
                runtime.press_key("f5", post_delay=0.9)
            if _wait_for_multiline_text(runtime, BAZAAR_GUIDE_KEYWORDS, guide_roi, timeout=3.5):
                frame = _safe_capture(runtime)
                in_guide = frame is not None
    if not in_guide or frame is None:
        runtime.log("Could not enter the Galactic Bazaar or open Bazaar Guide; returned safely.")
        return False

    if find_text_multiline(runtime, BAZAAR_DAILY_TAB_KEYWORDS, roi=(170, 130, 260, 100), frame=frame) is None:
        runtime.click(BAZAAR_TAB_DAILY[0], BAZAAR_TAB_DAILY[1], post_delay=0.6)
        frame = _safe_capture(runtime)

    cap_hit = runtime.find_text(BAZAAR_CAP_KEYWORDS, roi=BAZAAR_CAP_ROI, frame=frame) if frame is not None else None
    cap_before = cap_hit.text if cap_hit else ""

    claimed = 0
    for _ in range(8):
        if runtime.stopped:
            return False
        frame = _safe_capture(runtime)
        if frame is None:
            break
        hit = runtime.find_text(CLAIM_BUTTON_KEYWORDS, roi=BAZAAR_CARDS_ROI, frame=frame, exact=True)
        if hit is None:
            break
        runtime.click_box(hit.box, post_delay=0.8)
        dismiss_reward_popup(runtime, BAZAAR_GUIDE_KEYWORDS, (20, 15, 420, 260))
        claimed += 1

    after_frame = _safe_capture(runtime)
    cap_after_hit = runtime.find_text(BAZAAR_CAP_KEYWORDS, roi=BAZAAR_CAP_ROI, frame=after_frame) if after_frame is not None else None
    cap_info = cap_after_hit.text if cap_after_hit else cap_before

    close_tpl = _load_bgr("ui", "close_x.png")
    pt = _match_template_center(after_frame, close_tpl, CLOSE_X_ROI, threshold=0.75)
    if pt is not None:
        runtime.click(pt[0], pt[1], post_delay=0.6)
    else:
        runtime.press_key("phone", post_delay=0.6)

    extra = f" ({cap_info})" if cap_info else ""
    if not _return_to_main_hud(runtime):
        runtime.log("Bazaar rewards claimed, but return to the overworld could not be confirmed.")
        return False
    runtime.log(f"[Galactic Bazaar · Daily Social] Done: claimed {claimed} rewards{extra}.")
    return True


def run_redeem_codes(
    runtime: PPRuntime,
    *,
    use_builtin: bool = True,
    custom_codes_raw: str = "",
) -> bool:
    """依次兑换内置公测兑换码与自定义兑换码，终态自动去重落盘。"""
    custom_codes = parse_redeem_codes(custom_codes_raw)
    done_codes = load_done_redeem_codes()

    codes: list[str] = []
    skipped_codes: set[str] = set()
    if use_builtin:
        for c in load_builtin_redeem_codes():
            if c in done_codes:
                skipped_codes.add(c)
                continue
            if c not in codes:
                codes.append(c)
    for c in custom_codes:
        if c in done_codes:
            skipped_codes.add(c)
            continue
        if c not in codes:
            codes.append(c)

    skipped_total = len(skipped_codes)
    if not codes:
        if skipped_total > 0:
            runtime.log(f"[Redeem Gift Codes] All {skipped_total} gift codes are already recorded as redeemed; no need to submit again.")
        else:
            runtime.log("No custom gift codes entered and built-in gift codes are disabled; skipped.")
        return True

    frame = _safe_capture(runtime)
    if frame is None:
        runtime.log("No game frame captured; skipping Redeem Gift Codes.")
        return False

    gear_tpl = _load_bgr("ui", "phone_settings.png")
    acct_tpl = _load_bgr("ui", "settings_account.png")
    skip_note = f" (skipped {skipped_total} recorded gift codes)" if skipped_total else ""
    runtime.log(f"Starting Redeem Gift Codes ({len(codes)} to submit{skip_note})...")

    in_modal = runtime.find_text(REDEEM_MODAL_TITLE_KEYWORDS, roi=REDEEM_MODAL_TITLE_ROI, frame=frame) is not None
    in_account = in_modal or runtime.find_text(REDEEM_GO_KEYWORDS, roi=REDEEM_GO_ROI, frame=frame) is not None
    if not in_account:
        in_settings = runtime.find_text(SETTINGS_HEADER_KEYWORDS, roi=SETTINGS_HEADER_ROI, frame=frame) is not None
        if not in_settings:
            if not _ensure_phone_open(runtime):
                runtime.log("Could not open the phone UI; skipping Redeem Gift Codes.")
                return False
            frame = _safe_capture(runtime)
            gear_pt = _match_template_center(frame, gear_tpl, PHONE_DOCK_ROI, threshold=0.74) or PHONE_SETTINGS_FALLBACK
            runtime.click(gear_pt[0], gear_pt[1], post_delay=0.9)
            if runtime.wait_for_text(SETTINGS_HEADER_KEYWORDS, roi=SETTINGS_HEADER_ROI, timeout=4.0) is None:
                runtime.log("Could not enter Settings; returned safely.")
                _finish_phone_subpage(runtime)
                return False

        frame = _safe_capture(runtime)
        if runtime.find_text(REDEEM_GO_KEYWORDS, roi=REDEEM_GO_ROI, frame=frame) is None:
            acct_pt = _match_template_center(frame, acct_tpl, SETTINGS_TOP_PILL_ROI, threshold=0.72) or SETTINGS_ACCOUNT_FALLBACK
            runtime.click(acct_pt[0], acct_pt[1], post_delay=0.75)
            if runtime.wait_for_text(REDEEM_GO_KEYWORDS, roi=REDEEM_GO_ROI, timeout=3.5) is None:
                runtime.log("Redeem not found in Settings -> Account; returned safely.")
                _finish_phone_subpage(runtime)
                return False

    succeeded = 0
    modal_open = in_modal
    # 宿主控 ChildSession 下严禁触碰宿主机剪贴板，改走子会话内 input_text
    can_use_clipboard = runtime.task.runtime_mode != "child_session_host"
    borrowed_clip_prior: str | None = None
    borrowed_clip_code: str | None = None

    def _restore_borrowed_clipboard() -> None:
        nonlocal borrowed_clip_prior, borrowed_clip_code
        if borrowed_clip_prior is None or borrowed_clip_code is None:
            borrowed_clip_prior = None
            borrowed_clip_code = None
            return
        try:
            if borrowed_clip_prior != borrowed_clip_code and _get_clipboard_text() == borrowed_clip_code:
                _set_clipboard_text(borrowed_clip_prior)
        except OSError as exc:
            runtime.log(f"Failed to restore clipboard: {exc}", detail=True)
        finally:
            borrowed_clip_prior = None
            borrowed_clip_code = None

    try:
        for idx, code in enumerate(codes, 1):
            if runtime.stopped:
                return False
            if not modal_open:
                frame = _safe_capture(runtime)
                if frame is not None and runtime.find_text(REDEEM_MODAL_TITLE_KEYWORDS, roi=REDEEM_MODAL_TITLE_ROI, frame=frame) is not None:
                    modal_open = True
                else:
                    if runtime.click_text(REDEEM_GO_KEYWORDS, roi=REDEEM_GO_ROI, post_delay=0.65) is None:
                        runtime.click(REDEEM_GO_FALLBACK[0], REDEEM_GO_FALLBACK[1], post_delay=0.65)
                    if runtime.wait_for_text(REDEEM_MODAL_TITLE_KEYWORDS, roi=REDEEM_MODAL_TITLE_ROI, timeout=3.5) is None:
                        runtime.log(f"Gift code #{idx} ({code}) did not show an input field; skipping.")
                        continue
                    modal_open = True
            else:
                runtime.click(REDEEM_CLEAR_PT[0], REDEEM_CLEAR_PT[1], post_delay=0.25)

            pasted = False
            if can_use_clipboard:
                prior_clip = _get_clipboard_text()
                pasted = _set_clipboard_text(code)
                if pasted:
                    borrowed_clip_prior = prior_clip
                    borrowed_clip_code = code
                    runtime.click(REDEEM_PASTE_PT[0], REDEEM_PASTE_PT[1], post_delay=0.4)
                    _restore_borrowed_clipboard()
            if not pasted:
                runtime.click(REDEEM_INPUT_PT[0], REDEEM_INPUT_PT[1], post_delay=0.25)
                runtime.input_text(code)
                runtime.sleep(0.35)

            _wait_redeem_submit_ready(runtime, timeout=7.5)

            if runtime.click_text(("兑换", "Redeem"), roi=REDEEM_SUBMIT_ROI, post_delay=0.6, exact=True) is None:
                runtime.click(REDEEM_SUBMIT_FALLBACK[0], REDEEM_SUBMIT_FALLBACK[1], post_delay=0.6)

            outcome_deadline = task_time.monotonic() + 4.5
            resolved = False
            while not runtime.stopped and task_time.monotonic() < outcome_deadline:
                res_frame = _safe_capture(runtime)
                if res_frame is None:
                    break
                if runtime.find_text(REDEEM_RESULT_TITLE_KEYWORDS, roi=(420, 180, 440, 340), frame=res_frame) is not None:
                    body_hits = runtime.ocr(roi=REDEEM_RESULT_TEXT_ROI, frame=res_frame)
                    msg_text = " ".join(h.text.strip() for h in body_hits if h.text.strip())
                    low_msg = msg_text.casefold()
                    if any(kw.casefold() in low_msg for kw in REDEEM_SUCCESS_HINTS):
                        succeeded += 1
                    if is_terminal_redeem_message(msg_text):
                        mark_redeem_code_done(code)
                    runtime.log(f"Gift code {code}: {msg_text or 'Submitted'}", detail=True)
                    if runtime.click_text(CONFIRM_KEYWORDS, roi=REDEEM_CONFIRM_ROI, post_delay=0.65, exact=True) is None:
                        runtime.click(REDEEM_CONFIRM_FALLBACK[0], REDEEM_CONFIRM_FALLBACK[1], post_delay=0.65)
                    modal_open = False
                    resolved = True
                    break

                if _has_redeem_inline_error(res_frame):
                    err_hits = runtime.ocr(roi=REDEEM_INLINE_ERR_ROI, frame=res_frame)
                    msg_text = " ".join(h.text.strip() for h in err_hits if h.text.strip())
                    if is_terminal_redeem_message(msg_text):
                        mark_redeem_code_done(code)
                    runtime.log(f"Gift code {code}: {msg_text or 'inline prompt failed'}", detail=True)
                    resolved = True
                    break

                runtime.sleep(0.35)

            if not resolved:
                runtime.log(f"Gift code {code}: no result prompt detected; continuing to next.", detail=True)
    finally:
        _restore_borrowed_clipboard()

    if modal_open:
        runtime.click(REDEEM_MODAL_CLOSE_PT[0], REDEEM_MODAL_CLOSE_PT[1], post_delay=0.5)

    returned = _finish_phone_subpage(runtime)
    runtime.log(f"[Redeem Gift Codes] Done: submitted {len(codes)}, succeeded {succeeded} (claim rewards in Mailbox).")
    return returned


# ==================== 独立日常任务类 ====================


class ClaimMailTask(BasePPTask):
    """独立任务：领取飞件箱。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Claim Mailbox"
        self.description = "Opens Mailbox from the phone and automatically claims all Daily Mail and System Mail attachments; supports background mode"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.MAIL
        self.default_config.update(
            {
                "Delete Read Mail After Claiming": "Keep read mail (Recommended)",
            }
        )
        self.config_description.update(
            {
                "Delete Read Mail After Claiming": "Choose whether to delete read mail after claiming attachments",
            }
        )
        self.config_type["Delete Read Mail After Claiming"] = {
            "type": "drop_down",
            "options": ["Keep read mail (Recommended)", "Delete read mail after claiming"],
        }

    def run(self) -> bool:
        delete_read = self.config.get("Delete Read Mail After Claiming") == "Delete read mail after claiming"
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_claim_mail(runtime, delete_read=delete_read)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()


class ClaimEventsTask(BasePPTask):
    """独立任务：活动中心签到与领奖。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Event Center Check-In & Rewards"
        self.description = "Opens Event Center, completes the 7-Day Tea check-in, and safely claims red-dot event rewards"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.FLAG

    def run(self) -> bool:
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_claim_events(runtime)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()


class ClaimFootprintsTask(BasePPTask):
    """独立任务：领取足迹手册。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Claim Loomi Footprints"
        self.description = "Automatically claims Permanent milestones and Daily planet-lap rewards in Loomi Footprints"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.CHECKBOX

    def run(self) -> bool:
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_claim_footprints(runtime)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()


class ClaimEncyclopediaTask(BasePPTask):
    """独立任务：领取万象收藏。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Claim Encyclopedia"
        self.description = "Automatically scans all red-dot categories, sub-tabs, and collection-value milestone rewards in the Encyclopedia"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.BOOK_SHELF

    def run(self) -> bool:
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_claim_encyclopedia(runtime)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()


class ClaimBazaarDailyTask(BasePPTask):
    """独立任务：星空街市 · 每日交游领奖。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Galactic Bazaar · Daily Social"
        self.description = "Opens Bazaar Guide -> Daily Social and claims completed Bazaar Jelly rewards (travels to the Galactic Bazaar via Elsasani from the home planet)"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.PEOPLE

    def run(self) -> bool:
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_claim_bazaar_daily(runtime)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()


class RedeemCodesTask(BasePPTask):
    """独立任务：兑换码兑换。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Redeem Gift Codes"
        self.description = "Opens Settings -> Account -> Redeem and automatically submits built-in launch codes and custom codes with local deduplication"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.TAG
        self.default_config.update(
            {
                "Use Built-in Launch Gift Codes": True,
                "Custom Gift Codes": "",
            }
        )
        self.config_description.update(
            {
                "Use Built-in Launch Gift Codes": "Automatically tries the built-in launch gift codes (redeemed/invalid codes are recorded locally and skipped)",
                "Custom Gift Codes": "Supports multiple gift codes separated by newlines, spaces, or commas",
            }
        )
        self.config_type["Custom Gift Codes"] = {"type": "text_edit"}

    def run(self) -> bool:
        use_builtin = bool(self.config.get("Use Built-in Launch Gift Codes", True))
        custom_raw = str(self.config.get("Custom Gift Codes") or "")
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                ok = run_redeem_codes(runtime, use_builtin=use_builtin, custom_codes_raw=custom_raw)
                self.info_set("Status", "Completed" if ok else "Skipped")
                return ok
            finally:
                runtime.release()
