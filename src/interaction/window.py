"""Windows 游戏窗口查找、前台激活、DPI 感知坐标、用户活动礼让与底层消息工具。"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from ctypes import wintypes

import numpy as np
import psutil
import pywintypes
import win32api
import win32con
import win32gui
import win32ui
from ok.util.logger import Logger

logger = Logger.get_logger(__name__)
_ELEVATION_WARNING_LOGGED = False

# Win32 常量
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_MAPVK_VK_TO_VSC_EX = 4
_SMTO_NORMAL = 0x0000
_ERROR_TIMEOUT = 1460
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_MOUSEEVENTF_MOVE = 0x0001
_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_MONITOR_DEFAULTTONEAREST = 2
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_PW_CLIENTONLY = 0x00000001
_PW_RENDERFULLCONTENT = 0x00000002

_MOUSE_VKS = (0x01, 0x02, 0x04, 0x05, 0x06)  # L, R, M, X1, X2
_MODIFIER_VKS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, LWin, RWin
_USER_IDLE_THRESHOLD_MS = 150
_STILL_SAMPLES_REQUIRED = 3

# Windows MapVirtualKeyW(MAPVK_VK_TO_VSC_EX) 对方向键/导航键不返回 0xE0 前缀，
# 必须显式标为扩展键，否则 SendInput 会把它们发成数字小键盘键
_EXTENDED_VKS = {
    win32con.VK_PRIOR,
    win32con.VK_NEXT,
    win32con.VK_END,
    win32con.VK_HOME,
    win32con.VK_LEFT,
    win32con.VK_UP,
    win32con.VK_RIGHT,
    win32con.VK_DOWN,
    win32con.VK_INSERT,
    win32con.VK_DELETE,
    win32con.VK_LWIN,
    win32con.VK_RWIN,
    win32con.VK_APPS,
    win32con.VK_DIVIDE,
    win32con.VK_NUMLOCK,
    win32con.VK_RCONTROL,
    win32con.VK_RMENU,
}

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("_pad", ctypes.c_byte * 32),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _configure_win32_apis() -> None:
    """显式声明 ctypes 参数与返回类型，避免 64 位句柄/指针截断。"""
    _kernel32.GetCurrentThreadId.argtypes = []
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    _kernel32.GetTickCount.argtypes = []
    _kernel32.GetTickCount.restype = wintypes.DWORD

    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetClassNameW.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetClientRect.restype = wintypes.BOOL
    _user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.ClientToScreen.restype = wintypes.BOOL
    _user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.ScreenToClient.restype = wintypes.BOOL
    _user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _user32.PrintWindow.restype = wintypes.BOOL
    _user32.GetClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    _user32.GetClipCursor.restype = wintypes.BOOL
    _user32.ClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
    _user32.ClipCursor.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _user32.SetCursorPos.restype = wintypes.BOOL
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
    _user32.GetLastInputInfo.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.MonitorFromWindow.restype = wintypes.HMONITOR
    _user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    _user32.GetMonitorInfoW.restype = wintypes.BOOL
    _user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    _user32.MapVirtualKeyW.restype = wintypes.UINT
    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.SendMessageTimeoutW.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _user32.SendMessageTimeoutW.restype = ctypes.c_size_t
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    if hasattr(_user32, "SetThreadDpiAwarenessContext"):
        _user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        _user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE


_configure_win32_apis()


@contextmanager
def per_monitor_dpi():
    """在块内切换当前线程为 Per-Monitor DPI V2 感知，保证坐标为物理像素。"""
    prev = None
    if hasattr(_user32, "SetThreadDpiAwarenessContext"):
        try:
            prev = _user32.SetThreadDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        except OSError:
            prev = None
    try:
        yield
    finally:
        if prev:
            try:
                _user32.SetThreadDpiAwarenessContext(prev)
            except OSError as exc:
                logger.debug(f"Failed to restore thread DPI context: {exc}")


def is_valid_window(hwnd: int) -> bool:
    """判断窗口句柄是否仍有效。"""
    return bool(hwnd and _user32.IsWindow(hwnd))


def is_foreground(hwnd: int) -> bool:
    """判断目标窗口是否处于系统前台。"""
    return bool(hwnd and _user32.IsWindow(hwnd) and int(_user32.GetForegroundWindow() or 0) == int(hwnd))


def get_cursor_pos() -> tuple[int, int]:
    """读取物理屏幕像素坐标下的当前光标位置。"""
    with per_monitor_dpi():
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    return win32api.GetCursorPos()


def set_cursor_pos(x: int, y: int) -> bool:
    """在物理像素坐标系下移动系统光标。"""
    with per_monitor_dpi():
        return bool(_user32.SetCursorPos(int(x), int(y)))


def clamp_to_virtual_screen(x: int, y: int) -> tuple[int, int]:
    """将屏幕物理坐标钳位到多显示器虚拟桌面范围内，防止位移回放越界。"""
    with per_monitor_dpi():
        vx = int(_user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
        vy = int(_user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        vw = int(_user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        vh = int(_user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if vw <= 0 or vh <= 0:
        return int(x), int(y)
    return (
        max(vx, min(vx + vw - 1, int(x))),
        max(vy, min(vy + vh - 1, int(y))),
    )


def client_to_screen(hwnd: int, x: int, y: int) -> tuple[int, int]:
    """将窗口客户区物理像素坐标转换为屏幕物理像素坐标。"""
    with per_monitor_dpi():
        pt = wintypes.POINT(int(x), int(y))
        if _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    return win32gui.ClientToScreen(hwnd, (int(x), int(y)))


def screen_to_client(hwnd: int, x: int, y: int) -> tuple[int, int]:
    """将屏幕物理像素坐标转换为窗口客户区物理像素坐标。"""
    with per_monitor_dpi():
        pt = wintypes.POINT(int(x), int(y))
        if _user32.ScreenToClient(hwnd, ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    return win32gui.ScreenToClient(hwnd, (int(x), int(y)))


def get_clickable_screen_bounds(
    hwnd: int,
    *,
    margin_px: int = 2,
    check_work_area: bool = True,
) -> tuple[int, int, int, int] | None:
    """计算目标窗口客户区在物理屏幕中的安全可点击范围（默认避开任务栏与屏外边缘）。"""
    if not is_valid_window(hwnd):
        return None
    with per_monitor_dpi():
        rc = wintypes.RECT()
        if not _user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if cw <= 0 or ch <= 0:
            return None
        origin = wintypes.POINT(0, 0)
        if not _user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        c_left, c_top = int(origin.x), int(origin.y)
        c_right, c_bottom = c_left + cw, c_top + ch

        hmon = _user32.MonitorFromWindow(hwnd, _MONITOR_DEFAULTTONEAREST)
        if not hmon:
            return None
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None

        mon, work = mi.rcMonitor, mi.rcWork
        left = max(c_left, int(mon.left))
        top = max(c_top, int(mon.top))
        right = min(c_right, int(mon.right))
        bottom = min(c_bottom, int(mon.bottom))
        if left >= right or top >= bottom:
            return None
        if not check_work_area:
            return left, top, right, bottom

        # 前台全屏窗口本身覆盖任务栏，无需按工作区裁剪
        is_fullscreen_fg = (
            c_left <= int(mon.left)
            and c_top <= int(mon.top)
            and c_right >= int(mon.right)
            and c_bottom >= int(mon.bottom)
            and int(_user32.GetForegroundWindow() or 0) == int(hwnd)
        )
        if is_fullscreen_fg:
            return left, top, right, bottom

        pad = max(0, int(margin_px))
        s_left = int(work.left) + pad if work.left > mon.left else int(work.left)
        s_top = int(work.top) + pad if work.top > mon.top else int(work.top)
        s_right = int(work.right) - pad if work.right < mon.right else int(work.right)
        s_bottom = int(work.bottom) - pad if work.bottom < mon.bottom else int(work.bottom)
        left = max(left, s_left)
        top = max(top, s_top)
        right = min(right, s_right)
        bottom = min(bottom, s_bottom)
        if left >= right or top >= bottom:
            return None
        return left, top, right, bottom


def is_screen_point_clickable(
    hwnd: int,
    screen_x: int,
    screen_y: int,
    *,
    margin_px: int = 2,
    check_work_area: bool = True,
) -> bool:
    """检查给定物理屏幕坐标是否落在目标窗口的安全可点击区域内。"""
    bounds = get_clickable_screen_bounds(hwnd, margin_px=margin_px, check_work_area=check_work_area)
    if bounds is None:
        return False
    left, top, right, bottom = bounds
    return left <= int(screen_x) < right and top <= int(screen_y) < bottom


def any_mouse_button_down() -> bool:
    """检测用户当前是否正按住任意物理鼠标键。"""
    return any((_user32.GetAsyncKeyState(vk) & 0x8000) != 0 for vk in _MOUSE_VKS)


def any_modifier_down() -> bool:
    """检测用户当前是否正按住 Shift/Ctrl/Alt/Win 修饰键。"""
    return any((_user32.GetAsyncKeyState(vk) & 0x8000) != 0 for vk in _MODIFIER_VKS)


def get_last_input_age_ms() -> int | None:
    """获取距离上一次系统键盘或鼠标输入的毫秒数。"""
    info = _LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not _user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    now_tick = int(_kernel32.GetTickCount())
    return (now_tick - int(info.dwTime)) & 0xFFFFFFFF


def _is_self_process_foreground() -> bool:
    fg = int(_user32.GetForegroundWindow() or 0)
    if not fg:
        return False
    pid = wintypes.DWORD(0)
    _user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    return int(pid.value) in (os.getpid(), os.getppid())


def yield_for_user_mouse(
    *,
    move_budget_s: float = 0.30,
    button_budget_s: float = 1.20,
    stopped: Callable[[], bool] | None = None,
) -> bool:
    """借光标前礼让用户鼠标活动：若用户正按住按键或快速滑动光标则短暂等待停手。"""
    button_deadline = time.monotonic() + max(0.0, float(button_budget_s))
    move_deadline = time.monotonic() + max(0.0, float(move_budget_s))

    saw_button = False
    while any_mouse_button_down():
        saw_button = True
        if stopped and stopped():
            return False
        if time.monotonic() >= button_deadline:
            return True
        time.sleep(0.015)

    if saw_button:
        time.sleep(0.035)
        if stopped and stopped():
            return False

    age_ms = get_last_input_age_ms()
    if age_ms is not None and age_ms >= _USER_IDLE_THRESHOLD_MS:
        return True

    prev = get_cursor_pos()
    saw_motion = False
    still_samples = 0
    while time.monotonic() < move_deadline:
        if stopped and stopped():
            return False
        time.sleep(0.02)
        if any_mouse_button_down():
            while any_mouse_button_down() and time.monotonic() < button_deadline:
                if stopped and stopped():
                    return False
                time.sleep(0.015)
            return not (stopped and stopped())
        cur = get_cursor_pos()
        if cur == prev:
            if not saw_motion:
                return True
            still_samples += 1
            if still_samples >= _STILL_SAMPLES_REQUIRED:
                return True
        else:
            saw_motion = True
            still_samples = 0
            prev = cur
    return not (stopped and stopped())


def yield_for_user_idle(
    *,
    hwnd: int = 0,
    self_idle_ms: int = 350,
    other_idle_ms: int = 900,
    max_wait_s: float = 4.0,
    stopped: Callable[[], bool] | None = None,
) -> bool:
    """短暂焦脉冲发键前等待用户自然输入间隙，避免打断打字或输入法选词。"""
    deadline = time.monotonic() + max(0.0, float(max_wait_s))
    release_deadline = deadline + 1.5
    while True:
        if stopped and stopped():
            return False
        if hwnd and is_foreground(hwnd):
            return True
        now = time.monotonic()
        busy = any_mouse_button_down() or any_modifier_down()
        if not busy:
            threshold_ms = self_idle_ms if _is_self_process_foreground() else other_idle_ms
            age_ms = get_last_input_age_ms()
            if age_ms is None or age_ms >= threshold_ms or now >= deadline:
                return True
        elif now >= release_deadline:
            return True
        time.sleep(0.04)


def make_lparam(x: int, y: int) -> int:
    """打包坐标为 Win32 LPARAM（低 16 位 X，高 16 位 Y）。"""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def make_key_lparam(vk_code: int, *, is_up: bool = False, alt_down: bool = False) -> int:
    """生成带准确扫描码与扩展键标志位的键盘消息 LPARAM。"""
    vk = int(vk_code)
    scan_ex = int(_user32.MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC_EX))
    scan = scan_ex & 0xFF
    extended = 1 if (vk in _EXTENDED_VKS or (scan_ex >> 8) in (0xE0, 0xE1)) else 0
    lparam = 1 | (scan << 16) | (extended << 24)
    if alt_down:
        lparam |= 1 << 29
    if is_up:
        lparam |= (1 << 30) | (1 << 31)
    return lparam


def send_window_message(
    hwnd: int,
    msg: int,
    wparam: int = 0,
    lparam: int = 0,
    *,
    timeout_ms: int = 1000,
    allow_post_fallback: bool = True,
) -> bool:
    """使用 SendMessageTimeoutW 同步发送窗口消息，超时时可选降级为 PostMessageW。"""
    if not is_valid_window(hwnd):
        return False
    result = ctypes.c_size_t(0)
    ctypes.set_last_error(0)
    ok = _user32.SendMessageTimeoutW(
        hwnd,
        msg,
        wparam,
        lparam,
        _SMTO_NORMAL,
        timeout_ms,
        ctypes.byref(result),
    )
    if ok:
        return True
    err = ctypes.get_last_error()
    if allow_post_fallback and err in (0, _ERROR_TIMEOUT) and is_valid_window(hwnd):
        return bool(_user32.PostMessageW(hwnd, msg, wparam, lparam))
    if err == 5:
        global _ELEVATION_WARNING_LOGGED
        if not _ELEVATION_WARNING_LOGGED:
            _ELEVATION_WARNING_LOGGED = True
            logger.error(
                "Access denied (error 5) sending input to the game window. The game is running elevated; "
                "restart ok-pp as administrator so its mouse and keyboard messages can reach it."
            )
        return False
    logger.warning(f"SendMessageTimeoutW failed: hwnd={hwnd} msg={msg:#x} err={err}")
    return False


def post_window_message(hwnd: int, msg: int, wparam: int = 0, lparam: int = 0) -> bool:
    """异步投递窗口消息（PostMessageW）。"""
    if not is_valid_window(hwnd):
        return False
    return bool(_user32.PostMessageW(hwnd, msg, wparam, lparam))


def wake_background_window(hwnd: int, *, settle: float = 0.015) -> bool:
    """在不抢占系统前台焦点的前提下，向后台 Unity 窗口补发激活与焦点通知。"""
    if not is_valid_window(hwnd) or _user32.IsIconic(hwnd):
        return False
    if is_foreground(hwnd):
        return True
    if not send_window_message(hwnd, win32con.WM_ACTIVATE, win32con.WA_ACTIVE, 0, allow_post_fallback=True):
        return False
    send_window_message(hwnd, win32con.WM_SETFOCUS, 0, 0, allow_post_fallback=True)
    if settle > 0:
        time.sleep(settle)
    return True


def unclip_cursor_if_background(hwnd: int, restore_pos: tuple[int, int] | None = None) -> bool:
    """若游戏在后台被唤醒后擅自调用 ClipCursor 锁定鼠标，则立即解除并恢复光标。"""
    if is_foreground(hwnd):
        return False
    try:
        with per_monitor_dpi():
            rect = wintypes.RECT()
            if not _user32.GetClipCursor(ctypes.byref(rect)):
                return False
            sx = win32api.GetSystemMetrics(0)
            sy = win32api.GetSystemMetrics(1)
            is_clipped = (rect.right - rect.left) < sx or (rect.bottom - rect.top) < sy
            if is_clipped:
                _user32.ClipCursor(None)
                if restore_pos is not None:
                    _user32.SetCursorPos(int(restore_pos[0]), int(restore_pos[1]))
                return True
    except (OSError, pywintypes.error) as exc:
        logger.debug(f"Failed to release background window cursor clipping: {exc}")
    return False


def activate_window(hwnd: int, *, timeout: float = 1.0) -> bool:
    """可靠地将目标窗口置于系统前台（结合 AttachThreadInput 与单发 Alt-UP 解锁）。"""
    if not is_valid_window(hwnd):
        return False
    if is_foreground(hwnd):
        return True

    if _user32.IsIconic(hwnd):
        _user32.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.12)
    elif not _user32.IsWindowVisible(hwnd):
        _user32.ShowWindow(hwnd, win32con.SW_SHOW)
        time.sleep(0.08)

    if _user32.SetForegroundWindow(hwnd) and is_foreground(hwnd):
        return True

    # 通过 AttachThreadInput 借用当前前台线程输入队列完成切焦
    cur_tid = int(_kernel32.GetCurrentThreadId())
    fg_hwnd = int(_user32.GetForegroundWindow() or 0)
    fg_tid = int(_user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
    target_tid = int(_user32.GetWindowThreadProcessId(hwnd, None))
    attached: list[int] = []
    try:
        for tid in dict.fromkeys((fg_tid, target_tid)):
            if tid and tid != cur_tid and _user32.AttachThreadInput(cur_tid, tid, True):
                attached.append(tid)
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
    finally:
        for tid in reversed(attached):
            _user32.AttachThreadInput(cur_tid, tid, False)

    if not is_foreground(hwnd):
        # 兜底：单发 Alt 抬起解锁 Windows 前台锁定，不打开菜单栏
        send_scancode_key(win32con.VK_MENU, is_up=True)
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)

    deadline = time.monotonic() + max(0.0, timeout)
    while not is_foreground(hwnd) and time.monotonic() < deadline:
        time.sleep(0.02)
    return is_foreground(hwnd)


def send_mouse_relative(dx: int, dy: int, *, steps: int = 1, delay: float = 0.005) -> bool:
    """通过 SendInput 发送相对鼠标位移（适用于 3D 视角转向与瞄准）。"""
    total_steps = max(1, int(steps))
    base_dx, rem_dx = divmod(abs(int(dx)), total_steps)
    base_dy, rem_dy = divmod(abs(int(dy)), total_steps)
    sign_x = 1 if dx >= 0 else -1
    sign_y = 1 if dy >= 0 else -1

    ok = True
    for i in range(total_steps):
        step_dx = sign_x * (base_dx + (1 if i < rem_dx else 0))
        step_dy = sign_y * (base_dy + (1 if i < rem_dy else 0))
        if step_dx == 0 and step_dy == 0:
            continue
        inp = _INPUT(
            type=_INPUT_MOUSE,
            u=_INPUT_UNION(mi=_MOUSEINPUT(dx=step_dx, dy=step_dy, mouseData=0, dwFlags=_MOUSEEVENTF_MOVE)),
        )
        if _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) != 1:
            ok = False
        if delay > 0 and i + 1 < total_steps:
            time.sleep(delay)
    return ok


def send_scancode_key(vk_code: int, *, is_up: bool = False) -> bool:
    """使用 SendInput 发送带硬件扫描码的键盘事件（兼容 Unity New Input System）。"""
    vk = int(vk_code)
    scan_ex = int(_user32.MapVirtualKeyW(vk, _MAPVK_VK_TO_VSC_EX))
    scan = scan_ex & 0xFF
    extended = vk in _EXTENDED_VKS or (scan_ex >> 8) in (0xE0, 0xE1)

    flags = _KEYEVENTF_SCANCODE if scan else 0
    if extended:
        flags |= _KEYEVENTF_EXTENDEDKEY
    if is_up:
        flags |= _KEYEVENTF_KEYUP

    ki = _KEYBDINPUT(
        wVk=0 if scan else vk,
        wScan=scan,
        dwFlags=flags,
    )
    inp = _INPUT(type=_INPUT_KEYBOARD, u=_INPUT_UNION(ki=ki))
    return _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) == 1


def find_game_hwnd(
    exe_names: tuple[str, ...] | list[str] | str,
    hwnd_classes: tuple[str, ...] | list[str] | str = ("UnityWndClass",),
    *,
    preferred_hwnd: int | None = None,
) -> int:
    """使用 ctypes 安全枚举可见顶层窗口，返回最匹配的游戏窗口句柄。"""
    if isinstance(exe_names, str):
        exe_set = {exe_names.casefold()}
    else:
        exe_set = {str(n).casefold() for n in exe_names if n}

    if isinstance(hwnd_classes, str):
        class_set = {hwnd_classes}
    else:
        class_set = {str(c) for c in hwnd_classes if c}

    if not exe_set and not class_set:
        return 0

    candidates: list[tuple[bool, bool, int, int]] = []
    fg = int(_user32.GetForegroundWindow() or 0)
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _collect(hwnd: int, _lparam: int) -> bool:
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            if class_set:
                buf = ctypes.create_unicode_buffer(256)
                _user32.GetClassNameW(hwnd, buf, 256)
                if buf.value not in class_set:
                    return True
            if exe_set:
                pid = wintypes.DWORD()
                _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if psutil.Process(pid.value).name().casefold() not in exe_set:
                    return True
            rc = wintypes.RECT()
            _user32.GetWindowRect(hwnd, ctypes.byref(rc))
            area = max(0, rc.right - rc.left) * max(0, rc.bottom - rc.top)
            candidates.append((hwnd == preferred_hwnd, hwnd == fg, area, int(hwnd)))
        except Exception:
            # ctypes 枚举回调不能跨 ABI 抛出异常，保留堆栈后继续枚举其余窗口。
            logger.exception("Failed to enumerate game windows")
        return True

    _user32.EnumWindows(enum_proc_t(_collect), 0)
    return max(candidates)[-1] if candidates else 0


def find_render_child_hwnd(
    top_hwnd: int,
    class_names: tuple[str, ...] = ("Chrome_RenderWidgetHostHWND",),
) -> int:
    """在顶层窗口下查找可见的内嵌渲染子窗口（如 Qt+CEF 启动器的 Chromium 渲染控件）。"""
    if not is_valid_window(top_hwnd):
        return 0
    target_classes = {str(name) for name in class_names if name}
    if not target_classes:
        return 0

    candidates: list[tuple[int, int]] = []
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _collect(hwnd: int, _lparam: int) -> bool:
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            buf = ctypes.create_unicode_buffer(256)
            _user32.GetClassNameW(hwnd, buf, 256)
            if buf.value not in target_classes:
                return True
            rc = wintypes.RECT()
            _user32.GetWindowRect(hwnd, ctypes.byref(rc))
            area = max(0, rc.right - rc.left) * max(0, rc.bottom - rc.top)
            candidates.append((area, int(hwnd)))
        except Exception:
            logger.exception("Failed to enumerate render child windows")
        return True

    _user32.EnumChildWindows(int(top_hwnd), enum_proc_t(_collect), 0)
    return max(candidates)[-1] if candidates else 0


def click_child_window_bg(
    top_hwnd: int,
    child_hwnd: int,
    client_x: int,
    client_y: int,
    *,
    down_time: float = 0.05,
) -> bool:
    """向内嵌渲染子窗口（如 CEF）投递零抢焦、零移动光标的纯后台左键点击。"""
    if not is_valid_window(top_hwnd) or not is_valid_window(child_hwnd):
        return False
    sx, sy = client_to_screen(int(top_hwnd), int(client_x), int(client_y))
    cx, cy = screen_to_client(int(child_hwnd), sx, sy)
    lp = make_lparam(cx, cy)
    if not post_window_message(int(child_hwnd), win32con.WM_MOUSEMOVE, 0, lp):
        return False
    time.sleep(0.04)
    if not post_window_message(int(child_hwnd), win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lp):
        return False
    try:
        time.sleep(max(0.02, float(down_time)))
    finally:
        post_window_message(int(child_hwnd), win32con.WM_LBUTTONUP, 0, lp)
    return True


def click_window_bg(
    top_hwnd: int,
    client_x: int,
    client_y: int,
    *,
    down_time: float = 0.05,
) -> bool:
    """向目标窗口发送纯后台左键点击：若存在内嵌 CEF 渲染子窗口则自动路由至子窗口。"""
    if not is_valid_window(top_hwnd):
        return False
    child_hwnd = find_render_child_hwnd(int(top_hwnd))
    if child_hwnd:
        return click_child_window_bg(int(top_hwnd), child_hwnd, int(client_x), int(client_y), down_time=down_time)

    lp = make_lparam(int(client_x), int(client_y))
    if not post_window_message(int(top_hwnd), win32con.WM_MOUSEMOVE, 0, lp):
        return False
    time.sleep(0.04)
    if not post_window_message(int(top_hwnd), win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lp):
        return False
    try:
        time.sleep(max(0.02, float(down_time)))
    finally:
        post_window_message(int(top_hwnd), win32con.WM_LBUTTONUP, 0, lp)
    return True


def capture_window_client_bgr(hwnd: int) -> np.ndarray | None:
    """使用 ``PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)`` 独立后台抓取窗口客户区 BGR 帧。

    专用于启动器等临时过渡窗口的 OCR，不触碰 ``DeviceManager`` 与 ``HwndWindow`` 监控，
    避免启动器退出时触发 ``Game Exited`` 误报通知。
    """
    if not is_valid_window(hwnd) or _user32.IsIconic(int(hwnd)):
        return None
    with per_monitor_dpi():
        rc = wintypes.RECT()
        if not _user32.GetClientRect(int(hwnd), ctypes.byref(rc)):
            return None
        width, height = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if width <= 0 or height <= 0:
            return None

        hwnd_dc = 0
        mfc_dc = None
        save_dc = None
        bitmap = None
        try:
            hwnd_dc = win32gui.GetDC(int(hwnd))
            if not hwnd_dc:
                return None
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(bitmap)

            ok = bool(_user32.PrintWindow(int(hwnd), save_dc.GetSafeHdc(), _PW_CLIENTONLY | _PW_RENDERFULLCONTENT))
            if not ok:
                return None

            raw = bitmap.GetBitmapBits(True)
            img = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))
            return np.ascontiguousarray(img[:, :, :3])
        except (OSError, pywintypes.error, win32ui.error, ValueError) as exc:
            logger.debug(f"capture_window_client_bgr failed: hwnd={hwnd}, err={exc}")
            return None
        finally:
            if bitmap is not None:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except pywintypes.error as exc:
                    logger.debug(f"Failed to release capture bitmap: {exc}")
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except win32ui.error as exc:
                    logger.debug(f"Failed to release capture compatible DC: {exc}")
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except win32ui.error as exc:
                    logger.debug(f"Failed to release capture window DC: {exc}")
            if hwnd_dc:
                try:
                    win32gui.ReleaseDC(int(hwnd), hwnd_dc)
                except pywintypes.error as exc:
                    logger.debug(f"Failed to return capture window DC: {exc}")
