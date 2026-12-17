"""启动前的本地窗口探测，与游戏捕获设备的绑定生命周期分离。"""

from __future__ import annotations

import re
from typing import Any

import psutil
import pywintypes
import win32con
import win32gui
import win32process

from src.interaction.window import per_monitor_dpi

MIN_USABLE_WINDOW_SIZE = (640, 360)


def restore_launcher(hwnd: int) -> None:
    """恢复最小化的启动器，保留用户当前的活动窗口。"""
    win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)


def client_size(hwnd: int) -> tuple[int, int]:
    """读取物理像素尺寸，窗口已销毁时返回零尺寸。"""
    try:
        with per_monitor_dpi():
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
        return max(0, int(right - left)), max(0, int(bottom - top))
    except pywintypes.error:
        return 0, 0


def find_matching_window(
    exe_names: tuple[str, ...] | list[str],
    *,
    hwnd_class: str | None = None,
    title_pattern: re.Pattern[str] | None = None,
    min_size: tuple[int, int] = MIN_USABLE_WINDOW_SIZE,
    require_visible: bool = True,
) -> dict[str, Any] | None:
    """枚举满足进程名、类名/标题与最小客户区尺寸要求的顶层窗口。"""
    exe_set = {str(name).casefold() for name in exe_names if name}
    if not exe_set:
        return None

    pid_map: dict[int, str] = {}
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = proc.info.get("name") or ""
            if pname.casefold() in exe_set:
                pid_map[int(proc.info["pid"])] = pname
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not pid_map:
        return None

    candidates: list[tuple[bool, int, dict[str, Any]]] = []

    def _visit(hwnd: int, _lparam: int) -> bool:
        try:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowEnabled(hwnd):
                return True
            visible = bool(win32gui.IsWindowVisible(hwnd))
            if require_visible and not visible:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = pid_map.get(int(pid))
            if not proc_name:
                return True
            cls_name = win32gui.GetClassName(hwnd) or ""
            if hwnd_class and cls_name != hwnd_class:
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            if title_pattern and not title_pattern.search(title):
                return True
            iconic = bool(win32gui.IsIconic(hwnd))
            w, h = client_size(hwnd)
            if not iconic and (w < min_size[0] or h < min_size[1]):
                return True
            candidates.append(
                (
                    not iconic,
                    w * h,
                    {
                        "hwnd": int(hwnd),
                        "pid": int(pid),
                        "process": proc_name,
                        "hwnd_class": cls_name,
                        "title": title,
                        "width": w,
                        "height": h,
                        "iconic": iconic,
                    },
                )
            )
        except pywintypes.error:
            return True
        return True

    try:
        win32gui.EnumWindows(_visit, 0)
    except (pywintypes.error, OSError) as exc:
        raise RuntimeError("Could not enumerate launcher or game windows.") from exc
    return max(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else None
