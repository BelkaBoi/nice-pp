"""《星布谷地》安全关闭游戏任务（三模式后台与 ChildSession 兼容）。"""

from __future__ import annotations

import ctypes
import os
import re
from ctypes import wintypes
from typing import Any

from qfluentwidgets import FluentIcon

from src.config import GAME_HWND_CLASS
from src.tasks.BasePPTask import BasePPTask

GROUP_GAME_LIFECYCLE = "Game Control"

CLOSE_MODE_FORCE = "Graceful close, force kill on timeout (Recommended)"
CLOSE_MODE_GRACEFUL = "Graceful close only"

WM_CLOSE = 0x0010
PROCESS_TERMINATE = 0x0001
PROCESS_SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000

ALLOWED_CLASSES = {GAME_HWND_CLASS, "UnrealWindow"}
TITLE_PATTERN = re.compile(r"\s*(Petit\s*Planet|星布谷地)\s*", re.IGNORECASE)


def _is_process_alive(kernel32: Any, pid: int) -> bool:
    handle = kernel32.OpenProcess(PROCESS_SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def _terminate_process(kernel32: Any, pid: int) -> bool:
    handle = kernel32.OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        if not kernel32.TerminateProcess(handle, 0):
            return False
        kernel32.WaitForSingleObject(handle, 3000)
        return True
    finally:
        kernel32.CloseHandle(handle)


class CloseGameTask(BasePPTask):
    """安全关闭当前已连接的《星布谷地》游戏窗口，支持超时强制结束与 ChildSession 转发。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Close Game"
        self.description = "Sends a graceful close request to the Petit Planet window, optionally force-killing the process on timeout (commonly placed at the end of a daily queue)"
        self.group_name = GROUP_GAME_LIFECYCLE
        self.group_icon = FluentIcon.POWER_BUTTON
        self.icon = FluentIcon.POWER_BUTTON
        self.default_config.update(
            {
                "Close Method": CLOSE_MODE_FORCE,
                "Graceful Wait (sec)": 6,
            }
        )
        self.config_description.update(
            {
                "Close Method": "Requests the game window to exit gracefully first; force-kills the process on timeout when the recommended mode is selected",
                "Graceful Wait (sec)": "Maximum seconds to wait for the game to exit naturally after sending the close signal (1-20)",
            }
        )
        self.config_type["Close Method"] = {
            "type": "drop_down",
            "options": [CLOSE_MODE_FORCE, CLOSE_MODE_GRACEFUL],
        }

    def _close_child_session_game(self, dm: Any, *, graceful_wait: float) -> bool:
        client = dm.child_session_client()
        if client.try_call("ping") is None:
            self.log_info("Child session agent is not connected; skipping Close Game.")
            self.info_set("Status", "Child session disconnected")
            return True

        info = client.try_call("window_info") or {}
        if not info.get("exists"):
            self.log_info("Petit Planet is already closed in the child session.")
            self.info_set("Status", "Closed")
            return True

        self.log_info("Sending close request to Petit Planet in the child session...")
        client.try_call("close_windows", cls=GAME_HWND_CLASS, title_contains="PetitPlanet")
        for _ in self.loop(time_out=graceful_wait, yield_frame=False, raise_if_time_out=False, interval=0.3):
            cur = client.try_call("window_info") or {}
            if not cur.get("exists"):
                self.log_info("Closed Petit Planet in the child session.")
                self.info_set("Status", "Closed")
                return True
        self.log_info("Close request sent to the child session; please confirm whether the game exited.")
        self.info_set("Status", "Close Sent")
        return True

    def run(self) -> bool:
        force_kill = self.config.get("Close Method") != CLOSE_MODE_GRACEFUL
        graceful_wait = max(1.0, min(20.0, float(self.config.get("Graceful Wait (sec)") or 6.0)))

        if os.name != "nt":
            self.log_info("Close Game is only supported on Windows.")
            return False

        dm = self._device_manager()
        if dm is not None and callable(getattr(dm, "uses_child_session", None)) and dm.uses_child_session():
            return self._close_child_session_game(dm, graceful_wait=graceful_wait)

        hwnd_adapter = self._hwnd_adapter()
        hwnd = int(getattr(hwnd_adapter, "hwnd", 0) or 0)
        if not hwnd:
            self.log_info("No connected Petit Planet window found; skipping close.")
            self.info_set("Status", "Not Running")
            return True

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        if not user32.IsWindow(hwnd):
            self.log_info("Petit Planet window closed.")
            self.info_set("Status", "Closed")
            return True

        cls_buf = ctypes.create_unicode_buffer(257)
        user32.GetClassNameW(hwnd, cls_buf, len(cls_buf))
        title_len = user32.GetWindowTextLengthW(hwnd)
        title_buf = ctypes.create_unicode_buffer(max(1, title_len + 1))
        if title_len > 0:
            user32.GetWindowTextW(hwnd, title_buf, len(title_buf))

        if cls_buf.value not in ALLOWED_CLASSES or not TITLE_PATTERN.fullmatch(title_buf.value):
            self.log_info("The connected window is not Petit Planet; close was skipped for safety.")
            self.info_set("Status", "Safely Skipped")
            return False

        pid_val = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)

        self.log_info("Closing the Petit Planet game window...")
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)

        for _ in self.loop(time_out=graceful_wait, yield_frame=False, raise_if_time_out=False, interval=0.25):
            if not user32.IsWindow(hwnd) and (pid <= 0 or not _is_process_alive(kernel32, pid)):
                self.log_info("Petit Planet closed gracefully.")
                self.info_set("Status", "Closed Gracefully")
                return True

        if force_kill and pid > 0 and _is_process_alive(kernel32, pid):
            self.log_info("Window did not exit in time; force-ending the Petit Planet process...")
            if _terminate_process(kernel32, pid):
                self.log_info("Petit Planet closed.")
                self.info_set("Status", "Force Closed")
                return True
            self.log_info("Failed to terminate the Petit Planet process; check permissions and close it manually.")
            self.info_set("Status", "Force Close Failed")
            return False

        if not user32.IsWindow(hwnd):
            self.log_info("Closed the Petit Planet window.")
            self.info_set("Status", "Closed")
            return True

        self.log_info("Close request sent, but the game has not exited yet.")
        self.info_set("Status", "Not Exited")
        return True
