"""绑定游戏窗口的关闭请求与进程身份校验。"""

from __future__ import annotations

import re

import psutil
import pywintypes
import win32api
import win32con
import win32gui
import win32process
import win32security

from src.core.game_locator import GAME_EXE_NAME
from src.interaction.window import post_window_message

GAME_TITLE = re.compile(r"\s*(?:Petit\s*Planet|星布谷地)\s*", re.IGNORECASE)


def check_input_privilege(hwnd: int) -> None:
    """只查询窗口所属进程的提权标志，避免把跨权限输入失败误报为缺少工具。"""

    def elevated(process) -> bool:
        token = win32security.OpenProcessToken(process, win32con.TOKEN_QUERY)
        try:
            return bool(win32security.GetTokenInformation(token, win32security.TokenElevation))
        finally:
            token.Close()

    try:
        if elevated(win32api.GetCurrentProcess()):
            return
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        process = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        try:
            if elevated(process):
                raise RuntimeError(
                    "The game is running as administrator; the script cannot input reliably. "
                    "Start the game and script with the same privileges."
                )
        finally:
            process.Close()
    except pywintypes.error as exc:
        raise RuntimeError("Could not check game window input permissions; check the window and process state.") from exc


def request_game_close(hwnd: int, window_class: str) -> psutil.Process | None:
    """只向已验证的游戏主窗口发送 WM_CLOSE，保存进程创建时间以防 PID 复用。"""
    try:
        if not win32gui.IsWindow(hwnd) or win32gui.GetClassName(hwnd) != window_class:
            return None
        if not GAME_TITLE.fullmatch(win32gui.GetWindowText(hwnd)):
            return None
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        process = psutil.Process(pid)
        if process.name().casefold() != GAME_EXE_NAME.casefold():
            return None
        if win32process.GetWindowThreadProcessId(hwnd)[1] != pid or not process.is_running():
            return None
        if not post_window_message(hwnd, win32con.WM_CLOSE):
            return None
        return process
    except (pywintypes.error, psutil.Error) as exc:
        raise RuntimeError("Could not verify the game window and its process; check the connection and permissions.") from exc


def terminate_game(process: psutil.Process) -> bool:
    """使用原进程对象的身份检查，禁止超时后按 PID 重新打开其他进程。"""
    try:
        if process.is_running():
            process.terminate()
        return True
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False
