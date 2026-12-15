"""切换 Windows 会话前清理同一用户的闲置 Google Play 后端。"""

from __future__ import annotations

import winreg
from collections.abc import Callable
from pathlib import Path

import psutil
import win32api
from ok.child_session.win_api import process_session_id

from src.config import GAME_EXE


class GooglePlaySessionError(RuntimeError):
    """Cannot safely release the Google Play user backend occupied by another session."""


def _installation_root() -> Path:
    """协议注册位置随安装变化，不能凭通用的 Service.exe 文件名终止进程。"""
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"googleplaygames\shell\open\command") as key:
            command, _ = winreg.QueryValueEx(key, "")
        arguments = win32api.CommandLineToArgv(command)
        if not arguments or not Path(arguments[0]).is_absolute():
            raise GooglePlaySessionError("Google Play URI has no valid launcher registered; repair the Google Play installation")
        return Path(arguments[0]).parent
    except OSError as exc:
        raise GooglePlaySessionError("Cannot read Google Play URI registration; check the installation and permissions") from exc


def _foreign_backends(target_session: int, owner: str, root: Path) -> list[psutil.Process]:
    backends = []
    for process in psutil.process_iter(["name"]):
        name = (process.info["name"] or "").casefold()
        if name not in {"service.exe", GAME_EXE.casefold()}:
            continue
        session = process_session_id(process.pid)
        # 系统代理跨会话共享；它与每个用户会话的 Service.exe 生命周期不同。
        if session in (None, 0, target_session):
            continue
        try:
            if process.username().casefold() != owner:
                continue
            if name != GAME_EXE.casefold() and not Path(process.exe()).is_relative_to(root):
                continue
            # Google Play 首页也会启动虚拟机；只有实际游戏进程才阻止跨会话迁移。
            if name == GAME_EXE.casefold():
                raise GooglePlaySessionError(
                    f"Session {session} still has Petit Planet running; exit it normally in that session and retry"
                )
            backends.append(process)
        except psutil.NoSuchProcess:
            # 进程枚举与属性查询之间允许启动器自然退出。
            continue
    return backends


def prepare_google_play_session(
    target_session: int,
    wait_until: Callable[[Callable[[], bool]], bool],
) -> int:
    """仅释放同用户、其他会话的闲置后端；等待由调用任务提供以响应暂停和取消。"""
    root = _installation_root()
    try:
        owner = psutil.Process().username().casefold()
        if not _foreign_backends(target_session, owner, root):
            return 0
        # 枚举可能与启动器拉起游戏并发，在任何终止动作前再次检查忙碌状态。
        backends = _foreign_backends(target_session, owner, root)
        closing: dict[int, psutil.Process] = {}
        for backend in backends:
            try:
                session = process_session_id(backend.pid)
                for child in backend.children(recursive=True):
                    try:
                        if (
                            process_session_id(child.pid) == session
                            and child.username().casefold() == owner
                            and Path(child.exe()).is_relative_to(root)
                        ):
                            closing[child.pid] = child
                    except psutil.NoSuchProcess:
                        continue
                closing[backend.pid] = backend
            except psutil.NoSuchProcess:
                continue
        for process in closing.values():
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                continue
        if closing and not wait_until(lambda: all(not process.is_running() for process in closing.values())):
            raise GooglePlaySessionError("Google Play launcher in another session has not exited; launch stopped, try again later")
        return len(backends)
    except psutil.AccessDenied as exc:
        raise GooglePlaySessionError("Insufficient permissions to check or close the Google Play launcher in other sessions") from exc
