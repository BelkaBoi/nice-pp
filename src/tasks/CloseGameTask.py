"""《星布谷地》安全关闭游戏任务（三模式后台与 ChildSession 兼容）。"""

from __future__ import annotations

from typing import Any

from qfluentwidgets import FluentIcon

from src.config import GAME_HWND_CLASS
from src.interaction.game_window import GAME_TITLE, request_game_close, terminate_game
from src.tasks.BasePPTask import BasePPTask

GROUP_GAME_LIFECYCLE = "Game Control"

_LEGACY_FORCE = "Graceful close, force kill on timeout (Recommended)"
_LEGACY_FORCE_ZH = "正常关闭，超时强退（推荐）"
CLOSE_MODE_FORCE = "Graceful close, force kill on timeout"
CLOSE_MODE_GRACEFUL = "Graceful close only"


class CloseGameTask(BasePPTask):
    """安全关闭当前已连接的《星布谷地》游戏窗口，支持超时强制结束与 ChildSession 转发。"""

    can_start_unbound = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Close Game"
        self.description = "Sends a graceful close request to the Petit Planet window, optionally force-killing the process on timeout (commonly placed at the end of a daily queue)"
        self.group_name = GROUP_GAME_LIFECYCLE
        self.group_icon = FluentIcon.POWER_BUTTON
        self.icon = FluentIcon.POWER_BUTTON
        self.default_config.update(
            {
                "Close Method": CLOSE_MODE_GRACEFUL,
                "Graceful Wait (sec)": 6,
            }
        )
        self.config_description.update(
            {
                "Close Method": "Force-killing may interrupt saving and only targets the verified process of this session. In host-controlled ChildSession only a graceful close is requested.",
                "Graceful Wait (sec)": "Maximum seconds to wait for the game to exit naturally after sending the close signal (1-20)",
            }
        )
        self.config_type["Close Method"] = {
            "type": "drop_down",
            "options": [CLOSE_MODE_GRACEFUL, CLOSE_MODE_FORCE],
        }

    def post_init(self) -> None:
        super().post_init()
        if self.config.get("Close Method") in (_LEGACY_FORCE, _LEGACY_FORCE_ZH):
            self.config["Close Method"] = CLOSE_MODE_FORCE

    def _result(self, status: str, *, success: bool = False) -> bool:
        self.info_set("Status", status)
        self.log_info(f"Close Game · {status}")
        return success

    def _close_child_session_game(self, dm: Any, *, graceful_wait: float) -> bool:
        client = dm.child_session_client()
        ping = client.try_call("ping")
        if not ping or not ping.get("ok"):
            return self._result("Child session disconnected")
        info = client.try_call("window_info")
        if not info or "exists" not in info:
            return self._result("Cannot confirm ChildSession window state")
        if info["exists"] is False:
            return self._result("Window already closed", success=True)
        title = info.get("title") or ""
        if info["exists"] is not True or not GAME_TITLE.fullmatch(title):
            return self._result("ChildSession target mismatch; skipped")

        response = client.try_call("close_windows", cls=GAME_HWND_CLASS, title_contains=title)
        if not response or not response.get("closed"):
            return self._result("ChildSession did not confirm close request")
        for _ in self.loop(time_out=graceful_wait, yield_frame=False, raise_if_time_out=False, interval=0.3):
            # 断连与窗口消失是两个不同状态，代理必须明确报告窗口已不存在。
            current = client.try_call("window_info")
            if current and current.get("exists") is False:
                return self._result("Window closed", success=True)
        return self._result("ChildSession window close not confirmed")

    def _wait_for_exit(self, process: Any, seconds: float) -> bool:
        for _ in self.loop(time_out=seconds, yield_frame=False, raise_if_time_out=False, interval=0.25):
            if not process.is_running():
                return True
        return not process.is_running()

    def run(self) -> bool:
        graceful_wait = max(1.0, min(20.0, float(self.config.get("Graceful Wait (sec)") or 6.0)))
        if self.runtime_mode == "child_session_host":
            return self._close_child_session_game(self._device_manager(), graceful_wait=graceful_wait)

        hwnd = getattr(self._hwnd_adapter(), "hwnd", 0)
        if not hwnd:
            return self._result("No game window bound; skipped", success=True)
        process = request_game_close(hwnd, GAME_HWND_CLASS)
        if process is None:
            return self._result("Target mismatch or cannot send close request")
        if self._wait_for_exit(process, graceful_wait):
            return self._result("Closed gracefully", success=True)
        if self.config.get("Close Method") not in (CLOSE_MODE_FORCE, _LEGACY_FORCE, _LEGACY_FORCE_ZH):
            return self._result("Graceful close timed out; game still running")
        if terminate_game(process) and self._wait_for_exit(process, 3):
            return self._result("Force closed", success=True)
        return self._result("Process exit not confirmed")
