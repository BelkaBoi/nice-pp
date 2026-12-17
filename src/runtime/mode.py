"""从当前设备和输入后端识别会话，供启动、任务和界面共用。"""

from __future__ import annotations

from typing import Any, Literal

RuntimeMode = Literal["child_session_host", "child_session_internal", "desktop_background"]


def runtime_mode(executor: Any) -> RuntimeMode:
    """子会话内禁止嵌套，宿主在窗口尚未绑定时也要遵循已选的远程捕获方式。"""
    manager = getattr(executor, "device_manager", None)
    if getattr(manager, "in_child_session", False):
        return "child_session_internal"
    interaction = getattr(executor, "interaction", None)
    window = getattr(interaction, "hwnd_window", None) or getattr(manager, "hwnd_window", None)
    if getattr(window, "is_child_session", False) or type(interaction).__name__ == "ChildSessionInteraction":
        return "child_session_host"
    # 设备切换期间旧输入后端可能尚未销毁，启动器不能因此走本机启动路径。
    uses_child_session = getattr(manager, "uses_child_session", None)
    if uses_child_session is not None and uses_child_session():
        return "child_session_host"
    return "desktop_background"


def session_window(executor: Any) -> Any:
    """只返回与当前会话一致的窗口，切换期间的旧窗口视为未绑定。"""
    interaction = getattr(executor, "interaction", None)
    manager = getattr(executor, "device_manager", None)
    window = getattr(interaction, "hwnd_window", None) or getattr(manager, "hwnd_window", None)
    if window is None:
        return None
    remote = runtime_mode(executor) == "child_session_host"
    if bool(getattr(window, "is_child_session", False)) != remote:
        return None
    return window
