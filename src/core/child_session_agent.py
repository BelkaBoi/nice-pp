"""项目子会话代理入口：在实际输入会话内安装 Unity 原始相对位移适配。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import psutil


def patch_agent_input() -> None:
    """保持框架协议与会话鉴权，仅替换绝对光标模拟并保留重启后的适配。"""
    from ok.child_session.agent_input import Input
    from ok.child_session.agent_server import Agent

    def move_relative(self, hwnd: int, dx: int, dy: int) -> None:
        from src.interaction.window import send_mouse_relative

        self._front(hwnd)
        # SetCursorPos 不能提供 Unity 锁鼠场景需要的相对输入，必须在代理所在会话发 SendInput。
        if not send_mouse_relative(dx, dy):
            raise OSError("Failed to send child session relative mouse input")

    def restart(self) -> None:
        command = [
            sys.executable, str(Path(__file__).resolve()), "--wait-agent", str(os.getpid()),
            "--project", self.project_dir,
        ]
        if self.elevated:
            command.append("--elevated")
        subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW)
        self.exit_event.set()

    Input.move_relative = move_relative
    Agent.restart = restart


def main(argv: list[str] | None = None) -> None:
    """等待旧代理退出后，复用框架原有的会话校验、凭据和提权启动流程。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--wait-agent", type=int)
    args, remaining = parser.parse_known_args(argv)
    if args.wait_agent is not None:
        try:
            psutil.Process(args.wait_agent).wait(timeout=8)
        except psutil.NoSuchProcess:
            pass
    from src.core.ok_compat import _patch_session_input

    # 提权辅助进程会再次构造代理命令，必须让每一级辅助入口都保留项目代理路径。
    _patch_session_input()
    patch_agent_input()
    from ok.child_session.agent import main as agent_main

    agent_main(remaining)


if __name__ == "__main__":
    # 框架以文件路径启动代理，需显式加入项目根目录以加载项目输入适配。
    sys.path[0] = str(Path(__file__).resolve().parents[2])
    main()
