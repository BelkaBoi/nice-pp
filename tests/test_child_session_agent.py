"""子会话代理相对输入与重启入口回归，全部输入及进程操作均隔离。"""

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ok.child_session.agent_input import Input
from ok.child_session.agent_server import Agent

from src.core import child_session_agent
from src.core.ok_compat import _patch_session_input
from src.interaction import window


@pytest.fixture
def patched_agent(monkeypatch):
    monkeypatch.setattr(Input, "move_relative", Input.move_relative)
    monkeypatch.setattr(Agent, "restart", Agent.restart)
    child_session_agent.patch_agent_input()


@pytest.mark.parametrize("accepted", [False, True])
def test_agent_uses_relative_raw_input_only_after_child_window_is_ready(monkeypatch, patched_agent, accepted):
    input_adapter = Input.__new__(Input)
    input_adapter._front = MagicMock()
    send = MagicMock(return_value=accepted)
    monkeypatch.setattr(window, "send_mouse_relative", send)
    if accepted:
        input_adapter.move_relative(123, 42, -17)
    else:
        with pytest.raises(OSError, match="relative mouse input"):
            input_adapter.move_relative(123, 42, -17)
    input_adapter._front.assert_called_once_with(123)
    send.assert_called_once_with(42, -17)


def test_agent_does_not_send_when_game_is_not_ready(monkeypatch, patched_agent):
    input_adapter = Input.__new__(Input)
    input_adapter._front = MagicMock(side_effect=RuntimeError("not ready"))
    send = MagicMock()
    monkeypatch.setattr(window, "send_mouse_relative", send)
    with pytest.raises(RuntimeError, match="not ready"):
        input_adapter.move_relative(123, 42, -17)
    send.assert_not_called()


@pytest.mark.parametrize("elevated", [False, True])
def test_agent_restart_keeps_project_input_adapter_and_existing_elevation(
    monkeypatch, patched_agent, tmp_path, elevated,
):
    popen = MagicMock()
    monkeypatch.setattr(child_session_agent.subprocess, "Popen", popen)
    agent = SimpleNamespace(elevated=elevated, project_dir=str(tmp_path), exit_event=threading.Event())
    Agent.restart(agent)
    command = popen.call_args.args[0]
    assert Path(command[1]).resolve() == Path(child_session_agent.__file__).resolve()
    assert command[command.index("--project") + 1] == str(tmp_path)
    assert ("--elevated" in command) is elevated
    assert agent.exit_event.is_set()


def test_framework_agent_launch_discovers_project_bootstrap(tmp_path):
    from ok.child_session import host, launcher

    _patch_session_input()
    assert Path(host.agent_script()).resolve() == Path(child_session_agent.__file__).resolve()
    launch_args = launcher._agent_launch_args(str(tmp_path)).casefold()
    assert str(Path(child_session_agent.__file__).resolve()).casefold() in launch_args


def test_bootstrap_preserves_framework_helper_flags_and_project_entry(monkeypatch, tmp_path):
    from ok.child_session import agent, host

    def run_framework(arguments):
        assert Path(host.agent_script()).resolve() == Path(child_session_agent.__file__).resolve()
        assert arguments == ["--project", str(tmp_path), "--launch-in-session", "3"]

    run = MagicMock(side_effect=run_framework)
    patch_input = MagicMock()
    monkeypatch.setattr(agent, "main", run)
    monkeypatch.setattr(child_session_agent, "patch_agent_input", patch_input)
    child_session_agent.main(["--project", str(tmp_path), "--launch-in-session", "3"])
    run.assert_called_once()
    patch_input.assert_called_once()
