"""Google Play 跨会话启动冲突的隔离回归测试。"""

from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest

from src.core import google_play_sessions as sessions


@pytest.fixture
def process_env(monkeypatch, tmp_path):
    root = tmp_path / "Google" / "Play Games"
    processes = []
    session_ids = {}
    monkeypatch.setattr(sessions, "_installation_root", lambda: root)
    monkeypatch.setattr(sessions.psutil, "Process", lambda: MagicMock(username=lambda: "user"))
    monkeypatch.setattr(sessions.psutil, "process_iter", lambda attrs: iter(processes))
    monkeypatch.setattr(sessions, "process_session_id", lambda pid: session_ids[pid])

    def add(name, session, *, owner="user", inside=True):
        process = MagicMock()
        process.pid = len(processes) + 1
        process.info = {"name": name}
        process.username.return_value = owner
        process.exe.return_value = str((root if inside else tmp_path / "Other") / "current" / name)
        process.children.return_value = []
        process.is_running.side_effect = lambda: not process.terminate.called
        processes.append(process)
        session_ids[process.pid] = session
        return process

    return add


def test_cleanup_only_same_user_foreign_idle_google_backend(process_env):
    idle = process_env("Service.exe", 1)
    protected = [
        process_env("Service.exe", 3),
        process_env("Service.exe", 0),
        process_env("Service.exe", 2, owner="other"),
        process_env("Service.exe", 1, inside=False),
        process_env("GooglePlayGamesServices.exe", 0),
    ]
    assert sessions.prepare_google_play_session(3, lambda predicate: predicate()) == 1
    idle.terminate.assert_called_once()
    for process in protected:
        process.terminate.assert_not_called()


def test_busy_foreign_session_aborts_before_any_termination(process_env):
    idle = process_env("Service.exe", 1)
    process_env("PetitPlanet.exe", 1)
    with pytest.raises(sessions.GooglePlaySessionError, match="Petit Planet"):
        sessions.prepare_google_play_session(3, lambda predicate: predicate())
    idle.terminate.assert_not_called()


def test_google_play_homepage_vm_is_closed_with_backend_before_handoff(process_env):
    backend = process_env("Service.exe", 1)
    vm = process_env("crosvm.exe", 1)
    worker = process_env("crosvm.exe", 1)
    backend.children.return_value = [vm, worker]
    observed = []

    def wait_until(predicate):
        observed.append((backend.terminate.called, vm.terminate.called, worker.terminate.called))
        return predicate()

    assert sessions.prepare_google_play_session(3, wait_until) == 1
    assert observed == [(True, True, True)]
    backend.children.assert_called_once_with(recursive=True)


def test_handoff_waits_for_vm_children_to_exit(process_env):
    backend = process_env("Service.exe", 1)
    vm = process_env("crosvm.exe", 1)
    backend.children.return_value = [vm]
    vm.is_running.side_effect = None
    vm.is_running.return_value = True

    with pytest.raises(sessions.GooglePlaySessionError, match="has not exited"):
        sessions.prepare_google_play_session(3, lambda predicate: predicate())
    backend.terminate.assert_called_once()
    vm.terminate.assert_called_once()


def test_target_session_game_and_vm_do_not_block_idle_foreign_cleanup(process_env):
    idle = process_env("Service.exe", 1)
    process_env("PetitPlanet.exe", 3)
    process_env("crosvm.exe", 3)
    assert sessions.prepare_google_play_session(3, lambda predicate: predicate()) == 1
    idle.terminate.assert_called_once()


def test_cleanup_rechecks_busy_state_before_terminating(process_env, monkeypatch):
    idle = process_env("Service.exe", 1)
    original = sessions.psutil.process_iter
    scans = 0

    def process_iter(attrs):
        nonlocal scans
        scans += 1
        if scans == 2:
            process_env("PetitPlanet.exe", 1)
        return original(attrs)

    monkeypatch.setattr(sessions.psutil, "process_iter", process_iter)
    with pytest.raises(sessions.GooglePlaySessionError, match="Petit Planet"):
        sessions.prepare_google_play_session(3, lambda predicate: predicate())
    idle.terminate.assert_not_called()


def test_cleanup_waits_for_exit_and_reports_timeout(process_env):
    idle = process_env("Service.exe", 1)
    with pytest.raises(sessions.GooglePlaySessionError, match="has not exited"):
        sessions.prepare_google_play_session(3, lambda predicate: False)
    idle.terminate.assert_called_once()


def test_cleanup_does_not_terminate_cross_session_or_external_children(process_env):
    idle = process_env("Service.exe", 1)
    helper = process_env("crashpad_handler.exe", 1)
    protected = [
        process_env("GooglePlayGamesServices.exe", 0),
        process_env("helper.exe", 1, inside=False),
        process_env("helper.exe", 1, owner="other"),
    ]
    idle.children.return_value = [helper, *protected]
    sessions.prepare_google_play_session(3, lambda predicate: predicate())
    helper.terminate.assert_called_once()
    for process in protected:
        process.terminate.assert_not_called()


def test_permission_error_is_explicit(process_env):
    idle = process_env("Service.exe", 1)
    idle.terminate.side_effect = psutil.AccessDenied(idle.pid)
    with pytest.raises(sessions.GooglePlaySessionError, match="Insufficient permissions"):
        sessions.prepare_google_play_session(3, lambda predicate: predicate())


def test_installation_root_uses_registered_protocol(monkeypatch, tmp_path):
    import winreg

    executable = tmp_path / "Google" / "Play Games" / "Bootstrapper.exe"
    key = MagicMock()
    monkeypatch.setattr(winreg, "OpenKey", MagicMock(return_value=key))
    monkeypatch.setattr(winreg, "QueryValueEx", lambda *args: (f'"{executable}" --uri "%1"', winreg.REG_SZ))
    assert sessions._installation_root() == Path(executable).parent
