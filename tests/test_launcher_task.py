"""LauncherTask 启动器接管逻辑的离线单元测试（零真实 Win32 / 进程副作用）。"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from ok import TaskDisabledException
from ok.feature.FeatureSet import FeatureSet
from ok.task.TaskExecutor import TaskExecutor

from src.config import GAME_EXE, GAME_HWND_CLASS
from src.core.google_play_sessions import GooglePlaySessionError
from src.tasks.LauncherTask import (
    WORLD_HUD_FEATURES,
    EnterGameTask,
    LauncherTask,
    classify_ingame_text,
    classify_launcher_button,
    is_dangerous_ingame_context,
)


@pytest.fixture(autouse=True)
def google_play_process_boundary():
    """启动器编排测试不得枚举或结束真实桌面进程。"""
    with (
        patch("src.tasks.LauncherTask.prepare_google_play_session", return_value=0) as prepare,
        patch("src.tasks.LauncherTask.current_session_id", return_value=1),
    ):
        yield prepare


@pytest.mark.parametrize("internal,session", [(False, 1), (True, 3)])
def test_google_play_preflight_precedes_local_launch(google_play_process_boundary, internal, session):
    task, _, _, _ = _make_bare_launcher_task(in_child_session=internal, connected=False)
    task._find_game_window = MagicMock(return_value=None)
    task._launch_target_from_config = MagicMock(return_value=("google_play", "googleplaygames://launch/", 180))
    task._wait_for_launcher_or_game = MagicMock(return_value=None)
    task._attach_game_capture = MagicMock()
    task._maybe_enter_game = MagicMock(return_value=True)
    events = []
    google_play_process_boundary.side_effect = lambda *args: events.append("check") or 0
    with (
        patch("src.tasks.LauncherTask.current_session_id", return_value=session),
        patch("src.tasks.LauncherTask.execute", side_effect=lambda target: events.append("launch") or True),
    ):
        assert task._run_once() is True
    assert events == ["check", "launch"]
    assert google_play_process_boundary.call_args.args[0] == session


def test_google_play_host_preflight_uses_agent_session_before_launch(google_play_process_boundary):
    task, dm, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._launch_target_from_config = MagicMock(return_value=("google_play", "googleplaygames://launch/", 180))
    task._drive_child_session_launcher = MagicMock()
    task._attach_child_session_game = MagicMock()
    task._maybe_enter_game = MagicMock(return_value=True)
    events = []

    def call(command, **kwargs):
        if command == "ping":
            return {"session": 3}
        if command == "launch":
            events.append("launch")
        return {"exists": False}

    dm.child_session_client = MagicMock(return_value=SimpleNamespace(call=call, try_call=call))
    google_play_process_boundary.side_effect = lambda *args: events.append("check") or 0
    assert task._run_once() is True
    assert events == ["check", "launch"]
    assert google_play_process_boundary.call_args.args[0] == 3


def test_google_play_busy_preflight_aborts_without_launch(google_play_process_boundary):
    task, _, _, _ = _make_bare_launcher_task(connected=False)
    task._find_game_window = MagicMock(return_value=None)
    task._launch_target_from_config = MagicMock(return_value=("google_play", "googleplaygames://launch/", 180))
    google_play_process_boundary.side_effect = GooglePlaySessionError("游戏或虚拟机仍在运行")
    with patch("src.tasks.LauncherTask.execute") as execute, pytest.raises(TaskDisabledException):
        task._run_once()
    execute.assert_not_called()


def test_existing_game_skips_google_play_process_cleanup(google_play_process_boundary):
    task, _, _, _ = _make_bare_launcher_task()
    task._find_game_window = MagicMock(return_value={"hwnd": 300})
    task._attach_game_capture = MagicMock()
    assert task._run_once() is True
    google_play_process_boundary.assert_not_called()


def _make_bare_launcher_task(
    *,
    in_child_session: bool = False,
    uses_child_session: bool = False,
    connected: bool = True,
):
    """构造无真实外部依赖的 LauncherTask 与桩执行器/设备管理器。"""
    task = object.__new__(LauncherTask)
    task._active_time_paused_total = 0.0
    task._seen_executor_pause_start = None
    task._task_pause_started_at = None
    task.enable_after_start = True
    task.config = {"Auto Enter Game After Launch": False, "Enter Game Timeout (sec)": 180}
    task.info_set = MagicMock()
    task.log_info = MagicMock()
    task.log_warning = MagicMock()
    task.log_error = MagicMock()
    task.sleep = MagicMock()
    task.get_global_config = MagicMock(
        return_value={
            "Launch Mode": "Auto Detect",
            "Google Play URI": "googleplaygames://launch/?pid=2&id=com.HoYoverse.Planet",
            "Launch Wait Timeout (sec)": 180,
        }
    )

    preferred_device = {
        "imei": "pc_300",
        "device": "windows",
        "nick": "PetitPlanet",
        "connected": False,
        "width": 0,
        "height": 0,
        "resolution": "",
    }
    hwnd_window = SimpleNamespace(
        hwnd=300 if connected and not uses_child_session else 0,
        width=1920,
        height=1080,
        is_child_session=uses_child_session,
        exists=connected,
    )
    dm = SimpleNamespace(
        in_child_session=in_child_session,
        uses_child_session=MagicMock(return_value=uses_child_session),
        hwnd_window=hwnd_window,
        ensure_capture=MagicMock(),
        do_refresh=MagicMock(),
        get_preferred_device=MagicMock(return_value=preferred_device),
        update_resolution_for_hwnd=MagicMock(),
    )

    executor = SimpleNamespace(
        device_manager=dm,
        interaction=SimpleNamespace(hwnd_window=hwnd_window),
        paused=False,
        pause_start=None,
        exclusive_owner=None,
        exit_event=SimpleNamespace(wait=MagicMock(return_value=False)),
        check_enabled=MagicMock(),
        connected=MagicMock(return_value=connected),
        lock=Lock(),
        onetime_task_queue=[],
        config={"supported_resolution": {"ratio": "16:9", "min_size": (1280, 720)}},
        method=SimpleNamespace(get_frame=MagicMock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))),
    )
    executor.check_frame_and_resolution = lambda *args, **kwargs: TaskExecutor.check_frame_and_resolution(
        executor, *args, **kwargs
    )
    task._executor = executor
    return task, dm, executor, preferred_device


def test_classify_launcher_button_matches_multilingual_states():
    assert classify_launcher_button("开始游戏") == "start"
    assert classify_launcher_button("開始遊戲") == "start"
    assert classify_launcher_button("Start Game") == "start"
    assert classify_launcher_button("更新游戏") == "update"
    assert classify_launcher_button("Download") == "update"
    assert classify_launcher_button("游戏运行中") == "running"
    assert classify_launcher_button("Running") == "running"
    assert classify_launcher_button("公告 活动详情") is None
    assert classify_launcher_button("") is None


def test_launcher_task_agent_launcher_spec_matches_by_process_only():
    """子会话代理按启动器进程名匹配，不得因 HoYoPlay 标题不含 “Petit Planet” 而错过。"""
    assert LauncherTask._agent_launcher_window_spec() == {
        "exe": ["HYP.exe", "launcher.exe"],
        "hwnd_class": None,
        "title": None,
    }


def test_launcher_task_child_session_host_drives_hoyoplay_titled_launcher():
    """HoYoPlay 启动器标题不含 “Petit Planet” 时仍应识别并点击「开始游戏」。"""
    task, dm, executor, _preferred = _make_bare_launcher_task(uses_child_session=True, connected=False)
    clock = iter([float(i) for i in range(40)])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 100.0))
    task._pause_aware_wait = MagicMock()

    configured_specs: list[dict] = []
    launched_calls: list[dict] = []
    clicked_calls: list[dict] = []
    state = {"target": "game", "clicked": False}

    def _call(cmd, **kwargs):
        if cmd == "ping":
            return {"ok": True, "session": 3, "elevated": True}
        if cmd == "configure":
            spec = dict(kwargs["window"])
            configured_specs.append(spec)
            state["target"] = "launcher" if "HYP.exe" in (spec.get("exe") or []) else "game"
            return {"ok": True}
        if cmd == "launch":
            launched_calls.append(dict(kwargs))
            return {"ok": True}
        if cmd == "top_windows":
            if state["clicked"]:
                return {"windows": [{"class": GAME_HWND_CLASS, "title": "PetitPlanet"}]}
            # HoYoPlay 启动器标题没有 Petit Planet 字样
            return {"windows": [{"class": "Chrome_WidgetWin_1", "title": "HoYoPlay"}]}
        if cmd == "window_info":
            if state["target"] == "launcher":
                return {"exists": not state["clicked"], "width": 1280, "height": 720}
            return {"exists": state["clicked"], "width": 1920, "height": 1080}
        if cmd == "front":
            return {"ok": True}
        if cmd == "click":
            clicked_calls.append(dict(kwargs))
            state["clicked"] = True
            return {"ok": True}
        return {"ok": True}

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=_call),
        try_call=MagicMock(side_effect=_call),
        frame=MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8)),
        wait_until_reachable=MagicMock(return_value=True),
    )
    dm.child_session_client = MagicMock(return_value=fake_client)
    dm.do_refresh.side_effect = lambda _current=False: setattr(executor.connected, "return_value", True)

    start_box = SimpleNamespace(name="开始游戏", center=lambda: (1077, 632))
    task.ocr = MagicMock(return_value=[start_box])

    gp_uri = "googleplaygames://launch/?pid=2&id=com.HoYoverse.Planet"
    with (
        patch("src.tasks.LauncherTask.resolve_launch_target", return_value=("google_play", gp_uri)),
        patch("src.tasks.LauncherTask.communicate"),
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
    ):
        assert task.run() is True

    assert launched_calls == [{"path": gp_uri, "args": ""}]
    assert clicked_calls == [{"x": 1077, "y": 632, "key": "left", "down_time": 0.05}]
    assert configured_specs[-1]["exe"] == [GAME_EXE]


def test_launcher_task_child_session_host_drives_launcher_and_restores_game_spec():
    task, dm, executor, preferred = _make_bare_launcher_task(uses_child_session=True, connected=False)
    clock = iter([float(i) for i in range(40)])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 100.0))
    task._pause_aware_wait = MagicMock()

    configured_specs: list[dict] = []
    launched_calls: list[dict] = []
    clicked_calls: list[dict] = []
    state = {"target": "game", "clicked": False}

    def _call(cmd, **kwargs):
        if cmd == "ping":
            return {"ok": True, "session": 3, "elevated": True}
        if cmd == "configure":
            spec = dict(kwargs["window"])
            configured_specs.append(spec)
            state["target"] = "launcher" if "HYP.exe" in (spec.get("exe") or []) else "game"
            return {"ok": True}
        if cmd == "launch":
            launched_calls.append(dict(kwargs))
            return {"ok": True}
        if cmd == "top_windows":
            if state["clicked"]:
                return {"windows": [{"class": GAME_HWND_CLASS, "title": "PetitPlanet"}]}
            return {"windows": [{"class": "Qt51517QWindowIcon", "title": "Petit Planet"}]}
        if cmd == "window_info":
            if state["target"] == "launcher":
                return {"exists": not state["clicked"], "width": 1280, "height": 720}
            return {"exists": state["clicked"], "width": 1920, "height": 1080}
        if cmd == "front":
            return {"ok": True}
        if cmd == "click":
            clicked_calls.append(dict(kwargs))
            state["clicked"] = True
            return {"ok": True}
        return {"ok": True}

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=_call),
        try_call=MagicMock(side_effect=_call),
        frame=MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8)),
        wait_until_reachable=MagicMock(return_value=True),
    )
    dm.child_session_client = MagicMock(return_value=fake_client)
    dm.do_refresh.side_effect = lambda _current=False: setattr(executor.connected, "return_value", True)

    start_box = SimpleNamespace(name="开始游戏", center=lambda: (1077, 632))
    task.ocr = MagicMock(return_value=[start_box])

    gp_uri = "googleplaygames://launch/?pid=2&id=com.HoYoverse.Planet"
    with (
        patch("src.tasks.LauncherTask.resolve_launch_target", return_value=("google_play", gp_uri)),
        patch("src.tasks.LauncherTask.communicate") as mock_comm,
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
    ):
        assert task.run() is True

    assert launched_calls == [{"path": gp_uri, "args": ""}]
    assert clicked_calls == [{"x": 1077, "y": 632, "key": "left", "down_time": 0.05}]
    # 最后一次 configure 必须恢复追踪 PetitPlanet.exe
    assert configured_specs[-1]["exe"] == [GAME_EXE]
    assert configured_specs[-1]["hwnd_class"] == GAME_HWND_CLASS
    assert preferred["connected"] is True
    assert preferred["resolution"] == "1920x1080"
    mock_comm.adb_devices.emit.assert_called_once_with(True)


def test_launcher_task_fast_path_syncs_connected_ui_without_relaunching():
    task, dm, _, preferred = _make_bare_launcher_task(connected=True)
    game_win = {
        "hwnd": 300,
        "process": GAME_EXE,
        "hwnd_class": GAME_HWND_CLASS,
        "width": 1920,
        "height": 1080,
        "iconic": False,
    }
    task._find_game_window = MagicMock(return_value=game_win)

    with (
        patch("src.tasks.LauncherTask.execute") as mock_exec,
        patch("src.tasks.LauncherTask.communicate") as mock_comm,
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
    ):
        assert task.run() is True

    mock_exec.assert_not_called()
    dm.ensure_capture.assert_not_called()
    assert preferred["connected"] is True
    assert preferred["resolution"] == "1920x1080"
    mock_comm.adb_devices.emit.assert_called_once_with(True)


def test_launcher_task_google_play_full_flow_never_hijacks_device_manager():
    task, dm, executor, preferred = _make_bare_launcher_task(connected=False)
    launcher_win = {
        "hwnd": 200,
        "process": "HYP.exe",
        "hwnd_class": "Qt51517QWindowIcon",
        "width": 1920,
        "height": 1080,
        "iconic": False,
    }
    game_win = {
        "hwnd": 300,
        "process": GAME_EXE,
        "hwnd_class": GAME_HWND_CLASS,
        "width": 1920,
        "height": 1080,
        "iconic": False,
    }

    # 模拟 do_refresh 刷新后 WGC 连接就绪
    def _do_refresh(_current=False):
        executor.connected.return_value = True

    dm.do_refresh.side_effect = _do_refresh

    clock = iter([float(i) for i in range(40)])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 100.0))
    task._pause_aware_wait = MagicMock()

    game_probe = iter([None, None, None, None, game_win, game_win, game_win, game_win])
    task._find_game_window = MagicMock(side_effect=lambda: next(game_probe, game_win))
    task._find_launcher_window = MagicMock(return_value=launcher_win)

    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    update_box = SimpleNamespace(name="更新游戏", center=lambda: (1610, 945))
    start_box = SimpleNamespace(name="开始游戏", center=lambda: (1616, 949))
    ocr_seq = iter([[update_box], [start_box]])
    task.ocr = MagicMock(side_effect=lambda **_: next(ocr_seq, []))

    gp_uri = "googleplaygames://launch/?pid=2&id=com.HoYoverse.Planet"
    with (
        patch("src.tasks.LauncherTask.resolve_launch_target", return_value=("google_play", gp_uri)),
        patch("src.tasks.LauncherTask.execute", return_value=True) as mock_exec,
        patch("src.tasks.LauncherTask.capture_window_client_bgr", return_value=fake_frame),
        patch("src.tasks.LauncherTask.click_window_bg", return_value=True) as mock_bg_click,
        patch("src.tasks.LauncherTask._get_client_size", return_value=(1920, 1080)),
        patch("src.tasks.LauncherTask.communicate") as mock_comm,
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
    ):
        assert task.run() is True

    mock_exec.assert_called_once_with(gp_uri)
    # 启动器阶段全程不调用 ensure_capture 劫持 DeviceManager，彻底杜绝 Game Exited 误报
    dm.ensure_capture.assert_not_called()
    # 依次纯后台点击「更新游戏」和「开始游戏」
    assert [call.args for call in mock_bg_click.call_args_list] == [
        (200, 1610, 945),
        (200, 1616, 949),
    ]
    # 游戏稳定后通过标准 do_refresh 绑定并同步刷新 UI 连接状态
    dm.do_refresh.assert_called_once_with(True)
    assert preferred["connected"] is True
    assert preferred["resolution"] == "1920x1080"
    mock_comm.adb_devices.emit.assert_called_once_with(True)


def test_launcher_running_takes_priority_over_earlier_start_text():
    task, _, _, _ = _make_bare_launcher_task()
    task._find_game_window = MagicMock(side_effect=[None, {"hwnd": 300}])
    task.ocr = MagicMock(return_value=[SimpleNamespace(name="开始游戏"), SimpleNamespace(name="运行中")])
    task._pause_aware_wait = MagicMock()
    task._click_launcher_box = MagicMock()
    with patch("src.tasks.LauncherTask.capture_window_client_bgr", return_value=np.zeros((720, 1280, 3))):
        task._drive_launcher_to_start_game({"hwnd": 200}, timeout=10)
    task._click_launcher_box.assert_not_called()


def test_remote_game_window_matches_localized_or_spaced_titles_only_for_unity():
    client = MagicMock()
    for title in ("Petit Planet", "星布谷地", "PetitPlanet"):
        client.call.return_value = {"windows": [{"class": GAME_HWND_CLASS, "title": title}]}
        assert LauncherTask._agent_has_game_window(client)
    client.call.return_value = {"windows": [
        {"class": "Qt", "title": "Petit Planet"},
        {"class": GAME_HWND_CLASS, "title": "Unrelated"},
    ]}
    assert not LauncherTask._agent_has_game_window(client)


def test_launcher_click_rejection_aborts_dependent_actions():
    task, _, _, _ = _make_bare_launcher_task()
    with (
        patch("src.tasks.LauncherTask._get_client_size", return_value=(1920, 1080)),
        patch("src.tasks.LauncherTask.click_window_bg", return_value=False),
        pytest.raises(TaskDisabledException, match="click"),
    ):
        task._click_launcher_box({"hwnd": 200}, SimpleNamespace(center=lambda: (800, 450)))


def test_remote_launcher_rejects_failed_front_before_click():
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True)
    client = MagicMock()
    client.call.return_value = {"ok": False}
    with pytest.raises(TaskDisabledException, match="foreground"):
        task._click_remote_launcher(client, 800, 450)
    client.call.assert_called_once_with("front")


def test_launcher_task_scales_box_coords_when_frame_and_client_sizes_differ():
    task, _, _, _ = _make_bare_launcher_task()
    box = SimpleNamespace(name="开始游戏", center=lambda: (800, 450))
    with (
        patch("src.tasks.LauncherTask._get_client_size", return_value=(1920, 1080)),
        patch("src.tasks.LauncherTask.click_window_bg", return_value=True) as mock_bg_click,
    ):
        task._click_launcher_box({"hwnd": 200}, box, frame_shape=(540, 960))
    mock_bg_click.assert_called_once_with(200, 1600, 900)


def test_launcher_task_upgrades_fallback_bitblt_back_to_wgc():
    class BitBltCaptureMethod:
        pass

    class WindowsGraphicsCaptureMethod:
        pass

    task, dm, _, preferred = _make_bare_launcher_task(connected=True)
    dm.get_preferred_capture = MagicMock(return_value="WGC")
    dm.capture_method = BitBltCaptureMethod()

    def _upgrade(_current=False):
        dm.capture_method = WindowsGraphicsCaptureMethod()

    dm.do_refresh.side_effect = _upgrade
    game_win = {
        "hwnd": 300,
        "process": GAME_EXE,
        "hwnd_class": GAME_HWND_CLASS,
        "width": 1920,
        "height": 1080,
        "iconic": False,
    }
    task._find_game_window = MagicMock(return_value=game_win)
    task._pause_aware_wait = MagicMock()

    with (
        patch("src.tasks.LauncherTask.communicate") as mock_comm,
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
    ):
        assert task.run() is True

    dm.do_refresh.assert_called_once_with(True)
    assert type(dm.capture_method).__name__ == "WindowsGraphicsCaptureMethod"
    assert preferred["connected"] is True
    mock_comm.adb_devices.emit.assert_called_once_with(True)


def test_launcher_task_preflight_guard_prevents_pynput_deadlock_before_launch():
    task, _, executor, _ = _make_bare_launcher_task(in_child_session=True, connected=False)
    orig_next_frame = MagicMock(return_value="real_frame")
    executor.next_frame = orig_next_frame
    executor.can_capture = MagicMock(return_value=False)
    executor.current_task = task

    task._install_preflight_guard()
    # 当 LauncherTask 正在启动前且捕获未就绪时，直接返回 None 绕开 Pynput should_capture() 死锁
    assert executor.next_frame(time_out=4) is None
    orig_next_frame.assert_not_called()

    # 重载替换了任务实例，旧实例不应被守卫闭包永久持有。
    executor.current_task = LauncherTask.__new__(LauncherTask)
    assert executor.next_frame(time_out=4) is None
    from src.tasks.CloseGameTask import CloseGameTask

    executor.current_task = CloseGameTask.__new__(CloseGameTask)
    assert executor.next_frame(time_out=4) is None

    # 其他任务运行或捕获就绪后，完整透传原始 next_frame
    executor.current_task = object()
    assert executor.next_frame(time_out=4) == "real_frame"
    orig_next_frame.assert_called_once_with(time_out=4)

    executor.current_task = task
    executor.can_capture.return_value = True
    assert executor.next_frame(time_out=4) == "real_frame"


def test_launcher_task_recovers_oversized_window_and_unpauses_executor():
    task, dm, executor, _ = _make_bare_launcher_task(in_child_session=True, connected=True)
    dm.hwnd_window.hwnd = 197776
    dm.hwnd_window.pos_valid = False
    dm.hwnd_window.width = 1920
    dm.hwnd_window.height = 1080

    def _resize(candidates):
        assert (1600, 900) in candidates
        dm.hwnd_window.width = 1600
        dm.hwnd_window.height = 900
        dm.hwnd_window.pos_valid = True
        return True

    dm.hwnd_window.try_resize_to = MagicMock(side_effect=_resize)
    executor.config = {"supported_resolution": {"resize_to": [(1920, 1080), (1600, 900), (1280, 720)]}}
    executor.paused = True
    executor.start = MagicMock()

    with patch("src.tasks.LauncherTask.is_minimized", return_value=False):
        task._recover_oversized_window()

    dm.hwnd_window.try_resize_to.assert_called_once_with([(1920, 1080), (1600, 900), (1280, 720)])
    assert dm.hwnd_window.pos_valid is True
    executor.start.assert_called_once()


def test_launcher_task_times_out_cleanly_when_launcher_never_starts_game():
    task, dm, _, _ = _make_bare_launcher_task(connected=False)
    launcher_win = {
        "hwnd": 200,
        "process": "HYP.exe",
        "hwnd_class": "Qt51517QWindowIcon",
        "width": 1920,
        "height": 1080,
        "iconic": False,
    }
    task._find_game_window = MagicMock(return_value=None)
    task._find_launcher_window = MagicMock(return_value=launcher_win)
    task._pause_aware_wait = MagicMock()
    task.ocr = MagicMock(return_value=[])
    clock = iter([0.0, 0.1, 0.2, 500.0, 500.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 500.0))

    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    with (
        patch("src.tasks.LauncherTask.resolve_launch_target", return_value=("launcher", r"X:\Fake\launcher.exe")),
        patch("src.tasks.LauncherTask.execute", return_value=True),
        patch("src.tasks.LauncherTask.capture_window_client_bgr", return_value=fake_frame),
        pytest.raises(TaskDisabledException),
    ):
        task.run()

    dm.ensure_capture.assert_not_called()


def test_classify_ingame_text_covers_states_and_blocks_dangerous_buttons():
    assert classify_ingame_text("• 开始游戏 •") == "enter"
    assert classify_ingame_text("進入遊戲") == "enter"
    assert classify_ingame_text("Tap to Enter") == "enter"
    assert classify_ingame_text("确定") == "popup_confirm"
    assert classify_ingame_text("全部领取") == "popup_confirm"
    assert classify_ingame_text("Skip") == "popup_confirm"
    assert classify_ingame_text("正在下载资源 45%") == "updating"
    assert classify_ingame_text("文件下载中 163.5MB/222.6MB 1.3MB/s 73%") == "updating"
    assert classify_ingame_text("文件校验中 88%") == "updating"
    assert classify_ingame_text("Verifying resources") == "updating"
    assert classify_ingame_text("请先登录后再试") == "login_required"
    assert classify_ingame_text("扫码登录") == "login_required"
    assert classify_ingame_text("即将退出游戏，稍后将会从 Google Play Games 打开游戏") == "google_play_exit"
    # 包含退出/取消等危险词的文本不得误判为安全确认按钮，并能识别危险弹窗上下文
    assert classify_ingame_text("退出登录") is None
    assert classify_ingame_text("确认取消") is None
    assert classify_ingame_text("") is None
    assert is_dangerous_ingame_context("确定要退出游戏吗？") is True
    assert is_dangerous_ingame_context("当前账号已在其他设备登录") is True
    assert is_dangerous_ingame_context("是否领取今日签到奖励") is False


def test_launcher_task_default_config_and_skip_when_disabled():
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    # 校验真实默认配置键存在且默认开启
    real_task = LauncherTask.__new__(LauncherTask)
    from ok import BaseTask

    with patch.object(BaseTask, "__init__", lambda self, *a, **kw: None):
        real_task.default_config = {}
        real_task.config_description = {}
        real_task.config_type = {}
        LauncherTask.__init__(real_task)
    assert real_task.default_config["Auto Enter Game After Launch"] is True
    assert real_task.default_config["Enter Game Timeout (sec)"] == 180

    # 关闭自动进游开关时，fast path 不应触发 _enter_game
    task.config["Auto Enter Game After Launch"] = False
    task._enter_game = MagicMock()
    task._find_game_window = MagicMock(
        return_value={"hwnd": 300, "process": GAME_EXE, "hwnd_class": GAME_HWND_CLASS, "width": 1920, "height": 1080}
    )
    with patch("src.tasks.LauncherTask.communicate"), patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)):
        assert task.run() is True
    task._enter_game.assert_not_called()


def test_launcher_task_enter_game_fast_path_when_already_in_world():
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    task.config["Auto Enter Game After Launch"] = True
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task.click_box = MagicMock()
    task.ocr = MagicMock(return_value=[])
    task.find_one = MagicMock(
        side_effect=lambda name, **_: SimpleNamespace(x=10, y=10) if name in WORLD_HUD_FEATURES[:2] else None
    )

    clock = iter([0.0, 0.1, 0.4, 0.7])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 1.0))

    task._enter_game(timeout=30.0)
    task.click_box.assert_not_called()
    task.ocr.assert_not_called()
    task.info_set.assert_any_call("Current Phase", "Entered Game")


def test_launcher_task_enter_game_full_flow_with_updating_and_popup():
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    task.config["Auto Enter Game After Launch"] = True
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task.click_box = MagicMock()

    # 第 1~5 帧不在大世界，第 6~7 帧连续命中大世界 HUD
    world_seq = iter([False, False, False, False, False, True, True])
    task._is_in_game_world = MagicMock(side_effect=lambda _f=None: next(world_seq, True))

    enter_1 = SimpleNamespace(name="开始游戏", center=lambda: (960, 880))
    enter_2 = SimpleNamespace(name="进入游戏", center=lambda: (960, 880))
    upd_box = SimpleNamespace(name="正在下载资源", center=lambda: (960, 540))
    pop_box = SimpleNamespace(name="确定", center=lambda: (960, 700))

    def _ocr(x=0, y=0, to_x=1, to_y=1, *, frame=None, name=None, log=False):
        if name == "ingame_enter_roi":
            return next(_ocr.enter_iter, [])
        if name == "ingame_popup_roi":
            return next(_ocr.popup_iter, [])
        return []

    # 每帧先扫 popup_roi 检查阻断/热更新/风险弹窗，再扫 enter_roi
    _ocr.popup_iter = iter([[], [], [upd_box], [pop_box], []])
    _ocr.enter_iter = iter([[enter_1], [enter_2], [], []])
    task.ocr = MagicMock(side_effect=_ocr)

    # 验证第 3 帧遇到更新时即使原 timeout=15s 也会自动顺延而不超时
    now_box = [0.0]

    def _next_frame():
        now_box[0] += 3.5
        return fake_frame

    task.next_frame = MagicMock(side_effect=_next_frame)
    task.active_time = MagicMock(side_effect=lambda: now_box[0])

    task._enter_game(timeout=15.0)
    assert [c.args[0].name for c in task.click_box.call_args_list] == ["开始游戏", "进入游戏", "确定"]
    assert all(c.kwargs.get("down_time") == 0.05 for c in task.click_box.call_args_list)
    task.info_set.assert_any_call("Current Phase", "Entered Game")


def test_launcher_task_enter_game_presses_interact_key_on_intro_dialogue():
    """每日播报遮住世界 HUD 时，进游任务必须按交互键推进而不是空等到超时。"""
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task.click_box = MagicMock()
    task.press = MagicMock()
    task.ocr = MagicMock(return_value=[])

    # 前 3 帧为开场播报（深色气泡 + 继续图标），之后连续两帧命中大世界 HUD
    task._has_intro_dialogue = MagicMock(side_effect=[True, True, True, False, False])
    world_seq = iter([False, False, False, True, True])
    task._is_in_game_world = MagicMock(side_effect=lambda _f=None: next(world_seq, True))

    now_box = [0.0]

    def _next_frame():
        now_box[0] += 0.5
        return fake_frame

    task.next_frame = MagicMock(side_effect=_next_frame)
    task.active_time = MagicMock(side_effect=lambda: now_box[0])

    assert task._enter_game(timeout=30.0) is True
    assert task.press.call_count == 3
    task.press.assert_called_with("Interact", after_sleep=0.04)
    # 进游阶段绝不代替玩家点选分支
    task.click_box.assert_not_called()


@pytest.mark.parametrize(
    ("ocr_text", "expected_msg"),
    [
        ("即将退出游戏，稍后将会从 Google Play Games 打开游戏", "Google Play"),
        ("请先登录账号", "complete login manually"),
    ],
)
def test_launcher_task_enter_game_raises_on_blocking_dialog(ocr_text, expected_msg):
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task._is_in_game_world = MagicMock(return_value=False)
    task.click_box = MagicMock()

    def _ocr(x=0, y=0, to_x=1, to_y=1, *, frame=None, name=None, log=False):
        if name == "ingame_popup_roi":
            return [SimpleNamespace(name=ocr_text, center=lambda: (960, 680))]
        return []

    task.ocr = MagicMock(side_effect=_ocr)
    clock = iter([0.0, 0.1, 0.2])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 0.3))

    with pytest.raises(TaskDisabledException, match=expected_msg):
        task._enter_game(timeout=30.0)
    task.click_box.assert_not_called()
    task.log_error.assert_called_once()


def test_launcher_task_enter_game_prioritizes_blocking_modal_over_bottom_enter_button():
    """中央弹出阻断框且底部仍露出「开始游戏」时，必须优先阻断而绝不盲点底部入口。"""
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task._is_in_game_world = MagicMock(return_value=False)
    task.click_box = MagicMock()

    def _ocr(x=0, y=0, to_x=1, to_y=1, *, frame=None, name=None, log=False):
        if name == "ingame_popup_roi":
            return [SimpleNamespace(name="请先登录账号", center=lambda: (960, 540))]
        if name == "ingame_enter_roi":
            return [SimpleNamespace(name="开始游戏", center=lambda: (960, 880))]
        return []

    task.ocr = MagicMock(side_effect=_ocr)
    clock = iter([0.0, 0.1, 0.2])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 0.3))

    with pytest.raises(TaskDisabledException, match="complete login manually"):
        task._enter_game(timeout=30.0)
    task.click_box.assert_not_called()
    task.log_error.assert_called_once()


def test_launcher_task_enter_game_blocks_confirm_click_in_dangerous_dialog_context():
    """弹窗正文含退出/删除等高风险语义且配独立「确定」按钮时，严禁自动点击「确定」。"""
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task._is_in_game_world = MagicMock(return_value=False)
    task.click_box = MagicMock()

    def _ocr(x=0, y=0, to_x=1, to_y=1, *, frame=None, name=None, log=False):
        if name == "ingame_popup_roi":
            return [
                SimpleNamespace(name="确定要退出游戏吗？", center=lambda: (960, 480)),
                SimpleNamespace(name="确定", center=lambda: (1060, 620)),
            ]
        return []

    task.ocr = MagicMock(side_effect=_ocr)
    clock = iter([0.0, 0.1, 0.2, 0.3, 0.4, 35.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 35.0))

    with pytest.raises(TaskDisabledException, match="Timed out"):
        task._enter_game(timeout=30.0)
    task.click_box.assert_not_called()
    task.info_set.assert_any_call("Current Phase", "Risk popup detected; waiting to handle")


def test_launcher_task_enter_game_timeout_raises():
    task, _, _, _ = _make_bare_launcher_task(connected=True)
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    task.next_frame = MagicMock(return_value=fake_frame)
    task._is_in_game_world = MagicMock(return_value=False)
    task.ocr = MagicMock(return_value=[])
    clock = iter([0.0, 0.1, 35.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 35.0))

    with pytest.raises(TaskDisabledException, match="Timed out"):
        task._enter_game(timeout=30.0)


def test_launcher_task_existing_child_game_finishes_without_enter_world_wait():
    task, dm, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=True)
    task.config["Auto Enter Game After Launch"] = True
    task.config["Enter Game Timeout (sec)"] = 120
    fake_client = SimpleNamespace(
        call=MagicMock(return_value={"exists": True, "width": 1920, "height": 1080}),
        try_call=MagicMock(return_value={"ok": True}),
    )
    dm.child_session_client = MagicMock(return_value=fake_client)
    task._attach_child_session_game = MagicMock()
    task._enter_game = MagicMock(return_value=True)

    assert task.run() is True
    task._attach_child_session_game.assert_called_once()
    task._enter_game.assert_not_called()


@pytest.mark.parametrize("child_session", [False, True])
def test_start_dependency_tracks_binding_across_stop_restart_and_disconnect(child_session):
    from ok.core.start_controller import StartController

    task, dm, executor, _ = _make_bare_launcher_task(uses_child_session=child_session)
    business = SimpleNamespace(enabled=False, paused=False, name="cook")
    executor.current_task = None
    executor.get_all_tasks = lambda: [task, business]
    executor.start = MagicMock()
    controller = StartController.__new__(StartController)
    controller.start_exe = False
    controller.start_timeout = 180
    controller.resize_to_requested_size = MagicMock()
    controller.check_auto_hdr = MagicMock()
    controller.check_gpu_driver_post_processing = MagicMock()
    queue = []
    controller._mark_task_enabled = lambda item: queue.append(item)
    with (
        patch("ok.core.start_controller.og", SimpleNamespace(executor=executor, device_manager=dm)),
        patch("ok.core.start_controller.communicate"),
    ):
        for _ in range(2):
            queue.clear()
            assert controller.do_start(business)
            assert queue == [business]
        executor.connected.return_value = False
        dm.hwnd_window.exists = False
        queue.clear()
        assert controller.do_start(business)
        assert queue == [task, business]

        from src.tasks.CloseGameTask import CloseGameTask

        close = CloseGameTask.__new__(CloseGameTask)
        close._enabled = False
        task._app = SimpleNamespace(start_controller=controller)
        executor.get_all_tasks = lambda: [task, close, business]
        queue.clear()
        assert controller.do_start(close)
        assert queue == [close]
        queue.clear()
        assert controller.do_start(business)
        assert queue == [task, business]


def test_existing_desktop_game_does_not_wait_for_world_or_change_current_cooking_ui():
    task, _, _, _ = _make_bare_launcher_task()
    task.config["Auto Enter Game After Launch"] = True
    task._find_game_window = MagicMock(return_value={"hwnd": 300})
    task._attach_game_capture = MagicMock()
    task._enter_game = MagicMock(side_effect=AssertionError("已有烹饪界面不能被进游等待阻塞"))
    assert task.run() is True
    task._enter_game.assert_not_called()


def test_new_game_binding_completes_before_separately_queued_entry_and_business_tasks():
    task, _, executor, _ = _make_bare_launcher_task(connected=False)
    task.config["Auto Enter Game After Launch"] = True
    entry = EnterGameTask.__new__(EnterGameTask)
    entry.info_clear = MagicMock()
    business = SimpleNamespace(name="cook")
    executor.lock = Lock()
    executor.onetime_task_queue = [business]
    task.get_task_by_class = MagicMock(return_value=entry)
    task._find_game_window = MagicMock(return_value=None)
    task._launch_target_from_config = MagicMock(return_value=("direct", "test-game.exe", 30))
    task._attach_game_capture = MagicMock()
    task._enter_game = MagicMock(side_effect=AssertionError("绑定任务不能再同步等待进游"))
    with patch("src.tasks.LauncherTask.execute", return_value=True), patch("src.tasks.LauncherTask.communicate"):
        assert task.run()
        assert executor.onetime_task_queue == [entry, business]
        assert task._maybe_enter_game()
        assert executor.onetime_task_queue == [entry, business]
    assert entry.entry_timeout == 180
    assert entry.dependent_tasks == (business,)
    task._enter_game.assert_not_called()


@pytest.mark.parametrize("error", [None, TaskDisabledException("cancelled"), RuntimeError("input failed")])
def test_entry_dependency_completion_failure_and_cancel_are_bounded(error):
    entry = EnterGameTask.__new__(EnterGameTask)
    entry.entry_timeout = 37
    dependency = SimpleNamespace(disable=MagicMock())
    entry.dependent_tasks = (dependency,)
    entry._enter_game = MagicMock(return_value=True, side_effect=error)
    if error is None:
        assert entry.run()
        dependency.disable.assert_not_called()
    else:
        with pytest.raises(type(error), match=str(error)):
            entry.run()
        dependency.disable.assert_called_once()
    entry._enter_game.assert_called_once_with(timeout=37)
    assert entry.entry_timeout is None
    assert entry.dependent_tasks == ()


def test_launcher_task_enter_game_aborts_quickly_when_game_window_disconnects():
    """进游等待期间游戏窗口或子会话断开超过阈值时应迅速退出，且不得经 TaskExecutor.sleep 死锁。"""
    task, dm, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    fake_client = SimpleNamespace(try_call=MagicMock(return_value={"exists": False}))
    dm.child_session_client = MagicMock(return_value=fake_client)
    task.next_frame = MagicMock(return_value=None)
    # 明确禁止断连分支调用可能阻塞在 should_capture()==False 上的 task.sleep
    task.sleep = MagicMock(side_effect=AssertionError("断连分支不得调用 task.sleep"))
    task._pause_aware_wait = MagicMock()

    clock = iter([0.0, 0.1, 0.2, 0.3, 1.5, 1.6, 5.0, 5.1, 5.2])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 10.0))

    with pytest.raises(TaskDisabledException, match="disconnected"):
        task._enter_game(timeout=180.0)
    assert task._pause_aware_wait.call_count >= 1
    task.info_set.assert_any_call("Current Phase", "Game disconnected")
    task.log_error.assert_called_once()


def test_launcher_task_restarts_launch_flow_after_pause_resume_when_game_gone():
    """进游期间用户点击暂停再恢复且游戏已关闭时，应自动重新执行一次完整拉起流程。"""
    task, dm, executor, _ = _make_bare_launcher_task(uses_child_session=True, connected=True)
    task.config["Auto Enter Game After Launch"] = True
    executor.pause_start = 100.0

    # 第一次进入 _enter_game 模拟：暂停恢复后 pause_start 变化，且拿不到帧、子会话游戏已不在
    call_state = {"attempt": 0}
    fake_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def _next_frame():
        if call_state["attempt"] == 1:
            executor.pause_start = 200.0
            return None
        return fake_frame

    fake_client = SimpleNamespace(
        try_call=MagicMock(side_effect=lambda cmd, **_: {"exists": False} if cmd == "window_info" else {"ok": True}),
    )
    dm.child_session_client = MagicMock(return_value=fake_client)
    task.next_frame = MagicMock(side_effect=_next_frame)
    task._is_in_game_world = MagicMock(return_value=True)
    clock = iter([float(i) * 0.2 for i in range(30)])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 10.0))

    def _fake_run_once():
        call_state["attempt"] += 1
        return task._enter_game(timeout=30.0)

    task._run_once = MagicMock(side_effect=_fake_run_once)

    assert task.run() is True
    assert task._run_once.call_count == 2


def test_launcher_task_attach_child_session_game_aborts_when_agent_disconnects():
    """等待子会话游戏窗口期间若子会话代理停止，应快速退出而非卡满超时。"""
    task, dm, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    fake_client = SimpleNamespace(try_call=MagicMock(return_value=None))
    clock = iter([0.0, 0.1, 0.2, 4.5, 4.6])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 10.0))

    with pytest.raises(TaskDisabledException, match="disconnected"):
        task._attach_child_session_game(dm, fake_client, timeout=180.0, require_stable=True)
    task.log_error.assert_called_once()


@pytest.mark.parametrize("child_session", [False, True])
def test_attach_rejects_disconnect_during_first_frame_capture(child_session):
    """窗口已绑定后取首帧期间断开，也不能报告就绪或继续进游。"""
    task, dm, executor, preferred = _make_bare_launcher_task(uses_child_session=child_session)
    task._find_game_window = MagicMock(return_value={"width": 1920, "height": 1080})
    task._pause_aware_wait = MagicMock()
    task._is_game_window_alive = MagicMock(return_value=True)
    task._maybe_enter_game = MagicMock()
    clock = iter(i * 0.1 for i in range(1000))
    task.active_time = MagicMock(side_effect=lambda: next(clock))
    client = SimpleNamespace(
        try_call=MagicMock(
            side_effect=lambda cmd: {"ok": True} if cmd == "front" else {"exists": True, "width": 1920, "height": 1080}
        ),
    )

    def disconnect():
        executor.connected.return_value = False
        task._is_game_window_alive.return_value = False

    executor.method.get_frame.side_effect = disconnect
    controller = SimpleNamespace(check_resolution=MagicMock(return_value=None))
    runtime = SimpleNamespace(app=SimpleNamespace(start_controller=controller))
    with (
        patch("src.tasks.LauncherTask.og", runtime),
        patch("src.tasks.LauncherTask.communicate"),
        pytest.raises(TaskDisabledException, match="disconnected"),
    ):
        if child_session:
            task._attach_child_session_game(dm, client, timeout=20, require_stable=True)
        else:
            task._attach_game_capture(timeout=20, require_stable=True)

    assert preferred["connected"] is False
    task._maybe_enter_game.assert_not_called()
    assert not any(call.args == ("Current Phase", "Game Ready") for call in task.info_set.call_args_list)


def test_first_frame_timeout_is_capture_error_and_keeps_dependencies_from_running():
    task, _, executor, preferred = _make_bare_launcher_task()
    task._find_game_window = MagicMock(return_value={"width": 1920, "height": 1080})
    task._is_game_window_alive = MagicMock(return_value=True)
    task._pause_aware_wait = MagicMock()
    task._maybe_enter_game = MagicMock()
    executor.method.get_frame.return_value = None
    dependency = SimpleNamespace(disable=MagicMock())
    executor.onetime_task_queue = [dependency]
    clock = iter(i * 0.2 for i in range(1000))
    task.active_time = MagicMock(side_effect=lambda: next(clock))
    with patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)), pytest.raises(TaskDisabledException, match="No valid game frame"):
        task.run()
    assert preferred["connected"] is False
    task.info_set.assert_any_call("Current Phase", "Capture failed")
    dependency.disable.assert_called_once()
    task._maybe_enter_game.assert_not_called()


@pytest.mark.parametrize("error", [TaskDisabledException("cancelled"), RuntimeError("input failed")])
def test_launch_failure_cancels_tasks_queued_during_launch(error):
    task, _, executor, _ = _make_bare_launcher_task()
    original = SimpleNamespace(disable=MagicMock())
    later = SimpleNamespace(disable=MagicMock())
    executor.onetime_task_queue = [original]

    def fail():
        executor.onetime_task_queue.append(later)
        raise error

    task._run_once = fail
    with pytest.raises(type(error), match=str(error)):
        task.run()
    original.disable.assert_called_once()
    later.disable.assert_called_once()


@pytest.mark.parametrize("in_child_session", [False, True])
@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (1024, 576), (1280, 800)])
def test_first_frame_is_required_and_validates_actual_capture_size(size, in_child_session):
    task, _, executor, preferred = _make_bare_launcher_task(in_child_session=in_child_session)
    task._find_game_window = MagicMock(return_value={"width": 1920, "height": 1080})
    task._is_game_window_alive = MagicMock(return_value=True)
    task._pause_aware_wait = MagicMock()
    width, height = size
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    executor.method.get_frame.side_effect = [None, frame]
    dependency = SimpleNamespace(disable=MagicMock())
    executor.onetime_task_queue = [dependency]
    with (
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
        patch("src.tasks.LauncherTask.communicate"),
        patch("ok.task.TaskExecutor.communicate"),
    ):
        if size in ((1920, 1080), (1280, 720)):
            assert task.run()
            assert preferred["resolution"] == f"{width}x{height}"
            dependency.disable.assert_not_called()
        else:
            with pytest.raises(TaskDisabledException, match="resolution"):
                task.run()
            assert preferred["connected"] is False
            dependency.disable.assert_called_once()
    assert executor.method.get_frame.call_count == 2


def test_attach_rechecks_connection_after_frame_validation():
    task, _, _, preferred = _make_bare_launcher_task()
    task._find_game_window = MagicMock(return_value={"width": 1920, "height": 1080})
    task._is_game_window_alive = MagicMock(side_effect=[True, False])
    with (
        patch("src.tasks.LauncherTask.og", SimpleNamespace(app=None)),
        pytest.raises(TaskDisabledException, match="disconnected"),
    ):
        task.run()
    assert preferred["connected"] is False


def test_launcher_task_drive_child_session_launcher_aborts_when_agent_disconnects():
    """等待子会话启动器窗口期间若子会话代理停止，应快速退出并恢复追踪游戏配置。"""
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    configured: list[dict] = []

    def _try_call(cmd, **kwargs):
        if cmd == "configure":
            configured.append(dict(kwargs["window"]))
            return {"ok": True}
        return None

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=lambda cmd, **kw: {"ok": True}),
        try_call=MagicMock(side_effect=_try_call),
    )
    clock = iter([0.0, 0.1, 0.2, 4.5, 4.6])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 10.0))

    with pytest.raises(TaskDisabledException, match="disconnected"):
        task._drive_child_session_launcher(fake_client, timeout=180.0)
    task.log_error.assert_called_once()
    assert configured and configured[-1]["exe"] == [GAME_EXE]


def test_child_session_launcher_fallback_click_when_ocr_finds_no_button():
    """OCR 长时间识别不到「开始游戏」时，按 HoYoPlay 右下角典型按钮位置补位点击。"""
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    task.ocr = MagicMock(return_value=[])
    task._agent_has_game_window = MagicMock(return_value=False)
    task.loop = lambda **kwargs: iter([None])

# 第一阶段找到窗口后进入驱动阶段；此处只模拟驱动阶段的时钟推进。
    # 时间线：start_at=0.5，ocr_stall_since=1.5，第一帧 now=13.5 时超过 12s 触发补位点击。
    clock = iter([0.5, 1.0, 1.5, 2.0, 12.0, 13.5, 14.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 14.0))

    clicked: list[dict] = []
    state = {"clicked": False}

    def _call(cmd, **kwargs):
        if cmd == "configure":
            return {"ok": True}
        if cmd == "window_info":
            # 点击后启动器窗口消失（游戏开始加载）—— clean return
            return {"exists": not state["clicked"], "width": 1280, "height": 720}
        if cmd == "front":
            return {"ok": True}
        if cmd == "click":
            clicked.append(dict(kwargs))
            state["clicked"] = True
            return {"ok": True}
        if cmd == "top_windows":
            return {"windows": []}
        return {"ok": True}

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=_call),
        try_call=MagicMock(side_effect=_call),
        frame=MagicMock(return_value=np.zeros((720, 1280, 3), dtype=np.uint8)),
    )
    task._drive_child_session_launcher(fake_client, timeout=19.0)
    assert clicked, "фолбэк-клик должен был сработать после 12s OCR-стагнации"
    # 1280*0.80=1024, 720*0.88=634 (после округления)
    assert clicked[0]["x"] == 1024 and clicked[0]["y"] == 634


def test_child_session_launcher_fallback_click_when_frame_unavailable():
    """启动器窗口存在但子会话抓帧为 None 时，超时后按默认位置补位点击，而不是永远等画面。"""
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    task._agent_has_game_window = MagicMock(return_value=False)
    task.loop = lambda **kwargs: iter([None])
    clock = iter([0.0, 0.5, 1.0, 1.5, 9.5, 10.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 10.0))

    clicked: list[dict] = []
    state = {"clicked": False}

    def _call(cmd, **kwargs):
        if cmd == "configure":
            return {"ok": True}
        if cmd == "window_info":
            return {"exists": not state["clicked"], "width": 1280, "height": 720}
        if cmd == "front":
            return {"ok": True}
        if cmd == "click":
            clicked.append(dict(kwargs))
            state["clicked"] = True
            return {"ok": True}
        if cmd == "top_windows":
            return {"windows": []}
        return {"ok": True}

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=_call),
        try_call=MagicMock(side_effect=_call),
        frame=MagicMock(return_value=None),
    )
    task._drive_child_session_launcher(fake_client, timeout=20.0)
    assert clicked, "补位-клик должен сработать после 8s без кадров"
    assert clicked[0]["x"] == 1024 and clicked[0]["y"] == 634


def test_child_session_launcher_warns_about_consent_dialog_instead_of_silent_wait():
    """HoYoPlay 弹权限提升 consent 时主窗口不出现；脚本应提示用户确认而不是静默超时。"""
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    task.loop = lambda **kwargs: iter([None] * 4)

    def _call(cmd, **kwargs):
        if cmd == "configure":
            return {"ok": True}
        if cmd == "top_windows":
            return {"windows": [{"class": "$$$Secure UAP Dummy Window Class For Interim Dialog", "title": "HoYoPlay is requesting your permission"}]}
        if cmd == "window_info":
            return {"exists": False, "width": 0, "height": 0}
        return {"ok": True}

    fake_client = SimpleNamespace(call=MagicMock(side_effect=_call), try_call=MagicMock(side_effect=_call))
    # 第一阶段结束（loop 耗尽）仍找不到窗口 -> 超时中止
    with pytest.raises(TaskDisabledException, match="Timed out"):
        task._drive_child_session_launcher(fake_client, timeout=10.0)
    # 应提示确认 consent（不要求具体次数，只要提示过即可）
    consent_msg = "confirm the consent dialog"
    assert any(consent_msg in str(c.args) for c in task.log_info.call_args_list)


def test_child_session_launcher_accepts_smaller_launcher_window():
    """子会话内 HoYoPlay 启动器窗口尺寸可低于桌面阈值（320px 起），不应因此找不到窗口。"""
    task, _, _, _ = _make_bare_launcher_task(uses_child_session=True, connected=False)
    task._pause_aware_wait = MagicMock()
    task.ocr = MagicMock(return_value=[])
    task.loop = lambda **kwargs: iter([None])
    clock = iter([0.5, 1.0, 1.5, 2.0, 12.0, 13.5, 14.0])
    task.active_time = MagicMock(side_effect=lambda: next(clock, 14.0))
    state = {"clicked": False}

    def _call(cmd, **kwargs):
        if cmd == "configure":
            return {"ok": True}
        if cmd == "window_info":
            return {"exists": not state["clicked"], "width": 400, "height": 300}
        if cmd == "front":
            return {"ok": True}
        if cmd == "click":
            state["clicked"] = True
            return {"ok": True}
        if cmd == "top_windows":
            return {"windows": []}
        return {"ok": True}

    fake_client = SimpleNamespace(
        call=MagicMock(side_effect=_call),
        try_call=MagicMock(side_effect=_call),
        frame=MagicMock(return_value=np.zeros((300, 400, 3), dtype=np.uint8)),
    )
    task._drive_child_session_launcher(fake_client, timeout=15.0)
    # 窗口尺寸 400x300 低于桌面阈值，但高于子会话阈值：能找到窗口并完成驱动（点击后窗口消失即 clean return）
    assert state["clicked"] is True


def test_world_hud_split_templates_match_positive_and_reject_negative_fixtures():
    root = Path(__file__).resolve().parent.parent
    template_dir = root / "assets" / "templates"
    ok_templates_dir = root / "ok_templates"
    assert template_dir.is_dir()

    fs = FeatureSet(False, None, 0.002, 0.002, default_threshold=0.78, template_folder=str(template_dir))

    for pos_name in ("world_hud_1.png", "world_hud_2.png", "world_hud_sky_bg.png"):
        pos_frame = cv2.imread(str(ok_templates_dir / pos_name))
        assert pos_frame is not None
        for feat in WORLD_HUD_FEATURES:
            boxes = fs.find_feature(pos_frame, feat, threshold=0.78)
            assert len(boxes) == 1, f"{pos_name} 应唯一命中 {feat}"

    for neg_name in ("title_screen.png", "loading_screen.png"):
        neg_frame = cv2.imread(str(ok_templates_dir / neg_name))
        assert neg_frame is not None
        for feat in WORLD_HUD_FEATURES:
            boxes = fs.find_feature(neg_frame, feat, threshold=0.78)
            assert boxes == [], f"{neg_name} 不应误命中 {feat}"
