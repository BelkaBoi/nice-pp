"""停止、捕获断连及三模式输入释放的故障回归。"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ok import TaskDisabledException

from src.runtime.pp_runtime import PPInputAdapter, PPRuntime
from src.tasks import _coastal_fishing_engine as engine_module
from src.tasks._coastal_fishing_engine import CoastalFishingEngine
from src.tasks.BasePPTask import BasePPTask
from src.vision.fishing_vision import set_left_hold


def test_background_capture_does_not_wait_for_focus_or_release_held_input():
    task = SimpleNamespace(
        requires_foreground_input=True, _held_input_keys={"w"},
        executor=SimpleNamespace(device_manager=None),
        next_frame=MagicMock(return_value=np.full((720, 1280, 3), 120, dtype=np.uint8)),
        wait_for_input_ready=MagicMock(side_effect=AssertionError("后台截帧不能等待前台")),
    )
    frame = PPRuntime(task).capture()
    assert frame.shape == (720, 1280, 3)
    assert np.all(frame == 120)
    assert task._held_input_keys == {"w"}


def test_stopped_adapter_never_starts_another_hold():
    task = SimpleNamespace(enabled=False, paused=False, executor=None, mouse_down_action=MagicMock())
    adapter = PPInputAdapter(task)
    assert adapter.mouse_down(0) is False
    task.mouse_down_action.assert_not_called()


def test_missing_or_minimized_desktop_is_not_a_live_capture():
    task = SimpleNamespace(is_child_session_mode=False, _hwnd_adapter=lambda: None)
    adapter = PPInputAdapter(task)
    assert not adapter.window_alive()
    assert not adapter.foreground()
    task._hwnd_adapter = lambda: SimpleNamespace(hwnd=123, exists=True)
    with patch("src.interaction.window._user32") as system:
        system.IsIconic.return_value = 1
        assert adapter.minimized()
        assert not adapter.capturable()
        system.IsIconic.return_value = 0
        assert adapter.capturable()


def test_remote_capture_never_probes_a_host_handle():
    remote = SimpleNamespace(hwnd=0, is_child_session=True, exists=True)
    task = SimpleNamespace(is_child_session_mode=True, _hwnd_adapter=lambda: remote)
    adapter = PPInputAdapter(task)
    with patch("src.interaction.window._user32") as system:
        assert adapter.capturable()
        assert adapter.foreground()
        remote.exists = False
        assert not adapter.foreground()
        assert not adapter.capturable()
        assert not system.mock_calls


def test_mouse_dialogue_override_is_distinct_from_walking_left():
    task = SimpleNamespace(
        enabled=True, paused=False, executor=None,         game_key=lambda name: {"Left": "a"}[name],
        normalize_key_name=BasePPTask.normalize_key_name, click_mouse_button=MagicMock(return_value=True),
        send_raw_key=MagicMock(return_value=True),
    )
    runtime = PPRuntime(task, skip_key_override="left")
    assert runtime.press_key("skip", post_delay=0)
    task.click_mouse_button.assert_called_once_with("left", down_time=0.05, after_sleep=0)
    task.send_raw_key.assert_not_called()
    assert runtime.press_key("left")
    assert task.send_raw_key.call_args.args == ("a",)


def test_cancelling_a_queued_task_does_not_release_running_tasks_inputs():
    task = BasePPTask.__new__(BasePPTask)
    task._held_input_keys = set()
    task._held_input_buttons = set()
    interaction = SimpleNamespace(release_all=MagicMock())
    task._executor = SimpleNamespace(interaction=interaction, current_task=object())
    with patch("ok.BaseTask.disable"):
        task.disable()
    interaction.release_all.assert_not_called()


@pytest.mark.parametrize(("method", "args"), [
    ("click", (10, 20)), ("press_key", ("interact",)), ("move", (10, 20)),
    ("swipe", (10, 20, 30, 40)), ("scroll", (10, 20)),
    ("input_text", ("example",)), ("move_camera", (10, 20)), ("hold_key", ("forward", 0)),
])
def test_stopped_runtime_rejects_new_actions(method, args):
    runtime = PPRuntime(SimpleNamespace(enabled=False, paused=False, executor=None))
    assert getattr(runtime, method)(*args) is False


def test_reel_hold_reports_rejected_input():
    adapter = SimpleNamespace(
        foreground=lambda: True,
        buttons=set(),
        mouse_down=MagicMock(return_value=False),
    )
    assert set_left_hold(adapter, True) is False


@pytest.mark.parametrize("stop_on_bad_frame", [False, True])
def test_disconnected_capture_does_not_read_blocking_or_stale_frame(stop_on_bad_frame):
    class DisconnectedTask:
        executor = SimpleNamespace(device_manager=None, can_capture=lambda: False)

        @property
        def frame(self):
            raise AssertionError("不能读取会阻塞或包含旧场景的缓存帧")

    runtime = PPRuntime(DisconnectedTask())
    if stop_on_bad_frame:
        with pytest.raises(RuntimeError, match="No valid game frame captured"):
            runtime.capture()
    else:
        assert not runtime.capture(stop_on_bad_frame=False).any()


@pytest.mark.parametrize("child_session", [False, True])
def test_release_tracked_holds_without_backend_release_all(child_session):
    interaction = SimpleNamespace(
        mouse_down=MagicMock(), mouse_up=MagicMock(),
        send_key_down=MagicMock(), send_key_up=MagicMock(),
        hwnd_window=SimpleNamespace(is_child_session=child_session),
    )
    class Task(BasePPTask):
        executor = None

    task = Task.__new__(Task)
    task._held_input_keys = set()
    task._held_input_buttons = set()
    task.executor = SimpleNamespace(interaction=interaction, device_manager=SimpleNamespace(in_child_session=True))
    task.send_key_down = MagicMock()
    task.send_key_up = MagicMock()
    task.mouse_down_action(key="left")
    task.key_down_action("w")
    task.release_all_inputs()
    interaction.mouse_up.assert_called_once_with(key="left")
    interaction.send_key_up.assert_called_once_with("w")
    task.release_all_inputs()
    assert interaction.mouse_up.call_count == 1
    assert interaction.send_key_up.call_count == 1


def test_capture_retry_recovers_from_transient_frame_loss():
    frame = np.full((720, 1280, 3), 120, np.uint8)
    runtime = MagicMock(stopped=False)
    runtime.capture.side_effect = [RuntimeError("未获取到有效游戏画面"), np.zeros((720, 1280, 3), np.uint8), frame]
    engine = CoastalFishingEngine()
    releases = []
    got = engine._capture_bounded(runtime, on_first_failure=lambda: releases.append(True))
    assert got is frame
    assert releases == [True]
    assert engine._capture_lost is False


def test_capture_retry_exhaustion_is_recorded_as_lost():
    runtime = MagicMock(stopped=False)
    runtime.capture.side_effect = RuntimeError("未获取到有效游戏画面")
    engine = CoastalFishingEngine()
    assert engine._capture_bounded(runtime) is None
    assert engine._capture_lost is True
    assert runtime.sleep.call_count >= 2


def test_persistent_capture_loss_stops_patrol_and_releases_input(monkeypatch):
    frame = np.full((720, 1280, 3), 120, np.uint8)
    runtime = MagicMock(stopped=False)
    calls = [0]

    def capture(*_a, **_kw):
        calls[0] += 1
        if calls[0] > 30:
            raise RuntimeError("未获取到有效游戏画面")
        return frame

    runtime.capture.side_effect = capture
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w", "right": "d", "left": "a", "backward": "s"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda *a, **k: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda *a, **k: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "detect_incoming_call_popup", lambda _f: None)
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **k: mask)
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *a, **k: np.zeros((720, 1280), np.uint8))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *a, **k: "right")
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *a, **k: (
        np.zeros((720, 1280), np.uint8), np.zeros((720, 1280), np.uint8),
    ))
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda *a, **k: SimpleNamespace(detected=False))
    monkeypatch.setattr(engine_module, "analyze_pier_obstacle", lambda *a, **k: SimpleNamespace(detected=False))
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *a, **k: SimpleNamespace(
        ocean_ratio=0.2, steer_err_x=0.0, has_ahead_coast=True, front_ocean_ratio=0.05,
        inland_ocean_ratio=0.02,
    ))
    engine = CoastalFishingEngine()
    engine._prepare_start_location = MagicMock(return_value=True)
    engine._pitch_to_top_down = MagicMock()
    assert engine.execute(runtime, {"patrol_only": True, "patrol_profile": "v0118"}) is False
    assert "valid game frame" in engine.last_stop_reason
    assert engine._capture_lost is True
    adapter.release.assert_called_once()


class _TrackerRecorder:
    """离线统计记录器：捕获终态与结束原因，不写任何真实文件。"""

    last_finish: dict | None = None

    def __init__(self, *args, **kwargs) -> None:
        self.fish_rarity: dict[str, str] = {}

    def sync(self, **kwargs) -> None:
        return None

    def flush(self, **kwargs) -> None:
        return None

    def finish(self, **kwargs) -> None:
        type(self).last_finish = dict(kwargs)

    def note_catch_rarity(self, *args, **kwargs) -> None:
        return None

    def note_catch_radiant(self, *args, **kwargs) -> None:
        return None


def _coastal_runtime(frame):
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    runtime.find_text.return_value = None
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w", "right": "d", "left": "a", "backward": "s", "jump": "space"}
    return runtime, adapter


def _stub_patrol_scene(monkeypatch, lost_coast: bool):
    frame = np.full((720, 1280, 3), 120, np.uint8)
    runtime, _adapter = _coastal_runtime(frame)
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 800:] = 255
    monkeypatch.setattr(engine_module, "FishingVision", lambda *a, **k: SimpleNamespace(
        bite_ready=True, reticle_ready=True, tool_tab_ready=False, rod_action_ready=False, ready=True,
    ))
    monkeypatch.setattr(engine_module, "CoastalVision", lambda *a, **k: SimpleNamespace(reticle_ready=True))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda *a, **k: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "FoodVision", lambda *a, **k: SimpleNamespace(ready=False))
    monkeypatch.setattr(engine_module, "ensure_fishing_rod_equipped", lambda *a, **k: True)
    monkeypatch.setattr(engine_module, "detect_incoming_call_popup", lambda _f: None)
    monkeypatch.setattr(engine_module, "detect_fish_shadows", lambda *a, **k: [])
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *a, **k: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *a, **k: (
        np.zeros_like(ocean) if lost_coast else ocean, np.zeros_like(ocean),
    ))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **k: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *a, **k: "right")
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda *a, **k: SimpleNamespace(detected=False))
    monkeypatch.setattr(engine_module, "analyze_pier_obstacle", lambda *a, **k: SimpleNamespace(
        detected=False, total_px=0, blocking_center=False, pier_top_y=None, pier_bottom_y=None,
        pier_left_x=None, pier_right_x=None, ahead_px=0, near_feet_px=0,
    ))
    coast = SimpleNamespace(
        ocean_ratio=0.0 if lost_coast else 0.2,
        steer_err_x=0.0,
        has_ahead_coast=True,
        front_ocean_ratio=0.05,
        inland_ocean_ratio=0.02,
    )
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *a, **k: coast)
    monkeypatch.setattr(engine_module, "plan_coastal_contour_2d", lambda *a, **k: None)
    monkeypatch.setattr(engine_module, "coastal_scene_motion", lambda *a, **k: 9.0)
    monkeypatch.setattr(engine_module, "extract_shore_features", lambda *a, **k: SimpleNamespace(
        keypoints=(), descriptors=None,
    ))
    monkeypatch.setattr(engine_module, "match_shore_progress", lambda *a, **k: (False, 0, 0.0, 0.0, 0.0))
    engine = CoastalFishingEngine()
    engine._prepare_start_location = MagicMock(return_value=True)
    engine._pitch_to_top_down = MagicMock()
    engine._reacquire_lost_coast = MagicMock(return_value=(None, False))
    return frame, runtime, engine


def test_lost_coast_abort_is_reported_failed_not_completed(monkeypatch):
    _frame, runtime, engine = _stub_patrol_scene(monkeypatch, lost_coast=True)
    monkeypatch.setattr(engine_module, "FishingSessionTracker", _TrackerRecorder)
    _TrackerRecorder.last_finish = None
    assert engine.execute(runtime, {"patrol_profile": "contour_2d_walk", "max_catches": 0}) is False
    assert "Drifted far from the coast" in engine.last_stop_reason
    assert _TrackerRecorder.last_finish is not None
    assert _TrackerRecorder.last_finish["status"] == "failed"
    assert "Drifted far from the coast" in _TrackerRecorder.last_finish["stop_reason"]
    runtime._foreground_input.return_value.release.assert_called_once()


def test_bag_full_stop_is_reported_stopped_and_keeps_success(monkeypatch):
    _frame, runtime, engine = _stub_patrol_scene(monkeypatch, lost_coast=False)
    monkeypatch.setattr(engine_module, "FishingSessionTracker", _TrackerRecorder)
    _TrackerRecorder.last_finish = None
    runtime.find_text.return_value = SimpleNamespace(center=(640, 40))
    assert engine.execute(runtime, {"patrol_profile": "contour_2d_walk", "max_catches": 0}) is True
    assert _TrackerRecorder.last_finish["status"] == "stopped"
    assert "Backpack full" in _TrackerRecorder.last_finish["stop_reason"]
    runtime._foreground_input.return_value.release.assert_called_once()


def test_stats_finish_failure_still_releases_input(monkeypatch):
    _frame, runtime, engine = _stub_patrol_scene(monkeypatch, lost_coast=True)

    class _BrokenTracker(_TrackerRecorder):
        def finish(self, **kwargs) -> None:
            raise OSError("磁盘只读")

    monkeypatch.setattr(engine_module, "FishingSessionTracker", _BrokenTracker)
    assert engine.execute(runtime, {"patrol_profile": "contour_2d_walk", "max_catches": 0}) is False
    runtime._foreground_input.return_value.release.assert_called_once()
    assert any("Failed to finalize fishing stats" in str(call) for call in runtime.log.call_args_list)


def test_window_disconnect_is_reported_and_input_released(monkeypatch):
    runtime = MagicMock(stopped=False)
    runtime.capture.side_effect = TaskDisabledException("游戏窗口已断开")
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w"}
    engine = CoastalFishingEngine()
    engine._prepare_start_location = MagicMock(return_value=True)
    monkeypatch.setattr(engine_module, "FishingVision", lambda *a, **k: SimpleNamespace(tool_tab_ready=False))
    assert engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"}) is False
    assert "window" in engine.last_stop_reason.lower()
    adapter.release.assert_called_once()


def test_user_cancel_keeps_framework_cancellation_and_stopped_stats(monkeypatch):
    frame, runtime, engine = _stub_patrol_scene(monkeypatch, lost_coast=False)
    monkeypatch.setattr(engine_module, "FishingSessionTracker", _TrackerRecorder)
    _TrackerRecorder.last_finish = None
    adapter = runtime._foreground_input.return_value
    captured = {"count": 0}

    def _cancel_mid_patrol(*_args, **_kwargs):
        captured["count"] += 1
        if captured["count"] > 3:
            runtime.stopped = True
            raise TaskDisabledException("用户停止")
        return frame

    runtime.capture.side_effect = _cancel_mid_patrol

    with pytest.raises(TaskDisabledException, match="用户停止"):
        engine.execute(runtime, {"patrol_profile": "contour_2d_walk", "max_catches": 0})

    assert captured["count"] > 3
    assert _TrackerRecorder.last_finish["status"] == "stopped"
    assert _TrackerRecorder.last_finish["stop_reason"] == "Manual stop"
    adapter.release.assert_called_once()


def test_rejected_patrol_forward_input_stops_without_claiming_progress(monkeypatch):
    frame = np.full((720, 1280, 3), 120, np.uint8)
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w", "right": "d", "left": "a", "backward": "s"}
    adapter._down.return_value = False
    monkeypatch.setattr(engine_module, "FishingVision", lambda *a, **k: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda *a, **k: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "detect_incoming_call_popup", lambda _f: None)
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **k: mask)
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *a, **k: np.zeros((720, 1280), np.uint8))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *a, **k: "right")
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *a, **k: (
        np.zeros((720, 1280), np.uint8), np.zeros((720, 1280), np.uint8),
    ))
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda *a, **k: SimpleNamespace(detected=False))
    monkeypatch.setattr(engine_module, "analyze_pier_obstacle", lambda *a, **k: SimpleNamespace(detected=False))
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *a, **k: SimpleNamespace(
        ocean_ratio=0.2, steer_err_x=0.0, has_ahead_coast=True, front_ocean_ratio=0.05,
        inland_ocean_ratio=0.02,
    ))
    engine = CoastalFishingEngine()
    engine._prepare_start_location = MagicMock(return_value=True)
    engine._pitch_to_top_down = MagicMock()
    assert engine.execute(runtime, {"patrol_only": True, "patrol_profile": "v0118"}) is False
    assert "rejected" in engine.last_stop_reason
    adapter.release.assert_called_once()
