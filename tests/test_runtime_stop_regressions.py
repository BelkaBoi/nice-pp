"""停止、捕获断连及三模式输入释放的故障回归。"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.runtime.pp_runtime import PPInputAdapter, PPRuntime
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
