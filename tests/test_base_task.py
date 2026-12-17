"""BasePPTask 三模式后台路由与暂停感知 loop() 单元测试。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.tasks.BasePPTask import BasePPTask


class _FakeChildSessionInteraction:
    pass


class _ForegroundTask(BasePPTask):
    requires_foreground_input = True

    def run(self) -> bool:
        return True


class _NormalTask(BasePPTask):
    def run(self) -> bool:
        return True


# 模拟 ok-script 的 ChildSessionInteraction 类名以便验证运行模式识别
_FakeChildSessionInteraction.__name__ = "ChildSessionInteraction"


def _make_bare_task(*, interaction=None, hwnd_window=None, in_child_session: bool = False) -> BasePPTask:
    task = BasePPTask.__new__(BasePPTask)
    dm = SimpleNamespace(in_child_session=in_child_session, hwnd_window=hwnd_window)
    task._executor = SimpleNamespace(interaction=interaction, device_manager=dm)
    task._held_input_keys = set()
    task._held_input_buttons = set()
    task._active_time_paused_total = 0.0
    task.info_set = MagicMock()
    task.sleep = MagicMock()
    task.send_key = MagicMock()
    task.next_frame = MagicMock(return_value="frame")
    task.get_global_config = MagicMock(return_value={"Phone": "esc", "Interact": "f"})
    return task


def test_runtime_mode_detects_all_three_modes():
    cs_window = SimpleNamespace(is_child_session=True, bring_to_front=MagicMock(return_value=True))
    t_host = _make_bare_task(interaction=_FakeChildSessionInteraction(), hwnd_window=cs_window)
    assert t_host.runtime_mode == "child_session_host"
    assert t_host.is_child_session_mode is True

    t_internal = _make_bare_task(interaction=SimpleNamespace(), in_child_session=True)
    assert t_internal.runtime_mode == "child_session_internal"
    assert t_internal.is_child_session_mode is True

    t_desktop = _make_bare_task(interaction=SimpleNamespace(foreground_keyboard=True))
    assert t_desktop.runtime_mode == "desktop_background"
    assert t_desktop.is_child_session_mode is False


def test_child_session_selection_applies_before_window_binding():
    stale = SimpleNamespace(hwnd=123, exists=True, bring_to_front=MagicMock(return_value=True))
    task = _make_bare_task(hwnd_window=stale)
    task._executor.device_manager.uses_child_session = lambda: True
    assert task.runtime_mode == "child_session_host"
    assert task.ensure_foreground() is False
    stale.bring_to_front.assert_not_called()


def test_failed_drag_skips_settle_delay():
    interaction = SimpleNamespace(swipe=MagicMock(return_value=False))
    task = _make_bare_task(interaction=interaction)
    task.frame_size = lambda: (1280, 720)
    assert not task.swipe_720p(20, 30, 100, 110, after_sleep=0.3)
    task.sleep.assert_not_called()


def test_failed_registered_task_stops_before_framework_success_and_exit():
    from ok import TaskDisabledException

    class UnfinishedTask(BasePPTask):
        def run(self) -> bool:
            return False

    task = UnfinishedTask.__new__(UnfinishedTask)
    task._executor = SimpleNamespace(current_task=task, onetime_tasks=[task])
    with pytest.raises(TaskDisabledException):
        task.run()
    task._executor.onetime_tasks = []
    assert task.run() is False
    task._executor.onetime_tasks = [task]
    task._executor.current_task = object()
    assert task.run() is False


def test_normal_task_cannot_end_another_tasks_foreground_scope():
    interaction = SimpleNamespace(end_foreground_scope=MagicMock())
    task = _NormalTask.__new__(_NormalTask)
    task._executor = SimpleNamespace(interaction=interaction, current_task=object())
    task.run()
    task.on_destroy()
    interaction.end_foreground_scope.assert_not_called()


def test_disabling_queued_foreground_task_keeps_current_owner():
    from unittest.mock import patch

    interaction = SimpleNamespace(end_foreground_scope=MagicMock())
    task = _ForegroundTask.__new__(_ForegroundTask)
    task._executor = SimpleNamespace(interaction=interaction, current_task=object())
    task._held_input_buttons = set()
    task._held_input_keys = set()
    with patch("ok.BaseTask.disable"):
        task.disable()
    interaction.end_foreground_scope.assert_not_called()


def test_click_rejection_reaches_runtime_without_success_delay():
    from src.runtime.pp_runtime import PPRuntime

    interaction = SimpleNamespace(foreground_keyboard=True, click=MagicMock(return_value=False))
    task = _make_bare_task(interaction=interaction)
    task.frame_size = lambda: (1280, 720)
    assert PPRuntime(task).click(200, 300, post_delay=0.3) is False
    interaction.click.assert_called_once()
    task.sleep.assert_not_called()


def test_failed_child_alt_press_must_not_fall_through_to_plain_click():
    interaction = SimpleNamespace(click=MagicMock())
    task = _make_bare_task(interaction=interaction, in_child_session=True)
    task.frame_size = lambda: (1280, 720)
    task.key_down_action = MagicMock(return_value=False)
    assert not task.click_720p(200, 300, hold_alt=True)
    interaction.click.assert_not_called()


def test_foreground_task_scope_wraps_actual_run_entry():
    task = _ForegroundTask.__new__(_ForegroundTask)
    task.begin_foreground_scope = MagicMock(return_value=True)
    task.end_foreground_scope = MagicMock()
    assert task.run() is True
    task.begin_foreground_scope.assert_called_once_with()
    task.end_foreground_scope.assert_called_once_with()


def test_only_foreground_tasks_open_scope_on_desktop():
    interaction = SimpleNamespace(
        begin_foreground_scope=MagicMock(return_value=True),
        end_foreground_scope=MagicMock(),
    )
    executor = SimpleNamespace(interaction=interaction, device_manager=SimpleNamespace(in_child_session=False))

    normal = _NormalTask.__new__(_NormalTask)
    normal._executor = executor
    assert normal.begin_foreground_scope() is False
    interaction.begin_foreground_scope.assert_not_called()

    foreground = _ForegroundTask.__new__(_ForegroundTask)
    foreground._executor = executor
    assert foreground.begin_foreground_scope() is True
    interaction.begin_foreground_scope.assert_called_once_with(restore_focus=True)
    foreground.end_foreground_scope()
    interaction.end_foreground_scope.assert_called_once_with()


def test_press_routes_differently_for_child_session_and_desktop():
    # 桌面后台模式：走 PPInteraction 扩展参数（restore_focus / foreground）
    pp_inter = SimpleNamespace(foreground_keyboard=True, send_key=MagicMock(return_value=True))
    t_desktop = _make_bare_task(interaction=pp_inter)
    t_desktop.press("Phone", down_time=0.06, after_sleep=0.1, restore_focus=True, foreground=False)
    pp_inter.send_key.assert_called_once_with("esc", down_time=0.06, foreground=False, restore_focus=True)
    t_desktop.sleep.assert_called_once_with(0.1)
    t_desktop.send_key.assert_not_called()

    # ChildSession 宿主模式：直接走 BaseTask.send_key，不触发宿主切焦恢复
    cs_window = SimpleNamespace(is_child_session=True)
    t_cs = _make_bare_task(interaction=_FakeChildSessionInteraction(), hwnd_window=cs_window)
    t_cs.press("Interact", down_time=0.05, after_sleep=0.2)
    t_cs.send_key.assert_called_once_with("f", down_time=0.05, after_sleep=0.2)


def test_move_mouse_relative_supports_pp_child_session_and_pynput():
    # 1. PPInteraction: move_mouse_relative
    pp_inter = SimpleNamespace(move_mouse_relative=MagicMock(return_value=True))
    t_pp = _make_bare_task(interaction=pp_inter)
    assert t_pp.move_mouse_relative(50, -20, steps=4, delay=0.01) is True
    pp_inter.move_mouse_relative.assert_called_once_with(50, -20, steps=4, delay=0.01)

    # 2. ChildSessionInteraction: move_relative 分步拆分
    moves = []
    cs_inter = _FakeChildSessionInteraction()
    cs_inter.move_relative = lambda dx, dy: moves.append((dx, dy))
    t_cs = _make_bare_task(interaction=cs_inter, hwnd_window=SimpleNamespace(is_child_session=True))
    assert t_cs.move_mouse_relative(11, -5, steps=3, delay=0.005) is True
    assert sum(dx for dx, _ in moves) == 11
    assert sum(dy for _, dy in moves) == -5
    assert len(moves) == 3

    # 子会话内部的当前交互实现提供相对位移能力。
    pynput_inter = SimpleNamespace(move_relative=MagicMock(return_value=True))
    t_pynput = _make_bare_task(interaction=pynput_inter, in_child_session=True)
    assert t_pynput.move_mouse_relative(30, 15, steps=1) is True
    pynput_inter.move_relative.assert_called_once_with(30, 15)


def test_ensure_foreground_uses_hwnd_adapter_in_child_session():
    cs_window = SimpleNamespace(is_child_session=True, bring_to_front=MagicMock(return_value=True))
    t_cs = _make_bare_task(interaction=_FakeChildSessionInteraction(), hwnd_window=cs_window)
    assert t_cs.ensure_foreground() is True
    cs_window.bring_to_front.assert_called_once()


def test_loop_is_pause_aware_and_handles_timeout_policies():
    # 模拟 active_time：前三次在超时内，第四次到达超时边界
    ticks = iter([0.0, 0.2, 0.5, 1.0])
    task = _make_bare_task()
    task.active_time = MagicMock(side_effect=lambda: next(ticks))

    seen = []
    with pytest.raises(TimeoutError):
        seen.extend(task.loop(time_out=1.0))
    assert seen == ["frame", "frame"]

    # raise_if_time_out=False 正常退出且 yield_frame=False 不取帧
    ticks2 = iter([0.0, 0.4, 1.2])
    task2 = _make_bare_task()
    task2.active_time = MagicMock(side_effect=lambda: next(ticks2))
    out = list(task2.loop(time_out=1.0, yield_frame=False, raise_if_time_out=False))
    assert out == [None]
    task2.next_frame.assert_not_called()


def test_active_time_excludes_task_and_executor_pause():
    task = _make_bare_task()
    task._active_time_paused_total = 0.0
    task._seen_executor_pause_start = None
    task._task_pause_started_at = None
    task._executor.paused = False
    task._executor.pause_start = 100.0

    # 基线时刻 monotonic=10.0，随后任务暂停 5 秒期间活跃时间保持冻结
    from unittest.mock import patch

    with patch("src.tasks.BasePPTask.time.monotonic", return_value=10.0):
        t0 = task.active_time()
        task._task_pause_started_at = 10.0

    with patch("src.tasks.BasePPTask.time.monotonic", return_value=15.0):
        t_paused = task.active_time()

    assert t_paused == pytest.approx(t0)


def test_active_time_advances_in_mcp_exclusive_mode_even_when_executor_paused():
    """回归验证：Headless MCP 独占执行期间 executor.paused=True，但 active_time 必须正常推进。"""
    from unittest.mock import patch

    task = _make_bare_task()
    task._active_time_paused_total = 0.0
    task._seen_executor_pause_start = None
    task._task_pause_started_at = None
    task._executor.paused = True
    task._executor.pause_start = 100.0
    task._executor.exclusive_owner = "mcp:run-1"

    with (
        patch("src.tasks.BasePPTask.time.monotonic", side_effect=[10.0, 12.5]),
        patch("src.tasks.BasePPTask.time.time", side_effect=[101.0, 103.5]),
    ):
        t0 = task.active_time()
        t1 = task.active_time()

    assert t1 - t0 == pytest.approx(2.5)


def test_background_sleep_keeps_holds_and_advances_time():
    from unittest.mock import patch

    clock = [10.0]
    interaction = SimpleNamespace(
        input_ready=MagicMock(return_value=False), foreground_keyboard=False,
        release_all=MagicMock(), send_key_down=MagicMock(return_value=True), mouse_down=MagicMock(),
    )
    task = _make_bare_task(interaction=interaction, hwnd_window=SimpleNamespace(exists=True))
    task._held_input_keys = {"w"}
    task._held_input_buttons = {"left"}
    task.requires_foreground_input = True

    def wait(_seconds):
        clock[0] += _seconds

    task._executor.sleep = wait
    with patch("src.tasks.BasePPTask.time.monotonic", side_effect=lambda: clock[0]):
        BasePPTask.sleep(task, 2.0)
        assert task.active_time() == 12.0
    assert task._held_input_keys == {"w"}
    assert task._held_input_buttons == {"left"}
    interaction.release_all.assert_not_called()
    interaction.input_ready.assert_not_called()


def test_disconnected_input_target_fails_without_waiting_for_focus():
    from ok import TaskDisabledException

    interaction = SimpleNamespace(input_ready=lambda: False, release_all=MagicMock())
    task = _make_bare_task(interaction=interaction, hwnd_window=SimpleNamespace(exists=False))
    with pytest.raises(TaskDisabledException, match="Game window disconnected"):
        task.wait_for_input_ready()
    interaction.release_all.assert_not_called()


def test_background_key_and_mouse_actions_never_wait_for_foreground():
    interaction = SimpleNamespace(
        foreground_keyboard=False, input_ready=MagicMock(return_value=False),
        send_key=MagicMock(return_value=True), send_key_down=MagicMock(return_value=True),
        send_key_up=MagicMock(return_value=True), mouse_down=MagicMock(), mouse_up=MagicMock(), click=MagicMock(),
    )
    task = _make_bare_task(interaction=interaction)
    task.requires_foreground_input = True
    task.wait_for_input_ready = MagicMock(side_effect=AssertionError("后台动作不能等待宿主前台"))
    assert task.send_raw_key("esc")
    assert task.key_down_action("w")
    assert task.key_up_action("w")
    assert task.mouse_down_action(key="left")
    assert task.mouse_up_action(key="left")
    assert task.click_mouse_button("left")
    interaction.send_key.assert_called_once_with("esc", down_time=0.05, foreground=None, restore_focus=True)
    interaction.mouse_down.assert_called_once_with(-1, -1, key="left", move=False)
    interaction.click.assert_called_once_with(-1, -1, down_time=0.05, move=False, key="left")


@pytest.mark.parametrize("internal", [False, True])
def test_child_input_never_checks_host_foreground(internal):
    interaction = SimpleNamespace(input_ready=MagicMock(side_effect=AssertionError("不能读取宿主焦点")))
    task = _make_bare_task(
        interaction=interaction, hwnd_window=SimpleNamespace(is_child_session=not internal),
        in_child_session=internal,
    )
    task.wait_for_input_ready()
    interaction.input_ready.assert_not_called()


def test_foreground_task_fails_before_run_when_scope_cannot_start():
    task = _ForegroundTask.__new__(_ForegroundTask)
    task._executor = SimpleNamespace(interaction=None, device_manager=SimpleNamespace(in_child_session=False))
    task.begin_foreground_scope = MagicMock(return_value=False)
    task.end_foreground_scope = MagicMock()

    with pytest.raises(RuntimeError, match="foreground task not started"):
        task.run()

    task.begin_foreground_scope.assert_called_once_with()
    task.end_foreground_scope.assert_not_called()


def test_direct_game_action_keeps_raw_channel_after_rebinding():
    pp_inter = SimpleNamespace(
        foreground_keyboard=True,
        send_key=MagicMock(return_value=True),
        send_key_down=MagicMock(return_value=True),
    )
    task = _make_bare_task(interaction=pp_inter)
    task.get_global_config = MagicMock(return_value={"Interact": "m"})

    task.press("Interact")

    pp_inter.send_key.assert_called_once_with("m", down_time=0.05, foreground=True, restore_focus=True)
    assert task.key_down_action("m")
    pp_inter.send_key_down.assert_called_once_with("m", foreground=True)


@pytest.mark.parametrize(("target", "resolved", "expected_foreground"), [
    ("interact", "m", True),
    ("forward", "z", True),
    ("food", "z", True),
    ("food", "m", True),
    ("map", "f", None),
])
def test_runtime_action_routing_is_stable_after_rebinding(target, resolved, expected_foreground):
    from src.runtime.pp_runtime import PPRuntime

    task = SimpleNamespace(
        executor=None,
        enabled=True,
        paused=False,
        game_key=lambda _name: resolved,
        normalize_key_name=lambda key: key,
        send_raw_key=MagicMock(return_value=True),
    )
    runtime = PPRuntime(task)

    assert runtime.press_key(target)

    task.send_raw_key.assert_called_once_with(
        resolved,
        down_time=0.05,
        after_sleep=0.4,
        foreground=expected_foreground,
        restore_focus=True,
    )


def test_mouse_actions_do_not_report_rejected_press_as_held():
    interaction = SimpleNamespace(
        foreground_keyboard=True,
        click=MagicMock(return_value=False),
        mouse_down=MagicMock(return_value=False),
        mouse_up=MagicMock(return_value=False),
    )
    task = _make_bare_task(interaction=interaction)

    assert task.click_mouse_button("left", after_sleep=1) is False
    assert task.mouse_down_action(key="left") is False
    assert not task._held_input_buttons
    task._held_input_buttons.add("left")
    assert task.mouse_up_action(key="left") is False
    assert not task._held_input_buttons
    task.sleep.assert_not_called()
