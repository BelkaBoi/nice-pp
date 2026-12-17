"""业务任务核心流程与安全边界单元测试（全 mock 隔离，零真实窗口/键鼠/剪贴板副作用）。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.tasks.AutoCookTask import AutoCookResult, AutoCookTask, run_auto_cook_loop
from src.tasks.AutoDialogTask import AutoDialogTask
from src.tasks.ClaimTasks import REDEEM_MODAL_TITLE_ROI, run_redeem_codes
from src.tasks.CloseGameTask import CloseGameTask
from src.tasks.ResidentAssistTask import ASSIST_ITEMS, ResidentAssistTask
from src.vision.cooking_vision import (
    CookStartButton,
    HighQualityWarningHit,
    IngredientSlotInspection,
    SlotSafetyReport,
)


class _DummyRuntime:
    """无副作用的轻量假 PPRuntime，用于精确断言点击、按键与文本输入顺序。"""

    def __init__(self, *, is_child_session: bool = False) -> None:
        self.stopped = False
        self.is_child_session = is_child_session
        self.task = SimpleNamespace(runtime_mode="child_session_host" if is_child_session else "desktop_bg")
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[str] = []
        self.typed_texts: list[str] = []
        self.logs: list[str] = []
        self.frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        self._ocr_handler = None
        self._find_text_handler = None
        self._click_text_handler = None

    def capture(self, *, stop_on_bad_frame: bool = False) -> np.ndarray:
        return self.frame

    def click(self, x: int, y: int, *, post_delay: float = 0.0, **kwargs) -> bool:
        self.clicks.append((int(x), int(y)))
        return True

    def press_key(self, key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        self.keys.append(key)

    def input_text(self, text: str) -> bool:
        self.typed_texts.append(text)
        return True

    def sleep(self, seconds: float) -> None:
        return None

    def log(self, msg: str, *, detail: bool = False) -> None:
        self.logs.append(msg)

    def ocr(self, roi=None, frame=None):
        if callable(self._ocr_handler):
            return self._ocr_handler(roi, frame)
        return []

    def find_text(self, target, roi=None, frame=None, exact: bool = False):
        if callable(self._find_text_handler):
            return self._find_text_handler(target, roi, frame, exact)
        return None

    def wait_for_text(self, target, roi=None, timeout: float = 1.0, exact: bool = False):
        return self.find_text(target, roi=roi, frame=self.frame, exact=exact)

    def click_text(self, target, roi=None, post_delay: float = 0.0, exact: bool = False):
        if callable(self._click_text_handler):
            return self._click_text_handler(target, roi, post_delay, exact)
        return None

    def release(self) -> None:
        return None


def test_auto_cook_blocks_purple_slot_without_clicking_start():
    """第一层防护：右侧槽位含紫色食材时必须直接拦截停机，绝不点击开始烹饪。"""
    rt = _DummyRuntime()
    vision = MagicMock()
    vision.auto_cook_ready = True
    vision.detect_high_quality_warning.return_value = None
    vision.detect_cook_button.return_value = CookStartButton(
        click_point=(1140, 668), box=(1030, 632, 230, 72), score=0.95, yellow_ratio=0.80, enabled=True
    )
    vision.inspect_slots.return_value = SlotSafetyReport(
        slots=(
            IngredientSlotInspection(
                center=(1206, 260),
                rim_score=0.90,
                rarity="purple",
                normal_ratio=0.05,
                purple_ratio=0.82,
                gold_ratio=0.0,
            ),
        ),
        safe_normal_only=False,
        blocked_reason="purple_slot",
    )

    res = run_auto_cook_loop(
        rt,
        vision,
        max_rounds=5,
        settle_sec=0.0,
        double_check_sec=0.0,
        poll_sec=0.0,
        start_wait_sec=0.2,
    )
    assert res.succeeded is True
    assert res.rounds == 0
    assert res.stop_reason == "purple_slot"
    assert rt.clicks == []


def test_auto_cook_cancels_hq_warning_modal_immediately():
    """第二层防护：检测到高品质食材确认弹窗时必须点击取消点并安全停机。"""
    rt = _DummyRuntime()
    vision = MagicMock()
    vision.auto_cook_ready = True
    # 第一次检测命中高品质弹窗，点完取消后二次复检返回 None（已关闭）
    vision.detect_high_quality_warning.side_effect = [
        HighQualityWarningHit(cancel_point=(531, 588), title_score=0.92, cancel_score=0.91, structural_match=False),
        None,
    ]

    res = run_auto_cook_loop(rt, vision, max_rounds=5, settle_sec=0.0, double_check_sec=0.0, poll_sec=0.0)
    assert res.succeeded is True
    assert res.hq_cancels == 1
    assert res.stop_reason == "hq_warning_modal"
    assert rt.clicks == [(531, 588)]


def test_safe_cooking_can_start_and_finish_a_round_after_menu_is_preserved():
    rt = _DummyRuntime()
    vision = MagicMock()
    vision.auto_cook_ready = True
    vision.detect_high_quality_warning.return_value = None
    button = CookStartButton((1140, 668), (1030, 632, 230, 72), 0.95, 0.8, True)
    # 预检查、两次品质确认后进入动画，再返回菜单结算。
    vision.detect_cook_button.side_effect = [button, button, button, None, button]
    vision.inspect_slots.return_value = SlotSafetyReport((), True, "")
    with patch("src.tasks.AutoCookTask.CookingSkipController") as controller:
        controller.return_value.step.return_value = SimpleNamespace(action="", kind="")
        result = run_auto_cook_loop(
            rt, vision, max_rounds=1, settle_sec=0, double_check_sec=0, poll_sec=0,
        )
    assert result.succeeded
    assert result.rounds == 1
    assert result.stop_reason == "max_rounds_reached"
    assert rt.clicks == [button.click_point]
    assert vision.inspect_slots.call_count == 2


def test_cooking_start_without_response_is_a_failure_after_one_retry():
    rt = _DummyRuntime()
    vision = MagicMock()
    vision.auto_cook_ready = True
    vision.detect_high_quality_warning.return_value = None
    button = CookStartButton((1140, 668), (1030, 632, 230, 72), 0.95, 0.8, True)
    vision.detect_cook_button.return_value = button
    vision.inspect_slots.return_value = SlotSafetyReport((), True, "")
    with patch("src.tasks.AutoCookTask.task_time.monotonic", side_effect=[0.0, 0.0, 2.0, 4.0]):
        result = run_auto_cook_loop(rt, vision, settle_sec=0, double_check_sec=0, poll_sec=0)
    assert not result.succeeded
    assert result.stop_reason == "cook_start_no_response"
    assert rt.clicks == [button.click_point, button.click_point]


def test_cooking_task_returns_to_world_after_completion_and_releases_inputs():
    task = AutoCookTask.__new__(AutoCookTask)
    task.config = {}
    task.info_set = MagicMock()
    runtime = MagicMock(stopped=False)
    with (
        patch("src.tasks.AutoCookTask.PPRuntime", return_value=runtime),
        patch("src.tasks.AutoCookTask.CookingVision"),
        patch("src.tasks.AutoCookTask.run_auto_cook_loop", return_value=AutoCookResult(True, 1, "max_rounds_reached", 0, 0)),
        patch("src.tasks.AutoCookTask._return_to_main_hud", return_value=True) as back,
    ):
        assert task.run()
    back.assert_called_once_with(runtime)
    runtime.release.assert_called_once()


@patch("src.tasks.ClaimTasks._load_bgr", return_value=None)
def test_background_claim_closes_subpage_and_phone_until_world_is_confirmed(_load):
    from src.tasks.ClaimTasks import _finish_phone_subpage

    rt = _DummyRuntime()
    rt._use_background_input = lambda: True
    with (
        patch("src.tasks.ClaimTasks._is_main_hud", side_effect=[False, False, True]),
        patch("src.tasks.ClaimTasks._is_phone_open", side_effect=[False, True]),
        patch("src.tasks.ClaimTasks._match_template_center", return_value=(1200, 30)),
    ):
        assert _finish_phone_subpage(rt)
    assert rt.clicks == [(1200, 30), (58, 128)]


def test_claim_footprints_finds_phone_app_on_full_home_and_opens_page():
    """脚印应用位于手机主屏右列时也能被找到并打开（回归：旧左条 ROI 漏检）。"""
    from src.tasks.ClaimTasks import PHONE_HOME_ROI, run_claim_footprints

    rt = _DummyRuntime()
    rt._use_background_input = lambda: True

    phone_open = False
    clicked_home = False

    def _set_phone_open(*_args):
        nonlocal phone_open
        phone_open = True
        return True

    def _find_text(target, roi=None, frame=None, exact=False):
        if clicked_home and isinstance(target, tuple) and any("Footprints" in t or "足迹" in t for t in target):
            return SimpleNamespace(text=target[0], box=(100, 40, 200, 40))
        return None

    def _click_text(target, roi=None, post_delay=0.0, exact=False):
        nonlocal clicked_home
        if (
            phone_open
            and isinstance(target, tuple)
            and any("Footprints" in t or "足迹" in t for t in target)
            and tuple(roi) == PHONE_HOME_ROI
        ):
            clicked_home = True
            return SimpleNamespace(text=target[0], box=(300, 250, 200, 40))
        return None

    rt._find_text_handler = _find_text
    rt._click_text_handler = _click_text

    with (
        patch("src.tasks.ClaimTasks._is_main_hud", return_value=False),
        patch("src.tasks.ClaimTasks._is_phone_open", return_value=True),
        patch("src.tasks.ClaimTasks._ensure_phone_open", side_effect=_set_phone_open),
        patch("src.tasks.ClaimTasks.claim_footprints_current_page", return_value=(0, 0)) as claim,
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
    ):
        assert run_claim_footprints(rt) is True
    claim.assert_called_once()
    assert clicked_home is True


def test_claim_footprints_returns_false_when_phone_app_not_found():
    """手机上找不到足迹应用时任务失败并安全返回，不继续领奖逻辑。"""
    from src.tasks.ClaimTasks import run_claim_footprints

    rt = _DummyRuntime()
    rt._use_background_input = lambda: True

    with (
        patch("src.tasks.ClaimTasks._is_main_hud", return_value=False),
        patch("src.tasks.ClaimTasks._ensure_phone_open", return_value=True),
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True) as finish,
        patch("src.tasks.ClaimTasks.claim_footprints_current_page") as claim,
    ):
        assert run_claim_footprints(rt) is False
    claim.assert_not_called()
    finish.assert_called_once()


def test_claim_footprints_never_blind_clicks_unverified_phone_cells():
    """手机上未识别足迹应用时不得按固定坐标盲点应用网格。"""
    from src.tasks.ClaimTasks import _click_phone_footprints_app

    rt = _DummyRuntime()
    rt._use_background_input = lambda: True

    with (
        patch("src.tasks.ClaimTasks._is_phone_open", return_value=True),
        patch("src.tasks.ClaimTasks._safe_capture", return_value=np.full((720, 1280, 3), 120, dtype=np.uint8)),
    ):
        assert _click_phone_footprints_app(rt) is False
    assert rt.clicks == []


def test_world_return_never_sends_input_after_stop():
    from src.tasks.ClaimTasks import _return_to_main_hud

    rt = _DummyRuntime()
    rt.stopped = True
    assert not _return_to_main_hud(rt)
    assert not rt.clicks
    assert not rt.keys


@pytest.mark.parametrize("mode", ["child_session_host", "child_session_internal", "desktop_background"])
def test_redeem_codes_uses_input_text_without_touching_clipboard(mode):
    """三种模式都将兑换码交给当前输入后端。"""
    rt = _DummyRuntime(is_child_session=True)
    rt.task.runtime_mode = mode
    hit = SimpleNamespace(text="兑换成功，奖励已发至飞件箱", box=(500, 300, 200, 40))

    def _find_text(target, roi=None, frame=None, exact=False):
        if roi == REDEEM_MODAL_TITLE_ROI:
            return hit
        if isinstance(target, tuple) and "兑换提示" in target:
            return hit
        return None

    rt._find_text_handler = _find_text
    rt._ocr_handler = lambda roi, frame: [hit]
    rt._click_text_handler = lambda *args: hit

    with (
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
        patch("src.tasks.ClaimTasks._wait_redeem_submit_ready", return_value=True),
        patch("src.tasks.ClaimTasks.load_done_redeem_codes", return_value=set()),
        patch("src.tasks.ClaimTasks.mark_redeem_code_done") as mock_mark_done,
    ):
        ok = run_redeem_codes(rt, use_builtin=False, custom_codes_raw="PETITTEST2026")

    assert ok is True
    assert rt.typed_texts == ["PETITTEST2026"]
    mock_mark_done.assert_called_once_with("PETITTEST2026")


@pytest.mark.parametrize("delivered", [True, False])
def test_redeem_codes_does_not_submit_failed_input_or_during_cooldown(delivered):
    from src.tasks.ClaimTasks import REDEEM_SUBMIT_ROI

    rt = _DummyRuntime(is_child_session=True)
    rt._find_text_handler = lambda target, roi, *_: object() if roi == REDEEM_MODAL_TITLE_ROI else None
    rt.input_text = MagicMock(return_value=delivered)
    rt.click_text = MagicMock(return_value=object())
    with (
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
        patch("src.tasks.ClaimTasks._wait_redeem_submit_ready", return_value=False) as wait,
        patch("src.tasks.ClaimTasks.load_done_redeem_codes", return_value=set()),
        patch("src.tasks.ClaimTasks.mark_redeem_code_done") as mark,
        patch("src.tasks.ClaimTasks._has_redeem_inline_error", return_value=True),
    ):
        assert not run_redeem_codes(rt, use_builtin=False, custom_codes_raw="TEST")
    assert wait.call_count == int(delivered)
    assert not any(c.kwargs["roi"] == REDEEM_SUBMIT_ROI for c in rt.click_text.call_args_list)
    mark.assert_not_called()


def test_redeem_transient_error_does_not_count_as_success_or_continue():
    rt = _DummyRuntime(is_child_session=True)
    rt._find_text_handler = lambda *args: object()
    rt._click_text_handler = lambda *args: object()
    rt._ocr_handler = lambda *args: [SimpleNamespace(text="兑换未成功，请稍后再试")]
    with (
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
        patch("src.tasks.ClaimTasks._wait_redeem_submit_ready", return_value=True),
        patch("src.tasks.ClaimTasks.load_done_redeem_codes", return_value=set()),
        patch("src.tasks.ClaimTasks.mark_redeem_code_done") as mark,
    ):
        assert not run_redeem_codes(rt, use_builtin=False, custom_codes_raw="FIRST,SECOND")
    assert rt.typed_texts == ["FIRST"]
    mark.assert_not_called()
    assert "succeeded 0" in rt.logs[-1]


def test_wait_redeem_submit_ready_accepts_traditional_ocr_label():
    """兑换按钮被 OCR 读成繁体「兌换」时须立即就绪，不再白等 7.5 秒超时。"""
    from src.tasks.ClaimTasks import _wait_redeem_submit_ready

    rt = _DummyRuntime()
    hit = SimpleNamespace(text="兌换", box=(520, 410, 120, 42))
    rt._ocr_handler = lambda roi, frame: [hit]
    with (
        patch("src.tasks.ClaimTasks._safe_capture", return_value=rt.frame),
        patch("src.tasks.ClaimTasks.task_time.monotonic", side_effect=[0.0, 8.0, 8.0]) as mock_clock,
    ):
        assert _wait_redeem_submit_ready(rt, timeout=7.5) is True
    assert mock_clock.call_count == 1


def test_wait_redeem_submit_ready_rejects_cooldown_label():
    """按钮处于「兑换(5s)」冷却时不能判定就绪。"""
    from src.tasks.ClaimTasks import _wait_redeem_submit_ready

    rt = _DummyRuntime()
    hit = SimpleNamespace(text="兑换(5s)", box=(520, 410, 120, 42))
    rt._ocr_handler = lambda roi, frame: [hit]
    with (
        patch("src.tasks.ClaimTasks._safe_capture", return_value=rt.frame),
        patch("src.tasks.ClaimTasks.task_time.monotonic", side_effect=[0.0, 8.0, 8.0]),
    ):
        assert _wait_redeem_submit_ready(rt, timeout=7.5) is False


def test_redeem_codes_force_retry_resubmits_done_codes():
    """强制重试选项必须忽略本地已兑换记录，重新提交自定义码。"""
    rt = _DummyRuntime(is_child_session=True)
    hit = SimpleNamespace(text="兑换码已被使用", box=(500, 300, 200, 40))

    def _find_text(target, roi=None, frame=None, exact=False):
        if roi == REDEEM_MODAL_TITLE_ROI:
            return hit
        if isinstance(target, tuple) and "兑换提示" in target:
            return hit
        return None

    rt._find_text_handler = _find_text
    rt._ocr_handler = lambda roi, frame: [hit]
    rt._click_text_handler = lambda *args: hit

    with (
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
        patch("src.tasks.ClaimTasks._wait_redeem_submit_ready", return_value=True),
        patch("src.tasks.ClaimTasks.load_done_redeem_codes", return_value={"PTPL1204", "PTPL1204COZY"}),
        patch("src.tasks.ClaimTasks.mark_redeem_code_done") as mock_mark_done,
    ):
        ok = run_redeem_codes(
            rt,
            use_builtin=False,
            custom_codes_raw="PTPL1204\nPTPL1204COZY",
            force_retry=True,
        )

    assert ok is True
    assert rt.typed_texts == ["PTPL1204", "PTPL1204COZY"]
    assert mock_mark_done.call_count == 2


@pytest.mark.parametrize("reply", [None, {"exists": True}])
def test_close_child_session_requires_observed_exit(reply):
    task = CloseGameTask.__new__(CloseGameTask)
    task.log_info = MagicMock()
    task.info_set = MagicMock()
    task.loop = lambda **kwargs: iter([None])
    client = MagicMock()
    client.try_call.side_effect = [
        {"ok": True}, {"exists": True, "title": "Petit Planet"}, {"closed": 1}, reply,
    ]
    manager = SimpleNamespace(child_session_client=lambda: client)
    assert task._close_child_session_game(manager, graceful_wait=2) is False
    assert client.try_call.call_args_list[2].kwargs["title_contains"] == "Petit Planet"


def test_close_game_child_session_calls_agent_close_windows():
    """ChildSession 宿主模式下关闭游戏必须经由子会话代理 RPC，不操作宿主机窗口。"""
    task = CloseGameTask.__new__(CloseGameTask)
    task.config = {"Close Method": "Graceful close, force kill on timeout (Recommended)", "Graceful Wait (sec)": 2}
    task.log_info = MagicMock()
    task.info_set = MagicMock()
    task.loop = lambda **kwargs: iter([None])

    client = MagicMock()
    client.try_call.side_effect = [
        {"ok": True},  # ping
        {"exists": True, "title": "PetitPlanet"},  # window_info before close
        {"closed": 1},  # close_windows
        {"exists": False},  # window_info after close
    ]
    dm = SimpleNamespace(uses_child_session=lambda: True, child_session_client=lambda: client)
    task._executor = SimpleNamespace(device_manager=dm)

    assert task.run() is True
    called_cmds = [call.args[0] for call in client.try_call.call_args_list]
    assert "close_windows" in called_cmds


def _desktop_close_task():
    task = CloseGameTask.__new__(CloseGameTask)
    task.config = {"Close Method": "Graceful close only", "Graceful Wait (sec)": 2}
    task.log_info = MagicMock()
    task.info_set = MagicMock()
    task.loop = lambda **kwargs: iter([None])
    task._executor = SimpleNamespace(device_manager=SimpleNamespace(hwnd_window=SimpleNamespace(hwnd=12345)))
    return task


def test_daily_mail_does_not_treat_unknown_or_keep_as_delete():
    from src.tasks.DailyTask import DailyTask

    task = DailyTask.__new__(DailyTask)
    task._runtime = object()
    with patch("src.tasks.DailyTask.run_claim_mail") as claim:
        for value, expected in (("Keep read mail (Recommended)", False), ("false", False), (True, True)):
            task.config = {"Delete Read Mail After Claiming": value}
            task.claim_mail()
            claim.assert_called_with(task._runtime, delete_read=expected)


def test_mail_never_clicks_delete_by_coordinates_when_label_missing():
    from src.tasks.ClaimTasks import run_claim_mail

    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = np.ones((720, 1280, 3), dtype=np.uint8)
    runtime.click_text.side_effect = (
        lambda text, **kwargs: None if text == ("删除已读", "Delete Read") else object()
    )
    with (
        patch("src.tasks.ClaimTasks.dismiss_reward_popup"),
        patch("src.tasks.ClaimTasks._finish_phone_subpage", return_value=True),
        patch("src.tasks.ClaimTasks._load_bgr"),
    ):
        run_claim_mail(runtime, delete_read=True)
    runtime.click.assert_not_called()
    assert not any(call.args[0] == ("确认", "确定", "Confirm", "OK") for call in runtime.click_text.call_args_list)


@pytest.mark.parametrize("prompt", ["确认购买？", "是否删除未读飞件？", "", "删除已读和未读飞件？"])
def test_mail_stops_before_ambiguous_confirmation(prompt):
    from ok import TaskDisabledException

    from src.tasks.ClaimTasks import run_claim_mail

    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = np.ones((720, 1280, 3), dtype=np.uint8)
    runtime.ocr.return_value = [SimpleNamespace(text=prompt)]
    with (
        patch("src.tasks.ClaimTasks.dismiss_reward_popup"),
        patch("src.tasks.ClaimTasks._load_bgr"),
        pytest.raises(TaskDisabledException),
    ):
        run_claim_mail(runtime, delete_read=True)
    assert not any(call.args[0] == ("确认", "确定") for call in runtime.click_text.call_args_list)


@pytest.mark.parametrize("window_class,title,name,pid", [
    ("Notepad", "PetitPlanet", "PetitPlanet.exe", 10),
    ("UnityWndClass", "其他游戏", "PetitPlanet.exe", 10),
    ("UnityWndClass", "PetitPlanet", "other.exe", 10),
    ("UnityWndClass", "PetitPlanet", "PetitPlanet.exe", 11),
])
def test_close_game_desktop_refuses_non_target_window(window_class, title, name, pid):
    """窗口、进程或二次获取的 PID 不匹配时绝不发送 WM_CLOSE。"""
    with (
        patch("src.interaction.game_window.win32gui") as gui,
        patch("src.interaction.game_window.win32process.GetWindowThreadProcessId") as owner,
        patch("src.interaction.game_window.psutil.Process") as process,
        patch("src.interaction.game_window.post_window_message") as post,
    ):
        gui.IsWindow.return_value = True
        gui.GetClassName.return_value = window_class
        gui.GetWindowText.return_value = title
        process.return_value.name.return_value = name
        owner.side_effect = [(1, 10), (1, pid)]
        assert _desktop_close_task().run() is False
        post.assert_not_called()


@pytest.mark.parametrize("mode", [None, "Graceful close only", "Unknown mode"])
def test_close_game_timeout_does_not_force_by_default(mode):
    task = _desktop_close_task()
    if mode:
        task.config["Close Method"] = mode
    with patch("src.tasks.CloseGameTask.request_game_close") as request:
        request.return_value.is_running.return_value = True
        assert task.run() is False
        request.return_value.terminate.assert_not_called()


@pytest.mark.parametrize("exited", [True, False])
def test_close_game_migrates_legacy_force_and_verifies_original_process(exited):
    task = _desktop_close_task()
    task.config["Close Method"] = "Graceful close, force kill on timeout (Recommended)"
    task.post_init()
    assert task.config["Close Method"] == "Graceful close, force kill on timeout"
    with patch("src.tasks.CloseGameTask.request_game_close") as request:
        process = request.return_value
        process.is_running.return_value = True
        process.terminate.side_effect = lambda: setattr(process.is_running, "return_value", not exited)
        assert task.run() is exited
        process.terminate.assert_called_once_with()


def test_resident_assist_metadata_and_auto_dialog_yield():
    """验证 11 项常驻辅助元数据完整性，以及启用常驻自动对话时旧版 AutoDialogTask 自动让位。"""
    assert len(ASSIST_ITEMS) == 11
    keys = [item.key for item in ASSIST_ITEMS]
    assert len(set(keys)) == 11
    assert "Auto-Dialogue" in keys
    assert "Auto-Reel Fishing" in keys

    fake_resident = ResidentAssistTask.__new__(ResidentAssistTask)
    fake_resident._enabled = True
    fake_resident.config = {"Auto-Dialogue": True}

    legacy = AutoDialogTask.__new__(AutoDialogTask)
    legacy._executor = SimpleNamespace(trigger_tasks=[fake_resident])
    legacy.ocr = MagicMock()

    assert legacy.run() is False
    assert legacy.ocr.call_count == 0
