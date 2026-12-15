"""无 Qt 依赖的专项缺陷回归单元测试（零真实系统副作用）。

覆盖范围：
1. 钓鱼左键按放幂等：PPInputAdapter.buttons("left") 与 set_left_hold(0) 配对释放 + fishing_vision 3 处修复导入；
2. 协作停机响应：PPRuntime.stopped / PPInputAdapter.wait 响应执行器暂停并立即释放按键，且豁免 MCP 独占执行；
3. 自动对话选项：短选项/容差金色胶囊/亮背景半透明炭灰胶囊检出 + 底部收尾词不误拦顶部推进选项 + 友邻功能菜单仍暂停 + info_set 节流去重。
"""

from __future__ import annotations

import threading
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from src.runtime.pp_runtime import OCRHit, PPInputAdapter, PPRuntime
from src.tasks.ResidentAssistTask import ResidentAssistTask
from src.vision.dialogue_pickup_vision import (
    DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
    DialogueDetector,
    DialogueHit,
)
from src.vision.fishing_vision import (
    _is_map_blocking,
    dismiss_fishing_blocking_popup,
    format_harvest_summary,
    set_left_hold,
)


def _make_mock_task(*, enabled: bool = True, paused: bool = False, executor=None):
    return SimpleNamespace(
        enabled=enabled,
        paused=paused,
        executor=executor,
        is_child_session_mode=True,
        _hwnd_adapter=lambda: SimpleNamespace(is_child_session=True, exists=True, hwnd=0),
        mouse_down_action=MagicMock(return_value=True),
        mouse_up_action=MagicMock(return_value=True),
        key_down_action=MagicMock(return_value=True),
        key_up_action=MagicMock(return_value=True),
        release_all_inputs=MagicMock(),
        normalize_key_name=lambda k: str(k).lower(),
        game_key=lambda name: "lshift" if name == "Sprint" else "f",
    )


def test_set_left_hold_releases_string_button_idempotently():
    """回归：PPInputAdapter.buttons 存字符串 'left'，set_left_hold 必须能幂等按下与真正松开。"""
    task = _make_mock_task()
    adapter = PPInputAdapter(task, allow_background=True)

    assert set_left_hold(adapter, True, allow_background=True) is True
    assert task.mouse_down_action.call_count == 1
    assert adapter.is_mouse_held(0) is True
    assert adapter.is_mouse_held("left") is True

    # 重复按住幂等
    assert set_left_hold(adapter, True, allow_background=True) is True
    assert task.mouse_down_action.call_count == 1

    # 松手抛竿必须真正调用 mouse_up_action 并清空 buttons
    assert set_left_hold(adapter, False, allow_background=True) is True
    assert task.mouse_up_action.call_count == 1
    assert adapter.is_mouse_held(0) is False
    assert not adapter.buttons

    # 再次松手幂等
    assert set_left_hold(adapter, False, allow_background=True) is True
    assert task.mouse_up_action.call_count == 1


def test_fishing_vision_repaired_module_imports():
    """回归：验证 fishing_vision 中 3 处修复后的包路径导入不再抛出 ModuleNotFoundError。"""
    summary = format_harvest_summary(Counter({"红衫鱼": 2}), total_catches=2)
    assert "红衫鱼" in summary

    frame = np.full((720, 1280, 3), (59, 64, 65), dtype=np.uint8)
    fake_rt = SimpleNamespace(find_text=MagicMock(return_value=None), stopped=False)
    assert _is_map_blocking(fake_rt, frame) is False
    assert fake_rt.find_text.call_count >= 1

    plain_rt = SimpleNamespace(
        stopped=False,
        capture=lambda: frame,
        ocr=lambda **_kw: [],
        find_text=lambda *_a, **_kw: None,
        click=MagicMock(),
        log=MagicMock(),
    )
    dismissed, _ = dismiss_fishing_blocking_popup(plain_rt, frame=np.full((720, 1280, 3), 120, dtype=np.uint8))
    assert dismissed is False


def test_runtime_stopped_respects_executor_pause_and_exempts_mcp_exclusive():
    """回归：PPRuntime.stopped 响应执行器暂停并立即释放按键，但在 MCP 独占运行期间保持放行。"""
    exit_ev = threading.Event()
    exec_paused = SimpleNamespace(
        paused=True,
        exclusive_owner=None,
        debug_mode=False,
        exit_event=exit_ev,
        current_job=None,
        is_executor_thread=lambda: True,
        blocked_by_pause=lambda: True,
    )
    task = _make_mock_task(enabled=True, executor=exec_paused)
    rt = PPRuntime(task, allow_background=True)
    assert rt.stopped is True
    assert rt._input.stopped is True

    rt.sleep(5.0)
    assert task.release_all_inputs.call_count >= 1

    exec_mcp = SimpleNamespace(
        paused=True,
        exclusive_owner="mcp:session-1",
        debug_mode=False,
        exit_event=exit_ev,
        current_job=SimpleNamespace(cancel_requested=False),
        is_executor_thread=lambda: True,
        blocked_by_pause=lambda: False,
    )
    task_mcp = _make_mock_task(enabled=True, executor=exec_mcp)
    rt_mcp = PPRuntime(task_mcp, allow_background=True)
    assert rt_mcp.stopped is False

    exec_mcp.current_job.cancel_requested = True
    assert rt_mcp.stopped is True


def test_dialogue_detector_detects_short_translucent_and_gold_pills():
    """回归：2~3 字短炭灰选项（宽 68px）、亮背景半透明深灰胶囊与轻微色偏金色胶囊均应被稳定检出。"""
    frame = np.full((720, 1280, 3), (200, 210, 220), dtype=np.uint8)
    frame[380:424, 960:1028] = (64, 68, 74)
    frame[394:410, 976:1012] = (240, 240, 240)
    frame[310:356, 910:1060] = (114, 205, 236)
    frame[324:342, 935:1035] = (45, 45, 50)

    typed = DialogueDetector._find_choice_pills_typed(frame)
    assert len(typed) == 2
    assert typed[0][0] == 0
    assert typed[1][0] == 1
    assert typed[1][3] == 68


def test_dialogue_does_not_treat_clipped_scene_objects_as_choices():
    """场景物件在识别区边缘被截断后，不能变成带少量亮色的短选项。"""
    frame = np.full((720, 1280, 3), (200, 210, 220), dtype=np.uint8)
    frame[210:252, 1169:1280] = (42, 46, 53)
    frame[225:232, 1200:1220] = (240, 240, 240)
    assert DialogueDetector._find_choice_pills_typed(frame) == []


def test_world_interaction_keycap_does_not_become_dialogue_choice():
    """对话淡出时世界交互提示会先出现，带键帽的 NPC 名称不是选项。"""
    frame = np.full((720, 1280, 3), (200, 210, 220), dtype=np.uint8)
    frame[419:471, 868:1078] = (42, 46, 53)
    frame[434:454, 896:936] = (240, 240, 240)
    frame[435:455, 840:860] = (55, 70, 80)
    frame[440:449, 847:853] = (240, 240, 240)
    assert DialogueDetector._find_choice_pills_typed(frame) == []
    # 同色木桩可能连接到键帽外缘，仍应识别紧邻胶囊的键帽本体。
    frame[426:463, 828:866] = (55, 70, 80)
    frame[440:449, 847:853] = (240, 240, 240)
    assert DialogueDetector._find_choice_pills_typed(frame) == []


def test_resident_dialogue_blacklist_does_not_block_story_or_gold_choice_by_closing_option():
    """回归：顶部是金色任务选项或普通剧情选项、底部是『没什么事/下次再说』时，不得被底部收尾词误拦。"""
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task._choice_cache = {"sig": None, "matched": None, "empty_streak": 0, "logged_kw": None}

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    gold_hit = DialogueHit(
        "choice",
        "choice_2",
        1.0,
        1.0,
        box=(900, 300, 180, 48),
        choice_count=2,
        choice_boxes=((900, 300, 180, 48), (900, 360, 180, 48)),
        has_gold_choice=True,
    )
    rt_story_gold = SimpleNamespace(
        ocr=lambda **_kw: [
            OCRHit("家具做好了！", (910, 308, 120, 30), 0.99),
            OCRHit("没什么事", (910, 368, 90, 30), 0.99),
        ]
    )
    blocked, kw = task._should_skip_choice_menu(rt_story_gold, frame, gold_hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
    assert blocked is False and kw is None

    task._choice_cache = {"sig": None, "matched": None, "empty_streak": 0, "logged_kw": None}
    normal_hit = DialogueHit(
        "choice",
        "choice_2",
        1.0,
        1.0,
        box=(900, 300, 180, 48),
        choice_count=2,
        choice_boxes=((900, 300, 180, 48), (900, 360, 180, 48)),
        has_gold_choice=False,
    )
    rt_normal = SimpleNamespace(
        ocr=lambda **_kw: [
            OCRHit("我这就去看看！", (910, 308, 130, 30), 0.99),
            OCRHit("下次再说", (910, 368, 90, 30), 0.99),
        ]
    )
    blocked2, kw2 = task._should_skip_choice_menu(rt_normal, frame, normal_hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
    assert blocked2 is False and kw2 is None

    task._choice_cache = {"sig": None, "matched": None, "empty_streak": 0, "logged_kw": None}
    rt_npc_menu = SimpleNamespace(
        ocr=lambda **_kw: [
            OCRHit("聊聊天？", (910, 308, 90, 30), 0.98),
            OCRHit("没什么事", (910, 368, 90, 30), 0.99),
        ]
    )
    blocked3, kw3 = task._should_skip_choice_menu(rt_npc_menu, frame, normal_hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST)
    assert blocked3 is True and kw3 == "聊天"


def test_resident_update_info_panel_deduplicates_unchanged_snapshots():
    """回归：常驻辅助 10Hz 轮询状态未变时不得重复调用 info_set 狂刷日志。"""
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task._counts = {"dialogue": 0, "pickup": 0, "reel": 0, "claim": 0}
    task._last_info_snapshot = None
    task.info_set = MagicMock()

    task._update_info_panel(["Auto-Dialogue"])
    task._update_info_panel(["Auto-Dialogue"])
    task._update_info_panel(["Auto-Dialogue"])
    assert task.info_set.call_count == 2

    task._counts["dialogue"] = 1
    task._update_info_panel(["Auto-Dialogue"])
    assert task.info_set.call_count == 4


def test_choice_ocr_missing_target_does_not_cache_another_rows_blacklist():
    """OCR 漏掉顶部选项时，下方退出词不能永久锁住后续可识别的剧情选项。"""
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task._reset_choice_cache()
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    hit = DialogueHit(
        "choice", "choice_2", 1.0, 1.0, box=(900, 300, 180, 48),
        choice_count=2, choice_boxes=((900, 300, 180, 48), (900, 360, 180, 48)),
    )
    runtime = SimpleNamespace(ocr=MagicMock(side_effect=[
        [OCRHit("下次再说", (910, 368, 90, 30))],
        [OCRHit("我这就去看看", (910, 308, 130, 30)), OCRHit("下次再说", (910, 368, 90, 30))],
    ]))
    assert task._should_skip_choice_menu(runtime, frame, hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST) == (True, None)
    assert task._should_skip_choice_menu(runtime, frame, hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST) == (False, None)


def test_unreadable_protected_choice_does_not_fail_open_after_two_scans():
    """启用菜单保护时，连续漏字应继续等待，不能在第二轮变成允许点击。"""
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task._reset_choice_cache()
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    hit = DialogueHit("choice", "choice_1", 1.0, 1.0, box=(900, 300, 180, 48))
    runtime = SimpleNamespace(ocr=lambda **_kw: [])
    for _ in range(3):
        assert task._should_skip_choice_menu(runtime, frame, hit, DEFAULT_DIALOGUE_CHOICE_BLACKLIST) == (True, None)
