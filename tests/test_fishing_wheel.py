"""工具轮盘不应被误判为空闲持竿，借用焦点必须成对释放。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.interaction import game_window
from src.runtime.pp_runtime import PPInputAdapter
from src.vision.fishing_vision import FishingVision


def test_wheel_overlay_rejects_idle_rod():
    vision = Mock(rod_action_score=Mock(return_value=1.0))
    frame = object()
    vision.find_wheel_rod_slot.return_value = (641, 192)
    assert not FishingVision.is_fishing_rod_equipped(vision, frame)
    vision.find_wheel_rod_slot.return_value = None
    assert FishingVision.is_fishing_rod_equipped(vision, frame)


@pytest.mark.parametrize("child,foreground", [(True, False), (False, True), (False, False)])
def test_wheel_focus_release_on_failure(monkeypatch, child, foreground):
    check = Mock()
    monkeypatch.setattr(game_window, "check_input_privilege", check)
    interaction = Mock()
    task = SimpleNamespace(
        is_child_session_mode=child, _interaction=lambda: interaction, _hwnd_adapter=lambda: SimpleNamespace(hwnd=73)
    )
    adapter = PPInputAdapter(task)
    monkeypatch.setattr(adapter, "foreground", lambda: foreground)
    with pytest.raises(ValueError), adapter.tool_wheel_scope():
        raise ValueError
    assert check.call_count == int(not child)
    assert (
        interaction.begin_foreground_scope.call_count
        == interaction.end_foreground_scope.call_count
        == int(not child and not foreground)
    )


def test_lower_privilege_rejected_and_handles_closed(monkeypatch):
    process, own, target = Mock(), Mock(), Mock()
    monkeypatch.setattr(game_window.win32api, "GetCurrentProcess", lambda: 1)
    monkeypatch.setattr(game_window.win32api, "OpenProcess", lambda *args: process)
    monkeypatch.setattr(game_window.win32process, "GetWindowThreadProcessId", lambda hwnd: (1, 2))
    monkeypatch.setattr(game_window.win32security, "OpenProcessToken", Mock(side_effect=[own, target]))
    monkeypatch.setattr(game_window.win32security, "GetTokenInformation", Mock(side_effect=[0, 1]))
    with pytest.raises(RuntimeError, match="administrator"):
        game_window.check_input_privilege(73)
    for handle in (process, own, target):
        handle.Close.assert_called_once()


def test_footprints_uses_shortcut_without_world_click(monkeypatch):
    from src.tasks import ClaimTasks as claims

    runtime = Mock()
    runtime.find_text.return_value = None
    runtime._use_background_input.return_value = True
    monkeypatch.setattr(claims, "_load_bgr", Mock())
    monkeypatch.setattr(claims, "_safe_capture", Mock(return_value=object()))
    monkeypatch.setattr(claims, "_is_main_hud", Mock(return_value=True))
    monkeypatch.setattr(claims, "claim_footprints_current_page", Mock(return_value=(0, 0)))
    monkeypatch.setattr(claims, "_finish_phone_subpage", Mock(return_value=True))
    assert claims.run_claim_footprints(runtime)
    runtime.click_text.assert_not_called()
    runtime.press_key.assert_called_once_with("footprints", post_delay=0.9, allow_brief_focus=True)
