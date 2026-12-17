"""Alt 显示光标的焦点租约回归；所有桌面输入均替换为 mock。"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.interaction import pp_interaction as module
from src.interaction.pp_interaction import PPInteraction


@pytest.mark.parametrize("fail_click", [False, True])
def test_alt_click_releases_modifier_and_restores_focus_before_cursor(monkeypatch, fail_click):
    interaction = PPInteraction(SimpleNamespace(), SimpleNamespace(hwnd=123, visible_monitors=[]))
    interaction._target_hwnd = lambda: 123
    interaction._resolve_coords = lambda *_a: (10, 20, 110, 220, 42)
    interaction._point_allowed_for_borrow = lambda *_a: True
    interaction._move_cursor_tracked = MagicMock()
    foreground = [456]
    cleanup = []

    @contextmanager
    def cursor_lease(*_a, **_kw):
        try:
            yield
        finally:
            cleanup.append(("cursor", foreground[0]))

    interaction._borrowed_cursor = cursor_lease
    interaction.send_key_down = MagicMock(side_effect=lambda *_a, **_k: foreground.__setitem__(0, 123) or True)
    interaction.send_key_up = MagicMock(side_effect=lambda *_a, **_k: cleanup.append(("alt_up", foreground[0])))
    monkeypatch.setattr(module, "wake_background_window", lambda _h: True)
    monkeypatch.setattr(module, "is_foreground", lambda h: foreground[0] == h)
    monkeypatch.setattr(module, "is_valid_window", lambda _h: True)
    monkeypatch.setattr(module.win32gui, "GetForegroundWindow", lambda: foreground[0])
    monkeypatch.setattr(module, "activate_window", lambda h, **_k: foreground.__setitem__(0, h))
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(module, "post_window_message", MagicMock())
    send = MagicMock(side_effect=RuntimeError("click failed") if fail_click else None)
    monkeypatch.setattr(module, "send_window_message", send)

    if fail_click:
        with pytest.raises(RuntimeError, match="click failed"):
            interaction.click(10, 20, hold_alt=True)
    else:
        interaction.click(10, 20, hold_alt=True)
    interaction.send_key_down.assert_called_once_with("lalt", foreground=True)
    interaction.send_key_up.assert_called_once_with("lalt", foreground=True)
    assert cleanup == [("alt_up", 123), ("cursor", 456)]
    assert foreground[0] == 456


def test_alt_click_requests_focus_even_when_user_is_active(monkeypatch):
    interaction = PPInteraction(SimpleNamespace(), SimpleNamespace(hwnd=123, visible_monitors=[]))
    interaction._target_hwnd = lambda: 123
    interaction._resolve_coords = lambda *_a: (10, 20, 110, 220, 42)
    interaction._point_allowed_for_borrow = lambda *_a: True
    interaction._borrowed_cursor = MagicMock()
    interaction.send_key_down = MagicMock(return_value=True)
    monkeypatch.setattr(module, "wake_background_window", lambda _h: True)
    monkeypatch.setattr(module, "is_foreground", lambda _h: False)
    monkeypatch.setattr(module, "is_valid_window", lambda _h: True)
    monkeypatch.setattr(module, "send_window_message", MagicMock(return_value=True))
    monkeypatch.setattr(module, "activate_window", MagicMock(return_value=True))
    monkeypatch.setattr(module, "_key_name", lambda _key: "lalt")
    monkeypatch.setattr(interaction, "ensure_foreground", lambda: True)
    monkeypatch.setattr(interaction, "_foreground_ready", lambda _hwnd: True)
    interaction.click(10, 20, hold_alt=True)
    interaction._borrowed_cursor.assert_called_once()
    interaction.send_key_down.assert_called_once_with("lalt", foreground=True)
