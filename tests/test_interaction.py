"""PPInteraction 交互层单元测试（纯模拟 Win32 调用，零真实桌面副作用）。"""

from ctypes import wintypes
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import win32con

from src.interaction.mouse_blocker import _LLMHF_INJECTED, _MSLLHOOKSTRUCT, MouseInputBlocker
from src.interaction.pp_interaction import PPInteraction
from src.interaction.window import make_key_lparam, make_lparam


def _make_interaction():
    capture = SimpleNamespace(
        width=1920,
        height=1080,
        get_abs_cords=lambda x, y: (320 + int(x), 277 + int(y)),
    )
    hwnd_window = SimpleNamespace(
        hwnd=123456,
        top_hwnd=123456,
        visible_monitors=[],
        hwnds=[],
        is_foreground=lambda: False,
        get_top_window_cords=lambda x, y: (x, y),
    )
    pp = PPInteraction(capture, hwnd_window)
    pp._mouse_blocker = MagicMock()
    pp._mouse_blocker.start.return_value = True
    pp._mouse_blocker.consume_accum_delta.return_value = (0, 0)
    pp.check_clickable_work_area = False
    return pp


def test_make_lparam_packs_xy():
    assert make_lparam(1832, 896) == (896 << 16) | 1832


def test_make_key_lparam_flags():
    esc_down = make_key_lparam(win32con.VK_ESCAPE, is_up=False)
    esc_up = make_key_lparam(win32con.VK_ESCAPE, is_up=True)
    assert esc_down & 0xFFFF == 1
    assert (esc_down >> 30) & 0b11 == 0
    assert (esc_up >> 30) & 0b11 == 0b11
    # 方向键是扩展键，bit 24 应为 1
    right_down = make_key_lparam(win32con.VK_RIGHT, is_up=False)
    assert (right_down >> 24) & 1 == 1


def test_mouse_blocker_allows_injected_accumulates_motion_and_respects_lease():
    blocker = MouseInputBlocker()
    blocker._held_buttons = {win32con.VK_LBUTTON}
    blocker.set_expected_cursor(500, 400)

    # 脚本自身注入事件放行，并更新锚点不污染用户位移累计
    injected = _MSLLHOOKSTRUCT(pt=wintypes.POINT(600, 450), flags=_LLMHF_INJECTED)
    assert blocker._should_block(win32con.WM_MOUSEMOVE, injected) is False
    assert blocker.consume_accum_delta() == (0, 0)

    # 物理移动拦截，并相对于最新锚点 (600, 450) 累计位移 (+15, -10)
    physical_move = _MSLLHOOKSTRUCT(pt=wintypes.POINT(615, 440), flags=0)
    assert blocker._should_block(win32con.WM_MOUSEMOVE, physical_move) is True
    assert blocker.consume_accum_delta() == (15, -10)

    # 拦截前已按下的左键抬起必须放行一次，之后恢复拦截
    physical_up = _MSLLHOOKSTRUCT(flags=0)
    assert blocker._should_block(win32con.WM_LBUTTONUP, physical_up) is False
    assert blocker._should_block(win32con.WM_LBUTTONUP, physical_up) is True

    # 租约过期后自动放行，避免异常卡死物理鼠标
    blocker._lease_deadline = 1.0
    with patch("src.interaction.mouse_blocker.time.monotonic", return_value=2.0):
        assert blocker._should_block(win32con.WM_MOUSEMOVE, physical_move) is False


def test_text_stops_at_first_failed_character():
    pp = _make_interaction()
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch.object(pp, "_target_stable", return_value=True),
        patch("src.interaction.pp_interaction.post_window_message", return_value=False) as post,
    ):
        assert pp.input_text("TEST", activate=False) is False
        post.assert_called_once_with(123456, win32con.WM_CHAR, ord("T"), 0)


def test_bg_click_borrows_and_restores_cursor_with_motion_replay():
    pp = _make_interaction()
    pp._mouse_blocker.consume_accum_delta.return_value = (25, -15)
    sent_msgs = []
    cursor_moves = []

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(100, 200)),
        patch("src.interaction.pp_interaction.set_cursor_pos", side_effect=lambda x, y: cursor_moves.append((x, y))),
        patch("src.interaction.pp_interaction.clamp_to_virtual_screen", side_effect=lambda x, y: (x, y)),
        patch("src.interaction.pp_interaction.client_to_screen", side_effect=lambda h, x, y: (320 + x, 277 + y)),
        patch(
            "src.interaction.pp_interaction.send_window_message",
            side_effect=lambda h, m, w=0, l=0, **kw: sent_msgs.append((m, w, l)) or True,
        ),
        patch("src.interaction.pp_interaction.unclip_cursor_if_background") as mock_unclip,
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        pp.click(1832, 896)

    # 还原位置 = saved (100, 200) + accum_delta (25, -15) = (125, 185)
    assert cursor_moves == [(2152, 1173), (125, 185)]
    assert [m for m, _, _ in sent_msgs] == [
        win32con.WM_MOUSEMOVE,
        win32con.WM_LBUTTONDOWN,
        win32con.WM_LBUTTONUP,
    ]
    assert pp._mouse_blocker.start.call_count == 1
    assert pp._mouse_blocker.stop.call_count == 1
    mock_unclip.assert_called_once()


def test_bg_click_skips_when_outside_clickable_work_area():
    pp = _make_interaction()
    pp.check_clickable_work_area = True

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", return_value=False),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.client_to_screen", return_value=(500, 1590)),
        patch("src.interaction.pp_interaction.is_screen_point_clickable", return_value=False),
        patch("src.interaction.pp_interaction.send_window_message") as mock_send,
    ):
        pp.click(180, 1313)

    mock_send.assert_not_called()


def test_failed_button_delivery_is_not_a_click_or_a_held_input():
    pp = _make_interaction()
    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.client_to_screen", return_value=(100, 80)),
        patch("src.interaction.pp_interaction.post_window_message", side_effect=[True, False, True]) as post,
        patch("src.interaction.pp_interaction.send_window_message", return_value=False),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        assert not pp.click(move=False)
        assert post.call_count == 2
        assert not pp.mouse_down(move=False)
        assert not pp.mouse_up()


def test_bg_click_without_move_does_not_touch_cursor():
    pp = _make_interaction()
    posted = []

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.set_cursor_pos") as mock_set_cursor,
        patch("src.interaction.pp_interaction.client_to_screen", return_value=(1280, 817)),
        patch(
            "src.interaction.pp_interaction.post_window_message",
            side_effect=lambda h, m, w=0, l=0: posted.append(m) or True,
        ),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        pp.click(-1, -1, move=False)

    mock_set_cursor.assert_not_called()
    assert posted == [win32con.WM_MOUSEMOVE, win32con.WM_LBUTTONDOWN, win32con.WM_LBUTTONUP]


def test_scroll_sends_screen_coords_in_wm_mousewheel():
    pp = _make_interaction()
    wheel_lparams = []

    def fake_send(_h, msg, _w=0, lparam=0, **_kw):
        if msg == win32con.WM_MOUSEWHEEL:
            wheel_lparams.append(lparam)
        return True

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(10, 20)),
        patch("src.interaction.pp_interaction.set_cursor_pos"),
        patch("src.interaction.pp_interaction.client_to_screen", return_value=(1280, 817)),
        patch("src.interaction.pp_interaction.send_window_message", side_effect=fake_send),
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        pp.scroll(960, 540, -3)

    assert len(wheel_lparams) == 3
    assert all(lp == make_lparam(1280, 817) for lp in wheel_lparams)


@pytest.mark.parametrize("action", ["scroll", "swipe"])
def test_failed_pointer_movement_stops_and_releases_only_owned_drag(action):
    pp = _make_interaction()
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch.object(pp, "_target_stable", return_value=True),
        patch.object(pp, "_borrowed_cursor"),
        patch.object(pp, "_move_cursor_tracked"),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.client_to_screen", side_effect=lambda h, x, y: (x, y)),
        patch("src.interaction.pp_interaction.send_window_message") as send,
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        if action == "scroll":
            send.side_effect = [True, False]
            assert pp.scroll_delta(10, 10, steps=4) is False
            assert send.call_count == 2
        else:
            send.side_effect = [True, False]
            assert pp.swipe(10, 10, 100, 200) is False
            assert send.call_count == 2
            send.side_effect = [True, True, False, True]
            assert pp.swipe(10, 10, 100, 200) is False
            assert send.call_args.args[1] == win32con.WM_LBUTTONUP


def test_operate_nested_restores_cursor_once():
    pp = _make_interaction()
    cursor_moves = []

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.wake_background_window", return_value=True),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(50, 60)),
        patch("src.interaction.pp_interaction.set_cursor_pos", side_effect=lambda x, y: cursor_moves.append((x, y))),
        patch("src.interaction.pp_interaction.client_to_screen", side_effect=lambda h, x, y: (320 + x, 277 + y)),
        patch("src.interaction.pp_interaction.send_window_message", return_value=True),
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        pp.operate(lambda: (pp.click(100, 100), pp.click(200, 200)))

    assert cursor_moves == [(420, 377), (520, 477), (50, 60)]
    assert pp._mouse_blocker.start.call_count == 1
    assert pp._mouse_blocker.stop.call_count == 1




def test_raw_hold_is_released_on_original_channel_after_focus_changes():
    pp = _make_interaction()
    focused = [True]
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=lambda _h: focused[0]),
        patch("src.interaction.pp_interaction.send_scancode_key", return_value=True) as send,
        patch("src.interaction.pp_interaction.post_window_message") as post,
    ):
        assert pp.send_key_down("w", foreground=True)
        focused[0] = False
        assert pp.send_key_up("w")
    assert [call.kwargs['is_up'] for call in send.call_args_list] == [False, True]
    post.assert_not_called()
    assert not pp._pressed_fg_vks


def test_move_relative_alias_forwards_to_move_mouse_relative():
    pp = _make_interaction()
    with patch.object(pp, "move_mouse_relative", return_value=True) as mock_rel:
        assert pp.move_relative(12, -8) is True
    mock_rel.assert_called_once_with(12, -8, steps=1, delay=0.0, activate=True)




@pytest.mark.parametrize("cleanup", [True, False])
@pytest.mark.parametrize("next_hwnd", [0, 777])
def test_background_key_release_stays_on_original_window(cleanup, next_hwnd):
    pp = _make_interaction()
    hwnd = [333]
    with (
        patch.object(pp, "_target_hwnd", side_effect=lambda: hwnd[0]),
        patch.object(pp, "_target_stable", return_value=True),
        patch("src.interaction.pp_interaction.is_valid_window", side_effect=bool),
        patch("src.interaction.pp_interaction.is_foreground", return_value=True),
        patch("src.interaction.pp_interaction.post_window_message", return_value=True) as post,
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
    ):
        assert pp.send_key_down("e", foreground=False)
        hwnd[0] = next_hwnd
        if cleanup:
            pp.release_all()
        else:
            assert pp.send_key_up("e", foreground=False)
        assert [c.args[0] for c in post.call_args_list if c.args[1] == win32con.WM_KEYUP] == [333]
        assert not pp.send_key_up("e", foreground=False)


def test_release_all_clears_held_keys_and_mouse():
    pp = _make_interaction()
    pp._pressed_fg_vks[ord("W")] = 1
    pp._pressed_bg_vks[win32con.VK_ESCAPE] = 1
    pp._held_mouse_buttons["left"] = make_lparam(960, 540)

    fg_released = []
    bg_posted = []
    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch(
            "src.interaction.pp_interaction.send_scancode_key",
            side_effect=lambda vk, is_up=False: fg_released.append((vk, is_up)) or True,
        ),
        patch(
            "src.interaction.pp_interaction.post_window_message",
            side_effect=lambda h, m, w=0, l=0: bg_posted.append((m, w)) or True,
        ),
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
    ):
        pp.release_all()

    assert fg_released == [(ord("W"), True)]
    assert (win32con.WM_KEYUP, win32con.VK_ESCAPE) in bg_posted
    assert (win32con.WM_LBUTTONUP, 0) in bg_posted
    assert not pp._pressed_fg_vks
    assert not pp._pressed_bg_vks
    assert not pp._held_mouse_buttons


def test_foreground_key_requests_focus_without_yielding_and_restores():
    pp = _make_interaction()
    events = []
    foreground = [99999]

    def activate(hwnd, **_kwargs):
        foreground[0] = hwnd
        return True

    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=lambda h: foreground[0] == h),
        patch("src.interaction.pp_interaction.activate_window", side_effect=activate) as mock_activate,
        patch(
            "src.interaction.pp_interaction.send_scancode_key",
            side_effect=lambda vk, is_up=False: events.append((vk, is_up)) or True,
        ),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", side_effect=lambda: foreground[0]),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch("src.interaction.pp_interaction.set_cursor_pos") as cursor,
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        # 未按下的键直接抬起应被配对保护拦截
        assert pp.send_key_up("esc") is False
        assert events == []

        assert pp.send_key("esc", restore_focus=True) is True

    assert events == [(win32con.VK_ESCAPE, False), (win32con.VK_ESCAPE, True)]
    assert [c.args[0] for c in mock_activate.call_args_list] == [123456, 99999]
    cursor.assert_called_once_with(25, 35)


def test_camera_move_ignores_user_activity_and_requests_focus_immediately():
    """用户活动不应再阻止相对视角动作申请真实前台。"""
    pp = _make_interaction()
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=[False, True, True, True, True]),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", return_value=99999),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.send_mouse_relative", return_value=True) as send,
        patch("src.interaction.pp_interaction.activate_window", return_value=True) as activate,
        patch("src.interaction.pp_interaction.set_cursor_pos"),
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
    ):
        assert pp.move_mouse_relative(12, -8) is True
    send.assert_called_once_with(12, -8, steps=5, delay=0.005)
    activate.assert_called_once_with(99999, timeout=0.3)


@pytest.mark.parametrize("fail_input", [False, True])
def test_camera_move_returns_borrowed_focus_and_cursor_even_on_failure(fail_input):
    """普通桌面相对视角动作借焦后必须归还，失败路径也不能留下游戏前台。"""
    pp = _make_interaction()
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch.object(pp, "ensure_foreground", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=[False, True, True, True, True]),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", return_value=99999),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.send_mouse_relative", return_value=True,
              side_effect=RuntimeError("input failed") if fail_input else None),
        patch("src.interaction.pp_interaction.activate_window", return_value=True) as activate,
        patch("src.interaction.pp_interaction.unclip_cursor_if_background") as unclip,
        patch("src.interaction.pp_interaction.set_cursor_pos") as cursor,
    ):
        if fail_input:
            with pytest.raises(RuntimeError, match="input failed"):
                pp.move_mouse_relative(12, -8)
        else:
            assert pp.move_mouse_relative(12, -8) is True
    activate.assert_called_once_with(99999, timeout=0.3)
    unclip.assert_called_once_with(123456)
    cursor.assert_called_once_with(25, 35)


def test_camera_move_preserves_users_new_foreground_selection():
    """用户在借焦期间切走后，不再归还旧焦点或覆盖用户当前光标。"""
    pp = _make_interaction()
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch.object(pp, "ensure_foreground", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=[False, True, False]),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", return_value=99999),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch("src.interaction.pp_interaction.send_mouse_relative", return_value=True),
        patch("src.interaction.pp_interaction.activate_window") as activate,
        patch("src.interaction.pp_interaction.set_cursor_pos") as cursor,
    ):
        assert pp.move_mouse_relative(12, -8) is True
    activate.assert_not_called()
    cursor.assert_not_called()


def test_explicit_background_key_never_requests_focus():
    """foreground=False 保持纯后台语义，即使按键本身通常需要真实焦点。"""
    pp = _make_interaction()
    events = []
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", return_value=False),
        patch.object(pp, "ensure_foreground", side_effect=AssertionError("不能置前")),
        patch("src.interaction.pp_interaction.send_scancode_key", side_effect=AssertionError("不能发扫描码")),
        patch(
            "src.interaction.pp_interaction.post_window_message",
            side_effect=lambda h, msg, wparam=0, lparam=0: events.append((msg, wparam)) or True,
        ),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        assert pp.send_key("esc", foreground=False) is True
    assert events == [
        (win32con.WM_ACTIVATE, win32con.WA_ACTIVE),
        (win32con.WM_SETFOCUS, 0),
        (win32con.WM_KEYDOWN, win32con.VK_ESCAPE),
        (win32con.WM_KEYUP, win32con.VK_ESCAPE),
    ]


def test_prepare_hook_only_foregrounds_explicit_foreground_task():
    """框架首帧前的 on_run 只识别明确标记的前台任务。"""
    pp = _make_interaction()
    executor = SimpleNamespace(current_task=SimpleNamespace(requires_foreground_input=False))
    pp.hwnd_window.device_manager = SimpleNamespace(executor=executor)

    with patch.object(pp, "ensure_foreground", side_effect=AssertionError("普通任务不能置前")):
        pp.on_run()

    executor.current_task = SimpleNamespace(requires_foreground_input=True, restore_focus_after_run=False)
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_foreground", return_value=False),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", return_value=99999),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch.object(pp, "ensure_foreground", return_value=True) as ensure,
    ):
        pp.on_run()

    ensure.assert_called_once_with()
    assert pp._foreground_scope_active is True
    assert pp._foreground_scope_origin == (99999, (25, 35))
    assert pp._foreground_scope_restore is False


def test_foreground_scope_keeps_game_focus_until_task_exit():
    """前台任务范围内动作不来回切焦，退出时统一释放并可选还焦。"""
    pp = _make_interaction()
    pp._foreground_scope_active = True
    pp._foreground_scope_origin = (99999, (25, 35))
    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_foreground", return_value=True),
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch.object(pp, "ensure_foreground", side_effect=AssertionError("范围内无需重复置前")),
        patch("src.interaction.pp_interaction.send_mouse_relative", return_value=True) as send,
        patch("src.interaction.pp_interaction.activate_window", return_value=True) as activate,
        patch("src.interaction.pp_interaction.unclip_cursor_if_background") as unclip,
        patch("src.interaction.pp_interaction.set_cursor_pos") as cursor,
        patch("src.interaction.pp_interaction.send_scancode_key", return_value=True),
        patch("src.interaction.pp_interaction.post_window_message", return_value=True),
    ):
        assert pp.move_mouse_relative(10, 5) is True
        pp.end_foreground_scope()

    send.assert_called_once_with(10, 5, steps=5, delay=0.005)
    activate.assert_called_once_with(99999, timeout=0.3)
    assert unclip.call_args_list == [call(123456), call(123456)]
    cursor.assert_called_once_with(25, 35)
    assert pp._foreground_scope_active is False


@pytest.mark.parametrize("finish", ["keyup", "release_all", "failed", "exception", "user_switch"])
def test_held_raw_keys_return_borrowed_focus_on_all_exit_paths(finish):
    pp = _make_interaction()
    foreground = [99999]

    def activate(hwnd, **_kwargs):
        foreground[0] = hwnd
        return True

    def send(_vk, *, is_up):
        if not is_up and finish == "exception":
            raise RuntimeError("input failed")
        return is_up or finish != "failed"

    with (
        patch.object(pp, "_target_hwnd", return_value=123456),
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", side_effect=lambda h: foreground[0] == h),
        patch("src.interaction.pp_interaction.win32gui.GetForegroundWindow", side_effect=lambda: foreground[0]),
        patch("src.interaction.pp_interaction.activate_window", side_effect=activate),
        patch("src.interaction.pp_interaction.get_cursor_pos", return_value=(25, 35)),
        patch("src.interaction.pp_interaction.set_cursor_pos") as cursor,
        patch("src.interaction.pp_interaction.unclip_cursor_if_background"),
        patch("src.interaction.pp_interaction.post_window_message", return_value=True),
        patch("src.interaction.pp_interaction.send_scancode_key", side_effect=send),
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        if finish == "exception":
            with pytest.raises(RuntimeError, match="input failed"):
                pp.send_key_down("w")
        elif finish == "failed":
            assert pp.send_key_down("w") is False
        else:
            assert pp.send_key_down("w")
            assert pp.send_key_down("lshift")
            assert foreground[0] == 123456
            assert pp.send_key_up("w")
            assert foreground[0] == 123456
            cursor.assert_not_called()
            if finish == "release_all":
                pp.release_all()
            else:
                if finish == "user_switch":
                    foreground[0] = 77777
                assert pp.send_key_up("lshift")
    assert foreground[0] == (77777 if finish == "user_switch" else 99999)
    assert not pp._pressed_fg_vks
    assert pp._key_focus_origin is None
    if finish == "user_switch":
        cursor.assert_not_called()
    else:
        cursor.assert_called_once_with(25, 35)


def test_framework_send_key_defaults_to_restoring_focus():
    pp = _make_interaction()

    with (
        patch.object(pp, "send_key_down", return_value=True) as key_down,
        patch.object(pp, "send_key_up", return_value=True) as key_up,
        patch("src.interaction.pp_interaction.time.sleep"),
    ):
        assert pp.send_key("esc") is True

    key_down.assert_called_once_with("esc", foreground=True, restore_focus=True)
    key_up.assert_called_once_with("esc", foreground=True)


def test_mouse_actions_return_false_when_target_guards_reject_input():
    pp = _make_interaction()

    with (
        patch.object(pp, "_target_hwnd", return_value=0),
        patch("src.interaction.pp_interaction.send_window_message") as send,
        patch("src.interaction.pp_interaction.post_window_message") as post,
    ):
        assert pp.click() is False
        assert pp.mouse_down() is False
        assert pp.mouse_up() is False

    send.assert_not_called()
    post.assert_not_called()
    assert not pp._held_mouse_buttons
    assert not pp._held_mouse_hwnds


def test_desktop_backend_refuses_stale_hwnd_when_switching_to_child():
    pp = _make_interaction()
    pp.hwnd_window.device_manager = SimpleNamespace(uses_child_session=lambda: True)
    with (
        patch("src.interaction.pp_interaction.is_valid_window", return_value=True),
        patch("src.interaction.pp_interaction.is_foreground", return_value=True),
        patch("src.interaction.pp_interaction.post_window_message", return_value=True) as post,
    ):
        assert not pp.send_key_down("e", foreground=False)
        post.assert_not_called()
