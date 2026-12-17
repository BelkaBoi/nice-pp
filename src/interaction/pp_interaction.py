"""《星布谷地》（Petit Planet）专用 Windows 交互层。

面向非 ChildSession 普通桌面运行，针对 Unity 2022.3 (IL2CPP) + MHYSDKInputSystem 封装：
- UI 操作默认后台执行：窗口消息 + WH_MOUSE_LL 租约保护 + 借光标物理位移累积回放；
- 原始键盘、相对视角与 Alt HUD 必要步骤按需置前，核对实际前台后输入并按约定还焦；
- 与 ChildSessionInteraction 对齐 move_relative / operate 等接口，便于 BasePPTask 透明路由。
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import win32api
import win32con
import win32gui
from ok.device.interaction import PostMessageInteraction
from ok.device.interaction_methods.keys import (
    MK_XBUTTON1,
    MK_XBUTTON2,
    WM_XBUTTONDOWN,
    WM_XBUTTONUP,
    XBUTTON1,
    get_mouse_button,
    is_mouse_button,
    vk_key_dict,
)
from ok.util.logger import Logger

from src.interaction.mouse_blocker import MouseInputBlocker
from src.interaction.window import (
    activate_window,
    clamp_to_virtual_screen,
    client_to_screen,
    get_cursor_pos,
    is_foreground,
    is_screen_point_clickable,
    is_valid_window,
    make_key_lparam,
    make_lparam,
    post_window_message,
    send_mouse_relative,
    send_scancode_key,
    send_window_message,
    set_cursor_pos,
    unclip_cursor_if_background,
    wake_background_window,
)

logger = Logger.get_logger(__name__)

# Unity EventSystem / ScrollRect 时序参数
_HOVER_SETTLE_S = 0.05
_CURSOR_RESTORE_SETTLE_S = 0.025
_MIN_CLICK_HOLD_S = 0.04
_DRAG_PRIME_THRESHOLD_PX = 14.0
_DRAG_STEP_INTERVAL_S = 0.014
_FOREGROUND_REBIND_DELAY_S = 0.15

# 系统级按键（如 Alt 走 WM_SYSKEYDOWN/UP）
_SYS_KEYS = {win32con.VK_MENU, win32con.VK_LMENU, win32con.VK_RMENU}

# 常用别名归一化到 ok-script vk_key_dict 可识别的键名
_KEY_ALIASES = {
    "escape": "ESC",
    "return": "ENTER",
    "ctrl": "LCONTROL",
    "lctrl": "LCONTROL",
    "rctrl": "RCONTROL",
    "shift": "LSHIFT",
    "lshift": "LSHIFT",
    "rshift": "RSHIFT",
    "alt": "LMENU",
    "lalt": "LMENU",
    "ralt": "RMENU",
    "pageup": "PRIOR",
    "pagedown": "NEXT",
    "del": "DELETE",
    "arrow_left": "LEFT",
    "arrow_right": "RIGHT",
}

_MOUSE_MSG_MAP = {
    "left": (win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, win32con.WM_LBUTTONUP),
    "right": (win32con.WM_RBUTTONDOWN, win32con.MK_RBUTTON, win32con.WM_RBUTTONUP),
    "middle": (win32con.WM_MBUTTONDOWN, win32con.MK_MBUTTON, win32con.WM_MBUTTONUP),
}

# 历史实机探针确认这些 Unity 原始按键没有可依赖的后台窗口消息路径。
_FOREGROUND_KEY_NAMES = frozenset(
    {
        "esc", "escape", "e", "w", "a", "s", "d", "f", "r",
        "lshift", "rshift", "lctrl", "rctrl", "lalt", "ralt", "alt",
        "tab", "space",
    }
)


def _key_name(key: Any) -> str:
    """把按键别名归一化，供动作能力判断使用（不参与 Win32 发送）。"""
    if isinstance(key, int):
        return {win32con.VK_ESCAPE: "esc", win32con.VK_TAB: "tab", win32con.VK_SPACE: "space"}.get(key, str(key))
    return str(key).strip().lower()


class PPInteraction(PostMessageInteraction):
    """普通桌面交互，按动作在窗口消息和前台输入之间分流。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._input_lock = threading.RLock()
        self._mouse_blocker = MouseInputBlocker()
        self._mouse_block_depth = 0
        self._operate_depth = 0
        self._saved_cursor: tuple[int, int] | None = None
        # 配对跟踪当前按下的键盘和鼠标键，供异常/退出时安全释放
        self._pressed_fg_vks: dict[int, int] = {}
        # 后台按键按 VK 记录实际投递的 HWND，断线重绑后不能把抬键发到新窗口。
        self._pressed_bg_vks: dict[int, int] = {}
        self._key_focus_origin: tuple[int, tuple[int, int]] | None = None
        self._fg_restore_flags: dict[int, bool] = {}
        self._held_mouse_buttons: dict[str, int] = {}
        self._held_mouse_hwnds: dict[str, int] = {}
        # BasePPTask 以该标记识别桌面后台交互层；实际前台语义由动作能力和任务标记决定。
        self.foreground_keyboard: bool = True
        # 任务级前台范围：完整前台任务只切焦一次，结束时统一处理可选还焦。
        self._foreground_scope_active: bool = False
        self._foreground_scope_origin: tuple[int, tuple[int, int]] | None = None
        self._foreground_scope_restore: bool = True
        # 后台借光标前是否校验目标点位于工作区安全边界（避开任务栏与屏外）
        self.check_clickable_work_area: bool = True

    def on_run(self) -> None:
        """框架在首帧前调用：仅显式前台任务开启任务级前台范围。"""
        task = self._current_task()
        if not getattr(task, "requires_foreground_input", False):
            return
        self.begin_foreground_scope(restore_focus=bool(getattr(task, "restore_focus_after_run", True)))

    def _current_task(self) -> Any:
        """通过设备管理器读取执行器当前任务，兼容 GUI、CLI 与 MCP 的同一入口。"""
        hwnd_window = getattr(self, "hwnd_window", None)
        device_manager = getattr(hwnd_window, "device_manager", None)
        executor = getattr(device_manager, "executor", None)
        return getattr(executor, "current_task", None)

    def begin_foreground_scope(self, *, restore_focus: bool = True) -> bool:
        """开启任务级前台范围；已处于范围内时不重复切焦。"""
        if self._foreground_scope_active:
            return True
        hwnd = self._target_hwnd()
        if not hwnd:
            return False
        # 置前前记录原焦点，任务结束时只在游戏仍前台且原窗口有效时归还。
        origin = (
            (int(win32gui.GetForegroundWindow() or 0), get_cursor_pos()) if not is_foreground(hwnd) else None
        )
        if not self.ensure_foreground():
            return False
        self._foreground_scope_active = True
        self._foreground_scope_restore = bool(restore_focus)
        self._foreground_scope_origin = origin
        return True

    def end_foreground_scope(self, *, restore_focus: bool | None = None) -> None:
        """任务退出点统一释放输入并按需归还任务开始前的前台窗口与光标。"""
        if not self._foreground_scope_active:
            return
        self._foreground_scope_active = False
        restore = self._foreground_scope_restore if restore_focus is None else bool(restore_focus)
        origin = self._foreground_scope_origin
        self._foreground_scope_origin = None
        try:
            self.release_all()
        finally:
            if restore and origin is not None:
                self._restore_focus(origin)

    def _restore_focus(self, origin: tuple[int, tuple[int, int]]) -> None:
        """仅在游戏仍前台且原窗口有效时归还焦点与光标。"""
        previous_window, previous_cursor = origin
        hwnd = self._target_hwnd()
        if is_foreground(hwnd) and is_valid_window(previous_window) and activate_window(
            previous_window, timeout=0.3
        ):
            unclip_cursor_if_background(hwnd)
            self._move_cursor_tracked(*previous_cursor)

    def on_destroy(self) -> None:
        """退出或重建设备时，安全释放所有按住的键鼠并卸载物理鼠标钩子。"""
        try:
            self.end_foreground_scope()
            self.release_all()
        finally:
            try:
                self._mouse_blocker.close()
            finally:
                super().on_destroy()

    def should_capture(self) -> bool:
        """支持 WGC 后台截图，无需窗口始终在前台。"""
        return True

    # ==================== 窗口与坐标辅助 ====================

    def _target_hwnd(self) -> int:
        manager = getattr(self.hwnd_window, "device_manager", None)
        uses_child_session = getattr(manager, "uses_child_session", None)
        if uses_child_session is not None and uses_child_session():
            # 切换捕获方式到远程代理时，旧交互实例可能仍持有有效的宿主窗口。
            return 0
        hwnd = self.hwnd
        if is_valid_window(hwnd):
            return int(hwnd)
        fallback = getattr(self.hwnd_window, "hwnd", 0)
        return int(fallback) if is_valid_window(fallback) else 0

    def _resolve_coords(self, x: int, y: int) -> tuple[int, int, int, int, int]:
        """将输入客户区坐标解析为 (client_x, client_y, abs_x, abs_y, client_lparam)。"""
        hwnd = self._target_hwnd()
        if x < 0 or y < 0:
            cx = round(self.capture.width * 0.5)
            cy = round(self.capture.height * 0.5)
        else:
            cx, cy = int(x), int(y)
        abs_x, abs_y = client_to_screen(hwnd, cx, cy) if hwnd else self.capture.get_abs_cords(cx, cy)
        self.mouse_pos = (cx, cy)
        return cx, cy, abs_x, abs_y, make_lparam(cx, cy)

    def _resolve_vk(self, key: Any) -> int:
        """将键名统一转换为 Windows 虚拟键码（VK）。"""
        if isinstance(key, int):
            return key
        raw = str(key).strip()
        upper = raw.upper()
        alias = _KEY_ALIASES.get(raw.lower())
        if alias and alias in vk_key_dict:
            return int(vk_key_dict[alias])
        if upper in vk_key_dict:
            return int(vk_key_dict[upper])
        if len(raw) == 1:
            vk = win32api.VkKeyScan(raw)
            if vk != -1:
                return int(vk & 0xFF)
        return int(self.get_key_by_str(raw))

    def _move_cursor_tracked(self, abs_x: int, abs_y: int) -> bool:
        """同步钩子期望锚点后再移动物理光标，防止借光标跳变混入用户物理位移累计。"""
        if hasattr(self._mouse_blocker, "set_expected_cursor"):
            self._mouse_blocker.set_expected_cursor(abs_x, abs_y)
        return set_cursor_pos(abs_x, abs_y)

    def _restore_cursor_with_replay(self, saved: tuple[int, int]) -> tuple[int, int]:
        """将光标原子还原到 ``saved + 借用期用户物理位移`` 并钳位在虚拟桌面内。"""
        dx, dy = (0, 0)
        if hasattr(self._mouse_blocker, "consume_accum_delta"):
            dx, dy = self._mouse_blocker.consume_accum_delta()
        target_x, target_y = saved[0] + dx, saved[1] + dy
        if dx or dy:
            target_x, target_y = clamp_to_virtual_screen(target_x, target_y)
        self._move_cursor_tracked(target_x, target_y)
        return target_x, target_y

    def _point_allowed_for_borrow(self, hwnd: int, abs_x: int, abs_y: int) -> bool:
        """在启用工作区边界校验时，阻止借光标落到系统任务栏或屏外区域。"""
        if not self.check_clickable_work_area or not hwnd or is_foreground(hwnd):
            return True
        allowed = is_screen_point_clickable(hwnd, abs_x, abs_y, check_work_area=True)
        if not allowed:
            logger.debug(f"Target point ({abs_x}, {abs_y}) is outside the safe clickable workspace; skipping background cursor borrowing")
        return allowed

    def ensure_foreground(self, *, timeout: float = 1.0, rebind_delay: float = _FOREGROUND_REBIND_DELAY_S) -> bool:
        """确保游戏窗口成为前台；若刚完成切焦则等待 Unity 重新绑定 Raw Input。"""
        hwnd = self._target_hwnd()
        if not hwnd:
            return False
        if is_foreground(hwnd):
            return True
        if not activate_window(hwnd, timeout=timeout):
            logger.warning(f"Failed to bring game window to front: hwnd={hwnd}")
            return False
        if rebind_delay > 0:
            time.sleep(rebind_delay)
        return self._foreground_ready(hwnd)

    def _foreground_ready(self, expected_hwnd: int) -> bool:
        """确保切焦后目标未变化且确实成为系统前台，防止向错误窗口继续输入。"""
        return bool(expected_hwnd and self._target_hwnd() == expected_hwnd and is_foreground(expected_hwnd))

    def _target_stable(self, expected_hwnd: int) -> bool:
        """后台输入前复核目标窗口仍有效且未切换，避免向错误窗口继续发送。"""
        return bool(expected_hwnd and self._target_hwnd() == expected_hwnd and is_valid_window(expected_hwnd))

    def input_ready(self) -> bool:
        """检查当前原始输入是否已正确指向游戏。"""
        hwnd = self._target_hwnd()
        return bool(hwnd and is_foreground(hwnd))

    def try_activate(self, force: bool = False) -> None:
        """后台唤醒 Unity 窗口消息循环并防范后台 ClipCursor 锁鼠。"""
        hwnd = self._target_hwnd()
        if not hwnd:
            return
        if force or not is_foreground(hwnd):
            wake_background_window(hwnd)
            unclip_cursor_if_background(hwnd)

    # ==================== 物理鼠标保护与批量操作上下文 ====================

    def block_input(self, *, lease_s: float = MouseInputBlocker.DEFAULT_LEASE_S) -> None:
        """临时阻断物理鼠标输入（可重入），不影响键盘。"""
        with self._input_lock:
            if self._mouse_block_depth == 0:
                self._mouse_blocker.start(lease_s=lease_s)
            elif hasattr(self._mouse_blocker, "renew_lease"):
                self._mouse_blocker.renew_lease(lease_s)
            self._mouse_block_depth += 1

    def unblock_input(self) -> None:
        """减少鼠标拦截计数，归零时卸载钩子。"""
        with self._input_lock:
            if self._mouse_block_depth <= 0:
                return
            self._mouse_block_depth -= 1
            if self._mouse_block_depth == 0:
                self._mouse_blocker.stop()

    @contextmanager
    def _borrowed_cursor(
        self,
        abs_x: int,
        abs_y: int,
        *,
        block: bool = True,
        restore: bool = True,
        lease_s: float = MouseInputBlocker.DEFAULT_LEASE_S,
    ):
        """在后台点击/拖拽/滚轮期间短时借用光标，结束后按位移回放原子还原。"""
        is_outer = self._operate_depth == 0
        saved: tuple[int, int] | None = None
        blocked = False
        try:
            if block and is_outer:
                self.block_input(lease_s=lease_s)
                blocked = True
            elif hasattr(self._mouse_blocker, "renew_lease"):
                self._mouse_blocker.renew_lease(lease_s)
            if is_outer:
                saved = get_cursor_pos()
            self._move_cursor_tracked(abs_x, abs_y)
            yield
        finally:
            try:
                restored_pos = saved
                if is_outer and restore and saved is not None:
                    time.sleep(_CURSOR_RESTORE_SETTLE_S)
                    restored_pos = self._restore_cursor_with_replay(saved)
                hwnd = self._target_hwnd()
                if hwnd:
                    unclip_cursor_if_background(hwnd, restored_pos if restore else None)
            finally:
                if blocked:
                    self.unblock_input()

    def operate(self, fun: Callable[[], Any], block: bool = True, restore_cursor: bool = True) -> Any:
        """批量输入上下文：包裹多步操作，只保存和位移回放还原一次物理光标。"""
        with self._input_lock:
            is_outer = self._operate_depth == 0
            blocked = False
            try:
                if block and is_outer:
                    self.block_input(lease_s=3.5)
                    blocked = True
                if is_outer:
                    self._saved_cursor = get_cursor_pos()
                self._operate_depth += 1
                return fun()
            finally:
                self._operate_depth = max(0, self._operate_depth - 1)
                try:
                    restored_pos = self._saved_cursor
                    if is_outer and restore_cursor and self._saved_cursor is not None:
                        time.sleep(_CURSOR_RESTORE_SETTLE_S)
                        restored_pos = self._restore_cursor_with_replay(self._saved_cursor)
                    hwnd = self._target_hwnd()
                    if is_outer and hwnd:
                        unclip_cursor_if_background(hwnd, restored_pos if restore_cursor else None)
                finally:
                    if is_outer:
                        self._saved_cursor = None
                    if blocked:
                        self.unblock_input()

    # ==================== 鼠标操作 ====================

    def move(self, x: int, y: int, down_btn: int = 0) -> int:
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not self._target_stable(hwnd):
                return 0
            wake_background_window(hwnd, settle=0.0)
            if not self._target_stable(hwnd):
                return 0
            _, _, abs_x, abs_y, lparam = self._resolve_coords(x, y)
            self._move_cursor_tracked(abs_x, abs_y)
            send_window_message(hwnd, win32con.WM_MOUSEMOVE, down_btn, lparam)
            return lparam

    def click(
        self,
        x: int = -1,
        y: int = -1,
        move_back: bool = False,
        name: str | None = None,
        down_time: float = _MIN_CLICK_HOLD_S,
        move: bool = True,
        key: str = "left",
        hold_alt: bool = False,
    ) -> bool:
        """后台安全点击；任一安全守卫拒绝动作时返回 False，避免上层误判已执行。"""
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd:
                return False
            btn_down, btn_mk, btn_up = _MOUSE_MSG_MAP.get(key, _MOUSE_MSG_MAP["left"])
            _, _, abs_x, abs_y, lparam = self._resolve_coords(x, y)
            hold = max(float(down_time), _MIN_CLICK_HOLD_S)

            if not wake_background_window(hwnd) or not self._target_stable(hwnd):
                return False

            if move and x >= 0 and y >= 0:
                if not self._point_allowed_for_borrow(hwnd, abs_x, abs_y):
                    return False
                # Unity New Input System 读取实时物理光标，必须借光标再发消息
                with self._borrowed_cursor(abs_x, abs_y, block=True, restore=True):
                    previous_foreground = 0
                    alt_pressed = False
                    try:
                        if hold_alt:
                            # 游戏的光标模式读取真实 Alt 状态，仅发窗口消息不能解锁 HUD 点击。
                            if not is_foreground(hwnd):
                                previous_foreground = int(win32gui.GetForegroundWindow() or 0)
                            alt_pressed = self.send_key_down("lalt", foreground=True)
                            if not alt_pressed or not self._foreground_ready(hwnd):
                                return False
                            time.sleep(0.04)
                            self._move_cursor_tracked(abs_x, abs_y)
                        if not self._target_stable(hwnd):
                            return False
                        if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, lparam):
                            return False
                        time.sleep(_HOVER_SETTLE_S)
                        if not self._target_stable(hwnd) or not send_window_message(hwnd, btn_down, btn_mk, lparam):
                            return False
                        try:
                            time.sleep(hold)
                        finally:
                            released = send_window_message(hwnd, btn_up, 0, lparam)
                    finally:
                        try:
                            if alt_pressed:
                                self.send_key_up("lalt", foreground=True)
                        finally:
                            # 先归还焦点，外层光标租约才能在游戏解除锁鼠后还原用户位置。
                            if (
                                previous_foreground and not self._foreground_scope_active
                                and self._foreground_ready(hwnd) and is_valid_window(previous_foreground)
                            ):
                                activate_window(previous_foreground, timeout=0.3)
            else:
                # 无坐标 / move=False 场景（如后台钓鱼收线）：直接投递消息，不干扰物理鼠标
                if not post_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, lparam):
                    return False
                if not self._target_stable(hwnd) or not post_window_message(hwnd, btn_down, btn_mk, lparam):
                    return False
                try:
                    time.sleep(hold)
                finally:
                    released = post_window_message(hwnd, btn_up, 0, lparam)
            return bool(released)

    def right_click(
        self,
        x: int = -1,
        y: int = -1,
        move_back: bool = False,
        name: str | None = None,
        down_time: float = _MIN_CLICK_HOLD_S,
    ) -> None:
        self.click(x, y, move_back=move_back, name=name, down_time=down_time, key="right")

    def middle_click(
        self,
        x: int = -1,
        y: int = -1,
        move_back: bool = False,
        name: str | None = None,
        down_time: float = _MIN_CLICK_HOLD_S,
    ) -> None:
        self.click(x, y, move_back=move_back, name=name, down_time=down_time, key="middle")

    def mouse_down(
        self,
        x: int = -1,
        y: int = -1,
        name: str | None = None,
        key: str = "left",
        move: bool = True,
    ) -> bool:
        """按下鼠标键并保持；只有消息目标通过全部校验后才记录持有状态。"""
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd:
                return False
            btn_down, btn_mk, _ = _MOUSE_MSG_MAP.get(key, _MOUSE_MSG_MAP["left"])
            _, _, abs_x, abs_y, lparam = self._resolve_coords(x, y)
            if not wake_background_window(hwnd) or not self._target_stable(hwnd):
                return False
            if move and x >= 0 and y >= 0:
                if not self._point_allowed_for_borrow(hwnd, abs_x, abs_y):
                    return False
                self._move_cursor_tracked(abs_x, abs_y)
                if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, lparam):
                    return False
                time.sleep(0.02)
            elif not post_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, lparam):
                return False
            if not self._target_stable(hwnd) or not send_window_message(hwnd, btn_down, btn_mk, lparam):
                return False
            self._held_mouse_buttons[key] = lparam
            self._held_mouse_hwnds[key] = hwnd
            return True

    def mouse_up(self, key: str = "left") -> bool:
        """释放鼠标键；始终发回按下时的原始窗口，不因目标切换误发到新窗口。"""
        with self._input_lock:
            lparam = self._held_mouse_buttons.pop(key, None)
            hwnd = self._held_mouse_hwnds.pop(key, self._target_hwnd())
            if lparam is None or not is_valid_window(hwnd):
                return False
            _, _, btn_up = _MOUSE_MSG_MAP.get(key, _MOUSE_MSG_MAP["left"])
            released = send_window_message(hwnd, btn_up, 0, lparam)
            unclip_cursor_if_background(hwnd)
            return bool(released)

    def scroll(self, x: int, y: int, scroll_amount: int) -> None:
        """后台滚轮：使用屏幕绝对坐标作为 WM_MOUSEWHEEL 的 LPARAM，并借光标刷新悬停。"""
        if not scroll_amount:
            return
        sign = 1 if scroll_amount > 0 else -1
        self.scroll_delta(x, y, dy=win32con.WHEEL_DELTA * sign, steps=abs(int(scroll_amount)), step_interval=0.025)

    def scroll_delta(
        self,
        x: int,
        y: int,
        *,
        dx: int = 0,
        dy: int = -120,
        steps: int = 1,
        step_interval: float = 0.025,
    ) -> bool:
        """按指定滚轮增量与步数执行后台滚动，支持纵向与横向滚轮。"""
        if not dx and not dy:
            return True
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd or not wake_background_window(hwnd) or not self._target_stable(hwnd):
                return False
            _, _, abs_x, abs_y, client_lp = self._resolve_coords(x, y)
            if not self._point_allowed_for_borrow(hwnd, abs_x, abs_y):
                return False
            screen_lp = make_lparam(abs_x, abs_y)
            repeat = max(1, min(16, int(steps or 1)))
            gap = max(0.0, min(0.2, float(step_interval)))
            wparam_y = win32api.MAKELONG(0, max(-32768, min(32767, int(dy)))) if dy else 0
            wparam_x = win32api.MAKELONG(0, max(-32768, min(32767, int(dx)))) if dx else 0

            with self._borrowed_cursor(abs_x, abs_y, block=True, restore=True):
                if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, client_lp):
                    return False
                time.sleep(0.04)
                for idx in range(repeat):
                    if not self._target_stable(hwnd):
                        return False
                    if dy and not send_window_message(hwnd, win32con.WM_MOUSEWHEEL, wparam_y, screen_lp):
                        return False
                    if dx and not send_window_message(hwnd, 0x020E, wparam_x, screen_lp):
                        return False
                    if idx + 1 < repeat and gap > 0:
                        time.sleep(gap)
            return True

    def swipe(
        self,
        from_x: int,
        from_y: int,
        to_x: int,
        to_y: int,
        duration: int = 500,
        settle_time: float = 0.1,
    ) -> bool:
        """后台平滑拖拽（duration 单位毫秒）：跨过 Unity 拖拽阈值，并用终点停顿消除 ScrollRect 惯性。"""
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd or not wake_background_window(hwnd) or not self._target_stable(hwnd):
                return False
            cx0, cy0, sx0, sy0, lp0 = self._resolve_coords(from_x, from_y)
            cx1, cy1, sx1, sy1, _ = self._resolve_coords(to_x, to_y)
            if not self._point_allowed_for_borrow(hwnd, sx0, sy0) or not self._point_allowed_for_borrow(hwnd, sx1, sy1):
                return False
            duration_s = max(0.08, float(duration) / 1000.0)
            hold_s = max(0.0, float(settle_time))
            dist = math.hypot(cx1 - cx0, cy1 - cy0)
            last_lp = lp0
            lease_s = max(MouseInputBlocker.DEFAULT_LEASE_S, duration_s + hold_s + 1.0)

            with self._borrowed_cursor(sx0, sy0, block=True, restore=True, lease_s=lease_s):
                if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, 0, lp0):
                    return False
                time.sleep(0.025)
                if not self._target_stable(hwnd) or not send_window_message(
                    hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lp0,
                ):
                    return False
                try:
                    time.sleep(0.015)
                    if not self._target_stable(hwnd):
                        return False
                    start_cx, start_cy, start_sx, start_sy = cx0, cy0, sx0, sy0
                    if dist >= 40.0:
                        # 先小步越过 Unity EventSystem 默认 pixelDragThreshold，稳定触发 OnBeginDrag
                        frac = min(_DRAG_PRIME_THRESHOLD_PX, dist * 0.10) / dist
                        start_cx = round(cx0 + (cx1 - cx0) * frac)
                        start_cy = round(cy0 + (cy1 - cy0) * frac)
                        start_sx = round(sx0 + (sx1 - sx0) * frac)
                        start_sy = round(sy0 + (sy1 - sy0) * frac)
                        last_lp = make_lparam(start_cx, start_cy)
                        self._move_cursor_tracked(start_sx, start_sy)
                        if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, win32con.MK_LBUTTON, last_lp):
                            return False
                        time.sleep(_DRAG_STEP_INTERVAL_S)

                    t0 = time.monotonic()
                    last_pt = (start_cx, start_cy)
                    while True:
                        if not self._target_stable(hwnd):
                            return False
                        if hasattr(self._mouse_blocker, "renew_lease"):
                            self._mouse_blocker.renew_lease(1.5)
                        elapsed = time.monotonic() - t0
                        u = min(1.0, elapsed / duration_s)
                        ratio = 1.0 - (1.0 - u) ** 3 if hold_s > 0 else u
                        cx = round(start_cx + (cx1 - start_cx) * ratio)
                        cy = round(start_cy + (cy1 - start_cy) * ratio)
                        sx = round(start_sx + (sx1 - start_sx) * ratio)
                        sy = round(start_sy + (sy1 - start_sy) * ratio)
                        if (cx, cy) != last_pt or u >= 1.0:
                            last_lp = make_lparam(cx, cy)
                            self._move_cursor_tracked(sx, sy)
                            if not send_window_message(hwnd, win32con.WM_MOUSEMOVE, win32con.MK_LBUTTON, last_lp):
                                return False
                            last_pt = (cx, cy)
                        if u >= 1.0:
                            break
                        time.sleep(min(_DRAG_STEP_INTERVAL_S, max(0.0, duration_s - (time.monotonic() - t0))))

                    # 终点按住衰减 ScrollRect 惯性速度
                    if hold_s > 0:
                        time.sleep(hold_s)
                finally:
                    released = send_window_message(hwnd, win32con.WM_LBUTTONUP, 0, last_lp)
                return released

    def move_mouse_relative(
        self,
        dx: int,
        dy: int,
        *,
        steps: int = 5,
        delay: float = 0.005,
        activate: bool = True,
    ) -> bool:
        """相对视角需要真实前台；动作结束或任务范围结束后归还焦点与光标。"""
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd:
                return False
            origin: tuple[int, tuple[int, int]] | None = None
            was_foreground = bool(activate and is_foreground(hwnd))
            if activate and not was_foreground:
                origin = (int(win32gui.GetForegroundWindow() or 0), get_cursor_pos())
            try:
                if activate and not was_foreground and not self.ensure_foreground():
                    return False
                if not self._foreground_ready(hwnd):
                    return False
                return send_mouse_relative(dx, dy, steps=steps, delay=delay)
            finally:
                # 用户已自行切走或任务仍在前台范围时，保持当前选择，不抢回旧窗口。
                if origin and not self._foreground_scope_active and self._foreground_ready(hwnd):
                    self._restore_focus(origin)

    def move_relative(self, dx: int, dy: int) -> bool:
        """兼容 ``ChildSessionInteraction.move_relative`` 签名的单步相对移动入口。"""
        return self.move_mouse_relative(dx, dy, steps=1, delay=0.0, activate=True)

    # ==================== 键盘操作 ====================

    def _resolve_foreground(self, key: Any, foreground: bool | None) -> bool:
        """显式参数优先；未指定时按动作能力和当前任务范围决定是否使用真实焦点。"""
        if foreground is not None:
            return bool(foreground)
        if self._foreground_scope_active:
            return True
        return _key_name(key) in _FOREGROUND_KEY_NAMES

    def _restore_key_focus(self, *, restore: bool = True) -> None:
        """归还最后一个原始键的焦点租约；用户已自行切窗时保留其新选择。"""
        if not restore:
            self._key_focus_origin = None
            return
        if self._foreground_scope_active or self._pressed_fg_vks or self._key_focus_origin is None:
            return
        origin = self._key_focus_origin
        self._key_focus_origin = None
        self._restore_focus(origin)

    def send_key(
        self,
        key: Any,
        down_time: float = 0.05,
        *,
        foreground: bool | None = None,
        restore_focus: bool = True,
    ) -> bool:
        """发送配对按键；默认归还借用的焦点，需要保留前台时须显式关闭还焦。"""
        with self._input_lock:
            use_fg = self._resolve_foreground(key, foreground)
            if not self.send_key_down(key, foreground=use_fg, restore_focus=restore_focus):
                return False
            try:
                time.sleep(max(float(down_time), 0.02))
            finally:
                released = self.send_key_up(key, foreground=use_fg)
            return released

    def send_key_down(
        self,
        key: Any,
        activate: bool = True,
        *,
        foreground: bool | None = None,
        restore_focus: bool = True,
    ) -> bool:
        """按下按键。支持后台原子突发 PostMessage 与前台 SendInput 扫描码双通道。"""
        with self._input_lock:
            if is_mouse_button(key):
                return self._post_xbutton(key, is_down=True)

            use_fg = self._resolve_foreground(key, foreground)
            vk = self._resolve_vk(key)

            if use_fg:
                hwnd = self._target_hwnd()
                if not hwnd:
                    return False
                if not is_foreground(hwnd):
                    if not activate:
                        return False
                    if self._key_focus_origin is None:
                        self._key_focus_origin = (int(win32gui.GetForegroundWindow() or 0), get_cursor_pos())
                try:
                    if activate and not self.ensure_foreground():
                        return False
                    if not self._foreground_ready(hwnd) or not send_scancode_key(vk, is_up=False):
                        return False
                    self._pressed_fg_vks[vk] = self._pressed_fg_vks.get(vk, 0) + 1
                    self._fg_restore_flags[vk] = bool(restore_focus)
                    return True
                finally:
                    self._restore_key_focus()

            hwnd = self._target_hwnd()
            if not self._target_stable(hwnd):
                return False
            # 后台按键把 WM_ACTIVATE + WM_SETFOCUS + WM_KEYDOWN 无间隙连续投递，避免帧边界清焦
            if activate and not is_foreground(hwnd):
                post_window_message(hwnd, win32con.WM_ACTIVATE, win32con.WA_ACTIVE, 0)
                post_window_message(hwnd, win32con.WM_SETFOCUS, 0, 0)
            msg = win32con.WM_SYSKEYDOWN if vk in _SYS_KEYS else win32con.WM_KEYDOWN
            lparam = make_key_lparam(vk, is_up=False, alt_down=(vk in _SYS_KEYS))
            ok = post_window_message(hwnd, msg, vk, lparam)
            if ok:
                self._pressed_bg_vks[vk] = hwnd
            return ok

    def send_key_up(
        self,
        key: Any,
        *,
        foreground: bool | None = None,
    ) -> bool:
        """抬起按键，带配对保护避免向前台其他窗口误发未配对 KEYUP。"""
        with self._input_lock:
            if is_mouse_button(key):
                return self._post_xbutton(key, is_down=False)

            vk = self._resolve_vk(key)

            # 按下时确定的通道必须配对释放，期间切窗不能把扫描码 KEYUP 变成窗口消息。
            if self._pressed_fg_vks.get(vk, 0) > 0:
                self._pressed_fg_vks[vk] -= 1
                restore = True
                if self._pressed_fg_vks[vk] <= 0:
                    self._pressed_fg_vks.pop(vk, None)
                    restore = self._fg_restore_flags.pop(vk, True)
                try:
                    return send_scancode_key(vk, is_up=True)
                finally:
                    self._restore_key_focus(restore=restore)

            hwnd = self._pressed_bg_vks.pop(vk, None)
            if not hwnd or not is_valid_window(hwnd):
                return False
            msg = win32con.WM_SYSKEYUP if vk in _SYS_KEYS else win32con.WM_KEYUP
            lparam = make_key_lparam(vk, is_up=True, alt_down=(vk in _SYS_KEYS))
            return post_window_message(hwnd, msg, vk, lparam)

    def input_text(self, text: str, activate: bool = True) -> bool:
        """向输入框后台投递字符（如兑换码输入），不抢占前台焦点。"""
        with self._input_lock:
            hwnd = self._target_hwnd()
            if not hwnd:
                return False
            if activate and not wake_background_window(hwnd):
                return False
            for ch in text:
                if not self._target_stable(hwnd):
                    return False
                if not post_window_message(hwnd, win32con.WM_CHAR, ord(ch), 0):
                    return False
                time.sleep(0.015)
            return True

    def release_all(self) -> None:
        """紧急/收尾清理：释放当前由本交互层按住的所有键盘和鼠标键，防止卡键。"""
        with self._input_lock:
            try:
                for vk in list(self._pressed_fg_vks):
                    send_scancode_key(vk, is_up=True)
            finally:
                self._pressed_fg_vks.clear()
                self._fg_restore_flags.clear()
                self._restore_key_focus()

            hwnd = self._target_hwnd()
            for vk, target in self._pressed_bg_vks.items():
                if is_valid_window(target):
                    msg = win32con.WM_SYSKEYUP if vk in _SYS_KEYS else win32con.WM_KEYUP
                    post_window_message(target, msg, vk, make_key_lparam(vk, is_up=True, alt_down=vk in _SYS_KEYS))
            for btn, lparam in self._held_mouse_buttons.items():
                release_hwnd = self._held_mouse_hwnds.get(btn, hwnd)
                if is_valid_window(release_hwnd):
                    _, _, btn_up = _MOUSE_MSG_MAP.get(btn, _MOUSE_MSG_MAP["left"])
                    post_window_message(release_hwnd, btn_up, 0, lparam)
            if hwnd:
                unclip_cursor_if_background(hwnd)
            self._pressed_bg_vks.clear()
            self._held_mouse_buttons.clear()
            self._held_mouse_hwnds.clear()

    def _post_xbutton(self, key: Any, *, is_down: bool) -> bool:
        hwnd = self._target_hwnd()
        if not hwnd:
            return False
        btn = get_mouse_button(key)
        lparam = make_lparam(*self.mouse_pos)
        if is_down:
            wake_background_window(hwnd, settle=0.0)
            mk = MK_XBUTTON1 if btn == XBUTTON1 else MK_XBUTTON2
            return post_window_message(hwnd, WM_XBUTTONDOWN, win32api.MAKELONG(mk, btn), lparam)
        return post_window_message(hwnd, WM_XBUTTONUP, win32api.MAKELONG(0, btn), lparam)
