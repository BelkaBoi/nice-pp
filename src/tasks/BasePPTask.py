"""ok-pp 任务基类：统一封装三模式后台输入路由、暂停感知轮询与游戏键位读取。"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, Literal

from ok import BaseTask, TaskDisabledException

from src.config import game_key_option
from src.core.ok_compat import _patch_session_input

RuntimeMode = Literal["child_session_host", "child_session_internal", "desktop_background"]


class BasePPTask(BaseTask):
    """ok-pp 所有任务的统一基类。

    屏蔽三种运行模式之间的底层输入差异：
    - ``child_session_host``：宿主经 ``ChildSessionInteraction`` 驱动子会话内游戏；
    - ``child_session_internal``：应用本身运行在 ChildSession 内（如经 ok-manager 调度）；
    - ``desktop_background``：普通 Windows 桌面，优先走 ``PPInteraction`` 无感后台交互。
    """

    requires_foreground_input = False

    def __init__(self, *args, **kwargs):
        _patch_session_input()
        super().__init__(*args, **kwargs)
        self._active_time_paused_total: float = 0.0
        self._seen_executor_pause_start: float | None = None
        self._task_pause_started_at: float | None = None
        self._held_input_keys: set[str] = set()
        self._held_input_buttons: set[str] = set()

    # ==================== 运行模式感知 ====================

    def _interaction(self) -> Any:
        return getattr(getattr(self, "executor", None), "interaction", None)

    def _device_manager(self) -> Any:
        return getattr(getattr(self, "executor", None), "device_manager", None)

    def _hwnd_adapter(self) -> Any:
        executor = getattr(self, "executor", None)
        if executor is not None:
            interaction = getattr(executor, "interaction", None)
            if interaction is not None and getattr(interaction, "hwnd_window", None) is not None:
                return interaction.hwnd_window
            dm = getattr(executor, "device_manager", None)
            if dm is not None and getattr(dm, "hwnd_window", None) is not None:
                return dm.hwnd_window
        return getattr(self, "hwnd", None)

    @property
    def runtime_mode(self) -> RuntimeMode:
        """返回当前任务所处的后台运行模式。"""
        hwnd_adapter = self._hwnd_adapter()
        interaction = self._interaction()
        if getattr(hwnd_adapter, "is_child_session", False) or (
            interaction is not None and type(interaction).__name__ == "ChildSessionInteraction"
        ):
            return "child_session_host"
        if getattr(self._device_manager(), "in_child_session", False):
            return "child_session_internal"
        return "desktop_background"

    @property
    def is_child_session_mode(self) -> bool:
        """当前是否运行在 ChildSession 隔离环境（宿主控子会话或处于子会话内部）。"""
        return self.runtime_mode in ("child_session_host", "child_session_internal")

    # ==================== 暂停感知时钟与循环 ====================

    def pause(self):
        if getattr(self, "_task_pause_started_at", None) is None:
            self._task_pause_started_at = time.monotonic()
        self.release_all_inputs()
        return super().pause()

    def disable(self):
        """禁用/停止任务时立即释放所有长按键鼠，避免任务退出间隙卡键。"""
        try:
            return super().disable()
        finally:
            self.release_all_inputs()

    def unpause(self):
        started = getattr(self, "_task_pause_started_at", None)
        if started is not None:
            self._active_time_paused_total = getattr(self, "_active_time_paused_total", 0.0) + max(
                0.0, time.monotonic() - started
            )
            self._task_pause_started_at = None
        return super().unpause()

    def active_time(self) -> float:
        """返回排除框架与任务暂停时长后的单调活跃时钟（秒）。"""
        now = time.monotonic()
        paused_total = getattr(self, "_active_time_paused_total", 0.0)
        seen_pause_start = getattr(self, "_seen_executor_pause_start", None)
        executor = getattr(self, "executor", None)

        current_executor_pause = 0.0
        executor_pause_start = getattr(executor, "pause_start", None)
        # Headless MCP 独占执行期间常规调度器保持 paused=True，但当前任务本身处于活跃运行态
        in_exclusive_run = getattr(executor, "exclusive_owner", None) is not None
        if executor is not None and executor_pause_start is not None and not in_exclusive_run:
            if seen_pause_start is None:
                # 首次读取时同步基线，避免把任务启动前的历史暂停计入本次任务
                if getattr(executor, "paused", False):
                    current_executor_pause = max(0.0, time.time() - float(executor_pause_start))
                else:
                    self._seen_executor_pause_start = float(executor_pause_start)
            elif float(executor_pause_start) != seen_pause_start:
                duration = max(0.0, time.time() - float(executor_pause_start))
                if getattr(executor, "paused", False):
                    current_executor_pause = duration
                else:
                    paused_total += duration
                    self._active_time_paused_total = paused_total
                    self._seen_executor_pause_start = float(executor_pause_start)

        task_pause_started = getattr(self, "_task_pause_started_at", None)
        current_task_pause = max(0.0, now - task_pause_started) if task_pause_started is not None else 0.0
        return now - paused_total - current_executor_pause - current_task_pause

    def wait_for_input_ready(self) -> None:
        """检查普通桌面目标连接，不因游戏失焦挂起后台任务。"""
        if self.is_child_session_mode:
            return
        hwnd = self._hwnd_adapter()
        if hwnd is not None and not hwnd.exists:
            raise TaskDisabledException("Game window disconnected")

    def loop(
        self,
        time_out: float = 10.0,
        *,
        yield_frame: bool = True,
        raise_if_time_out: bool | type[BaseException] | BaseException = True,
        interval: float = 0.0,
    ) -> Iterator[Any]:
        """暂停感知的超时轮询生成器，替代裸写 ``while time.monotonic()``。

        基于 ``self.active_time()`` 计时（任务或执行器暂停期间计时自动冻结），默认每轮产出下一帧。
        """
        start = self.active_time()
        limit = max(0.0, float(time_out))
        executor = getattr(self, "executor", None)
        check_enabled = getattr(executor, "check_enabled", None)
        while self.active_time() - start < limit:
            if callable(check_enabled):
                check_enabled()
            yield self.next_frame() if yield_frame else None
            if not yield_frame and interval > 0:
                self.sleep(interval)

        if raise_if_time_out is True:
            raise TimeoutError(f"Loop time out after {limit:.2f}s.")
        if isinstance(raise_if_time_out, BaseException):
            raise raise_if_time_out
        if isinstance(raise_if_time_out, type) and issubclass(raise_if_time_out, BaseException):
            raise raise_if_time_out(f"Loop time out after {limit:.2f}s.")

    # ==================== 游戏键位与统一输入 ====================

    def game_key(self, name: str) -> str:
        """按中文动作名取游戏按键，例如 ``self.game_key("交互")``。"""
        keys = self.get_global_config(game_key_option)
        return keys.get(name) or game_key_option.default_config[name]

    def press(
        self,
        name: str,
        *,
        down_time: float = 0.05,
        after_sleep: float = 0.2,
        restore_focus: bool = True,
        foreground: bool | None = None,
    ) -> None:
        """按一次游戏内按键，在三种后台模式下自动路由最优通道。

        - ChildSession 模式（宿主控/子会话内）：直接发往子会话独立队列，不触发宿主切焦恢复；
        - 非 ChildSession 桌面模式：后台消息与礼让借焦扫描码双通道，原始输入结束后归还焦点。
        """
        self.send_raw_key(
            self.game_key(name), down_time=down_time, after_sleep=after_sleep,
            foreground=foreground, restore_focus=restore_focus,
        )

    def operate(self, fun: Callable[[], Any], *, block: bool = True, restore_cursor: bool = True) -> Any:
        """在批量鼠标保护上下文中执行多步 UI 点击；在 ChildSession / Pynput 模式下自动直通执行。"""
        interaction = self._interaction()
        if hasattr(interaction, "operate"):
            return interaction.operate(fun, block=block, restore_cursor=restore_cursor)
        return fun()

    def move_mouse_relative(self, dx: int, dy: int, *, steps: int = 5, delay: float = 0.005) -> bool:
        """发送相对鼠标位移以转动 3D 视角，自动兼容 PPInteraction、ChildSessionInteraction 与 Pynput。"""
        interaction = self._interaction()
        if interaction is None:
            return False

        if hasattr(interaction, "move_mouse_relative"):
            return bool(interaction.move_mouse_relative(dx, dy, steps=steps, delay=delay))

        # ChildSessionInteraction 暴露 move_relative(dx, dy)，按步长平滑拆分转发至子会话
        if hasattr(interaction, "move_relative"):
            total_steps = max(1, int(steps))
            base_dx, rem_dx = divmod(abs(int(dx)), total_steps)
            base_dy, rem_dy = divmod(abs(int(dy)), total_steps)
            sign_x = 1 if dx >= 0 else -1
            sign_y = 1 if dy >= 0 else -1
            for i in range(total_steps):
                step_dx = sign_x * (base_dx + (1 if i < rem_dx else 0))
                step_dy = sign_y * (base_dy + (1 if i < rem_dy else 0))
                if step_dx == 0 and step_dy == 0:
                    continue
                if interaction.move_relative(step_dx, step_dy) is False:
                    return False
                if delay > 0 and i + 1 < total_steps:
                    self.sleep(delay)
            return True

        return False

    # ==================== 跨三模式统一键鼠与 720p 坐标桥接 ====================

    @staticmethod
    def normalize_key_name(key: str | int) -> str:
        """将虚拟键码或按键别名归一为三模式交互层通用键名。"""
        if isinstance(key, int):
            vk = int(key)
            if 65 <= vk <= 90 or 48 <= vk <= 57:
                return chr(vk).lower()
            if 112 <= vk <= 135:
                return f"f{vk - 111}"
            vk_map = {
                8: "backspace",
                9: "tab",
                13: "enter",
                16: "lshift",
                17: "lctrl",
                18: "lalt",
                27: "esc",
                32: "space",
                33: "pageup",
                34: "pagedown",
                35: "end",
                36: "home",
                37: "arrow_left",
                38: "up",
                39: "arrow_right",
                40: "down",
                45: "insert",
                46: "delete",
                160: "lshift",
                161: "rshift",
                162: "lctrl",
                163: "rctrl",
                164: "lalt",
                165: "ralt",
            }
            return vk_map.get(vk, str(vk))
        raw = str(key).strip().lower()
        alias_map = {
            "escape": "esc",
            "return": "enter",
            "ctrl": "lctrl",
            "control": "lctrl",
            "shift": "lshift",
            "alt": "lalt",
            "menu": "lalt",
            "mouseleft": "left",
            "mouseright": "right",
            "mousemiddle": "middle",
        }
        return alias_map.get(raw, raw)

    def send_raw_key(
        self,
        key: str | int,
        *,
        down_time: float = 0.05,
        after_sleep: float = 0.0,
        restore_focus: bool = True,
        foreground: bool | None = None,
    ) -> bool:
        """直接按键名或 VK 码触发一次按键，自动兼容三种后台运行模式。"""
        norm = self.normalize_key_name(key)
        if norm in ("left", "right", "middle"):
            return self.click_mouse_button(norm, down_time=down_time, after_sleep=after_sleep)
        interaction = self._interaction()
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            ok = bool(
                interaction.send_key(
                    norm,
                    down_time=down_time,
                    foreground=foreground,
                    restore_focus=restore_focus,
                )
            )
            if ok and after_sleep > 0:
                self.sleep(after_sleep)
            return ok
        self.send_key(norm, down_time=down_time, after_sleep=after_sleep)
        return True

    def key_down_action(
        self,
        key: str | int,
        *,
        foreground: bool | None = None,
    ) -> bool:
        """按下并保持指定键盘键或鼠标键，配套调用 ``key_up_action``。"""
        norm = self.normalize_key_name(key)
        if norm in ("left", "right", "middle"):
            return self.mouse_down_action(key=norm, move=False)
        interaction = self._interaction()
        if interaction is None:
            return False
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            if not interaction.send_key_down(norm, foreground=foreground):
                return False
        else:
            self.send_key_down(norm)
        self._held_input_keys.add(norm)
        return True

    def key_up_action(
        self,
        key: str | int,
        *,
        foreground: bool | None = None,
    ) -> bool:
        """释放指定键盘键或鼠标键。"""
        norm = self.normalize_key_name(key)
        if norm in ("left", "right", "middle"):
            return self.mouse_up_action(key=norm)
        interaction = self._interaction()
        if interaction is None:
            return False
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            result = bool(interaction.send_key_up(norm, foreground=foreground))
            self._held_input_keys.discard(norm)
            return result
        self.send_key_up(norm)
        getattr(self, "_held_input_keys", set()).discard(norm)
        return True

    def click_mouse_button(
        self,
        key: str = "left",
        *,
        down_time: float = 0.05,
        after_sleep: float = 0.0,
    ) -> bool:
        """原地点击鼠标按键（不移动物理光标，用于 3D 场景动作如赶海/捕虫/抛竿收竿）。"""
        interaction = self._interaction()
        if interaction is None:
            return False
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            interaction.click(-1, -1, down_time=down_time, move=False, key=key)
        else:
            interaction.click(-1, -1, down_time=down_time, key=key)
        if after_sleep > 0:
            self.sleep(after_sleep)
        return True

    def mouse_down_action(
        self,
        x: int = -1,
        y: int = -1,
        *,
        key: str = "left",
        move: bool = False,
    ) -> bool:
        """按下并保持鼠标按键（默认原地不移动光标，便于后台钓鱼收线）。"""
        interaction = self._interaction()
        if interaction is None:
            return False
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            interaction.mouse_down(x, y, key=key, move=move)
        else:
            interaction.mouse_down(x, y, key=key)
        self._held_input_buttons.add(key)
        return True

    def mouse_up_action(self, *, key: str = "left") -> bool:
        """释放鼠标按键。"""
        interaction = self._interaction()
        if interaction is None:
            return False
        interaction.mouse_up(key=key)
        getattr(self, "_held_input_buttons", set()).discard(key)
        return True

    def input_text_action(self, text: str) -> bool:
        """向当前聚焦的游戏输入框投递文本（三模式兼容）。"""
        interaction = self._interaction()
        if interaction is None or not hasattr(interaction, "input_text"):
            return False
        interaction.input_text(str(text))
        return True

    def release_all_inputs(self) -> None:
        """释放当前可能被交互层按住的所有键盘和鼠标按键，防止退出或异常时卡键。"""
        if (
            not self._held_input_keys and not self._held_input_buttons
            and getattr(self.executor, "current_task", None) is not self
        ):
            return
        interaction = self._interaction()
        if interaction is None:
            return
        if hasattr(interaction, "release_all"):
            interaction.release_all()
            self._held_input_keys.clear()
            self._held_input_buttons.clear()
        else:
            # 子会话与 Pynput 没有全量释放接口，只归还本任务实际持有的输入。
            for key in tuple(getattr(self, "_held_input_keys", ())):
                interaction.send_key_up(key)
                self._held_input_keys.discard(key)
            for button in tuple(getattr(self, "_held_input_buttons", ())):
                interaction.mouse_up(key=button)
                self._held_input_buttons.discard(button)

    def frame_size(self) -> tuple[int, int]:
        """返回当前捕获画面的 ``(width, height)``，未捕获时回退为 ``(1920, 1080)``。"""
        frame = getattr(self, "frame", None)
        if frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2:
            h, w = int(frame.shape[0]), int(frame.shape[1])
            if w > 0 and h > 0:
                return w, h
        w = int(getattr(self, "width", 0) or 0)
        h = int(getattr(self, "height", 0) or 0)
        if w > 0 and h > 0:
            return w, h
        return (1920, 1080)

    def scale_720p_to_client(self, x720: float, y720: float) -> tuple[int, int]:
        """将 1280×720 归一化坐标映射到当前捕获客户区像素坐标。"""
        cw, ch = self.frame_size()
        x = max(0, min(cw - 1, round(float(x720) * cw / 1280.0)))
        y = max(0, min(ch - 1, round(float(y720) * ch / 720.0)))
        return int(x), int(y)

    def click_720p(
        self,
        x720: float,
        y720: float,
        *,
        down_time: float = 0.04,
        after_sleep: float = 0.0,
        hold_alt: bool = False,
        key: str = "left",
    ) -> bool:
        """按 1280×720 参考坐标执行三模式透明点击。"""
        cx, cy = self.scale_720p_to_client(x720, y720)
        interaction = self._interaction()
        if interaction is None:
            return False
        if not self.is_child_session_mode and hasattr(interaction, "foreground_keyboard"):
            interaction.click(cx, cy, down_time=down_time, move=True, key=key, hold_alt=hold_alt)
        elif hold_alt:
            self.key_down_action("lalt")
            try:
                self.sleep(0.06)
                interaction.click(cx, cy, down_time=down_time, key=key)
                self.sleep(0.03)
            finally:
                self.key_up_action("lalt")
        else:
            interaction.click(cx, cy, down_time=down_time, key=key)
        if after_sleep > 0:
            self.sleep(after_sleep)
        return True

    def scroll_720p(
        self,
        x720: float,
        y720: float,
        *,
        dx: int = 0,
        dy: int = -120,
        steps: int = 1,
        step_interval: float = 0.025,
        after_sleep: float = 0.0,
    ) -> bool:
        """按 1280×720 参考坐标执行三模式透明滚轮滚动。"""
        cx, cy = self.scale_720p_to_client(x720, y720)
        interaction = self._interaction()
        if interaction is None:
            return False
        if hasattr(interaction, "scroll_delta"):
            ok = bool(
                interaction.scroll_delta(
                    cx,
                    cy,
                    dx=dx,
                    dy=dy,
                    steps=steps,
                    step_interval=step_interval,
                )
            )
        else:
            notches = max(1, round(abs(dy) / 120.0)) * max(1, int(steps))
            amount = notches if dy >= 0 else -notches
            interaction.scroll(cx, cy, amount)
            ok = True
        if ok and after_sleep > 0:
            self.sleep(after_sleep)
        return ok

    def swipe_720p(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 180,
        end_hold_ms: int = 250,
        after_sleep: float = 0.0,
    ) -> bool:
        """按 1280×720 参考坐标执行三模式透明拖拽。"""
        cx1, cy1 = self.scale_720p_to_client(x1, y1)
        cx2, cy2 = self.scale_720p_to_client(x2, y2)
        interaction = self._interaction()
        if interaction is None:
            return False
        settle_s = max(0.0, float(end_hold_ms) / 1000.0)
        interaction.swipe(cx1, cy1, cx2, cy2, int(max(80, duration_ms)), settle_time=settle_s)
        if after_sleep > 0:
            self.sleep(after_sleep)
        return True

    def ensure_foreground(self) -> bool:
        """确保目标游戏窗口就绪可接收输入（ChildSession 宿主模式下仅置前子会话内窗口）。"""
        if self.runtime_mode == "child_session_host":
            hwnd_adapter = self._hwnd_adapter()
            if hwnd_adapter is not None and hasattr(hwnd_adapter, "bring_to_front"):
                return bool(hwnd_adapter.bring_to_front())
            return False

        interaction = self._interaction()
        if hasattr(interaction, "ensure_foreground"):
            return bool(interaction.ensure_foreground())

        hwnd_adapter = self._hwnd_adapter()
        if hwnd_adapter is not None and hasattr(hwnd_adapter, "bring_to_front"):
            return bool(hwnd_adapter.bring_to_front())
        return False
