"""ok-pp 统一任务运行时与三模式后台输入适配层。

为日常领奖、自动钓鱼、安全做菜、3D 自动寻路及 11 项常驻辅助提供统一 1280×720 画面归一化、
OCR 坐标映射、暂停感知时钟与三模式后台透明输入路由：
- ChildSession 宿主 / 内部模式：全部动作直通子会话独立输入队列，零宿主干扰；
- 普通桌面后台模式：UI 点击/滚动/拖拽与后台左键经 ``PPInteraction`` 零切焦执行，
  原始快捷键、3D 长按与相对视角按需置前后归还；采帧与等待不抢占宿主机焦点。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ok import Logger

from src.runtime.task_clock import task_time
from src.vision.paths import vision_path

logger = Logger.get_logger(__name__)

REFERENCE_SIZE = (1280, 720)
FULL_ROI = (0, 0, 1280, 720)

# 逻辑动作名 -> ok-pp 全局「游戏按键」配置键名与默认值
ACTION_TO_CONFIG_KEY: dict[str, tuple[str, str]] = {
    "phone": ("Phone", "esc"),
    "menu": ("Phone", "esc"),
    "tool_ring": ("Tool Ring", "tab"),
    "backpack": ("Backpack", "e"),
    "footprints": ("Loomi Footprints", "l"),
    "star_bay": ("Star Bay", "x"),
    "camera": ("Camera", "c"),
    "map": ("Map", "m"),
    "memo": ("Memo", "j"),
    "emote": ("Emote", "q"),
    "action_wheel": ("Emote", "q"),
    "life_guide": ("Life Guide", "g"),
    "events": ("Event Center", "f2"),
    "gacha": ("Starsea Voyage", "f3"),
    "interact": ("Interact", "f"),
    "skip": ("Interact", "f"),
    "jump": ("Vault", "space"),
    "food": ("Portable Food", "z"),
    "cursor": ("Show Cursor", "lalt"),
    "stow_tool": ("Quick Stow Tool", "r"),
    "slow_walk": ("Slow Walk", "lctrl"),
    "sprint": ("Sprint", "lshift"),
    "forward": ("Forward", "w"),
    "left": ("Left", "a"),
    "backward": ("Backward", "s"),
    "right": ("Right", "d"),
    "primary_action": ("Primary Action", "left"),
    "secondary_action": ("Sprint", "right"),
    "chat": ("Chat", "enter"),
}

# 这些逻辑动作已验证依赖 Unity 原始输入；改绑按键不应把同一动作改成后台窗口消息。
_RAW_INPUT_ACTIONS = frozenset(
    {
        "phone", "menu", "tool_ring", "backpack", "interact", "skip", "jump", "food",
        "cursor", "stow_tool", "slow_walk", "sprint", "forward", "backward", "left", "right",
    }
)

_MOUSE_BUTTON_NAMES = {
    0: "left",
    1: "right",
    2: "middle",
    "left": "left",
    "right": "right",
    "middle": "middle",
    "mouseleft": "left",
    "mouseright": "right",
    "mousemiddle": "middle",
}


@dataclass(frozen=True)
class OCRHit:
    """归一化到 1280×720 坐标系下的单条 OCR 识别结果。"""

    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


def find_text_multiline(
    runtime: Any,
    patterns: str | Iterable[str],
    *,
    roi: Sequence[int] = FULL_ROI,
    frame: np.ndarray | None = None,
) -> OCRHit | None:
    """先用单条 OCR 文本匹配；未命中时把多词关键词拆词，检查各词是否都出现在 ROI 内。

    英文 HUD 标签（如 ``Bazaar Guide``）在游戏内会折行显示，OCR 返回两条独立结果，
    单条 substring 查找会漏检。
    """
    hit = runtime.find_text(patterns, roi=roi, frame=frame)
    if hit is not None:
        return hit
    pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
    ocr_fn = getattr(runtime, "ocr", None)
    if not pattern_list or not callable(ocr_fn):
        return None
    hits = [
        h
        for h in (ocr_fn(roi=roi, frame=frame) or [])
        if str(getattr(h, "text", "") or "").strip()
    ]
    if not hits:
        return None
    folded = [(h, str(h.text).strip().casefold()) for h in hits]
    for pattern in pattern_list:
        tokens = [tok for tok in re.split(r"\s+", str(pattern).strip().casefold()) if tok]
        if len(tokens) < 2:
            continue
        if all(any(tok in text for _, text in folded) for tok in tokens):
            for h, text in folded:
                if tokens[0] in text:
                    return h
            return hits[0]
    return None


def normalize_frame_720p(frame: np.ndarray | None) -> np.ndarray | None:
    """将任意 16:9 游戏 BGR 帧缩放为 1280×720 连续数组，已为 720p 时零拷贝返回。"""
    if frame is None or not hasattr(frame, "shape") or frame.size == 0 or frame.ndim != 3:
        return None
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if w == REFERENCE_SIZE[0] and h == REFERENCE_SIZE[1]:
        return frame
    interp = cv2.INTER_AREA if (w >= REFERENCE_SIZE[0] and h >= REFERENCE_SIZE[1]) else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(frame, REFERENCE_SIZE, interpolation=interp))


def _normalize_box(box: Any) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    if hasattr(box, "x") and hasattr(box, "y"):
        w = getattr(box, "width", getattr(box, "w", 0))
        h = getattr(box, "height", getattr(box, "h", 0))
        return (int(box.x), int(box.y), int(w), int(h))
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    return None


def _resolve_button(button: int | str) -> str:
    if isinstance(button, str):
        return _MOUSE_BUTTON_NAMES.get(button.strip().lower(), "left")
    return _MOUSE_BUTTON_NAMES.get(int(button), "left")


def _is_execution_stopped(task: Any) -> bool:
    """统一判断当前任务或执行器是否已被停止/暂停（兼容 MCP 独占运行与 TaskTestCase 离线单测）。"""
    executor = getattr(task, "executor", None)
    if executor is None:
        return (not bool(getattr(task, "enabled", True))) or bool(getattr(task, "paused", False))

    exit_event = getattr(executor, "exit_event", None)
    if exit_event is not None and callable(getattr(exit_event, "is_set", None)) and exit_event.is_set():
        return True

    cur_job = getattr(executor, "current_job", None)
    if cur_job is not None and bool(getattr(cur_job, "cancel_requested", False)):
        return True

    is_exec_thread_fn = getattr(executor, "is_executor_thread", None)
    if callable(is_exec_thread_fn) and not is_exec_thread_fn():
        # TaskTestCase 在主线程直接调用 task.run() 时，真实 TaskExecutor 默认 paused=True 且 current_task=None
        if getattr(executor, "current_task", None) is not task:
            return False
        return (not bool(getattr(task, "enabled", True))) or bool(getattr(task, "paused", False))

    if not bool(getattr(task, "enabled", True)):
        return True
    if bool(getattr(task, "paused", False)):
        return True

    blocked_fn = getattr(executor, "blocked_by_pause", None)
    if callable(blocked_fn):
        return bool(blocked_fn())

    return bool(
        getattr(executor, "paused", False)
        and getattr(executor, "exclusive_owner", None) is None
        and not bool(getattr(executor, "debug_mode", False))
    )


@dataclass(frozen=True)
class KeyBinding:
    """按键逻辑绑定描述，供寻路与钓鱼巡逻状态机统一复用。"""

    kind: str  # "key" | "mouse"
    code: str | int


class PPInputAdapter:
    """面向钓鱼、寻路与常驻辅助的统一三模式输入适配器。

    所有按键/鼠标/视角操作均通过 ``BasePPTask`` 转发到当前 ``executor.interaction``，
    同时跟踪长按键鼠并在退出/停止时兜底释放，防止卡键。
    """

    def __init__(self, task: Any, *, allow_background: bool = True) -> None:
        self.task = task
        self.allow_background = bool(allow_background)
        self.capture_requires_foreground: bool = False
        self.held: set[str] = set()
        self.buttons: set[str] = set()
        self._bg_left_held: bool = False
        self.bindings: dict[str, KeyBinding] = {
            "forward": KeyBinding("key", "forward"),
            "backward": KeyBinding("key", "backward"),
            "left": KeyBinding("key", "left"),
            "right": KeyBinding("key", "right"),
            "jump": KeyBinding("key", "jump"),
            "sprint": KeyBinding("key", "sprint"),
            "interact": KeyBinding("key", "interact"),
            "skip": KeyBinding("key", "skip"),
            "tool_ring": KeyBinding("key", "tool_ring"),
            "map": KeyBinding("key", "map"),
            "food": KeyBinding("key", "food"),
        }

    def _down(self, binding: KeyBinding | str | int | None) -> bool:
        if binding is None:
            return False
        target = binding.code if isinstance(binding, KeyBinding) else binding
        return self.key_down(target)

    def _up(self, binding: KeyBinding | str | int | None) -> bool:
        if binding is None:
            return False
        target = binding.code if isinstance(binding, KeyBinding) else binding
        return self.key_up(target)

    def _resolve_action_key(self, key: str | int) -> str:
        if isinstance(key, int):
            return self.task.normalize_key_name(key)
        raw = str(key).strip()
        if raw in ACTION_TO_CONFIG_KEY:
            cfg_name, fallback = ACTION_TO_CONFIG_KEY[raw]
            resolved = self.task.game_key(cfg_name)
            if resolved:
                return self.task.normalize_key_name(resolved)
            return self.task.normalize_key_name(fallback)
        return self.task.normalize_key_name(raw)

    @property
    def stopped(self) -> bool:
        return _is_execution_stopped(self.task)

    def window_alive(self) -> bool:
        hwnd_adapter = self.task._hwnd_adapter()
        return bool(getattr(hwnd_adapter, "exists", False))

    def minimized(self) -> bool:
        from src.interaction.window import is_minimized

        window = self.task._hwnd_adapter()
        if getattr(window, "is_child_session", False):
            return False
        return is_minimized(getattr(window, "hwnd", 0))

    def foreground(self) -> bool:
        """仅允许已连接的子会话代理或当前桌面真正的前台窗口执行前台操作。"""
        if not self.window_alive():
            return False
        if self.task.is_child_session_mode:
            return True
        hwnd_adapter = self.task._hwnd_adapter()
        hwnd = int(getattr(hwnd_adapter, "hwnd", 0) or 0)
        from src.interaction.window import is_foreground

        return is_foreground(hwnd)

    @contextmanager
    def tool_wheel_scope(self):
        """让 Unity 在归还焦点前处理松键，子会话和外层前台任务自行管理焦点。"""
        if self.task.is_child_session_mode:
            yield
            return
        from src.interaction.game_window import check_input_privilege

        check_input_privilege(self.task._hwnd_adapter().hwnd)
        if self.foreground():
            yield
            return
        interaction = self.task._interaction()
        if not interaction.begin_foreground_scope():
            raise RuntimeError("Could not bring the game window to the foreground; cannot operate the tool wheel.")
        try:
            yield
        finally:
            interaction.end_foreground_scope()

    def capturable(self) -> bool:
        return self.window_alive() and not self.minimized()

    def check(self) -> None:
        executor = getattr(self.task, "executor", None)
        check_enabled = getattr(executor, "check_enabled", None)
        if callable(check_enabled):
            check_enabled()

    @property
    def generation(self) -> int:
        return 0

    def bg_left_down(self) -> bool:
        """纯后台按住鼠标左键（不抢焦、不移动宿主机光标，适用于钓鱼收线）。"""
        if self.stopped:
            return False
        if self._bg_left_held:
            return True
        ok = self.task.mouse_down_action(key="left", move=False)
        if ok:
            self._bg_left_held = True
        return ok

    def bg_left_up(self) -> bool:
        """释放后台左键按住状态。"""
        if not self._bg_left_held:
            return True
        try:
            return self.task.mouse_up_action(key="left")
        finally:
            self._bg_left_held = False

    def is_mouse_held(self, button: int | str = 0) -> bool:
        """兼容整数编号（0/1/2）与按钮名（left/right/middle）判断鼠标键是否处于按住态。"""
        btn = _resolve_button(button)
        return btn in self.buttons or button in self.buttons

    def mouse_down(self, button: int | str = 0) -> bool:
        if self.stopped:
            return False
        btn = _resolve_button(button)
        ok = self.task.mouse_down_action(key=btn, move=False)
        if ok:
            self.buttons.add(btn)
        return ok

    def mouse_up(self, button: int | str = 0) -> bool:
        btn = _resolve_button(button)
        self.buttons.discard(btn)
        self.buttons.discard(button)  # type: ignore[arg-type]
        return self.task.mouse_up_action(key=btn)

    def release_mouse(self, button: int | str = 0) -> None:
        if self.is_mouse_held(button):
            self.mouse_up(button)

    def force_release_mouse(self, button: int | str = 0) -> None:
        btn = _resolve_button(button)
        self.buttons.discard(btn)
        self.task.mouse_up_action(key=btn)
        if btn == "left":
            self._bg_left_held = False

    def click_mouse(self, button: int | str = 0, seconds: float = 0.05) -> bool:
        if self.stopped:
            return False
        btn = _resolve_button(button)
        return self.task.click_mouse_button(btn, down_time=max(0.02, float(seconds)))

    def key_down(self, key: str | int, *, foreground: bool | None = None) -> bool:
        if self.stopped:
            return False
        norm = self._resolve_action_key(key)
        if norm in ("left", "right", "middle"):
            return self.mouse_down(norm)
        ok = self.task.key_down_action(norm, foreground=foreground)
        if ok:
            self.held.add(norm)
        return ok

    def key_up(self, key: str | int, *, foreground: bool | None = None) -> bool:
        norm = self._resolve_action_key(key)
        if norm in ("left", "right", "middle"):
            return self.mouse_up(norm)
        self.held.discard(norm)
        return self.task.key_up_action(norm, foreground=foreground)

    def release_key(self, key: str | int) -> None:
        norm = self._resolve_action_key(key)
        if norm in self.held:
            self.key_up(norm)

    def hold(self, key: str | int, seconds: float) -> bool:
        if self.stopped:
            return False
        dur = max(0.0, float(seconds))
        if dur <= 0:
            return self.task.send_raw_key(self._resolve_action_key(key), down_time=0.04)
        if not self.key_down(key):
            return False
        try:
            self.wait(dur)
        finally:
            self.key_up(key)
        return True

    def wait(self, seconds: float, *, restore: bool = True) -> None:
        dur = max(0.0, float(seconds))
        if dur <= 0:
            return
        deadline = task_time.monotonic() + dur
        while task_time.monotonic() < deadline:
            if self.stopped:
                self.release()
                return
            self.check()
            rem = deadline - task_time.monotonic()
            if rem <= 0:
                break
            task_time.sleep(min(0.05, rem))

    def move_camera(self, dx: int, dy: int, *, steps: int = 1, delay: float = 0.0) -> bool:
        """发送相对视角位移（自动路由至 ChildSession / Pynput / PPInteraction）。"""
        if self.stopped:
            return False
        return bool(self.task.move_mouse_relative(int(dx), int(dy), steps=steps, delay=delay))

    def face_camera(self) -> dict[str, float]:
        """轻按 Ctrl+W 使角色面向当前镜头方向。"""
        self.release()
        hold_s, settle_s = 0.08, 0.35
        self.key_down("lctrl")
        try:
            self.key_down("forward")
            try:
                self.wait(hold_s, restore=False)
            finally:
                self.key_up("forward")
        finally:
            self.key_up("lctrl")
        self.wait(settle_s, restore=False)
        return {"hold_seconds": hold_s, "settle_seconds": settle_s}

    def release(self) -> None:
        """安全释放所有由本适配器按住的键盘与鼠标键。"""
        # 单个后端释放失败时仍须尝试其余输入，全部清理后再向调用方暴露首个异常。
        first_error = None
        for key in list(self.held):
            try:
                self.task.key_up_action(key)
            except Exception as exc:
                logger.exception("Failed to release keyboard input")
                if first_error is None:
                    first_error = exc
        self.held.clear()
        for btn in list(self.buttons):
            try:
                self.task.mouse_up_action(key=btn)
            except Exception as exc:
                logger.exception("Failed to release mouse input")
                if first_error is None:
                    first_error = exc
        self.buttons.clear()
        self.bg_left_up()
        self.task.release_all_inputs()
        if first_error is not None:
            raise first_error


class PPRuntime:
    """将 ``BasePPTask`` 封装为 1280×720 坐标系、三模式后台兼容的任务运行时。"""

    def __init__(
        self,
        task: Any,
        *,
        allow_background: bool = True,
        skip_key_override: str | None = None,
    ) -> None:
        self.task = task
        self.allow_background = bool(allow_background)
        self.skip_key_override = skip_key_override
        self._input = PPInputAdapter(task, allow_background=allow_background)
        self._last_frame_720p: np.ndarray | None = None
        self._last_frame_client: np.ndarray | None = None
        self._template_cache: dict[str, np.ndarray | None] = {}

    @property
    def stopped(self) -> bool:
        return _is_execution_stopped(self.task)

    @property
    def is_child_session_mode(self) -> bool:
        return bool(self.task.is_child_session_mode)

    @property
    def capture_vertical_scale(self) -> float:
        return 1.0

    def _use_background_input(self) -> bool:
        """判断当前是否应优先采用后台零切焦路径。"""
        if self.is_child_session_mode:
            return False
        return self.allow_background and not self._input.foreground()

    def _foreground_input(self) -> PPInputAdapter:
        return self._input

    def sleep(self, seconds: float) -> None:
        dur = max(0.0, float(seconds))
        if dur <= 0:
            return
        if self.stopped:
            self._input.release()
            return
        if dur <= 0.08:
            task_time.sleep(dur)
            if self.stopped:
                self._input.release()
            return
        deadline = task_time.monotonic() + dur
        while True:
            if self.stopped:
                self._input.release()
                return
            rem = deadline - task_time.monotonic()
            if rem <= 0:
                return
            task_time.sleep(min(0.05, rem))

    def log(self, text: str, *, detail: bool = False, ui_text: str | None = None) -> None:
        msg = text if ui_text is None else ui_text
        if detail:
            log_debug = getattr(self.task, "log_debug", None)
            if callable(log_debug):
                log_debug(text)
                return
        self.task.log_info(msg)

    def diagnostic(self, tag: str, message: str = "") -> None:
        """记录本地调试日志（不向任何外部服务上传数据）。"""
        self.log(f"[{tag}] {message}".strip(), detail=True)

    def capture(self, *, stop_on_bad_frame: bool = True) -> np.ndarray:
        """抓取下一帧并归一化至 1280×720 BGR 图像。"""
        executor = getattr(self.task, "executor", None)
        dm = getattr(executor, "device_manager", None)
        capture_method = getattr(dm, "capture_method", None)
        can_capture = getattr(executor, "can_capture", None)

        raw = None
        # 离屏 ImageCaptureMethod 未注入有效测试图像（images 为空或仅含空路径）或设备不可捕获时，
        # 避免陷入 TaskExecutor.next_frame 阻塞等待
        is_empty_image_capture = (
            capture_method is not None
            and type(capture_method).__name__ == "ImageCaptureMethod"
            and not any(getattr(capture_method, "images", None) or ())
        )
        if not is_empty_image_capture and not (callable(can_capture) and not can_capture()):
            raw = self.task.next_frame()

        norm = normalize_frame_720p(raw)
        if norm is None:
            if stop_on_bad_frame:
                raise RuntimeError("No valid game frame captured")
            return np.zeros((720, 1280, 3), dtype=np.uint8)
        self._last_frame_720p = norm
        self._last_frame_client = raw
        return norm

    def click(
        self,
        x: int,
        y: int,
        *,
        post_delay: float = 0.45,
        hold_alt: bool = False,
        key: str = "left",
    ) -> bool:
        if self.stopped:
            return False
        ok = self.task.click_720p(x, y, hold_alt=hold_alt, key=key, after_sleep=post_delay)
        return bool(ok)

    def click_box(self, box: Sequence[int], *, post_delay: float = 0.45) -> bool:
        norm = _normalize_box(box)
        if norm is None:
            return False
        x, y, w, h = norm
        return self.click(x + w // 2, y + h // 2, post_delay=post_delay)

    def move(self, x: int, y: int) -> bool:
        if self.stopped:
            return False
        cx, cy = self.task.scale_720p_to_client(x, y)
        interaction = self.task._interaction()
        if interaction is None or not hasattr(interaction, "move"):
            return False
        interaction.move(cx, cy)
        return True

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 160,
        end_hold_ms: int = 300,
        post_delay: float = 0.35,
    ) -> bool:
        if self.stopped:
            return False
        return bool(
            self.task.swipe_720p(
                x1,
                y1,
                x2,
                y2,
                duration_ms=duration_ms,
                end_hold_ms=end_hold_ms,
                after_sleep=post_delay,
            )
        )

    def scroll(
        self,
        x: int,
        y: int,
        *,
        dx: int = 0,
        dy: int = -120,
        steps: int = 1,
        step_interval: float = 0.025,
        post_delay: float = 0.25,
    ) -> bool:
        if self.stopped:
            return False
        return bool(
            self.task.scroll_720p(
                x,
                y,
                dx=dx,
                dy=dy,
                steps=steps,
                step_interval=step_interval,
                after_sleep=post_delay,
            )
        )

    def press_key(
        self,
        target: str | int,
        *,
        post_delay: float = 0.4,
        allow_brief_focus: bool | None = None,
    ) -> bool:
        """未指定时由 PPInteraction 按动作能力自动分流；显式 False 保持纯后台语义。"""
        if self.stopped:
            return False
        action = target if isinstance(target, str) else None
        if target == "skip" and self.skip_key_override:
            # 对话配置保存的是物理键名，left 在逻辑动作表中另指角色向左移动。
            norm = self.task.normalize_key_name(self.skip_key_override)
        else:
            norm = self._input._resolve_action_key(target)
        if norm in ("left", "right", "middle"):
            ok = self.task.click_mouse_button(norm, down_time=0.05, after_sleep=post_delay)
            return bool(ok)
        foreground = allow_brief_focus
        if foreground is None and action in _RAW_INPUT_ACTIONS:
            foreground = True
        return bool(
            self.task.send_raw_key(
                norm,
                down_time=0.05,
                after_sleep=post_delay,
                foreground=foreground,
                restore_focus=True,
            )
        )

    def hold_key(self, target: str | int, seconds: float) -> bool:
        return self._input.hold(target, seconds)

    def input_text(self, text: str) -> bool:
        if self.stopped:
            return False
        return self.task.input_text_action(text)

    def move_camera(self, dx: int, dy: int, *, steps: int = 1, delay: float = 0.0) -> bool:
        return self._input.move_camera(dx, dy, steps=steps, delay=delay)

    def ocr(
        self,
        *,
        roi: Sequence[int] = FULL_ROI,
        expected: Sequence[str] | None = None,
        frame: np.ndarray | None = None,
    ) -> list[OCRHit]:
        """在 1280×720 ROI 区域执行 ok-script 内置 OnnxOCR，返回 720p 坐标系 ``OCRHit`` 列表。"""
        image = self.capture() if frame is None else normalize_frame_720p(frame)
        if image is None:
            return []
        rx, ry, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        x2, y2 = min(1280, rx + rw), min(720, ry + rh)
        rx, ry = max(0, rx), max(0, ry)
        if rw <= 0 or rh <= 0 or x2 <= rx or y2 <= ry:
            return []

        # 框架的 OCR 调试框采用捕获像素；送入同尺寸图像，再仅将业务结果转回参考坐标。
        cw, ch = self.task.frame_size()
        if image is self._last_frame_720p and self._last_frame_client is not None:
            image = self._last_frame_client
        elif frame is not None and frame.shape[:2] == (ch, cw):
            image = frame
        if (image.shape[1], image.shape[0]) != (cw, ch):
            image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
        raw_boxes = (
            self.task.ocr(
                x=rx / 1280.0,
                y=ry / 720.0,
                to_x=x2 / 1280.0,
                to_y=y2 / 720.0,
                frame=image,
                target_height=720,
                log=False,
            )
            or []
        )

        patterns = [re.compile(p) for p in expected] if expected else None
        hits: list[OCRHit] = []
        for item in raw_boxes:
            text = str(getattr(item, "name", "") or "").strip()
            if not text:
                continue
            if patterns and not any(p.search(text) for p in patterns):
                continue
            bx = round(item.x * 1280 / cw)
            by = round(item.y * 720 / ch)
            right = round((item.x + item.width) * 1280 / cw)
            bottom = round((item.y + item.height) * 720 / ch)
            bx, by = max(rx, bx), max(ry, by)
            bw, bh = min(x2, right) - bx, min(y2, bottom) - by
            conf = float(getattr(item, "confidence", 1.0) or 1.0)
            if bw > 0 and bh > 0:
                hits.append(OCRHit(text=text, box=(bx, by, bw, bh), score=conf))
        return hits

    def find_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        frame: np.ndarray | None = None,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
        if not pattern_list:
            return None
        hits = self.ocr(roi=roi, frame=frame)
        for pattern in pattern_list:
            folded_pattern = str(pattern).casefold()
            for hit in hits:
                if regex:
                    if re.search(pattern, hit.text):
                        return hit
                elif exact:
                    if hit.text.casefold() == folded_pattern:
                        return hit
                else:
                    if folded_pattern in hit.text.casefold():
                        return hit
        return None

    def click_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        post_delay: float = 0.65,
        frame: np.ndarray | None = None,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        hit = self.find_text(patterns, roi=roi, frame=frame, exact=exact, regex=regex)
        if hit is None:
            return None
        if self.click_box(hit.box, post_delay=post_delay):
            return hit
        return None

    def wait_for_text(
        self,
        patterns: str | Iterable[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        timeout: float = 5.0,
        interval: float = 0.45,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        deadline = task_time.monotonic() + max(0.1, float(timeout))
        while not self.stopped:
            hit = self.find_text(patterns, roi=roi, exact=exact, regex=regex)
            if hit is not None:
                return hit
            if task_time.monotonic() >= deadline:
                return None
            self.sleep(interval)
        return None

    def load_vision_bgr(self, rel_path: str) -> np.ndarray | None:
        """按 ``assets/vision/<rel_path>`` 缓存加载 BGR 模板图像。"""
        if rel_path in self._template_cache:
            return self._template_cache[rel_path]
        path = vision_path(*Path(rel_path).parts)
        if not path.is_file():
            self._template_cache[rel_path] = None
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        img = np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None
        self._template_cache[rel_path] = img
        return img

    def find_template(
        self,
        templates: str | Sequence[str],
        *,
        roi: Sequence[int] = FULL_ROI,
        threshold: float = 0.8,
        frame: np.ndarray | None = None,
    ) -> tuple[int, int, int, int] | None:
        tpl_list = [templates] if isinstance(templates, str) else list(templates)
        image = self.capture() if frame is None else normalize_frame_720p(frame)
        if image is None:
            return None
        rx, ry, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        crop = image[ry : ry + rh, rx : rx + rw]
        for rel in tpl_list:
            tpl = self.load_vision_bgr(rel)
            if tpl is None:
                continue
            th, tw = tpl.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) >= threshold:
                return (rx + int(max_loc[0]), ry + int(max_loc[1]), tw, th)
        return None

    def release(self) -> None:
        self._input.release()
