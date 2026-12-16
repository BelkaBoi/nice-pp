"""友邻循环闲聊任务的流程、设置与安全停机单元测试（全 mock 隔离，零真实副作用）。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from src.runtime.pp_runtime import OCRHit
from src.tasks.NeighbourChatTask import (
    BUBBLE_INTERIOR_ROI,
    NeighbourChatResult,
    NeighbourChatTask,
    run_neighbour_chat,
)
from src.vision.dialogue_pickup_vision import DialogueHit


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeRuntime:
    """无副作用的状态机：world -> menu -> dialogue -> world，记录所有输入动作。"""

    def __init__(
        self,
        clock: _FakeClock,
        *,
        prompt_present: bool = True,
        prompt_name: str = "Elsasani",
        chat_option: str | None = "Chat",
        closing_option: str | None = "Maybe later",
        other_options: tuple[str, ...] = (),
        stop_after_chats: int | None = None,
        dialogue_open_fails: bool = False,
    ) -> None:
        self.clock = clock
        self.stopped = False
        self.state = "world"
        self.prompt_present = prompt_present
        self.prompt_name = prompt_name
        self.chat_option = chat_option
        self.closing_option = closing_option
        self.other_options = other_options
        self.stop_after_chats = stop_after_chats
        self.dialogue_open_fails = dialogue_open_fails
        self.chat_count = 0
        self.dialogue_advances = 0
        self.actions: list[tuple[str, Any]] = []
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[str] = []
        self.logs: list[str] = []
        self.stop_action_index: int | None = None
        self.world_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        self.cream_frame = self._make_cream_frame()

    @staticmethod
    def _make_cream_frame() -> np.ndarray:
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        rx, ry, rw, rh = BUBBLE_INTERIOR_ROI
        frame[ry : ry + rh, rx : rx + rw] = (212, 234, 236)
        return frame

    def _menu_hits(self) -> list[OCRHit]:
        hits: list[OCRHit] = []
        y = 297
        if self.chat_option is not None:
            hits.append(OCRHit(self.chat_option, (900, y, 160, 40), 0.99))
            y += 68
        if self.closing_option is not None:
            hits.append(OCRHit(self.closing_option, (900, y, 160, 40), 0.99))
            y += 68
        for text in self.other_options:
            hits.append(OCRHit(text, (900, y, 160, 40), 0.99))
            y += 68
        return hits

    def _hit_for_box(self, box: tuple[int, int, int, int]) -> str | None:
        for hit in self._menu_hits():
            if hit.box == box:
                return hit.text
        return None

    def capture(self, *, stop_on_bad_frame: bool = True) -> np.ndarray:
        return self.world_frame if self.state == "world" else self.cream_frame

    def find_template(
        self,
        templates: Any,
        *,
        roi: Any = None,
        threshold: float = 0.8,
        frame: Any = None,
    ) -> tuple[int, int, int, int] | None:
        if self.state == "world" and self.prompt_present:
            return (850, 400, 18, 20)
        return None

    def find_text(
        self,
        patterns: Any,
        *,
        roi: Any = None,
        frame: Any = None,
        exact: bool = False,
        regex: bool = False,
    ) -> Any:
        if self.state != "world" or not self.prompt_present:
            return None
        pattern = patterns[0] if isinstance(patterns, (list, tuple)) else patterns
        if str(pattern).casefold() in self.prompt_name.casefold():
            return SimpleNamespace(text=self.prompt_name, box=(870, 390, 120, 30))
        return None

    def ocr(self, *, roi: Any = None, frame: Any = None) -> list[OCRHit]:
        if self.state == "menu":
            return self._menu_hits()
        return []

    def press_key(self, key: str, *, post_delay: float = 0.0, **kwargs: Any) -> None:
        self.keys.append(key)
        self.actions.append(("press", key))
        if key == "interact":
            if self.state == "world":
                if not self.dialogue_open_fails:
                    self.state = "menu"
            elif self.state == "dialogue":
                self.dialogue_advances += 1
                if self.dialogue_advances >= 2:
                    self.state = "world"
        self.clock.sleep(post_delay)

    def click(self, x: int, y: int, *, post_delay: float = 0.0, **kwargs: Any) -> bool:
        self.clicks.append((int(x), int(y)))
        self.actions.append(("click", (int(x), int(y))))
        if self.state == "dialogue":
            self.dialogue_advances += 1
            if self.dialogue_advances >= 2:
                self.state = "world"
        self.clock.sleep(post_delay)
        return True

    def click_box(self, box: Any, *, post_delay: float = 0.0) -> bool:
        x, y, w, h = (int(v) for v in box)
        self.clicks.append((x + w // 2, y + h // 2))
        self.actions.append(("click_box", tuple(box)))
        if self.state == "menu":
            text = self._hit_for_box(tuple(box))
            if text == self.chat_option and self.chat_option is not None:
                self.state = "dialogue"
                self.chat_count += 1
                self.dialogue_advances = 0
            elif text == self.closing_option and self.closing_option is not None:
                self.state = "world"
        self.clock.sleep(post_delay)
        return True

    def sleep(self, seconds: float) -> None:
        self.clock.sleep(seconds)
        if (
            self.stop_after_chats is not None
            and self.chat_count >= self.stop_after_chats
            and self.state == "world"
            and not self.stopped
        ):
            self.stopped = True
            self.stop_action_index = len(self.actions)

    def log(self, msg: str, *, detail: bool = False) -> None:
        self.logs.append(msg)

    def release(self) -> None:
        return None


class _FakeDetector:
    ready = True

    def __init__(self, runtime: _FakeRuntime) -> None:
        self.runtime = runtime

    def detect(self, frame: np.ndarray, *, include_waiting: bool = False) -> DialogueHit | None:
        if self.runtime.state == "menu":
            hits = self.runtime._menu_hits()
            boxes = tuple(hit.box for hit in hits)
            return DialogueHit(
                "choice",
                f"choice_{len(boxes)}",
                1.0,
                1.0,
                box=boxes[0] if boxes else (900, 297, 160, 40),
                choice_count=len(boxes),
                choice_boxes=boxes,
            )
        if self.runtime.state == "dialogue":
            return DialogueHit("typing", "bubble_quote.png", 1.0, 1.0)
        return None


def test_task_metadata_and_default_settings():
    def _base_init(self: Any, *args: Any, **kwargs: Any) -> None:
        self.default_config = {}
        self.config_description = {}
        self.config_type = {}
        self.config = {}

    with patch("src.tasks.BasePPTask.BasePPTask.__init__", _base_init):
        task = NeighbourChatTask()
    assert task.name == "Spam Chat with Neighbours"
    assert task.group_name == "Life & Navigation"
    assert task.default_config["Neighbour Name"] == ""
    assert task.default_config["Navigation Timeout (sec)"] == 70
    assert task.default_config["Max Chat Rounds"] == 0
    assert task.default_config["Delay Between Chats (sec)"] == 1.5
    assert task.default_config["Stop If Chat Option Missing"] is True
    for key in task.default_config:
        assert key in task.config_description
    assert task.config_type["Neighbour Name"] == {"type": "line_edit"}
    assert task.config_type["Max Chat Rounds"]["min"] == 0
    assert task.config_type["Delay Between Chats (sec)"]["max"] == 60


def test_loop_chats_until_max_rounds_reached():
    clock = _FakeClock()
    rt = _FakeRuntime(clock)
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=2,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(2, "max_rounds_reached", True)
    assert rt.chat_count == 2
    assert rt.keys.count("interact") >= 4
    # 每轮都从友邻菜单选择聊天项，而不是送礼等其它选项
    chat_clicks = [box for action, box in rt.actions if action == "click_box"]
    assert len(chat_clicks) == 2
    assert all(box[1] == 297 for box in chat_clicks)


def test_unlimited_chat_runs_until_stopped_without_extra_input():
    clock = _FakeClock()
    rt = _FakeRuntime(clock, stop_after_chats=3)
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=0,
            delay_between_chats=0.5,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(3, "stopped", False)
    assert rt.chat_count == 3
    assert rt.stop_action_index is not None
    assert len(rt.actions) == rt.stop_action_index


def test_missing_chat_option_stops_safely_and_never_clicks_unsafe_choices():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option=None,
        closing_option="Maybe later",
        other_options=("Gift", "Go to Galactic Bazaar"),
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=0,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(0, "chat_unavailable", False)
    assert rt.chat_count == 0
    closing_hits = [hit for hit in rt._menu_hits() if hit.text == "Maybe later"]
    closing_centers = {(hit.box[1] + hit.box[3] // 2) for hit in closing_hits}
    assert rt.clicks
    assert all(cy in closing_centers for _, cy in rt.clicks)


def test_menu_with_only_unsafe_options_makes_no_clicks():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option=None,
        closing_option=None,
        other_options=("Gift", "Neighbor Outfit"),
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=0,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(0, "chat_unavailable", False)
    assert rt.clicks == []
    assert rt.chat_count == 0


def test_no_prompt_without_name_fails_without_sending_any_input():
    clock = _FakeClock()
    rt = _FakeRuntime(clock, prompt_present=False)
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(rt, neighbour_name="", max_rounds=1, detector=_FakeDetector(rt))
    assert result == NeighbourChatResult(0, "no_neighbour_prompt", False)
    assert rt.actions == []


def test_named_neighbour_navigates_when_prompt_is_for_another_target():
    clock = _FakeClock()
    rt = _FakeRuntime(clock, prompt_name="Other")
    nav = MagicMock()

    def _navigate(name: str, *, timeout_s: float) -> bool:
        rt.prompt_name = name
        return True

    nav.navigate_to.side_effect = _navigate
    with (
        patch("src.tasks.NeighbourChatTask.task_time", clock),
        patch("src.tasks.NeighbourChatTask.start_map_tracking", return_value=True) as track,
        patch("src.tasks.NeighbourChatTask.BeaconNavigator", return_value=nav),
    ):
        result = run_neighbour_chat(
            rt,
            neighbour_name="Mobai",
            max_rounds=1,
            delay_between_chats=0.1,
            navigation_timeout=85,
            detector=_FakeDetector(rt),
        )
    track.assert_called_once_with(rt, "Mobai", category="Neighbors")
    nav.navigate_to.assert_called_once_with("Mobai", timeout_s=85.0)
    assert result == NeighbourChatResult(1, "max_rounds_reached", True)
    assert rt.chat_count == 1


def test_task_run_passes_settings_and_updates_info():
    task = NeighbourChatTask.__new__(NeighbourChatTask)
    task.config = {
        "Neighbour Name": " Mobai ",
        "Navigation Timeout (sec)": 95,
        "Max Chat Rounds": 4,
        "Delay Between Chats (sec)": 2.5,
        "Stop If Chat Option Missing": False,
    }
    task.info_set = MagicMock()
    runtime = MagicMock()
    result = NeighbourChatResult(4, "max_rounds_reached", True)
    with (
        patch("src.tasks.NeighbourChatTask.PPRuntime", return_value=runtime) as runtime_cls,
        patch("src.tasks.NeighbourChatTask.run_neighbour_chat", return_value=result) as runner,
    ):
        assert task.run() is True
    runtime_cls.assert_called_once_with(task, allow_background=True)
    assert runner.call_args.args[0] is runtime
    kwargs = runner.call_args.kwargs
    assert kwargs["neighbour_name"] == "Mobai"
    assert kwargs["navigation_timeout"] == 95.0
    assert kwargs["max_rounds"] == 4
    assert kwargs["delay_between_chats"] == 2.5
    assert kwargs["stop_if_chat_missing"] is False
    assert callable(kwargs["on_chat_completed"])
    runtime.release.assert_called_once()
    task.info_set.assert_any_call("Chats Completed", 4)
    task.info_set.assert_any_call("Status", "Completed")
