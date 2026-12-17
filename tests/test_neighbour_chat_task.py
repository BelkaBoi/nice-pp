"""友邻循环闲聊任务的流程、设置与安全停机单元测试（全 mock 隔离，零真实副作用）。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.runtime.pp_runtime import OCRHit
from src.tasks.NeighbourChatTask import (
    BUBBLE_INTERIOR_ROI,
    NeighbourChatResult,
    NeighbourChatTask,
    _classify_choice_hits,
    _group_choice_hits,
    _is_chat_option,
    _is_closing_option,
    _is_submenu_open_option,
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
        nested_menu: bool = False,
        closing_farewell: bool = False,
        chat_from_other: str | None = None,
        ignore_chat_clicks: int = 0,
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
        self.nested_menu = nested_menu
        self.in_submenu = False
        self.closing_farewell = closing_farewell
        self.chat_from_other = chat_from_other
        self.ignore_chat_clicks = ignore_chat_clicks
        self.chat_count = 0
        self.dialogue_advances = 0
        self.actions: list[tuple[str, Any]] = []
        self.clicks: list[tuple[int, int]] = []
        self.clicked_texts: list[str] = []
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
        if self.nested_menu:
            if self.in_submenu:
                options = ("You should try this outfit!", "Let's chat!", "All good. See ya!")
            else:
                options = (
                    "Starsea Voyage, here I come!",
                    "Let's head to the Galactic Bazaar!",
                    "Actually, there's something else...",
                    "All good. See ya!",
                )
            return [OCRHit(text, (900, 297 + i * 68, 260, 40), 0.99) for i, text in enumerate(options)]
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
            elif self.state == "farewell":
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
            if text is not None:
                self.clicked_texts.append(text)
            if self.nested_menu and not self.in_submenu and text == "Actually, there's something else...":
                self.in_submenu = True
            elif (text == self.chat_option and self.chat_option is not None) or (
                text == self.chat_from_other and self.chat_from_other is not None
            ):
                if self.ignore_chat_clicks > 0:
                    self.ignore_chat_clicks -= 1
                else:
                    self.state = "dialogue"
                    self.chat_count += 1
                    self.dialogue_advances = 0
            elif text == self.closing_option and self.closing_option is not None:
                self.state = "farewell" if self.closing_farewell else "world"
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
        if self.runtime.state == "farewell":
            return DialogueHit("teardrop", "continue_cream.png", 1.0, 1.0)
        return None


@pytest.mark.parametrize(
    "text",
    [
        "Let's have a quick chat!",
        "Can we talk for a bit?",
        "Have a conversation",
        "随便聊两句",
        "Want to catch up?",
        "Got a sec?",
        "Got a minute?",
        "Do you have a second?",
        "Have a moment?",
        "Free to talk?",
    ],
)
def test_varied_chat_prompts_are_classified_as_chat(text):
    assert _is_chat_option(text)


@pytest.mark.parametrize(
    "text",
    [
        "See ya!",
        "See you around!",
        "Bye for now!",
        "Cya!",
        "All good. See ya!",
        "Catch you later!",
        "Take care!",
        "Gotta run!",
        "I'll get back to you...",
        "回头见",
        "拜拜",
    ],
)
def test_varied_goodbye_prompts_are_classified_as_closing(text):
    assert _is_closing_option(text)


def test_normal_player_chat_reply_is_not_mistaken_for_goodbye():
    assert not _is_closing_option("Seems something slipped into the mix there.")


def test_submenu_open_only_matches_explicit_more_options_prompts():
    assert _is_submenu_open_option("Actually, there's something else...")
    assert _is_submenu_open_option("其实还有别的事……")
    assert not _is_submenu_open_option("Starsea Voyage, here I come!")
    assert not _is_submenu_open_option("Starsea Voyag, here I come!")


def test_multiline_menu_ocr_fragments_are_grouped_per_choice_pill():
    hits = [
        OCRHit("come!", (900, 190, 60, 30), 0.95),
        OCRHit("Starsea Voyage, here I", (900, 165, 260, 30), 0.95),
        OCRHit("Let's head to the", (900, 270, 200, 30), 0.95),
        OCRHit("Galacti", (900, 300, 80, 30), 0.95),
        OCRHit("Actually,", (900, 360, 110, 30), 0.95),
        OCRHit("there's somethin", (900, 390, 200, 30), 0.95),
        OCRHit("else..", (900, 415, 70, 30), 0.95),
        OCRHit("All good. See ya!", (900, 475, 200, 30), 0.95),
    ]
    pills = ((880, 150, 340, 90), (880, 250, 340, 90), (880, 345, 340, 100), (880, 455, 340, 70))
    grouped = _group_choice_hits(hits, pills)
    chat, close, others = _classify_choice_hits(grouped)
    assert chat is None
    assert close is not None and close.text == "All good. See ya!"
    assert len(others) == 1
    assert "somethin" in others[0].text.casefold()
    assert _is_submenu_open_option(others[0].text)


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


def test_nested_neighbour_menu_opens_safe_submenu_before_chatting():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option="Let's chat!",
        closing_option="All good. See ya!",
        nested_menu=True,
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=1,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(1, "max_rounds_reached", True)
    assert rt.chat_count == 1
    assert rt.clicked_texts[:2] == ["Actually, there's something else...", "Let's chat!"]
    assert "Starsea Voyage, here I come!" not in rt.clicked_texts
    assert "Let's head to the Galactic Bazaar!" not in rt.clicked_texts
    assert "You should try this outfit!" not in rt.clicked_texts


def test_two_option_goodbye_menu_treats_unique_safe_option_as_chat():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option=None,
        closing_option="Talk to you later!",
        other_options=("Mind hanging out for a bit?",),
        chat_from_other="Mind hanging out for a bit?",
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=1,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(1, "max_rounds_reached", True)
    assert rt.chat_count == 1
    assert rt.clicked_texts[0] == "Mind hanging out for a bit?"


def test_chat_click_retry_never_presses_leave_when_menu_lingers():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option="Got a minute?",
        closing_option="Talk to you later!",
        ignore_chat_clicks=1,
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=1,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(1, "max_rounds_reached", True)
    assert rt.chat_count == 1
    assert rt.clicked_texts.count("Got a minute?") == 2
    assert "Talk to you later!" not in rt.clicked_texts


def test_chat_click_failure_does_not_click_leave_or_count_chat():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option="Got a minute?",
        closing_option="Talk to you later!",
        ignore_chat_clicks=99,
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=1,
            delay_between_chats=0.1,
            max_failures=1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(0, "chat_unavailable", False)
    assert rt.chat_count == 0
    assert rt.clicked_texts
    assert "Talk to you later!" not in rt.clicked_texts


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


def test_goodbye_farewell_bubble_is_dismissed_before_returning():
    clock = _FakeClock()
    rt = _FakeRuntime(
        clock,
        chat_option=None,
        closing_option="All good. See ya!",
        closing_farewell=True,
    )
    with patch("src.tasks.NeighbourChatTask.task_time", clock):
        result = run_neighbour_chat(
            rt,
            max_rounds=1,
            delay_between_chats=0.1,
            detector=_FakeDetector(rt),
        )
    assert result == NeighbourChatResult(0, "chat_unavailable", False)
    assert rt.state == "world"
    assert rt.keys.count("interact") >= 2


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
