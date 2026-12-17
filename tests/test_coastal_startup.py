"""海岸巡逻起步时离开街市与等待本星就绪的回归。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.tasks import _coastal_fishing_engine as engine_module
from src.tasks._coastal_fishing_engine import CoastalFishingEngine


@pytest.fixture
def location(monkeypatch):
    bazaar, loading, home = (np.full((720, 1280, 3), i, dtype=np.uint8) for i in range(3))
    runtime = MagicMock(stopped=False)
    runtime.task.loop.return_value = iter(range(3))
    runtime.capture.return_value = bazaar
    runtime.find_text.return_value = SimpleNamespace(center=(870, 45))
    runtime.click.return_value = True
    monkeypatch.setattr(engine_module, "is_in_bazaar", lambda _r, f: f is bazaar)
    monkeypatch.setattr(engine_module, "_is_main_hud", lambda _r, f: f is bazaar or f is home)
    return runtime, bazaar, loading, home


def test_enabled_return_leaves_bazaar_and_waits_for_home(location):
    runtime, bazaar, loading, home = location
    runtime.capture.side_effect = [bazaar, bazaar, loading, home]

    assert CoastalFishingEngine()._prepare_start_location(runtime, allow_map_return=True)
    runtime.click.assert_called_once_with(870, 45, hold_alt=True, post_delay=0.8)
    assert runtime.capture.call_count == 4
    runtime._foreground_input.return_value.release.assert_called_once()


def test_disabled_return_does_not_leave_bazaar(location):
    runtime, *_ = location

    assert not CoastalFishingEngine()._prepare_start_location(runtime, allow_map_return=False)
    runtime.click.assert_not_called()
    runtime.task.loop.assert_not_called()


def test_home_start_does_not_click_exit(location):
    runtime, _, _, home = location
    runtime.capture.return_value = home

    assert CoastalFishingEngine()._prepare_start_location(runtime, allow_map_return=True)
    runtime.click.assert_not_called()
    runtime.task.loop.assert_not_called()


def test_unconfirmed_transition_does_not_start_patrol_or_repeat_exit(location):
    runtime, *_ = location

    assert not CoastalFishingEngine()._prepare_start_location(runtime, allow_map_return=True)
    runtime.click.assert_called_once()


def test_cancelled_start_has_no_input(location):
    runtime, *_ = location
    runtime.stopped = True

    assert not CoastalFishingEngine()._prepare_start_location(runtime, allow_map_return=True)
    runtime.click.assert_not_called()
