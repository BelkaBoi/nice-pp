"""抛竿确认使用相同的画面和取消边界，路径恢复策略仍由各任务决定。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.tasks._bazaar_bridge_engine import BazaarBridgeFishingEngine
from src.tasks._coastal_fishing_engine import CoastalFishingEngine
from src.tasks.BasePPTask import BasePPTask


def _runtime():
    task = BasePPTask.__new__(BasePPTask)
    task._executor = SimpleNamespace()
    clock = [0.0]
    task.active_time = lambda: clock[0]
    runtime = MagicMock(task=task, stopped=False)
    runtime.capture.return_value = np.ones((720, 1280, 3), np.uint8)
    runtime.ocr.return_value = []
    runtime.find_text.return_value = None
    runtime.sleep.side_effect = lambda sec: clock.__setitem__(0, clock[0] + sec)
    return runtime


@pytest.mark.parametrize("engine", [CoastalFishingEngine, BazaarBridgeFishingEngine])
def test_cancel_during_cast_wait_never_captures_another_frame(engine):
    runtime = _runtime()
    runtime.sleep.side_effect = lambda _: setattr(runtime, "stopped", True)
    vision = MagicMock(tool_tab_ready=True)
    extra = {"active_side": "right"} if engine is BazaarBridgeFishingEngine else {}
    outcome = engine()._finish_cast_and_reel(
        runtime, MagicMock(), vision, None, None, bite_timeout=3, reel_timeout=3,
        record_harvest=False, harvest_counts={}, cast_idx=1, **extra,
    )
    assert outcome == ("stopped", None)
    runtime.capture.assert_not_called()


@pytest.mark.parametrize(
    ("visible", "toast", "expected"),
    [(False, "", "entered"), (False, "体力不足", "stamina"), (False, "离水面近一点", "rejected"),
     (True, "无法钓鱼", "rejected"), (True, "", "unconfirmed")],
)
def test_cast_does_one_ocr_and_prioritizes_explicit_rejection(visible, toast, expected):
    from src.tasks.fishing_cast import observe_cast

    runtime = _runtime()
    vision = SimpleNamespace(tool_tab_ready=True, is_tool_visible=lambda _: visible)
    runtime.ocr.return_value = [SimpleNamespace(text=toast)]
    state, frame = observe_cast(runtime, vision)
    assert state == expected
    assert frame is runtime.capture.return_value
    runtime.ocr.assert_called_once()
    assert 1 <= runtime.capture.call_count <= 19


def test_missing_tab_reference_does_not_delay_or_claim_success():
    from src.tasks.fishing_cast import observe_cast

    runtime = _runtime()
    assert observe_cast(runtime, SimpleNamespace(tool_tab_ready=False)) == ("unknown", None)
    runtime.sleep.assert_not_called()
    runtime.capture.assert_not_called()


@pytest.mark.parametrize("failure", ["empty", "bag", "exception"])
def test_spot_early_exit_never_marks_session_completed(monkeypatch, failure):
    from src.tasks import FishingTask as spot

    runtime = _runtime()
    task = spot.FishingTask.__new__(spot.FishingTask)
    task.config = {}
    task.info_set = MagicMock()
    tracker = MagicMock()
    monkeypatch.setattr(spot, "PPRuntime", lambda *_a, **_kw: runtime)
    monkeypatch.setattr(spot, "FishingSessionTracker", lambda *_a, **_kw: tracker)
    monkeypatch.setattr(spot, "FishingVision", lambda: SimpleNamespace(bite_ready=True))
    monkeypatch.setattr(spot, "CoastalVision", lambda: SimpleNamespace(reticle_ready=False))
    monkeypatch.setattr(spot, "FoodVision", lambda: SimpleNamespace(ready=False))
    if failure == "exception":
        runtime.capture.side_effect = RuntimeError("capture interrupted")
        with pytest.raises(RuntimeError, match="capture interrupted"):
            task.run()
    else:
        if failure == "bag":
            runtime.find_text.return_value = object()
        else:
            runtime.capture.return_value.fill(0)
        assert task.run() is False
    assert tracker.finish.call_args.kwargs["status"] != "completed"
    assert tracker.finish.call_args.kwargs["stop_reason"]
    runtime._foreground_input.return_value.release.assert_called_once()


@pytest.mark.parametrize(("count", "ok"), [(0, False), (1, True)])
def test_bridge_distinguishes_protective_stop_from_reached_target(monkeypatch, count, ok):
    from src.tasks import _bazaar_bridge_engine as bridge

    runtime = _runtime()
    tracker = MagicMock()
    tracker.fish_rarity = {}
    monkeypatch.setattr(bridge, "FishingSessionTracker", lambda *_a, **_kw: tracker)
    monkeypatch.setattr(bridge, "FishingVision", lambda: SimpleNamespace(bite_ready=True))
    monkeypatch.setattr(bridge, "CoastalVision", lambda: SimpleNamespace(reticle_ready=True))
    monkeypatch.setattr(bridge, "BazaarBridgeLocalizer", lambda: SimpleNamespace(ready=True))
    monkeypatch.setattr(bridge, "ensure_fishing_rod_equipped", lambda *_: True)
    monkeypatch.setattr(bridge, "FoodVision", lambda: SimpleNamespace(ready=False))
    pose = SimpleNamespace(x=0.0, y=-1.0, yaw_deg=0, keyframe=1, inliers=10)
    engine = bridge.BazaarBridgeFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    engine._acquire_initial_pose = MagicMock(return_value=pose)
    engine._navigate_to_spot = MagicMock(return_value=pose)
    engine._fish_current_spot = MagicMock(return_value=("stop", count, 1, 0))
    assert engine.execute(runtime, {"max_catches": 1}) is ok
    assert (tracker.finish.call_args.kwargs["status"] == "completed") is ok
    runtime._foreground_input.return_value.release.assert_called_once()
