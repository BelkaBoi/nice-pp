"""Bazaar bridge engine regressions: pose acquisition and dead-backend safety.

Real bridge localization depends on SIFT matching against the runtime atlas and on live
game frames, so unit tests exercise only the engine's control-flow contracts with mocked
runtime/adapter/localizer inputs.  No real mouse/keyboard/game window is touched.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.tasks._bazaar_bridge_engine import BazaarBridgeFishingEngine


def _runtime(capture_result=None, *, capture_raises: bool = False) -> MagicMock:
    runtime = MagicMock()
    runtime.stopped = False
    if capture_raises:
        runtime.capture.side_effect = RuntimeError("No valid game frame captured")
    else:
        runtime.capture.return_value = (
            capture_result if capture_result is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
        )
    return runtime


def _adapter() -> MagicMock:
    adapter = MagicMock()
    adapter.bindings = {"left": "a", "right": "d", "forward": "w", "backward": "s"}
    return adapter


def _localizer_none() -> MagicMock:
    localizer = MagicMock()
    localizer.estimate_pose.return_value = None
    return localizer


def test_estimate_pose_returns_none_instead_of_crashing_on_dead_capture():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime(capture_raises=True)
    localizer = _localizer_none()
    pose, frame = engine._estimate_pose(runtime, localizer, None)
    assert pose is None
    assert frame is None


def test_estimate_pose_uses_provided_frame_without_capturing():
    engine = BazaarBridgeFishingEngine()
    runtime = MagicMock()
    localizer = _localizer_none()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pose, _ = engine._estimate_pose(runtime, localizer, None, frame=frame)
    runtime.capture.assert_not_called()
    assert pose is None


def test_acquire_initial_pose_returns_immediately_when_bridge_not_visible():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime()
    adapter = _adapter()

    class _State:
        bridge_visible = False
        water_left_ratio = 0.0
        water_right_ratio = 0.0

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "src.tasks._bazaar_bridge_engine.analyze_bazaar_bridge", lambda frame: _State()
        )
        result = engine._acquire_initial_pose(runtime, adapter, _localizer_none())
    assert result is None
    assert runtime.move_camera.call_count == 0
    assert "not visible" in runtime.log.call_args_list[-1][0][0]


def test_acquire_initial_pose_sweeps_both_directions_and_steps_forward():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime()
    adapter = _adapter()

    class _State:
        bridge_visible = True
        water_left_ratio = 0.3
        water_right_ratio = 0.3

    seen = {"estimate": 0}

    def fake_estimate(runtime_, localizer, hint, *, frame=None):
        seen["estimate"] += 1
        return (None, np.zeros((720, 1280, 3), dtype=np.uint8))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("src.tasks._bazaar_bridge_engine.analyze_bazaar_bridge", lambda frame: _State())
        mp.setattr(engine, "_estimate_pose", fake_estimate)
        result = engine._acquire_initial_pose(runtime, adapter, _localizer_none())
    assert result is None
    assert runtime.move_camera.call_count == 28  # 14 steps * 2 directions
    assert adapter._down.called  # walked one forward step after the first sweep


def test_acquire_initial_pose_returns_pose_when_sweep_finds_it():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime()
    adapter = _adapter()
    pose_sentinel = SimpleNamespace(x=0.0, y=0.0, yaw_deg=0.0)

    class _State:
        bridge_visible = True
        water_left_ratio = 0.3
        water_right_ratio = 0.3

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("src.tasks._bazaar_bridge_engine.analyze_bazaar_bridge", lambda frame: _State())
        mp.setattr(engine, "_pitch_to_top_down", lambda *a, **k: None)
        counter = {"n": 0}

        def fake_estimate(runtime_, localizer, hint, *, frame=None):
            counter["n"] += 1
            if counter["n"] >= 4:
                return (pose_sentinel, np.zeros((720, 1280, 3), dtype=np.uint8))
            return (None, np.zeros((720, 1280, 3), dtype=np.uint8))

        mp.setattr(engine, "_estimate_pose", fake_estimate)
        result = engine._acquire_initial_pose(runtime, adapter, _localizer_none())
    assert result is pose_sentinel


def test_safe_release_swallows_dead_backend_error():
    engine = BazaarBridgeFishingEngine()
    adapter = MagicMock()
    adapter.release.side_effect = RuntimeError("cannot reach the child-session agent: [WinError 10061]")
    engine._safe_release(adapter)  # must not raise


def test_safe_capture_returns_none_on_dead_backend():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime(capture_raises=True)
    assert engine._safe_capture(runtime) is None


def test_move_to_world_xy_does_not_crash_when_backend_dies_midway():
    engine = BazaarBridgeFishingEngine()
    runtime = _runtime(capture_raises=True)
    adapter = _adapter()
    localizer = _localizer_none()
    result = engine._move_to_world_xy(
        runtime, adapter, localizer, 0.0, 0.0, 0.0, None, max_seconds=0.1
    )
    assert result is None