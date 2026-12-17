"""石礁主动避障的几何、颜色与时间判定回归。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.tasks import _coastal_fishing_engine as engine_module
from src.tasks._coastal_fishing_engine import CoastalFishingEngine
from src.vision.coastal_vision import analyze_rock_obstacle, coastal_forward_progress


@pytest.fixture(autouse=True)
def _start_at_verified_coast(monkeypatch):
    """石礁用例从已就绪海岸起步；街市转场由独立起步回归覆盖。"""
    monkeypatch.setattr(CoastalFishingEngine, "_prepare_start_location", lambda *_args, **_kwargs: True)


def _scene(box=(430, 160, 300, 160), *, hsv=(107, 140, 100)):
    frame = np.full((720, 1280, 3), (65, 90, 120), np.uint8)
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 800:] = 255
    frame[:, 800:] = (110, 100, 5)
    color = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
    x, y, w, h = box
    frame[y:y + h, x:x + w] = color
    return frame, ocean


def test_large_near_rock_blocks_travel_corridor():
    frame, ocean = _scene()
    state = analyze_rock_obstacle(frame, ocean_mask=ocean)
    assert state.detected
    assert state.near_px >= 1800


@pytest.mark.parametrize("box", [(200, 140, 200, 220), (480, 90, 250, 100), (580, 290, 35, 30)])
def test_off_path_distant_and_small_rocks_do_not_turn(box):
    frame, ocean = _scene(box)
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean).detected


@pytest.mark.parametrize("hsv", [(94, 245, 160), (20, 120, 160), (60, 160, 100), (100, 10, 250)])
def test_water_sand_grass_and_foam_do_not_become_rocks(hsv):
    frame, ocean = _scene(hsv=hsv)
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean).detected


def test_ocean_mask_excludes_underwater_blue_gray_patch():
    frame, ocean = _scene()
    ocean[160:320, 430:730] = 255
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean).detected


def test_uniform_gray_ground_is_not_a_raised_obstacle():
    frame, ocean = _scene()
    frame[:, :800] = (90, 90, 90)
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean).detected


@pytest.mark.parametrize("width", [300, 420, 520])
def test_gray_ground_ending_at_player_feet_is_not_cut_into_a_fake_rock(width):
    frame, ocean = _scene(box=(430, 90, width, 380), hsv=(0, 0, 100))
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean).detected


def test_gray_ground_does_not_hide_a_separate_boulder_in_front():
    frame, ocean = _scene()
    frame[350:470, 520:760] = (100, 100, 100)
    assert analyze_rock_obstacle(frame, ocean_mask=ocean).detected


@pytest.mark.parametrize("probe_result", ["ocean", "ocean_lost"])
def test_water_boundary_and_lost_coast_are_not_reported_as_rock_failure(monkeypatch, probe_result):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.side_effect = [frame] * 3 + [StopIteration("结束有界探路场景")]
    runtime._foreground_input.return_value.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "right")
    engine = CoastalFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    engine._walk_guarded = MagicMock(return_value=probe_result)
    engine._try_smooth_turn_with_streak = MagicMock()
    with pytest.raises(StopIteration, match="结束有界探路场景"):
        engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"})
    engine._try_smooth_turn_with_streak.assert_not_called()
    assert not any("Rock turnaround failed" in str(call) for call in runtime.log.call_args_list)


def test_mirrored_coast_has_same_rock_decision():
    frame, ocean = _scene()
    assert analyze_rock_obstacle(frame[:, ::-1].copy(), ocean_mask=ocean[:, ::-1].copy()).detected


def test_gray_pier_keeps_existing_pier_bypass_route():
    frame, ocean = _scene(hsv=(0, 20, 100))
    pier = np.zeros_like(ocean)
    pier[160:320, 430:730] = 255
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean, pier_mask=pier).detected


def test_pier_context_excludes_gray_roof_outside_the_deck_mask():
    frame, ocean = _scene()
    pier = np.zeros_like(ocean)
    pier[300:600, 400:850] = 255
    assert not analyze_rock_obstacle(frame, ocean_mask=ocean, pier_mask=pier).detected


@pytest.mark.parametrize("stop_after_first", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("sliding", [False, True])
def test_patrol_confirms_rock_then_stops_on_failed_turn_and_releases(
    monkeypatch, stop_after_first, blocked, sliding,
):
    frame, ocean = _scene()
    now = [10.0]
    runtime = MagicMock()
    runtime.stopped = False
    runtime.capture.return_value = frame
    capture_count = 4 if blocked and sliding else 3
    runtime.capture.side_effect = [frame] * capture_count + [AssertionError("候选判定未按预期结束")]
    def sleep(seconds):
        now[0] += seconds
        if stop_after_first:
            runtime.stopped = True

    runtime.sleep.side_effect = sleep
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module.task_time, "monotonic", lambda: now[0])
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "right")
    engine = CoastalFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    def probe(*_a, **_kw):
        if not blocked:
            runtime.stopped = True
        return "stalled" if blocked and not sliding else "done"

    engine._walk_guarded = MagicMock(side_effect=probe)
    monkeypatch.setattr(engine_module, "coastal_forward_progress", lambda *_a, **_k: (0.9, 0.0), raising=False)
    engine._try_smooth_turn_with_streak = MagicMock(return_value=("fallback", "right", 0))
    engine._turn_around = MagicMock(return_value="left")
    engine._last_turnaround_found_coast = False
    engine._reacquire_lost_coast = MagicMock(return_value=(None, False))
    result = engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"})
    if stop_after_first or not blocked:
        engine._try_smooth_turn_with_streak.assert_not_called()
        assert result is False
        assert runtime.capture.call_count == (2 if stop_after_first else 3)
    else:
        assert result is False
        engine._try_smooth_turn_with_streak.assert_called_once()
        assert engine._try_smooth_turn_with_streak.call_args.kwargs["label"] == "Rock ahead"
        assert runtime.capture.call_count == capture_count
    adapter._down.assert_not_called()
    adapter.release.assert_called_once()


def test_stop_during_turnaround_is_reported_as_user_stop(monkeypatch):
    """停止请求会打断掉头核验，此时终态原因必须是停止而不是掉头失败。"""
    frame, ocean = _scene()
    runtime = MagicMock()
    runtime.stopped = False
    runtime.capture.return_value = frame
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "right")
    engine = CoastalFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    engine._walk_guarded = MagicMock(return_value="stalled")
    monkeypatch.setattr(engine_module, "coastal_forward_progress", lambda *_a, **_k: (0.9, 0.0), raising=False)

    def stop_during_turn(*_args, **_kwargs):
        runtime.stopped = True
        return "fallback", "right", 0

    engine._try_smooth_turn_with_streak = MagicMock(side_effect=stop_during_turn)
    engine._turn_around = MagicMock(return_value="left")
    engine._last_turnaround_found_coast = False
    engine._reacquire_lost_coast = MagicMock(return_value=(None, False))

    assert engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"}) is False
    assert engine.last_stop_reason == "Manual stop"
    adapter.release.assert_called_once()


def test_turnaround_never_accepts_best_heading_still_blocked_by_rock(monkeypatch):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_k: ocean)
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_k: "left")
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, front_ocean_ratio=0.1, inland_ocean_ratio=0.1)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_k: coast)
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock()
    engine._pitch_to_top_down = MagicMock()
    engine._turn_around(runtime, MagicMock(), "right", desired_offset_px=45)
    assert engine._last_turnaround_found_coast is False


@pytest.mark.parametrize("traversable", [False, True])
def test_regular_rock_recovery_verifies_gray_candidate_instead_of_discarding_it(monkeypatch, traversable):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "left")
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, front_ocean_ratio=.83, inland_ocean_ratio=.1)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _m: .12)
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock()
    engine._pitch_to_top_down = MagicMock()
    engine._verify_rock_turnaround = MagicMock(return_value=(traversable, 0))
    engine._turn_around(runtime, MagicMock(), "right", desired_offset_px=45, recovery_level=1, verify_rock=True)
    assert engine._last_turnaround_found_coast is traversable
    assert 1 <= engine._verify_rock_turnaround.call_count <= 2


def test_reacquire_does_not_invent_a_side_when_only_front_ocean_is_visible(monkeypatch):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_k: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_k: None)
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock(return_value="stalled")
    engine._pitch_to_top_down = MagicMock()
    side, ok = engine._reacquire_lost_coast(runtime, MagicMock(), "right", desired_offset_px=45, allow_map_return=False)
    assert (side, ok) == (None, False)


@pytest.mark.parametrize(("error", "accepted"), [(186, True), (215, True), (216, False)])
@pytest.mark.parametrize(("gray_candidate", "progress"), [(False, 0), (True, 8), (True, 0)])
@pytest.mark.parametrize("corridor_water", [0.22, 0.28, 0.29])
def test_rock_postcheck_respects_existing_smooth_turn_alignment_tolerance(
    monkeypatch, error, accepted, gray_candidate, progress, corridor_water,
):
    blocked, ocean = _scene()
    clear, _ = _scene(box=(430, 160, 300, 160) if gray_candidate else (200, 140, 180, 150))
    clear = clear[:, ::-1].copy()
    clear_ocean = ocean[:, ::-1].copy()
    runtime = MagicMock(stopped=False)
    frames = iter([blocked, blocked, blocked])
    runtime.capture.side_effect = lambda: next(frames, clear)
    runtime.task.loop.side_effect = lambda **_kw: iter(range(12))
    runtime._foreground_input.return_value.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_k: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda frame, **_k: (
        clear_ocean if frame is clear else ocean, np.zeros_like(ocean),
    ))

    def side(frame, **_kw):
        if frame is clear:
            return "left"
        return "right"

    monkeypatch.setattr(engine_module, "detect_ocean_side", side)
    monkeypatch.setattr(engine_module, "coastal_forward_progress", lambda *_a, **_k: (0.9, progress))

    passed = []

    def on_log(message, **_kw):
        if message.startswith("Rock turnaround verified"):
            passed.append(True)
            runtime.stopped = True

    runtime.log.side_effect = on_log
    # 远景海比很高仍可能有可走的近端沙滩，掉头复核应沿用真实行走走廊。
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _o: corridor_water)
    coast = SimpleNamespace(ocean_ratio=0.2, has_ahead_coast=True, steer_err_x=error,
                            front_ocean_ratio=0.83, inland_ocean_ratio=0.0)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_k: coast)
    engine = CoastalFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    engine._try_smooth_turn_with_streak = MagicMock(return_value=("smooth_turned", "left", 0))
    engine._last_smooth_turn_net_yaw_dx = 1500
    probes = iter(["stalled"])
    engine._walk_guarded = MagicMock(side_effect=lambda *_a, **_kw: next(probes, "done"))
    engine._turn_around = MagicMock(return_value="left")
    engine._last_turnaround_found_coast = True
    expected = accepted and corridor_water <= 0.28 and (not gray_candidate or progress > 1)
    engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"})
    assert bool(passed) is expected
    engine._try_smooth_turn_with_streak.assert_called_once()
    runtime._foreground_input.return_value.release.assert_called_once()


@pytest.mark.parametrize("target_side", ["left", "right"])
@pytest.mark.parametrize("recovery", ["settle", "fallback", "blocked", "wrong_side", "cancel"])
def test_rock_turn_rechecks_before_resuming_and_bounds_recovery(monkeypatch, target_side, recovery):
    blocked, ocean = _scene()
    clear, _ = _scene(box=(200, 140, 180, 150))
    old_side = "right" if target_side == "left" else "left"
    runtime = MagicMock(stopped=False)
    frames = iter([blocked, blocked, blocked])
    runtime.capture.side_effect = lambda: next(frames, clear)
    runtime.task.loop.side_effect = lambda **_kw: iter(range(8))
    adapter = runtime._foreground_input.return_value
    adapter.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda f, **_kw: old_side if f is blocked else target_side)
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda f, **_kw: SimpleNamespace(
        detected=f is blocked, area_px=10717, near_px=3414,
    ))
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, inland_ocean_ratio=0, ocean_ratio=.2)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    checks = [0]
    recovered = [False]

    def corridor(_mask):
        checks[0] += 1
        if (recovery == "settle" and checks[0] > 1) or recovered[0]:
            return .12
        return .35

    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", corridor)
    engine = CoastalFishingEngine()
    engine._pitch_to_top_down = MagicMock()
    engine._walk_guarded = MagicMock(return_value="stalled")
    engine._last_smooth_turn_net_yaw_dx = 1500 if old_side == "right" else -1500
    turning = [False]

    def smooth(*_a, **_kw):
        turning[0] = True
        return "smooth_turned", target_side, 0

    engine._try_smooth_turn_with_streak = MagicMock(side_effect=smooth)
    actions = []
    engine._unwind_yaw = MagicMock(side_effect=lambda *_a: actions.append("unwind"))
    yaw_before_fallback = [0]

    def fallback(*_a, **kw):
        actions.append("fallback")
        yaw_before_fallback[0] = sum(call.args[0] for call in runtime.move_camera.call_args_list)
        assert kw["recovery_level"] >= 1
        recovered[0] = recovery == "fallback"
        engine._last_turnaround_found_coast = True
        return old_side if recovery == "wrong_side" else target_side

    engine._turn_around = MagicMock(side_effect=fallback)

    def on_log(message, **_kw):
        if message.startswith("Rock turnaround verified"):
            actions.append("resume")
            runtime.stopped = True

    runtime.log.side_effect = on_log
    if recovery == "cancel":
        def cancel(_seconds):
            if turning[0]:
                runtime.stopped = True

        runtime.sleep.side_effect = cancel
    result = engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"})
    if recovery == "settle":
        assert result is False  # stopped 仅用于结束离线无限巡逻；成功由 actions 中的 resume 验证。
        assert checks[0] >= 3
        assert actions == ["resume"]
        engine._turn_around.assert_not_called()
    elif recovery == "fallback":
        assert result is False  # stopped 仅用于结束离线无限巡逻；成功由 actions 中的 resume 验证。
        assert actions == ["unwind", "fallback", "resume"]
        engine._turn_around.assert_called_once()
    elif recovery in ("blocked", "wrong_side"):
        assert result is False
        assert actions == ["unwind", "fallback"]
        engine._turn_around.assert_called_once()
        assert checks[0] <= 16
        engine._unwind_yaw.assert_called_once_with(
            runtime, engine._last_smooth_turn_net_yaw_dx + yaw_before_fallback[0],
        )
    else:
        assert result is False
        engine._turn_around.assert_not_called()
    adapter._down.assert_not_called()
    adapter.release.assert_called_once()


@pytest.mark.parametrize(
    ("response", "progress", "after_water", "rigid", "expected"),
    [
        (0.9, 8, .12, None, True),
        (0.39, 8, .12, None, False),
        (0.9, 1, .12, None, False),
        (0.9, 8, .35, None, False),
        # 低纹理滩面：地标匹配失败时，只要短探前后是整体平移且干岸景物确有位移，仍证明通行。
        (0.16, 61.9, .12, (61.9, 2.0, 3.0), True),
        (0.08, 82.4, .12, (82.4, -5.0, 4.0), True),
        (0.08, 19.0, .12, (19.0, 1.0, 2.0), False),
        # 反例：低置信度却报出大位移。残余 10° 转镜会让竖条出现 ~105px“前向”，
        # 但纵向位移随横坐标线性变化，左右半区纵向差高达 ~143px，不能算前行。
        (0.03, 105.0, .12, (105.0, 0.0, 143.0), False),
        # 反例：纯横滑只产生横向位移，纵向位移接近零。
        (0.35, 3.0, .12, (3.0, -40.0, 1.0), False),
        # 反例：仅浪花/浅水动画小幅纵向抖动，干岸景物运动量不足。
        (0.05, 45.0, .12, (45.0, 1.0, 2.0), False),
    ],
)
def test_rock_turn_requires_real_progress_and_rechecks_after_movement(
    monkeypatch, response, progress, after_water, rigid, expected,
):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    runtime.task.loop.side_effect = lambda **_kw: iter(range(8))
    moved = [False]
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, None))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "left")
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _m: after_water if moved[0] else .12)
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, inland_ocean_ratio=0)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    engine = CoastalFishingEngine()

    def probe(*_a, **_kw):
        moved[0] = True
        return "done"

    engine._walk_guarded = MagicMock(side_effect=probe)
    monkeypatch.setattr(engine_module, "coastal_forward_progress", lambda *_a, **_kw: (response, progress))
    # 低置信度反例按几何量显式建模：纵向位移、横向位移、左右半区纵向差。
    monkeypatch.setattr(
        engine_module,
        "coastal_forward_translation",
        lambda *_a, **_kw: (response, *(rigid or (0.0, 0.0, 0.0))),
    )
    monkeypatch.setattr(
        engine_module,
        "coastal_scene_motion",
        lambda *_a, **_kw: 0.4 if rigid == (45.0, 1.0, 2.0) else 5.0,
    )
    ok, _ = engine._verify_rock_turnaround(runtime, MagicMock(), "left", desired_offset_px=45)
    assert ok is expected
    engine._walk_guarded.assert_called_once()
    assert runtime.capture.call_count >= (5 if expected else 3)


@pytest.mark.parametrize(("dx", "dy", "expected"), [(0, 8, True), (20, 0, False), (45, 0, False), (0, 0, False)])
def test_rock_turn_uses_landmarks_when_camera_rotation_invalidates_strip_registration(monkeypatch, dx, dy, expected):
    noise = np.random.default_rng(17).integers(40, 180, (720, 1280), np.uint8)
    before = cv2.cvtColor(cv2.GaussianBlur(noise, (3, 3), 0), cv2.COLOR_GRAY2BGR)
    transform = cv2.getRotationMatrix2D((640, 420), 3, 1)
    transform[:, 2] += (dx, dy)
    after = cv2.warpAffine(before, transform, (1280, 720))
    assert coastal_forward_progress(before, after, ocean_side="left")[0] < .40
    runtime = MagicMock(stopped=False)
    frames = iter([before, before])
    runtime.capture.side_effect = lambda: next(frames, after)
    runtime.task.loop.side_effect = lambda **_kw: iter(range(8))
    ocean = np.zeros((720, 1280), np.uint8)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, None))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "left")
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _m: .12)
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, inland_ocean_ratio=0)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda *_a, **_kw: SimpleNamespace(detected=True))
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock(return_value="done")
    ok, _ = engine._verify_rock_turnaround(runtime, MagicMock(), "left", desired_offset_px=45)
    assert ok is expected
    engine._walk_guarded.assert_called_once()


@pytest.mark.parametrize("scenario", ["flicker", "lost", "rejected", "timeout"])
def test_rock_turn_verification_is_bounded_and_never_walks_without_stable_coast(monkeypatch, scenario):
    from types import MethodType

    from src.tasks.BasePPTask import BasePPTask

    frame, ocean = _scene()
    now = [0.0]
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    runtime.sleep.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
    task = SimpleNamespace(active_time=lambda: now[0], executor=None)
    task.loop = MethodType(BasePPTask.loop, task)
    runtime.task = task
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, None))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: None if scenario == "lost" else "right")
    ratios = iter([.12, .35] * 10)
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _m: next(ratios) if scenario == "flicker" else .35)
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, inland_ocean_ratio=0)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock()
    runtime.move_camera.return_value = scenario != "rejected"
    ok, yaw = engine._verify_rock_turnaround(runtime, MagicMock(), "right", desired_offset_px=45)
    assert ok is False
    engine._walk_guarded.assert_not_called()
    assert runtime.capture.call_count <= 18
    assert runtime.move_camera.call_count <= 2
    assert yaw == (-50 if scenario in ("flicker", "timeout") else 0)
    if scenario == "lost":
        runtime.move_camera.assert_not_called()


def test_guarded_probe_rejected_movement_releases_only_accepted_keys():
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = np.ones((720, 1280, 3), np.uint8)
    adapter = MagicMock()
    adapter.bindings = {"forward": "w", "left": "a"}
    adapter._down.side_effect = [True, False]
    result = CoastalFishingEngine()._walk_guarded(runtime, adapter, ("forward", "left"), 0.72)
    assert result == "stopped"
    runtime.sleep.assert_not_called()
    adapter._up.assert_called_once_with("w")


def test_guarded_probe_without_key_binding_is_not_reported_as_done():
    runtime = MagicMock(stopped=False)
    adapter = MagicMock()
    adapter.bindings = {}
    engine = CoastalFishingEngine()
    assert engine._walk_guarded(runtime, adapter, ("forward",), 0.4) == "no_binding"
    adapter._down.assert_not_called()
    adapter._up.assert_not_called()


@pytest.mark.parametrize("ocean_side", ["left", "right"])
@pytest.mark.parametrize(("dx", "dy"), [(-30, -3), (0, 8)])
def test_forward_registration_distinguishes_side_slip_from_walking(ocean_side, dx, dy):
    noise = np.random.default_rng(7).integers(40, 180, (720, 1280), np.uint8)
    gray = cv2.GaussianBlur(noise, (3, 3), 0)
    before = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    after = cv2.warpAffine(before, np.float32([[1, 0, dx], [0, 1, dy]]), (1280, 720))
    response, forward_px = coastal_forward_progress(before, after, ocean_side=ocean_side)
    assert response >= 0.4
    assert forward_px == pytest.approx(dy, abs=1)


def test_flat_shore_is_not_confident_motion_evidence():
    before = np.full((720, 1280, 3), 100, np.uint8)
    response, _ = coastal_forward_progress(before, before.copy(), ocean_side="right")
    assert response < 0.4


@pytest.mark.parametrize("confirmed", [True, False])
def test_inland_bypass_requires_confirmed_seaward_return(monkeypatch, confirmed):
    """绕行“走完流程”不等于已清障：回贴岸线必须由新画面确认。"""
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    adapter = MagicMock()
    adapter.bindings = {"forward": "w", "backward": "s", "left": "a", "right": "d"}
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: SimpleNamespace(
        ocean_ratio=0.02, steer_err_x=None, has_ahead_coast=True, front_ocean_ratio=0.05,
        inland_ocean_ratio=0.02,
    ))
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock(return_value="done")
    engine._return_seaward_after_bypass = MagicMock(return_value=confirmed)
    stage = engine._try_inland_edge_nudge(runtime, adapter, "left", desired_offset_px=45)
    assert (stage == 1) is confirmed
    engine._return_seaward_after_bypass.assert_called_once()


@pytest.mark.parametrize("on_lane", [True, False])
def test_pier_bypass_requires_fresh_lane_confirmation(monkeypatch, on_lane):
    frame, ocean = _scene()
    now = [0.0]
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    runtime.sleep.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
    monkeypatch.setattr(engine_module.task_time, "monotonic", lambda: now[0])
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "coastal_scene_motion", lambda *_a, **_kw: 9.0)
    monkeypatch.setattr(engine_module, "analyze_pier_obstacle", lambda *_a, **_kw: SimpleNamespace(
        detected=False, total_px=0, blocking_center=False, pier_top_y=None, pier_bottom_y=None,
        pier_left_x=None, pier_right_x=None, ahead_px=0, near_feet_px=0,
    ))
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: SimpleNamespace(
        ocean_ratio=0.2 if on_lane else 0.02,
        steer_err_x=0.0 if on_lane else None,
        has_ahead_coast=True,
        front_ocean_ratio=0.05,
        inland_ocean_ratio=0.02,
    ))
    engine = CoastalFishingEngine()
    adapter = MagicMock()
    adapter.bindings = {"forward": "w", "left": "a", "right": "d", "backward": "s"}
    result = engine._bypass_pier_obstacle(runtime, adapter, "left", desired_offset_px=45)
    assert result is on_lane
    adapter.release.assert_called()


def _textured_topdown(seed: int = 7):
    noise = np.random.default_rng(seed).integers(40, 180, (720, 1280), np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(noise, (3, 3), 0), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize(
    ("motion", "expected"),
    [
        ("yaw", False),
        ("forward", True),
    ],
)
def test_rock_turn_passage_uses_geometry_not_apparent_shift(monkeypatch, motion, expected):
    """真实几何回归：10° 转镜在低置信度下会报出 >20px“前向”，但整体前行才是通行证据。"""
    before = _textured_topdown()
    if motion == "yaw":
        after = cv2.warpAffine(before, cv2.getRotationMatrix2D((640, 420), 10, 1), (1280, 720))
    else:
        after = cv2.warpAffine(before, np.float32([[1, 0, 0], [0, 1, 26]]), (1280, 720))
    ocean = np.zeros((720, 1280), np.uint8)
    ocean[:, 800:] = 255
    runtime = MagicMock(stopped=False)
    frames = iter([before, before])
    runtime.capture.side_effect = lambda: next(frames, after)
    runtime.task.loop.side_effect = lambda **_kw: iter(range(8))
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, None))
    monkeypatch.setattr(engine_module, "extend_ocean_with_surf", lambda _f, mask, **_kw: mask)
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "right")
    monkeypatch.setattr(engine_module, "_ahead_corridor_water_ratio", lambda _m: 0.12)
    coast = SimpleNamespace(has_ahead_coast=True, steer_err_x=0, inland_ocean_ratio=0, ocean_ratio=0.2)
    monkeypatch.setattr(engine_module, "analyze_coastline", lambda *_a, **_kw: coast)
    monkeypatch.setattr(engine_module, "analyze_rock_obstacle", lambda *_a, **_kw: SimpleNamespace(detected=True))
    monkeypatch.setattr(engine_module, "extract_shore_features", lambda *_a, **_kw: SimpleNamespace(
        keypoints=(), descriptors=None,
    ))
    monkeypatch.setattr(engine_module, "match_shore_progress", lambda *_a, **_kw: (False, 0, 0.0, 0.0, 0.0))
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock(return_value="done")
    ok, _ = engine._verify_rock_turnaround(runtime, MagicMock(), "right", desired_offset_px=45)
    assert ok is expected


def test_guarded_probe_releases_keys_while_recapturing_after_frame_loss():
    """探路中短暂丢帧：先松开移动键再重试，恢复后重新按键并继续。"""
    frame = np.ones((720, 1280, 3), np.uint8)
    runtime = MagicMock(stopped=False)
    adapter = MagicMock()
    adapter.bindings = {"forward": "w"}
    order = []
    adapter._down.side_effect = lambda b: order.append(("down", b)) or True
    adapter._up.side_effect = lambda b: order.append(("up", b)) or True
    runtime.sleep.side_effect = lambda seconds: order.append(("sleep", seconds))
    calls = [0]

    def capture():
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("未获取到有效游戏画面")
        return frame

    runtime.capture.side_effect = capture
    engine = CoastalFishingEngine()
    assert engine._walk_guarded(runtime, adapter, ("forward",), 0.36, step_s=0.12) == "done"
    up_idx = [i for i, item in enumerate(order) if item[0] == "up"]
    down_idx = [i for i, item in enumerate(order) if item[0] == "down"]
    assert up_idx and down_idx[-1] > up_idx[0]
    assert engine._capture_lost is False


@pytest.mark.parametrize(("rigid", "motion", "expected"), [
    ((80.0, 0.0, 2.0), 5.0, True),
    ((80.0, 0.0, 2.0), 0.4, False),
    ((3.0, 0.0, 1.0), 5.0, False),
])
def test_forward_probe_evidence_requires_rigid_motion_in_low_texture(monkeypatch, rigid, motion, expected):
    frame = np.ones((720, 1280, 3), np.uint8)
    monkeypatch.setattr(engine_module, "coastal_forward_progress", lambda *_a, **_kw: (0.08, 100.0))
    monkeypatch.setattr(engine_module, "extract_shore_features", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine_module, "match_shore_progress", lambda *_a, **_kw: (False, 0, 0.0, 0.0, 0.0))
    monkeypatch.setattr(engine_module, "coastal_forward_translation", lambda *_a, **_kw: (0.1, *rigid))
    monkeypatch.setattr(engine_module, "coastal_scene_motion", lambda *_a, **_kw: motion)

    assert engine_module._forward_probe_evidence(frame, frame, ocean_side="left")[0] is expected


def test_main_rock_probe_rejects_low_texture_without_motion(monkeypatch):
    frame, ocean = _scene()
    runtime = MagicMock(stopped=False)
    runtime.capture.return_value = frame
    runtime._foreground_input.return_value.bindings = {"forward": "w"}
    monkeypatch.setattr(engine_module, "FishingVision", lambda: SimpleNamespace(tool_tab_ready=False))
    monkeypatch.setattr(engine_module, "DialogueDetector", lambda: SimpleNamespace(detect=lambda _f: None))
    monkeypatch.setattr(engine_module, "segment_open_ocean", lambda *_a, **_kw: ocean)
    monkeypatch.setattr(engine_module, "segment_coastal_scene", lambda *_a, **_kw: (ocean, np.zeros_like(ocean)))
    monkeypatch.setattr(engine_module, "detect_ocean_side", lambda *_a, **_kw: "right")
    monkeypatch.setattr(
        engine_module, "_forward_probe_evidence", MagicMock(return_value=(False, 0.08, 100.0, "无刚性位移"))
    )
    engine = CoastalFishingEngine()
    engine._walk_guarded = MagicMock(return_value="done")
    engine._turn_around = MagicMock(return_value="left")

    def stop_after_turn(*_args, **_kwargs):
        runtime.stopped = True
        return "fallback", "right", 0

    engine._try_smooth_turn_with_streak = MagicMock(side_effect=stop_after_turn)

    assert engine.execute(runtime, {"patrol_only": True, "patrol_profile": "contour_2d_walk"}) is False

    engine_module._forward_probe_evidence.assert_called_once()
    engine._try_smooth_turn_with_streak.assert_called_once()
    assert engine._try_smooth_turn_with_streak.call_args.kwargs["label"] == "Rock ahead"
