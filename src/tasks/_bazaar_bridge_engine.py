"""H-shaped 4-spot Galactic Bazaar bridge patrol auto-fishing for 《星布谷地》(Petit Planet).

Uses true 3-DOF metric visual localization (`BazaarBridgeLocalizer`: Bird's-Eye IPM +
CLAHE-SIFT + RANSAC rigid pose `(x, y, yaw_deg)` in unified bridge world coordinates)
to drive clean closed-loop waypoint navigation around the arched canal bridge:

Unified Bridge World Coordinates (Bird's-Eye ground units, ~70 px per meter):
- Origin `(0, 0)`: geometric center of the arched bridge deck.
- `+X`: East, `-X`: West; `+Y`: North (toward Wild Coffee), `-Y`: South (toward UNO plaza).
- `yaw_deg` in `[-180, 180]`: `0` = facing North, `+-180` = facing South.

H-Shaped 4-Spot Waypoint Loop:
- South Bank (`yaw = 0 deg`):
  SW Spot `(-255, -210)` <-> approach lane `y = -295` <-> SE Spot `(+225, -195)` (approach `x = +175`)
  -> South Entrance `(0, -300)` -> cross bridge -> North Exit `(0, +295)` -> pure in-place 180 deg turn
- North Bank (`yaw = 180 deg`):
  NE Spot `(+275, +235)` <-> approach lane `y = +295` <-> NW Spot `(-275, +225)`
  -> North Entrance `(0, +300)` -> cross bridge -> South Exit `(0, -295)` -> pure in-place 180 deg turn

Fishing & Safety:
- Narrow-canal 3D fish detector (`detect_bazaar_canal_fish`) calibrated to the near-half
  elliptical cast arc (`bazaar_cast_ellipse_ratio`) with closed-loop reticle aiming
  (`aim_and_cast_reticle`), real-time floating bobber escape retract (`detect_bazaar_bobber`),
  red-line reel guard, auto-equip rod (`Tab`), zero-hunger auto-eat (`Z`), and bag-full stop.
"""
from __future__ import annotations

import math
from collections import Counter
from contextlib import suppress

import numpy as np

from src.core.fishing_stats import FishingSessionTracker
from src.navigation.beacon_nav import _is_sprinting
from src.runtime.pp_runtime import KeyBinding as Binding
from src.runtime.pp_runtime import PPInputAdapter as ForegroundInput
from src.runtime.pp_runtime import PPRuntime as Runtime
from src.runtime.task_clock import task_time
from src.vision.bazaar_fishing_vision import (
    BAZAAR_RED_LINE_ROI,
    BazaarBridgeLocalizer,
    BazaarOtherCastCache,
    BazaarOtherCastHit,
    BazaarPose,
    analyze_bazaar_bridge,
    bazaar_cast_ellipse_ratio,
    bazaar_scene_motion,
    build_bazaar_other_cast_cache,
    detect_bazaar_bobber,
    detect_bazaar_canal_fish,
    detect_bazaar_other_player_cast,
    segment_bazaar_canal,
    world_delta_to_camera,
    wrap_angle_deg,
)
from src.vision.coastal_vision import (
    RECAST_SEARCH_RADIUS_PX,
    CoastalVision,
    FishShadow,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    reacquire_nearby_fish,
)
from src.vision.dialogue_pickup_vision import DialogueDetector
from src.vision.fishing_vision import (
    BAG_FULL_KEYWORDS,
    CENTER_TOAST_ROI,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    REJECT_CAST_KEYWORDS,
    BiteHit,
    FishingVision,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    format_harvest_summary,
    inspect_catch_toast_rarity,
    is_idle_hud,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    recognize_catch_info,
    retract_cast_and_wait,
    retract_if_line_still_active,
    run_reel_loop,
)
from src.vision.food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat


class _NullSampleCollector:
    """本地空样本收集器（ok-pp 严禁向任何第三方服务上传截图或遥测数据）。"""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def submit(self, *args, **kwargs) -> None:
        return None

    def maybe_capture_lighting_shift(self, *args, **kwargs) -> None:
        return None


def _noop_submit_aim_samples(*args, **kwargs) -> None:
    return None

CoastalSampleCollector = _NullSampleCollector
submit_aim_samples = _noop_submit_aim_samples


_MAX_CATCHES_PER_SPOT = 8
_LSHIFT_BINDING = Binding("key", "lshift")

# Canonical metric waypoints for the symmetric H-shaped 4-spot loop around the bridge.
_BANK_PLANS: tuple[dict, ...] = (
    {
        "bank": "South Bank",
        "yaw": 0.0,
        "approach_y": -295.0,
        "entrance": (0.0, -300.0),
        "cross_exit": (0.0, 290.0),
        "opposite_yaw": 180.0,
        "spots": (
            {"label": "South Bank West Corner", "side": "left", "x": -255.0, "y": -210.0},
            {"label": "South Bank East Corner", "side": "right", "x": 225.0, "y": -195.0, "approach_x": 175.0},
        ),
    },
    {
        "bank": "North Bank",
        "yaw": 180.0,
        "approach_y": 295.0,
        "entrance": (0.0, 300.0),
        "cross_exit": (0.0, -290.0),
        "opposite_yaw": 0.0,
        "spots": (
            {"label": "North Bank East Corner", "side": "left", "x": 275.0, "y": 235.0},
            {"label": "North Bank West Corner", "side": "right", "x": -275.0, "y": 225.0},
        ),
    },
)


class BazaarBridgeFishingEngine:
    """Autonomous 3-DOF world-pose H-shaped fishing patrol around the Galactic Bazaar bridge."""

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    def _record_catch_info(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
        toast_frames=(),
        live_fallback: bool = True,
    ):
        info = recognize_catch_info(
            runtime,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        )
        if info.name:
            counts[info.name] += 1
        return info

    def _record_catch_ocr(
        self,
        runtime: Runtime,
        counts: Counter[str],
        *,
        dialogue_frame=None,
        toast_frames=(),
        live_fallback: bool = True,
    ) -> str | None:
        return self._record_catch_info(
            runtime,
            counts,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        ).name

    def _ensure_stamina(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        food_vision: FoodVision,
        frame,
        *,
        auto_eat: bool,
        fishing_vision: FishingVision | None = None,
        dialogue_detector=None,
    ) -> tuple[bool, int, object]:
        if not food_vision.ready:
            return (True, 0, frame)
        food_st = food_vision.inspect(frame, runtime=runtime)
        if not (food_st.hud_visible and food_st.hunger_zero):
            return (True, 0, frame)

        adapter.release()
        if not auto_eat:
            runtime.log("Hunger at 0 and auto-eat is disabled; Bazaar Bridge Auto-Fishing stopped safely.")
            return (False, 0, frame)
        if not food_st.food_configured:
            runtime.log("Hunger at 0 but no quick-slot food is configured; Bazaar Bridge Auto-Fishing stopped safely.")
            return (False, 0, frame)

        ate_ok, eaten_now, latest = perform_safe_eat(
            runtime,
            food_vision,
            frame,
            max_attempts=MAX_EAT_ATTEMPTS,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12,
        )
        if ate_ok:
            if eaten_now > 0:
                runtime.log("Hunger at 0; pressed Z to restore food automatically.", detail=True)
            return (True, eaten_now, latest)
        runtime.log("Hunger is still 0 after pressing Z twice (food exhausted or on cooldown); Bazaar Bridge Auto-Fishing stopped safely.")
        return (False, 0, latest)

    def _try_fallback_eat(
        self,
        runtime: Runtime,
        food_vision: FoodVision,
        ref_frame,
        *,
        auto_eat: bool,
        reason: str,
        fishing_vision: FishingVision | None = None,
        adapter: ForegroundInput | None = None,
        dialogue_detector=None,
        exhausted_recoveries: int = 0,
    ) -> tuple[bool, int]:
        if adapter is not None:
            adapter.release()
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}; Bazaar Bridge Auto-Fishing stopped safely.")
            return (False, 0)
        st_now = food_vision.inspect(ref_frame, runtime=runtime) if (food_vision.ready and ref_frame is not None) else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log("Character has no stamina and no quick-slot food is configured; Bazaar Bridge Auto-Fishing stopped safely.")
            return (False, 0)
        ref_frame = retract_if_line_still_active(
            runtime, adapter, fishing_vision, ref_frame, retract_fn=retract_cast_and_wait
        )
        if runtime.stopped:
            return (False, 0)
        toast_chk = (
            (lambda f: runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f) is not None)
            if callable(getattr(runtime, "find_text", None))
            else None
        )
        recovered, eaten, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12 if adapter is not None else 0.0,
        )
        if not recovered and not runtime.stopped:
            runtime.log("Could not confirm stamina recovery after eating; Bazaar Bridge Auto-Fishing stopped safely.")
        return (recovered, eaten)

    def _pitch_to_top_down(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        steps: int = 7,
        dy_step: int = 200,
    ) -> None:
        """Push third-person camera pitch smoothly down to the maximum top-down angle."""
        adapter.check()
        for _ in range(steps):
            if runtime.stopped:
                return
            runtime.move_camera(0, dy_step)
            runtime.sleep(0.03)
        runtime.sleep(0.10)

    def _hold_key_timed(
        self,
        adapter: ForegroundInput,
        binding_name: str,
        seconds: float,
    ) -> None:
        if seconds <= 0.0:
            return
        adapter.check()
        b = adapter.bindings.get(binding_name)
        adapter._down(b)
        try:
            adapter.wait(seconds, restore=False)
        finally:
            adapter._up(b)

    def _set_sprint(
        self,
        adapter: ForegroundInput,
        frame,
        now_t: float,
        last_sprint_tap: float,
        *,
        want_sprint: bool,
    ) -> float:
        """Toggle LShift sprint on or off to match `want_sprint` using the bottom-right glow."""
        if (now_t - last_sprint_tap) < 1.1:
            return last_sprint_tap
        if _is_sprinting(frame) == want_sprint:
            return last_sprint_tap
        adapter.check()
        adapter._down(_LSHIFT_BINDING)
        try:
            adapter.wait(0.04, restore=False)
        finally:
            adapter._up(_LSHIFT_BINDING)
        return now_t

    def _estimate_pose(
        self,
        runtime: Runtime,
        localizer: BazaarBridgeLocalizer,
        hint_xy: tuple[float, float] | None,
        *,
        frame=None,
    ) -> tuple[BazaarPose | None, object]:
        """Estimate pose, never crashing on a temporary capture failure.

        ``runtime.capture()`` raises ``RuntimeError`` when the capture backend briefly loses
        the game window (ChildSession agent reconnect, alt-tab, minimized). Return
        ``(None, None)`` so every caller treats it as a lost-pose tick; the pose-lost paths
        already release held keys and exit cleanly.
        """
        try:
            img = runtime.capture() if frame is None else frame
        except RuntimeError:
            return (None, None)
        pose = localizer.estimate_pose(img, hint_xy=hint_xy)
        return (pose, img)

    @staticmethod
    def _safe_capture(runtime: Runtime) -> object:
        """Return the current 720p frame or None if the capture backend is temporarily down."""
        try:
            return runtime.capture()
        except RuntimeError:
            return None

    @staticmethod
    def _safe_release(adapter: ForegroundInput) -> None:
        """Release all held keys without letting a dead input backend crash the engine.

        ``adapter.release()`` raises the first backend error after trying every input (see
        ``PPInputAdapter.release``). During a ChildSession reconnect the backend is gone and
        the raise would turn a clean stop into a traceback; releasing what we can and
        ignoring the stale-backend error matches the engine's "stop safely" contract.
        """
        with suppress(Exception):
            adapter.release()

    def _acquire_initial_pose(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
    ) -> BazaarPose | None:
        """Localize the player in unified bridge world coordinates.

        Tries the current view first, then sweeps the camera in BOTH directions (many
        deployments start already facing the bridge, so the first rotation direction
        matters less than coverage). If the bridge is clearly not in view, give up quickly
        with a diagnostic message instead of silently returning None after 20 blind moves.
        """
        pose, _ = self._estimate_pose(runtime, localizer, None)
        if pose is not None:
            return pose

        probe_frame = self._safe_capture(runtime)
        if probe_frame is None:
            probe_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        st0 = analyze_bazaar_bridge(probe_frame)
        if not st0.bridge_visible and st0.water_left_ratio < 0.04 and st0.water_right_ratio < 0.04:
            runtime.log(
                "Bridge pose not found and the bridge/water is not visible on screen; "
                "stand near the blue-gold arched bridge in the Galactic Bazaar and retry.",
                detail=True,
            )
            return None

        for direction in (1, -1):
            for step in range(14):
                if runtime.stopped:
                    return None
                adapter.check()
                runtime.move_camera(190 * direction, 0)
                runtime.sleep(0.13)
                pose, _ = self._estimate_pose(runtime, localizer, None)
                if pose is None:
                    continue
                self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=180)
                pose2, _ = self._estimate_pose(runtime, localizer, (pose.x, pose.y))
                return pose2 or pose
            # After a full blind sweep one way, walk a short step forward: the player may
            # be parked slightly outside the atlas coverage or pressed against a building.
            if direction == 1 and not runtime.stopped:
                adapter.check()
                self._hold_key_timed(adapter, "forward", 0.45)
        runtime.log(
            "Bridge pose not found after a two-direction sweep; "
            "stand near the blue-gold arched bridge in the Galactic Bazaar and retry.",
            detail=True,
        )
        return None

    def _rotate_to_world_yaw(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        target_yaw_deg: float,
        hint_xy: tuple[float, float] | None,
        *,
        tol_deg: float = 5.0,
        max_steps: int = 34,
    ) -> BazaarPose | None:
        """Pure in-place closed-loop camera rotation to `target_yaw_deg` (NEVER presses W/A/S/D).

        Directly measures exact world yaw from the Bird's-Eye bridge atlas so a 180-deg turn
        never stops early at 90/140 deg and never steps forward mid-rotation.
        """
        adapter.release()
        last_xy = hint_xy
        turn_sign = 1
        blind_ticks = 0
        squish_recovered = False
        last_pose: BazaarPose | None = None

        for _ in range(max_steps):
            if runtime.stopped:
                return None
            adapter.check()
            pose, frame = self._estimate_pose(runtime, localizer, last_xy)
            if pose is not None:
                last_pose = pose
                last_xy = (pose.x, pose.y)
                blind_ticks = 0
                err_deg = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(err_deg) <= tol_deg:
                    self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
                    final_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
                    return final_pose or pose
                # Choose shortest turn direction; when nearly 180 deg away, consistently turn CW (+1).
                if abs(err_deg) >= 165.0:
                    turn_sign = 1
                    dx = 240
                else:
                    turn_sign = 1 if err_deg >= 0.0 else -1
                    dx = int(max(-240, min(240, round(err_deg * 8.2))))
                    if abs(dx) < 18:
                        dx = 18 * turn_sign
                runtime.move_camera(dx, 0)
                runtime.sleep(0.065 if abs(err_deg) > 25.0 else 0.10)
            else:
                blind_ticks += 1
                # If a building behind the player pushed the camera completely into the character's
                # head (zero bridge/water visible below y=85, only purple rail peeking at top edge),
                # take one short forward step toward the rail to restore normal camera distance.
                if not squish_recovered and blind_ticks >= 3:
                    st = analyze_bazaar_bridge(frame) if frame is not None else None
                    if frame is not None and (
                        not st.bridge_visible
                        and st.water_left_ratio < 0.03
                        and st.water_right_ratio < 0.03
                        and st.top_edge_bridge_px >= 2500
                    ):
                        squish_recovered = True
                        self._hold_key_timed(adapter, "forward", 0.50)
                        self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=180)
                        continue
                runtime.move_camera(turn_sign * 175, 0)
                runtime.sleep(0.065)

        self._pitch_to_top_down(runtime, adapter, steps=2, dy_step=160)
        final_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
        return final_pose or last_pose

    def _move_to_world_xy(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        target_x: float,
        target_y: float,
        target_yaw_deg: float,
        hint_xy: tuple[float, float] | None,
        *,
        tol_xy: float = 42.0,
        tol_x: float | None = None,
        tol_y: float | None = None,
        allow_sprint: bool = True,
        stop_on_bridge_exit: bool = False,
        max_seconds: float = 8.0,
    ) -> BazaarPose | None:
        """Closed-loop 2D metric waypoint navigation `(x, y) -> (target_x, target_y)` with yaw hold.

        Projects world displacement `(dx_w, dy_w)` into exact camera `(right, forward)` axes via
        measured `pose.yaw_deg`, continuously keeps camera yaw aligned to `target_yaw_deg`, and
        uses two-speed LShift sprint (sprint > 165 px, walk <= 145 px) for zero-overshoot arrival.
        """
        adapter.release()
        last_xy = hint_xy
        start = task_time.monotonic()
        last_yaw_at = start
        last_sprint_tap = 0.0
        lost_ticks = 0
        held_x: str | None = None  # "left" | "right" | None
        held_y: str | None = None  # "forward" | "backward" | None
        last_prog_xy: tuple[float, float] | None = None
        last_prog_at = start
        dodges = 0
        last_pose: BazaarPose | None = None

        def _release_move_keys() -> None:
            nonlocal held_x, held_y
            for attr in ("held_x", "held_y"):
                key = held_x if attr == "held_x" else held_y
                if key is None:
                    continue
                with suppress(Exception):
                    adapter._up(adapter.bindings.get(key))
                if attr == "held_x":
                    held_x = None
                else:
                    held_y = None

        try:
            while (task_time.monotonic() - start) < max_seconds and not runtime.stopped:
                adapter.check()
                pose, frame = self._estimate_pose(runtime, localizer, last_xy)
                now_m = task_time.monotonic()

                if pose is None:
                    lost_ticks += 1
                    # On the South-exit leg (facing South away from the bridge where the open
                    # South plaza ahead has no bridge mosaic), if we already crossed the bridge
                    # midpoint and the bridge/water just left the upper viewport, treat the exit
                    # stair landing as reached and hand off cleanly to the 180-deg turn!
                    if (
                        stop_on_bridge_exit
                        and last_pose is not None
                        and (
                            (target_y > 0.0 and last_pose.y > 40.0)
                            or (target_y < 0.0 and last_pose.y < -40.0)
                        )
                    ):
                        st_ex = analyze_bazaar_bridge(frame) if frame is not None else None
                        if (
                            frame is not None
                            and not st_ex.bridge_visible
                            and st_ex.water_left_ratio < 0.04
                            and st_ex.water_right_ratio < 0.04
                        ):
                            _release_move_keys()
                            if _is_sprinting(frame):
                                self._set_sprint(adapter, frame, now_m, 0.0, want_sprint=False)
                            return BazaarPose(
                                x=last_pose.x,
                                y=target_y,
                                yaw_deg=last_pose.yaw_deg,
                                inliers=last_pose.inliers,
                                keyframe="bridge_exit_handoff",
                            )
                    if lost_ticks == 2:
                        _release_move_keys()
                    if lost_ticks >= 7:
                        break
                    runtime.sleep(0.06)
                    continue

                lost_ticks = 0
                last_pose = pose
                last_xy = (pose.x, pose.y)

                dx_w = target_x - pose.x
                dy_w = target_y - pose.y
                dist = math.hypot(dx_w, dy_w)

                arrived = (
                    (abs(dx_w) <= tol_x and abs(dy_w) <= tol_y)
                    if (tol_x is not None and tol_y is not None)
                    else (dist <= tol_xy)
                )
                if arrived:
                    _release_move_keys()
                    if _is_sprinting(frame):
                        self._set_sprint(adapter, frame, now_m, 0.0, want_sprint=False)
                    return pose

                # Track metric progress for obstacle/NPC dodge.
                if last_prog_xy is None or math.hypot(
                    pose.x - last_prog_xy[0], pose.y - last_prog_xy[1]
                ) >= 18.0:
                    last_prog_xy = (pose.x, pose.y)
                    last_prog_at = now_m
                elif (now_m - last_prog_at) >= 0.85 and (held_x is not None or held_y is not None):
                    _release_move_keys()
                    dodges += 1
                    if dodges > 2:
                        break
                    # Step briefly away from canal curb/railing or sidestep an NPC.
                    self._hold_key_timed(adapter, "backward", 0.32)
                    last_prog_xy = None
                    last_prog_at = task_time.monotonic()
                    continue

                # Continuous damped yaw hold using exact measured world yaw error.
                yaw_err = wrap_angle_deg(target_yaw_deg - pose.yaw_deg)
                if abs(yaw_err) > 6.0 and (now_m - last_yaw_at) >= 0.22:
                    yaw_dx = int(max(-140, min(140, round(yaw_err * 6.5))))
                    if abs(yaw_dx) >= 16:
                        runtime.move_camera(yaw_dx, 0)
                        last_yaw_at = now_m

                # Project world delta into current camera (right, forward) axes.
                move_right, move_fwd = world_delta_to_camera(dx_w, dy_w, pose.yaw_deg)
                deadband = 24.0 if dist > 90.0 else 16.0
                want_x = "right" if move_right > deadband else ("left" if move_right < -deadband else None)
                want_y = "forward" if move_fwd > deadband else ("backward" if move_fwd < -deadband else None)

                if want_x != held_x:
                    if held_x is not None:
                        adapter._up(adapter.bindings.get(held_x))
                    held_x = want_x
                    if held_x is not None:
                        adapter._down(adapter.bindings.get(held_x))
                if want_y != held_y:
                    if held_y is not None:
                        adapter._up(adapter.bindings.get(held_y))
                    held_y = want_y
                    if held_y is not None:
                        adapter._down(adapter.bindings.get(held_y))

                # Two-speed LShift sprint control: sprint far (>165), walk near (<=145).
                if allow_sprint and (now_m - start) >= 0.12 and (held_x is not None or held_y is not None):
                    if dist > 165.0:
                        last_sprint_tap = self._set_sprint(
                            adapter, frame, now_m, last_sprint_tap, want_sprint=True
                        )
                    elif dist <= 145.0:
                        last_sprint_tap = self._set_sprint(
                            adapter, frame, now_m, last_sprint_tap, want_sprint=False
                        )

                runtime.sleep(0.04 if dist <= 150.0 else 0.06)
        finally:
            _release_move_keys()

        runtime.sleep(0.06)
        end_pose, _ = self._estimate_pose(runtime, localizer, last_xy)
        return end_pose or last_pose

    def _approach_curb(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        target_curb_y: float = 372.0,
        max_seconds: float = 1.25,
    ) -> None:
        """Walk gently flush up to the white stone curb so the character squares up facing the canal."""
        adapter.release()
        fwd_b = adapter.bindings.get("forward")
        start = task_time.monotonic()
        prev_frame = self._safe_capture(runtime)
        if prev_frame is None:
            return
        st = analyze_bazaar_bridge(prev_frame)
        if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
            self._hold_key_timed(adapter, "forward", 0.14)
            runtime.sleep(0.08)
            return

        stall_ticks = 0
        adapter._down(fwd_b)
        try:
            while (task_time.monotonic() - start) < max_seconds and not runtime.stopped:
                adapter.check()
                runtime.sleep(0.07)
                frame = self._safe_capture(runtime)
                if frame is None:
                    break
                st = analyze_bazaar_bridge(frame)
                if st.curb_water_y is not None and st.curb_water_y >= target_curb_y:
                    break
                if (task_time.monotonic() - start) >= 0.28:
                    if bazaar_scene_motion(prev_frame, frame) < 1.15:
                        stall_ticks += 1
                        if stall_ticks >= 3:
                            break
                    else:
                        stall_ticks = 0
                prev_frame = frame
        finally:
            adapter._up(fwd_b)
        runtime.sleep(0.08)

    def _micro_slide_for_fish(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        side: str,
        fish: FishShadow,
    ) -> None:
        """Take a tiny curb-side slide to center a far-lateral canal fish while preserving bridge anchor."""
        offset_x = fish.cx - 640.0
        if abs(offset_x) <= 165.0:
            return
        frame = self._safe_capture(runtime)
        if frame is None:
            return
        st = analyze_bazaar_bridge(frame)

        if offset_x < -165.0:
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x >= 1030:
                return
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x >= 445:
                return
            dur = min(0.45, max(0.18, abs(offset_x) / 860.0))
            self._hold_key_timed(adapter, "left", dur)
        else:
            if side == "right" and st.bridge_right_x is not None and st.bridge_right_x <= 370:
                return
            if side == "left" and st.bridge_left_x is not None and st.bridge_left_x <= 820:
                return
            dur = min(0.45, max(0.18, abs(offset_x) / 860.0))
            self._hold_key_timed(adapter, "right", dur)

        self._hold_key_timed(adapter, "forward", 0.16)
        runtime.sleep(0.10)

    def _finish_cast_and_reel(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        *,
        active_side: str,
        bite_timeout: float,
        reel_timeout: float,
        record_harvest: bool,
        harvest_counts: Counter[str],
        cast_idx: int,
        detect_reticle=None,
    ) -> tuple[str, np.ndarray | None]:
        """Confirm cast and reel in, returning a frame when recovery or recasting is possible."""
        cast_confirm_deadline = task_time.monotonic() + 2.2
        cast_confirmed = not vision.tool_tab_ready
        exhausted_toast = False
        check_frame = runtime.capture()
        while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
            runtime.sleep(0.12)
            check_frame = runtime.capture()
            if vision.tool_tab_ready and not vision.is_tool_visible(check_frame):
                if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                    exhausted_toast = True
                else:
                    cast_confirmed = True
                break

        if runtime.stopped:
            return ("stopped", None)

        if not exhausted_toast and not cast_confirmed:
            check_frame = runtime.capture()
            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                exhausted_toast = True

        if exhausted_toast:
            return ("stamina", check_frame)

        if not cast_confirmed:
            if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                runtime.log("This cast reports being too far from the water; rescanning the canal for fish.", detail=True)
            else:
                runtime.log(f"Cast #{cast_idx} did not confirm water entry; continuing patrol.", detail=True)
            runtime.sleep(0.45)
            return ("miss", None)

        bite_deadline = task_time.monotonic() + bite_timeout
        bite_start = task_time.monotonic()
        bite_hit: BiteHit | None = None
        early_dialogue = False
        cast_cancelled = False
        cancelled_by_stamina = False
        escaped_retract = False
        tab_return_streak = 0
        never_close_streak = 0
        swimming_away_streak = 0
        late_empty_streak = 0
        min_fish_bobber_dist = 999.0
        prev_nearest_d: float | None = None
        last_escape_check_at = bite_start
        frame = check_frame

        while task_time.monotonic() < bite_deadline and not runtime.stopped:
            frame = runtime.capture()
            now_b = task_time.monotonic()
            hit = vision.detect_bite(frame)
            if hit is not None:
                bite_hit = hit
                break
            if detector.detect(frame) is not None:
                early_dialogue = True
                break
            if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
                if vision.is_tool_visible(frame):
                    tab_return_streak += 1
                    if tab_return_streak >= 3:
                        cast_cancelled = True
                        if (
                            self._is_zero_hunger(food_vision, frame)
                            or runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None
                        ):
                            cancelled_by_stamina = True
                        break
                else:
                    tab_return_streak = 0

            # Real-time fish escape detection anchored to the actual floating red-white bobber.
            elapsed_b = now_b - bite_start
            if elapsed_b >= 2.8 and (now_b - last_escape_check_at) >= 0.25:
                last_escape_check_at = now_b
                water_b = segment_bazaar_canal(frame)
                bobber_xy = detect_bazaar_bobber(frame, water_mask=water_b)
                if bobber_xy is not None:
                    bx, by = bobber_xy
                    live_fish = [
                        f
                        for f in detect_bazaar_canal_fish(
                            frame, water_mask=water_b, active_side=active_side
                        )
                        if f.area_px >= 140
                    ]
                    nearest_d = (
                        min(math.hypot(f.cx - bx, f.cy - by) for f in live_fish)
                        if live_fish
                        else 999.0
                    )
                    min_fish_bobber_dist = min(min_fish_bobber_dist, nearest_d)

                    if min_fish_bobber_dist > 110.0 and nearest_d > 130.0:
                        never_close_streak += 1
                    else:
                        never_close_streak = 0

                    smooth_outward = (
                        nearest_d < 500.0
                        and prev_nearest_d is not None
                        and abs(nearest_d - prev_nearest_d) <= 75.0
                        and min_fish_bobber_dist <= 115.0
                        and nearest_d > 135.0
                        and (nearest_d - min_fish_bobber_dist) >= 32.0
                    )
                    if smooth_outward:
                        swimming_away_streak += 1
                    else:
                        swimming_away_streak = 0

                    if elapsed_b >= 8.5 and nearest_d > 135.0:
                        late_empty_streak += 1
                    else:
                        late_empty_streak = 0

                    if nearest_d < 500.0:
                        prev_nearest_d = nearest_d

                    if (
                        never_close_streak >= 5
                        or swimming_away_streak >= 4
                        or late_empty_streak >= 4
                    ):
                        escaped_retract = True
                        break

            runtime.sleep(0.06)

        if runtime.stopped:
            return ("stopped", None)

        if cast_cancelled:
            return ("stamina", frame) if cancelled_by_stamina else ("miss", None)

        if bite_hit is None and not early_dialogue:
            if escaped_retract:
                runtime.log(f"Cast #{cast_idx}: fish near the float swam away; retracting early to search again.", detail=True)
            else:
                runtime.log(f"Cast #{cast_idx} waited {bite_timeout:.0f}s with no bite; retracting to search again.", detail=True)
            outcome = "escaped" if escaped_retract else "miss"
            if retract_cast_and_wait(runtime, adapter, vision) and not runtime.stopped:
                idle_frame = runtime.capture()
                if is_idle_hud(vision, idle_frame):
                    return (outcome, idle_frame)
            return (outcome, None)

        reel_outcome = "new_catch" if early_dialogue else "timeout"
        red_pauses = 0
        dialogue_catch_frame = frame if early_dialogue else None
        toast_catch_frames: tuple = ()
        if bite_hit is not None:
            runtime.log(
                f"Cast #{cast_idx}: bite icon detected (scale={bite_hit.scale:.2f}); auto-reeling.",
                detail=True,
            )
            reel_result = run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=detect_reticle,
                reel_timeout=reel_timeout,
                allow_background=True,
                red_line_bounds=BAZAAR_RED_LINE_ROI,
            )
            reel_outcome = reel_result.outcome
            red_pauses = reel_result.red_events
            if reel_result.dialogue_frame is not None:
                dialogue_catch_frame = reel_result.dialogue_frame
            toast_catch_frames = reel_result.catch_toast_frames

        if runtime.stopped or reel_outcome == "stopped":
            return ("stopped", None)

        if reel_outcome == "new_catch":
            catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(toast_catch_frames)
            caught_name = None
            caught_radiant = False
            if record_harvest:
                catch_info = self._record_catch_info(
                    runtime,
                    harvest_counts,
                    dialogue_frame=dialogue_catch_frame,
                    toast_frames=toast_catch_frames,
                    live_fallback=False,
                )
                caught_name = catch_info.name
                caught_radiant = catch_info.is_radiant
            name_tag = f" [{caught_name}]" if caught_name else ""
            radiant_tag = " [Radiant]" if caught_radiant else ""
            runtime.log(f"Cast #{cast_idx}: new encyclopedia/catch bubble triggered{name_tag}{radiant_tag} (red-line control pauses: {red_pauses}).", detail=True)
            for _ in range(8):
                if runtime.stopped:
                    return ("stopped", None)
                runtime.press_key("skip", post_delay=0.45)
                after = runtime.capture()
                if vision.tool_tab_ready and vision.is_tool_visible(after):
                    break
                if detector.detect(after) is None:
                    runtime.sleep(0.35)
                    if detector.detect(runtime.capture()) is None:
                        break
            if record_harvest and caught_name is None:
                fb_info = self._record_catch_info(runtime, harvest_counts, live_fallback=True)
                caught_name = fb_info.name
                caught_radiant = caught_radiant or fb_info.is_radiant
            self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
            self._last_catch_radiant = caught_radiant
            self._last_catch_new = True
            return ("caught", None)

        if reel_outcome == "caught":
            catch_rarity, catch_badge_bgr = inspect_catch_toast_rarity(toast_catch_frames)
            caught_name = None
            caught_radiant = False
            if record_harvest:
                if not toast_catch_frames:
                    runtime.sleep(0.25)
                catch_info = self._record_catch_info(
                    runtime,
                    harvest_counts,
                    toast_frames=toast_catch_frames,
                    live_fallback=not bool(toast_catch_frames),
                )
                caught_name = catch_info.name
                caught_radiant = catch_info.is_radiant
            self._last_catch_info = (caught_name, catch_rarity, catch_badge_bgr)
            self._last_catch_radiant = caught_radiant
            self._last_catch_new = False
            name_tag = f" ({caught_name})" if caught_name else ""
            radiant_tag = " [Radiant]" if caught_radiant else ""
            runtime.log(f"Cast #{cast_idx}: catch landed{name_tag}{radiant_tag} (red-line control pauses: {red_pauses}).", detail=True)
            return ("caught", None)

        runtime.log(f"Cast #{cast_idx}: reeling not finished ({reel_outcome}); continuing scan.", detail=True)
        return ("miss", None)

    @staticmethod
    def _same_other_cast(
        a: BazaarOtherCastHit,
        b: BazaarOtherCastHit,
        *,
        max_dist_px: float = 120.0,
    ) -> bool:
        """Require same target kind and <= max_dist_px center drift across 2-frame competition checks."""
        return a.kind == b.kind and math.hypot(b.cx - a.cx, b.cy - a.cy) <= max_dist_px

    def _confirm_other_player_cast(
        self,
        runtime: Runtime,
        fishing_vision: FishingVision,
        frame,
        *,
        side: str,
    ) -> BazaarOtherCastHit | None:
        """Confirm another player has actively cast into our side of the canal across 2 frames."""
        if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame):
            return None
        hit1 = detect_bazaar_other_player_cast(frame, active_side=side)
        if hit1 is None:
            return None
        runtime.sleep(0.11)
        if runtime.stopped:
            return None
        frame2 = runtime.capture()
        if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame2):
            return None
        hit2 = detect_bazaar_other_player_cast(frame2, active_side=side)
        if hit2 is not None and self._same_other_cast(hit1, hit2):
            return hit2
        return None

    def _make_aim_competition_guard(
        self,
        runtime: Runtime,
        *,
        side: str,
    ):
        """Return a fast per-frame abort callback for `aim_and_cast_reticle` on a locked aim camera."""
        cache_holder: list[BazaarOtherCastCache | None] = [None]
        cache_ready = False

        def _guard(aim_frame, ret) -> str | None:
            nonlocal cache_ready
            if not cache_ready:
                cache_holder[0] = build_bazaar_other_cast_cache(
                    aim_frame, active_side=side, aiming=True
                )
                cache_ready = True
            ctx = cache_holder[0]
            if ctx is None:
                return None
            ret_xy = (float(ret.cx), float(ret.cy)) if ret is not None else None
            hit1 = detect_bazaar_other_player_cast(
                aim_frame,
                active_side=side,
                exclude_reticle_xy=ret_xy,
                allow_line_check=ret is not None,
                cache=ctx,
            )
            if hit1 is None:
                return None
            runtime.sleep(0.09)
            if runtime.stopped:
                return None
            confirm_frame = runtime.capture()
            hit2 = detect_bazaar_other_player_cast(
                confirm_frame,
                active_side=side,
                exclude_reticle_xy=ret_xy,
                allow_line_check=ret is not None,
                cache=ctx,
            )
            if hit2 is not None and self._same_other_cast(hit1, hit2):
                return "other_player_cast"
            return None

        return _guard

    def _fish_current_spot(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        coastal_vision: CoastalVision,
        fishing_vision: FishingVision,
        detector: DialogueDetector,
        food_vision: FoodVision,
        sampler: CoastalSampleCollector,
        *,
        side: str,
        spot_label: str,
        max_catches: int,
        catches: int,
        casts: int,
        bite_timeout: float,
        reel_timeout: float,
        auto_eat: bool,
        record_harvest: bool,
        avoid_competition: bool = True,
        harvest_counts: Counter[str],
        stats: Counter[str] | None = None,
        stats_tracker: FishingSessionTracker | None = None,
    ) -> tuple[str, int, int, int]:
        """Clear all reachable near-half canal fish at the current bridge corner spot."""
        catches_added = 0
        casts_added = 0
        eats_added = 0
        skip_zones: list[tuple[float, float, float]] = []
        consecutive_misses = 0

        def detect_canal_fish(image):
            return detect_bazaar_canal_fish(image, active_side=side)

        def retry_candidates(image):
            now = task_time.monotonic()
            return (fish for fish in detect_canal_fish(image)
                    if bazaar_cast_ellipse_ratio(fish.cx, fish.cy) <= 1.14
                    and fish.dist_to_player <= 540.0
                    and not any(exp > now and math.hypot(fish.cx - sx, fish.cy - sy) <= 75.0
                                for sx, sy, exp in skip_zones))

        while not runtime.stopped:
            if max_catches > 0 and (catches + catches_added) >= max_catches:
                return ("stop", catches_added, casts_added, eats_added)
            if catches_added >= _MAX_CATCHES_PER_SPOT:
                runtime.log(f"{spot_label}has caught {catches_added} fish; moving to the next bridge corner spot.", detail=True)
                return ("done", catches_added, casts_added, eats_added)

            adapter.check()
            frame = runtime.capture()
            sampler.maybe_capture_lighting_shift(frame)
            if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame) is not None:
                runtime.log("Backpack full or rod status prompt detected; Bazaar Bridge Auto-Fishing stopped safely.")
                return ("stop", catches_added, casts_added, eats_added)

            d_hit = detector.detect(frame)
            if d_hit is not None:
                if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
                    continue
                runtime.press_key("skip", post_delay=0.45)
                continue

            if fishing_vision.tool_tab_ready and not fishing_vision.is_tool_visible(frame):
                cleared, _ = dismiss_fishing_blocking_popup(runtime, frame)
                if cleared:
                    continue

            can_cont, eat_inc, frame = self._ensure_stamina(
                runtime,
                adapter,
                food_vision,
                frame,
                auto_eat=auto_eat,
                fishing_vision=fishing_vision,
                dialogue_detector=detector,
            )
            eats_added += eat_inc
            if not can_cont:
                return ("stop", catches_added, casts_added, eats_added)

            if avoid_competition:
                other_hit = self._confirm_other_player_cast(
                    runtime, fishing_vision, frame, side=side
                )
                if other_hit is not None:
                    kind_cn = "float" if other_hit.kind == "bobber" else "fishing line"
                    runtime.log(
                        f"{spot_label}Another player's fishing rod detected ({kind_cn}); yielding to avoid competition and moving to the next spot."
                    )
                    return ("avoided", catches_added, casts_added, eats_added)

            now_t = task_time.monotonic()
            skip_zones = [(sx, sy, exp) for sx, sy, exp in skip_zones if exp > now_t]
            target_frame = frame
            fishes1 = detect_bazaar_canal_fish(target_frame, active_side=side)
            if not fishes1:
                runtime.sleep(0.20)
                target_frame = runtime.capture()
                fishes1 = detect_bazaar_canal_fish(target_frame, active_side=side)

            def _depth_reachable(fish: FishShadow) -> bool:
                return bazaar_cast_ellipse_ratio(640.0, fish.cy) <= 1.12

            candidates = [
                f
                for f in fishes1
                if _depth_reachable(f)
                and f.dist_to_player <= 540.0
                and not any(math.hypot(f.cx - sx, f.cy - sy) <= 75.0 for sx, sy, _ in skip_zones)
            ]
            candidates.sort(
                key=lambda f: (
                    0 if f.is_gold else 1,
                    0 if bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.05 else 1,
                    bazaar_cast_ellipse_ratio(f.cx, f.cy),
                )
            )
            if not candidates:
                runtime.log(f"{spot_label}No castable fish in the near half of the canal; switching to the next spot.", detail=True)
                return ("done", catches_added, casts_added, eats_added)

            target = candidates[0]
            if bazaar_cast_ellipse_ratio(target.cx, target.cy) > 0.95 and abs(target.cx - 640.0) > 165.0:
                self._micro_slide_for_fish(runtime, adapter, side, target)
                if runtime.stopped:
                    return ("stopped", catches_added, casts_added, eats_added)
                slide_frame = runtime.capture()
                if avoid_competition:
                    other_hit = self._confirm_other_player_cast(
                        runtime, fishing_vision, slide_frame, side=side
                    )
                    if other_hit is not None:
                        kind_cn = "float" if other_hit.kind == "bobber" else "fishing line"
                        runtime.log(
                            f"{spot_label}Another player's fishing rod detected ({kind_cn}); yielding to avoid competition and moving to the next spot."
                        )
                        return ("avoided", catches_added, casts_added, eats_added)
                refreshed = detect_bazaar_canal_fish(slide_frame, active_side=side)
                refreshed = [
                    f
                    for f in refreshed
                    if _depth_reachable(f)
                    and bazaar_cast_ellipse_ratio(f.cx, f.cy) <= 1.14
                    and not any(math.hypot(f.cx - sx, f.cy - sy) <= 75.0 for sx, sy, _ in skip_zones)
                ]
                if not refreshed:
                    continue
                target = refreshed[0]
                target_frame = slide_frame
            elif bazaar_cast_ellipse_ratio(target.cx, target.cy) > 1.14:
                skip_zones.append((target.cx, target.cy, task_time.monotonic() + 10.0))
                continue

            if target.is_gold:
                gold_meta = {
                    "frame_kind": "pre_aim",
                    "target_xy": [round(float(target.cx), 1), round(float(target.cy), 1)],
                    "box": [int(v) for v in target.box],
                    "source": str(target.source),
                    "is_gold": True,
                    "spot": spot_label,
                    "side": side,
                }
                if target.source in ("ai_fish", "ai_gold"):
                    gold_meta["ai_conf"] = round(float(target.peak_contrast) / 100.0, 3)
                sampler.submit(target_frame, "bazaar_gold_fish", meta=gold_meta, priority=True)
            gold_tag = "golden-rim high-quality " if target.is_gold else ""
            runtime.log(
                f"{spot_label}Locked onto {gold_tag} canal fish ({int(target.cx)},{int(target.cy)}, area {target.area_px}); aiming for a precise cast...",
                detail=True,
            )
            bazaar_extra_meta = {"spot": spot_label, "side": side}
            exhausted_recoveries = 0
            recast_used = False
            while True:
                aim_res = aim_and_cast_reticle(
                    runtime,
                    adapter,
                    coastal_vision,
                    fishing_vision,
                    mode="strict",
                    initial_target=target,
                    ocean_side=side,
                    fish_detector=detect_canal_fish,
                    cancel_direction="down",
                    abort_check=(
                        self._make_aim_competition_guard(runtime, side=side)
                        if avoid_competition
                        else None
                    ),
                )
                if aim_res.status == "stopped" or runtime.stopped:
                    return ("stopped", catches_added, casts_added, eats_added)
                if aim_res.status == "cancelled":
                    outcome = "cancelled"
                    break
                if aim_res.status == "stamina":
                    outcome, recovery_frame = "stamina", aim_res.frame
                else:
                    self._last_catch_info = (None, None, None)
                    self._last_catch_radiant = False
                    self._last_catch_new = False
                    outcome, recovery_frame = self._finish_cast_and_reel(
                        runtime,
                        adapter,
                        fishing_vision,
                        detector,
                        food_vision,
                        active_side=side,
                        bite_timeout=bite_timeout,
                        reel_timeout=reel_timeout,
                        record_harvest=record_harvest,
                        harvest_counts=harvest_counts,
                        cast_idx=casts + casts_added + 1,
                        detect_reticle=(
                            (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                            if getattr(coastal_vision, "reticle_ready", False)
                            else None
                        ),
                    )
                if outcome == "stamina":
                    recovered, eaten = self._try_fallback_eat(
                        runtime,
                        food_vision,
                        recovery_frame,
                        auto_eat=auto_eat,
                        reason="Character has no stamina while casting",
                        fishing_vision=fishing_vision,
                        adapter=adapter,
                        dialogue_detector=detector,
                        exhausted_recoveries=exhausted_recoveries,
                    )
                    if runtime.stopped:
                        return ("stopped", catches_added, casts_added, eats_added)
                    if not recovered:
                        return ("stop", catches_added, casts_added, eats_added)
                    eats_added += eaten
                    exhausted_recoveries += 1
                    runtime.log(f"{spot_label}Stamina restored; rechecking the previous fish in place.", detail=True)
                    refreshed = reacquire_nearby_fish(runtime, target, retry_candidates)
                    if refreshed is None:
                        outcome = "target_lost"
                        break
                else:
                    casts_added += 1
                    if recast_used or outcome not in ("escaped", "miss") or recovery_frame is None:
                        break
                    refreshed = reacquire_nearby_fish(
                        runtime, target, retry_candidates,
                        first_frame=recovery_frame, search_radius_px=RECAST_SEARCH_RADIUS_PX,
                    )
                    if refreshed is None:
                        break
                    recast_used = True
                    consecutive_misses += 1
                    if stats is not None:
                        stats["escaped" if outcome == "escaped" else "misses"] += 1
                    submit_aim_samples(
                        sampler,
                        aim_res,
                        pre_aim_frame=target_frame,
                        target=target,
                        bite_outcome=outcome,
                        extra_meta=bazaar_extra_meta,
                    )
                    sampler.submit(
                        recovery_frame,
                        "bazaar_cast_escape",
                        meta={**bazaar_extra_meta, "bite_outcome": outcome},
                    )
                    runtime.log(f"{spot_label}Found a nearby fish after retracting; recasting in place.", detail=True)
                target, target_frame = refreshed
                if avoid_competition and self._confirm_other_player_cast(runtime, fishing_vision, target_frame, side=side):
                    runtime.log(f"{spot_label}Another player's rod detected before recasting; moving to the next spot.")
                    return ("avoided", catches_added, casts_added, eats_added)

            if outcome == "stopped" or runtime.stopped:
                return ("stopped", catches_added, casts_added, eats_added)
            if outcome == "target_lost":
                runtime.log(f"{spot_label}No original fish found nearby after eating; rescanning the canal.", detail=True)
                continue
            if outcome == "cancelled":
                if aim_res.cancel_reason == "other_player_cast":
                    runtime.log(
                        f"{spot_label}Another player's rod detected while aiming; abandoning the cast and moving to the next spot."
                    )
                    return ("avoided", catches_added, casts_added, eats_added)
                if stats is not None:
                    stats["aim_cancels"] += 1
                    stats[f"cancel:{aim_res.cancel_reason or 'timeout'}"] += 1
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=target_frame,
                    target=target,
                    extra_meta=bazaar_extra_meta,
                )
                sampler.submit(
                    aim_res.frame,
                    "bazaar_cast_escape",
                    meta={**bazaar_extra_meta, "cancel_reason": aim_res.cancel_reason or "timeout"},
                )
                skip_zones.append((target.cx, target.cy, task_time.monotonic() + 7.5))
                consecutive_misses += 1
                runtime.sleep(0.35)
                if consecutive_misses >= 3:
                    return ("done", catches_added, casts_added, eats_added)
                continue

            c_name, c_rarity, c_badge_bgr = getattr(self, "_last_catch_info", (None, None, None))
            submit_aim_samples(
                sampler,
                aim_res,
                pre_aim_frame=target_frame,
                target=target,
                bite_outcome=outcome,
                catch_name=c_name,
                catch_rarity=c_rarity,
                catch_badge_bgr=c_badge_bgr,
                extra_meta=bazaar_extra_meta,
            )
            if outcome == "caught":
                catches_added += 1
                if stats is not None and target.is_gold:
                    stats["gold_catches"] += 1
                if stats_tracker is not None:
                    stats_tracker.note_catch_rarity(c_name, c_rarity)
                    if getattr(self, "_last_catch_radiant", False):
                        stats_tracker.note_catch_radiant(c_name)
                    if getattr(self, "_last_catch_new", False):
                        stats_tracker.new_catches += 1
                consecutive_misses = 0
            else:
                if stats is not None:
                    if outcome == "escaped":
                        stats["escaped"] += 1
                    else:
                        stats["misses"] += 1
                if outcome in ("escaped", "miss"):
                    sampler.submit(
                        runtime.capture(),
                        "bazaar_cast_escape",
                        meta={**bazaar_extra_meta, "bite_outcome": outcome},
                    )
                consecutive_misses += 1
                if consecutive_misses >= 3:
                    return ("done", catches_added, casts_added, eats_added)

            runtime.sleep(0.35)
            self._pitch_to_top_down(runtime, adapter, steps=3, dy_step=160)

        return ("stopped", catches_added, casts_added, eats_added)

    def _navigate_to_spot(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        pose: BazaarPose,
        *,
        spot_x: float,
        spot_y: float,
        approach_y: float,
        bank_yaw: float,
        approach_x: float | None = None,
    ) -> BazaarPose | None:
        """Navigate cleanly to a bridge corner spot via the bank's obstacle-free approach lane."""
        # 1. Square camera to the bank's facing yaw first so all movement is clean & predictable.
        if abs(wrap_angle_deg(bank_yaw - pose.yaw_deg)) > 12.0:
            pose2 = self._rotate_to_world_yaw(
                runtime, adapter, localizer, bank_yaw, (pose.x, pose.y)
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        # 2. If moving horizontally across the bridge entrance, step back to the approach lane first
        #    so we cleanly bypass curved purple railings, corner planters, and the SE umbrella tent.
        lane_x = spot_x if approach_x is None else approach_x
        if abs(spot_x - pose.x) > 120.0:
            if abs(pose.y) < abs(approach_y) - 35.0:
                retreat_x = min(pose.x, 175.0) if (bank_yaw == 0.0 and pose.x > 175.0) else pose.x
                pose2 = self._move_to_world_xy(
                    runtime,
                    adapter,
                    localizer,
                    retreat_x,
                    approach_y,
                    bank_yaw,
                    (pose.x, pose.y),
                    tol_x=45.0 if retreat_x < pose.x else 90.0,
                    tol_y=36.0,
                    allow_sprint=False,
                    max_seconds=3.5,
                )
                if pose2 is None or runtime.stopped:
                    return None
                pose = pose2
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                lane_x,
                approach_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0,
                tol_y=45.0,
                allow_sprint=True,
                max_seconds=7.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        # 3. Advance to the stone curb at `(spot_x, spot_y)` and square up to the canal.
        if math.hypot(spot_x - pose.x, spot_y - pose.y) > 48.0:
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                spot_x,
                spot_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0,
                tol_y=40.0,
                allow_sprint=False,
                max_seconds=4.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        self._approach_curb(runtime, adapter)
        if runtime.stopped:
            return None
        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, bank_yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10
        )
        return pose2 or pose

    def _cross_bridge_to_opposite_bank(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        localizer: BazaarBridgeLocalizer,
        pose: BazaarPose,
        *,
        approach_y: float,
        entrance_xy: tuple[float, float],
        exit_xy: tuple[float, float],
        bank_yaw: float,
        opposite_yaw: float,
    ) -> BazaarPose | None:
        """Center at bridge entrance, walk straight to exact opposite exit, then turn 180 deg."""
        # 1. Back cleanly into approach lane (angling inward from SE to clear the umbrella tent),
        #    then center on bridge entrance `(0, +-300)`.
        if abs(pose.y) < abs(approach_y) - 35.0:
            retreat_x = min(pose.x, 175.0) if (bank_yaw == 0.0 and pose.x > 175.0) else pose.x
            pose2 = self._move_to_world_xy(
                runtime,
                adapter,
                localizer,
                retreat_x,
                approach_y,
                bank_yaw,
                (pose.x, pose.y),
                tol_x=45.0 if retreat_x < pose.x else 90.0,
                tol_y=36.0,
                allow_sprint=False,
                max_seconds=3.5,
            )
            if pose2 is None or runtime.stopped:
                return None
            pose = pose2

        pose2 = self._move_to_world_xy(
            runtime,
            adapter,
            localizer,
            entrance_xy[0],
            entrance_xy[1],
            bank_yaw,
            (pose.x, pose.y),
            tol_x=42.0,
            tol_y=45.0,
            allow_sprint=True,
            max_seconds=6.5,
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, bank_yaw, (pose.x, pose.y), tol_deg=4.5, max_steps=10
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        # 2. Cross straight across the arched bridge to the exact opposite exit `(0, +-290)`.
        pose2 = self._move_to_world_xy(
            runtime,
            adapter,
            localizer,
            exit_xy[0],
            exit_xy[1],
            bank_yaw,
            (pose.x, pose.y),
            tol_x=75.0,
            tol_y=48.0,
            allow_sprint=True,
            stop_on_bridge_exit=True,
            max_seconds=6.5,
        )
        if pose2 is None or runtime.stopped:
            return None
        pose = pose2

        # 3. Pure in-place 180-deg camera turn (NEVER moves until facing opposite_yaw cleanly!).
        pose2 = self._rotate_to_world_yaw(
            runtime, adapter, localizer, opposite_yaw, (pose.x, pose.y), tol_deg=5.0, max_steps=34
        )
        return pose2

    def execute(self, runtime: Runtime, params: dict | None = None) -> bool:
        params = dict(params or {})
        fishing_vision = FishingVision()
        coastal_vision = CoastalVision()
        localizer = BazaarBridgeLocalizer()
        detector = DialogueDetector()
        food_vision = FoodVision()
        sampler = CoastalSampleCollector()
        adapter = runtime._foreground_input()
        max_catches = max(0, min(500, int(params.get("max_catches", 0))))
        bite_timeout = max(8.0, min(40.0, float(params.get("bite_timeout", 18.0))))
        reel_timeout = max(15.0, min(60.0, float(params.get("reel_timeout", 45.0))))
        auto_eat = bool(params.get("auto_eat", True))
        record_harvest = bool(params.get("record_harvest", True))
        avoid_competition = bool(params.get("avoid_competition", True))

        if not fishing_vision.bite_ready:
            runtime.log("Missing bite icon template resource/image/fishing/bite_icon.png; Bazaar Bridge Auto-Fishing cannot start.")
            return False
        if not coastal_vision.reticle_ready:
            runtime.log("Missing cast landing templates resource/image/fishing/cast_bobber_*.png; Bazaar Bridge Auto-Fishing cannot start.")
            return False
        if not localizer.ready:
            runtime.log("Missing bridge localization atlas resource/data/bazaar_bridge_atlas.npz; Bazaar Bridge Auto-Fishing cannot start.")
            return False

        target_note = "Unlimited loop" if max_catches == 0 else f"Target {max_catches} fish"
        eat_note = " + auto-eat at zero hunger" if (auto_eat and food_vision.ready) else ""
        avoid_note = " + avoid competing anglers" if avoid_competition else ""
        runtime.log(
            f"Starting Galactic Bazaar Bridge Auto-Fishing ({target_note}; 3D bridge pose localization with H-shaped four-spot loop{avoid_note}{eat_note})..."
        )

        casts = 0
        catches = 0
        eats = 0
        crossings = 0
        avoided_spots = 0
        pose_lost_failure = False
        harvest_counts: Counter[str] = Counter()
        spot_stats: Counter[str] = Counter()
        stats_tracker = FishingSessionTracker(
            "bazaar_bridge",
            record_harvest=record_harvest,
            meta={"avoid_competition": avoid_competition},
        )

        try:
            if not ensure_fishing_rod_equipped(runtime, adapter, fishing_vision):
                return False
            if runtime.stopped:
                return False

            self._pitch_to_top_down(runtime, adapter, steps=7, dy_step=200)
            if runtime.stopped:
                return False

            pose = self._acquire_initial_pose(runtime, adapter, localizer)
            if runtime.stopped:
                return False
            if pose is None:
                sampler.submit(self._safe_capture(runtime), "bazaar_pose_lost", meta={"frame_kind": "startup"}, priority=True)
                runtime.log("Could not localize the current position from the bridge view; stand near the blue-gold arched bridge in the Galactic Bazaar and retry.")
                return False
            sampler.submit(self._safe_capture(runtime), "bazaar_startup", meta={"frame_kind": "startup"})

            # Pick initial bank and starting corner directly from true metric world coordinates.
            bank_idx = 0 if pose.y < 0.0 else 1
            first_plan = _BANK_PLANS[bank_idx]
            start_spot_idx = 0
            if (bank_idx == 0 and pose.x > 80.0) or (bank_idx == 1 and pose.x < -80.0):
                start_spot_idx = 1

            runtime.log(
                f"Localized current pose (X={pose.x:+.0f}, Y={pose.y:+.0f}, yaw={pose.yaw_deg:+.1f}°, "
                f"reference={pose.keyframe}/{pose.inliers} points); starting from {first_plan['spots'][start_spot_idx]['label']}.",
                detail=True,
            )

            while not runtime.stopped:
                if max_catches > 0 and catches >= max_catches:
                    break

                plan = _BANK_PLANS[bank_idx % 2]
                spots = plan["spots"]

                for spot_i in range(start_spot_idx, len(spots)):
                    spot = spots[spot_i]
                    runtime.log(f"Heading to {spot['label']} fishing spot...", detail=True)
                    pose = self._navigate_to_spot(
                        runtime,
                        adapter,
                        localizer,
                        pose,
                        spot_x=spot["x"],
                        spot_y=spot["y"],
                        approach_y=plan["approach_y"],
                        bank_yaw=plan["yaw"],
                        approach_x=spot.get("approach_x"),
                    )
                    if runtime.stopped:
                        return False
                    if pose is None:
                        cleared, _ = dismiss_fishing_blocking_popup(runtime)
                        if cleared and not runtime.stopped:
                            recovered = self._acquire_initial_pose(runtime, adapter, localizer)
                            if recovered is not None:
                                pose = self._navigate_to_spot(
                                    runtime,
                                    adapter,
                                    localizer,
                                    recovered,
                                    spot_x=spot["x"],
                                    spot_y=spot["y"],
                                    approach_y=plan["approach_y"],
                                    bank_yaw=plan["yaw"],
                                    approach_x=spot.get("approach_x"),
                                )
                    if pose is None:
                        sampler.submit(self._safe_capture(runtime), "bazaar_pose_lost")
                        pose_lost_failure = True
                        runtime.log(f"Heading to {spot['label']}: lost bridge localization; Bazaar Bridge Auto-Fishing stopped safely.")
                        break

                    status, c_add, cast_add, eat_add = self._fish_current_spot(
                        runtime,
                        adapter,
                        coastal_vision,
                        fishing_vision,
                        detector,
                        food_vision,
                        sampler,
                        side=spot["side"],
                        spot_label=spot["label"],
                        max_catches=max_catches,
                        catches=catches,
                        casts=casts,
                        bite_timeout=bite_timeout,
                        reel_timeout=reel_timeout,
                        auto_eat=auto_eat,
                        record_harvest=record_harvest,
                        avoid_competition=avoid_competition,
                        harvest_counts=harvest_counts,
                        stats=spot_stats,
                        stats_tracker=stats_tracker,
                    )
                    catches += c_add
                    casts += cast_add
                    eats += eat_add
                    if status == "avoided":
                        avoided_spots += 1
                    if c_add > 0 or cast_add > 0:
                        stats_tracker.sync(
                            casts=casts,
                            catches=catches,
                            gold_catches=int(spot_stats["gold_catches"]),
                            eats=eats,
                            escaped=int(spot_stats["escaped"]),
                            timeouts=int(spot_stats["misses"]),
                            fish=harvest_counts,
                            meta={
                                "avoid_competition": avoid_competition,
                                "crossings": crossings,
                                "avoided_spots": avoided_spots,
                            },
                        )
                        stats_tracker.flush(force=True)
                    if status == "stopped":
                        return False
                    if status == "stop":
                        pose = None
                        break

                    # Refresh metric pose after fishing (in case micro-sliding shifted us along curb).
                    refreshed, _ = self._estimate_pose(runtime, localizer, (pose.x, pose.y))
                    if refreshed is not None:
                        pose = refreshed

                start_spot_idx = 0
                if pose is None or (max_catches > 0 and catches >= max_catches):
                    break

                runtime.log(f"{plan['bank']}Both spots inspected; crossing the bridge and turning a full 180° in place to the opposite bank...", detail=True)
                pose = self._cross_bridge_to_opposite_bank(
                    runtime,
                    adapter,
                    localizer,
                    pose,
                    approach_y=plan["approach_y"],
                    entrance_xy=plan["entrance"],
                    exit_xy=plan["cross_exit"],
                    bank_yaw=plan["yaw"],
                    opposite_yaw=plan["opposite_yaw"],
                )
                if runtime.stopped:
                    return False
                if pose is None:
                    cleared, _ = dismiss_fishing_blocking_popup(runtime)
                    if cleared and not runtime.stopped:
                        pose = self._acquire_initial_pose(runtime, adapter, localizer)
                if pose is None:
                    sampler.submit(self._safe_capture(runtime), "bazaar_pose_lost")
                    pose_lost_failure = True
                    runtime.log("Could not relocalize the bridge pose after crossing or a 180° turn; Bazaar Bridge Auto-Fishing stopped safely.")
                    break
                crossings += 1
                bank_idx += 1
        except RuntimeError:
            # Temporary capture/input backend failure (ChildSession reconnect, minimized
            # window, alt-tab). Release held keys and fail the session cleanly instead of
            # surfacing a raw traceback to the user.
            self._safe_release(adapter)
            runtime.log("Game capture/input backend disconnected during Bazaar Bridge Auto-Fishing; stopped safely.")
            return False
        finally:
            stats_tracker.finish(
                status="stopped" if runtime.stopped else ("interrupted" if pose_lost_failure else "completed"),
                stop_reason=(
                    "Manual stop"
                    if runtime.stopped
                    else ("Bridge pose lost" if pose_lost_failure else "")
                ),
                casts=casts,
                catches=catches,
                gold_catches=int(spot_stats["gold_catches"]),
                eats=eats,
                escaped=int(spot_stats["escaped"]),
                timeouts=int(spot_stats["misses"]),
                fish=harvest_counts,
                meta={
                    "avoid_competition": avoid_competition,
                    "crossings": crossings,
                    "avoided_spots": avoided_spots,
                },
            )

            self._safe_release(adapter)

        eat_summary = f", auto-eat {eats} times" if eats > 0 else ""
        cross_summary = f", bridge crossings {crossings} times" if crossings > 0 else ""
        avoid_summary = f", competition yields {avoided_spots} times" if avoided_spots > 0 else ""
        harvest_summary = (
            format_harvest_summary(harvest_counts, catches, fish_rarity=stats_tracker.fish_rarity)
            if record_harvest
            else ""
        )
        harvest_note = f"; Catch stats: {harvest_summary}" if harvest_summary else ""
        runtime.log(
            f"Galactic Bazaar Bridge Auto-Fishing finished: casts {casts}, catches {catches} fish{cross_summary}{avoid_summary}{eat_summary}{harvest_note}."
        )
        return not pose_lost_failure



