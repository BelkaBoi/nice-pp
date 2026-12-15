"""《星布谷地》定点自动钓鱼任务（三模式后台兼容 + 渔获台账持久化）。

完整流程：
1. 零饥饿自动吃食物与空挥熔断（防过饱弹窗拦截）；
2. 自动切出钓竿 + 可选抛竿落点自动瞄准鱼影（兼容淡水池塘、海岸及星空街市运河，支持金边优先）；
3. 多尺度黄色咬钩图标识别 + 初始提竿 + 细红线抗断脉冲控线；
4. 自动关闭新图鉴/渔获气泡并 OCR 识别鱼种/焕彩/品质，实时写入 06:00 日切渔获台账。
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from qfluentwidgets import FluentIcon

from src.core.fishing_stats import FishingSessionTracker
from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock, task_time
from src.tasks.BasePPTask import BasePPTask
from src.vision.bazaar_fishing_vision import (
    detect_bazaar_canal_fish,
    is_bazaar_canal_water,
    segment_bazaar_canal,
)
from src.vision.coastal_vision import (
    CoastalAdaptiveTracker,
    CoastalVision,
    aim_and_cast_reticle,
    detect_fish_shadows,
    detect_runtime_reticle,
    normalize_fish_target_quality,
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
    is_cast_line_active,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    recognize_catch_info,
    retract_cast_and_wait,
    retract_if_line_still_active,
    run_reel_loop,
)
from src.vision.fishing_vision import (
    set_left_hold as _set_left_hold,
)
from src.vision.food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat

GROUP_FISHING = "Auto Fishing"

CAST_COUNT_OPTIONS: dict[str, int] = {
    "10 casts (quick test)": 10,
    "20 casts (Recommended)": 20,
    "50 casts": 50,
    "100 casts": 100,
}

CAST_HOLD_OPTIONS: dict[str, float] = {
    "Short (charge 0.20s)": 0.20,
    "Medium (charge 0.35s, Recommended)": 0.35,
    "Long (charge 0.65s)": 0.65,
}

SPOT_QUALITY_OPTIONS: dict[str, str] = {
    "All fish shadows (default, fish at every shadow)": "all",
    "Golden-rim shadows first (fish normal shadows if none)": "gold_priority",
}


class FishingTask(BasePPTask):
    """定点自动钓鱼任务（支持 ChildSession 与普通桌面后台）。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Spot Auto-Fishing"
        self.description = "Equips the rod, aims casts at fish shadows, detects bite icons, prevents line snaps with red-line pulses, auto-eats at zero hunger, and records the Fishing Report"
        self.group_name = GROUP_FISHING
        self.group_icon = FluentIcon.SEND
        self.icon = FluentIcon.FLAG
        self.default_config.update(
            {
                "Planned Casts": "20 casts (Recommended)",
                "Cast Charge Duration": "Medium (charge 0.35s, Recommended)",
                "Auto-Aim at Fish Shadows": True,
                "Fish Shadow Target Strategy": "All fish shadows (default, fish at every shadow)",
                "Auto-Eat at Zero Hunger": True,
                "Record Fish Species": True,
            }
        )
        self.config_description.update(
            {
                "Planned Casts": "Maximum number of cast rounds in this Spot Auto-Fishing run",
                "Cast Charge Duration": "Charge duration used when auto-aim is off or no fish shadow is detected and the cast falls back to a direct cast",
                "Auto-Aim at Fish Shadows": "Hold the left button to aim at the landing circle and lock onto fish; works in freshwater ponds, the coast, and Galactic Bazaar canals",
                "Fish Shadow Target Strategy": "Choose whether to prioritize golden-rim rare fish shadows or fish at every shadow",
                "Auto-Eat at Zero Hunger": "Presses Z to eat quick-slot food at 0 hunger or when the no-stamina prompt appears",
                "Record Fish Species": "Uses OCR to record each catch's species, rarity, and Radiant status and syncs them to the Fishing Report",
            }
        )
        self.config_type["Planned Casts"] = {"type": "drop_down", "options": list(CAST_COUNT_OPTIONS.keys())}
        self.config_type["Cast Charge Duration"] = {"type": "drop_down", "options": list(CAST_HOLD_OPTIONS.keys())}
        self.config_type["Fish Shadow Target Strategy"] = {"type": "drop_down", "options": list(SPOT_QUALITY_OPTIONS.keys())}

    @staticmethod
    def _record_catch_info(
        runtime: PPRuntime,
        counts: Counter[str],
        *,
        dialogue_frame: Any = None,
        toast_frames: tuple[Any, ...] = (),
        live_fallback: bool = True,
    ) -> Any:
        info = recognize_catch_info(
            runtime,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            live_fallback=live_fallback,
        )
        if info.name:
            counts[info.name] += 1
        return info

    @staticmethod
    def _is_zero_hunger(food_vision: FoodVision, frame: Any) -> bool:
        if not food_vision.ready:
            return False
        st = food_vision.inspect(frame)
        return st.hud_visible and st.hunger_zero

    @staticmethod
    def _try_fallback_eat(
        runtime: PPRuntime,
        food_vision: FoodVision,
        ref_frame: Any,
        *,
        auto_eat: bool,
        exhausted_recoveries: int,
        reason: str,
        fishing_vision: FishingVision | None = None,
        adapter: Any = None,
        dialogue_detector: Any = None,
    ) -> tuple[bool, bool, int]:
        if adapter is not None:
            adapter.release()
        if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
            runtime.log(f"{reason}; Auto-Fishing stopped safely.")
            return (False, False, exhausted_recoveries)
        st_now = food_vision.inspect(ref_frame, runtime=runtime) if (food_vision.ready and ref_frame is not None) else None
        if st_now is not None and st_now.hud_visible and not st_now.food_configured:
            runtime.log("Character has no stamina and no quick-slot food is configured; Auto-Fishing stopped safely.")
            return (False, False, exhausted_recoveries)
        ref_frame = retract_if_line_still_active(
            runtime, adapter, fishing_vision, ref_frame, retract_fn=retract_cast_and_wait
        )
        if runtime.stopped:
            return (False, False, exhausted_recoveries)
        next_recoveries = exhausted_recoveries + 1
        toast_chk = (
            (lambda f: runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f) is not None)
            if callable(getattr(runtime, "find_text", None))
            else None
        )
        ate_ok, _, _ = perform_safe_eat(
            runtime,
            food_vision,
            ref_frame,
            max_attempts=1,
            stamina_toast_active_fn=toast_chk,
            idle_hud_ready_fn=make_idle_hud_ready_fn(fishing_vision),
            pre_eat_ready_fn=make_pre_eat_ready_fn(fishing_vision, dialogue_detector=dialogue_detector),
            pre_eat_settle_s=0.12 if adapter is not None else 0.0,
        )
        return (True, ate_ok, next_recoveries)

    def run(self) -> bool:
        max_casts = CAST_COUNT_OPTIONS.get(str(self.config.get("Planned Casts") or ""), 20)
        cast_hold = CAST_HOLD_OPTIONS.get(str(self.config.get("Cast Charge Duration") or ""), 0.35)
        auto_aim = bool(self.config.get("Auto-Aim at Fish Shadows", True))
        raw_quality = SPOT_QUALITY_OPTIONS.get(str(self.config.get("Fish Shadow Target Strategy") or ""), "all")
        target_quality = "gold_priority" if normalize_fish_target_quality(raw_quality) != "all" else "all"
        auto_eat = bool(self.config.get("Auto-Eat at Zero Hunger", True))
        record_harvest = bool(self.config.get("Record Fish Species", True))
        bite_timeout = 18.0
        reel_timeout = 45.0

        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            vision = FishingVision()
            coastal_vision = CoastalVision()
            adaptive_tracker = CoastalAdaptiveTracker()
            detector = DialogueDetector()
            food_vision = FoodVision()
            adapter = runtime._foreground_input()

            if not vision.bite_ready:
                runtime.log("Missing bite icon template (assets/vision/fishing/bite_icon.png); Auto-Fishing cannot start.")
                return False

            aim_enabled = auto_aim and coastal_vision.reticle_ready
            aim_suffix = " (golden-rim priority)" if (aim_enabled and target_quality == "gold_priority") else ""
            aim_note = f" + auto-aim casts at fish shadows{aim_suffix}" if aim_enabled else ""
            eat_note = " + auto-eat at zero hunger" if (auto_eat and food_vision.ready) else ""
            runtime.log(
                f"Starting Spot Auto-Fishing (planned {max_casts} casts, cast charge {cast_hold:.2f}s{aim_note}, bite icon + red-line anti-snap{eat_note})..."
            )

            casts = 0
            catches = 0
            gold_catches = 0
            eats = 0
            gold_casts = 0
            bite_timeouts = 0
            reel_failures = 0
            exhausted_recoveries = 0
            stop_reason = ""
            harvest_counts: Counter[str] = Counter()
            stats_tracker = FishingSessionTracker(
                "spot",
                record_harvest=record_harvest,
                meta={"auto_aim": aim_enabled, "target_quality": target_quality},
            )
            max_loop_guards = max_casts * 2 + 8
            loop_steps = 0

            try:
                while casts < max_casts and loop_steps < max_loop_guards:
                    loop_steps += 1
                    idx = casts + 1
                    self.info_set("Casts", f"{casts}/{max_casts}")
                    self.info_set("Catches", catches)
                    if runtime.stopped:
                        stop_reason = "Manual stop"
                        return False

                    pre_frame = runtime.capture(stop_on_bad_frame=False)
                    if int(pre_frame.max()) == 0:
                        stop_reason = "No game frame captured"
                        runtime.log("No valid game frame captured; Spot Auto-Fishing stopped safely.")
                        return False

                    if runtime.find_text(BAG_FULL_KEYWORDS, roi=CENTER_TOAST_ROI, frame=pre_frame) is not None:
                        stop_reason = "Backpack full or rod issue"
                        runtime.log("Backpack full or rod status prompt detected; Auto-Fishing stopped safely.")
                        break

                    d_hit = detector.detect(pre_frame)
                    if d_hit is not None:
                        if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, pre_frame):
                            pre_frame = runtime.capture()
                        else:
                            runtime.press_key("skip", post_delay=0.5)
                            pre_frame = runtime.capture()

                    if (
                        vision.tool_tab_ready
                        and not vision.is_tool_visible(pre_frame)
                        and not vision.is_fishing_rod_active(pre_frame)
                    ):
                        cleared, refreshed = dismiss_fishing_blocking_popup(runtime, pre_frame)
                        if cleared and refreshed is not None:
                            pre_frame = refreshed

                    if casts == 0 and vision.tool_tab_ready and vision.is_tool_visible(pre_frame):
                        if not ensure_fishing_rod_equipped(runtime, adapter, vision, frame=pre_frame):
                            stop_reason = "Fishing rod not held"
                            return False
                        pre_frame = runtime.capture()

                    if food_vision.ready:
                        food_st = food_vision.inspect(pre_frame, runtime=runtime)
                        if food_st.hud_visible and food_st.hunger_zero:
                            if not auto_eat:
                                stop_reason = "Hunger at 0"
                                runtime.log("Hunger is 0 and auto-eat is disabled; Auto-Fishing stopped safely.")
                                break
                            if not food_st.food_configured:
                                stop_reason = "No quick-slot food configured"
                                runtime.log("Hunger is 0 but no quick-slot food is configured; Auto-Fishing stopped safely.")
                                break
                            if food_st.should_eat:
                                adapter.release()
                                ate_ok, eaten_now, after_eat = perform_safe_eat(
                                    runtime,
                                    food_vision,
                                    pre_frame,
                                    max_attempts=MAX_EAT_ATTEMPTS,
                                    idle_hud_ready_fn=make_idle_hud_ready_fn(vision),
                                    pre_eat_ready_fn=make_pre_eat_ready_fn(vision, dialogue_detector=detector),
                                    pre_eat_settle_s=0.12,
                                )
                                if after_eat is not None:
                                    pre_frame = after_eat
                                if ate_ok:
                                    if eaten_now > 0:
                                        eats += eaten_now
                                        runtime.log(f"Hunger at 0; pressed Z to eat food automatically (total {eats} times).", detail=True)
                                else:
                                    stop_reason = "Food exhausted"
                                    runtime.log("Hunger is still 0 after pressing Z twice; Auto-Fishing stopped safely.")
                                    break

                    cast_aim_res = None
                    already_cast = (
                        (vision.tool_tab_ready or vision.rod_action_ready)
                        and is_cast_line_active(vision, pre_frame)
                        and not vision.is_tool_visible(pre_frame, runtime, allow_ocr=True)
                    )
                    if already_cast:
                        if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=pre_frame) is not None:
                            cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                runtime,
                                food_vision,
                                pre_frame,
                                auto_eat=auto_eat,
                                exhausted_recoveries=exhausted_recoveries,
                                reason="Character has no stamina to use the fishing rod",
                                fishing_vision=vision,
                                adapter=adapter,
                                dialogue_detector=detector,
                            )
                            if not cont:
                                stop_reason = "Insufficient stamina"
                                break
                            if ate_ok:
                                eats += 1
                            continue
                        casts += 1
                    else:
                        if aim_enabled:
                            used_coastal_detector = False

                            def _detect_stationary_fish(frame: Any) -> list[Any]:
                                nonlocal used_coastal_detector
                                bazaar_water = segment_bazaar_canal(frame)
                                if is_bazaar_canal_water(frame, water_mask=bazaar_water):
                                    return detect_bazaar_canal_fish(frame, water_mask=bazaar_water)
                                used_coastal_detector = True
                                return detect_fish_shadows(frame, tracker=adaptive_tracker)

                            aim_res = aim_and_cast_reticle(
                                runtime,
                                adapter,
                                coastal_vision,
                                vision,
                                mode="stationary",
                                fallback_hold_s=cast_hold,
                                target_quality=target_quality,
                                fish_detector=_detect_stationary_fish,
                                tracker=adaptive_tracker,
                            )
                            if aim_res.status == "stopped" or runtime.stopped:
                                stop_reason = "Manual stop"
                                return False
                            if used_coastal_detector and aim_res.status != "stamina":
                                adapt_note = adaptive_tracker.record_aim_outcome(aim_res, now=task_time.monotonic())
                                if adapt_note:
                                    runtime.log(adapt_note, detail=True)
                            if aim_res.status == "stamina":
                                cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                    runtime,
                                    food_vision,
                                    aim_res.frame,
                                    auto_eat=auto_eat,
                                    exhausted_recoveries=exhausted_recoveries,
                                    reason="Character has no stamina to continue casting",
                                    fishing_vision=vision,
                                    adapter=adapter,
                                    dialogue_detector=detector,
                                )
                                if not cont:
                                    stop_reason = "Insufficient stamina"
                                    break
                                if ate_ok:
                                    eats += 1
                                continue
                            cast_aim_res = aim_res
                            if aim_res.target_is_gold:
                                gold_casts += 1
                        else:
                            adapter.check()
                            _set_left_hold(adapter, True, allow_background=True)
                            try:
                                adapter.wait(cast_hold, restore=False)
                            finally:
                                _set_left_hold(adapter, False, allow_background=True)

                        cast_confirm_deadline = task_time.monotonic() + 2.2
                        cast_confirmed = not vision.tool_tab_ready
                        exhausted_toast = False
                        check_frame = pre_frame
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
                            stop_reason = "Manual stop"
                            return False

                        if not exhausted_toast and not cast_confirmed:
                            check_frame = runtime.capture()
                            if runtime.find_text(NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                                exhausted_toast = True

                        if exhausted_toast:
                            cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                runtime,
                                food_vision,
                                check_frame,
                                auto_eat=auto_eat,
                                exhausted_recoveries=exhausted_recoveries,
                                reason="Character has no stamina to continue casting",
                                fishing_vision=vision,
                                adapter=adapter,
                                dialogue_detector=detector,
                            )
                            if not cont:
                                stop_reason = "Insufficient stamina"
                                break
                            if ate_ok:
                                eats += 1
                            continue

                        if not cast_confirmed:
                            if runtime.find_text(REJECT_CAST_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame) is not None:
                                stop_reason = "Too far from water to cast"
                                runtime.log("Current position is too far from water or cannot cast; move closer to the water and face it before retrying.")
                                break
                            casts += 1
                            runtime.sleep(0.6)
                            continue
                        casts += 1

                    bite_deadline = task_time.monotonic() + bite_timeout
                    bite_start = task_time.monotonic()
                    bite_hit: BiteHit | None = None
                    early_dialogue = False
                    cast_cancelled = False
                    cancelled_by_stamina = False
                    tab_return_streak = 0
                    frame = pre_frame

                    while task_time.monotonic() < bite_deadline and not runtime.stopped:
                        frame = runtime.capture()
                        hit = vision.detect_bite(frame)
                        if hit is not None:
                            bite_hit = hit
                            break
                        if detector.detect(frame) is not None:
                            early_dialogue = True
                            break
                        if vision.tool_tab_ready and (task_time.monotonic() - bite_start) >= 1.8:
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
                        runtime.sleep(0.06)

                    if runtime.stopped:
                        stop_reason = "Manual stop"
                        return False

                    if cast_cancelled:
                        if cancelled_by_stamina:
                            casts = max(0, casts - 1)
                            cont, ate_ok, exhausted_recoveries = self._try_fallback_eat(
                                runtime,
                                food_vision,
                                frame,
                                auto_eat=auto_eat,
                                exhausted_recoveries=exhausted_recoveries,
                                reason="Character has no stamina to cast",
                                fishing_vision=vision,
                                adapter=adapter,
                                dialogue_detector=detector,
                            )
                            if not cont:
                                stop_reason = "Insufficient stamina"
                                break
                            if ate_ok:
                                eats += 1
                            continue
                        runtime.sleep(0.5)
                        continue

                    if bite_hit is None and not early_dialogue:
                        exhausted_recoveries = 0
                        bite_timeouts += 1
                        runtime.log(f"Cast {idx} waited {bite_timeout:.0f}s without a bite icon; retracting and recasting.", detail=True)
                        retract_cast_and_wait(runtime, adapter, vision)
                        continue

                    exhausted_recoveries = 0
                    reel_outcome = "new_catch" if early_dialogue else "timeout"
                    red_pauses = 0
                    dialogue_catch_frame = frame if early_dialogue else None
                    toast_catch_frames: tuple[Any, ...] = ()
                    if bite_hit is not None:
                        reel_result = run_reel_loop(
                            adapter,
                            vision,
                            capture_frame=runtime.capture,
                            sleep_fn=runtime.sleep,
                            is_stopped=lambda: runtime.stopped,
                            now_fn=task_time.monotonic,
                            detect_dialogue=detector.detect,
                            detect_reticle=(
                                (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                                if coastal_vision.reticle_ready
                                else None
                            ),
                            reel_timeout=reel_timeout,
                            allow_background=True,
                        )
                        reel_outcome = reel_result.outcome
                        red_pauses = reel_result.red_events
                        if reel_result.dialogue_frame is not None:
                            dialogue_catch_frame = reel_result.dialogue_frame
                        toast_catch_frames = reel_result.catch_toast_frames

                    if runtime.stopped or reel_outcome == "stopped":
                        stop_reason = "Manual stop"
                        return False

                    cast_is_gold = bool(cast_aim_res is not None and getattr(cast_aim_res, "target_is_gold", False))
                    catch_rarity, _ = inspect_catch_toast_rarity(toast_catch_frames)
                    caught_name: str | None = None

                    if reel_outcome == "new_catch":
                        catches += 1
                        if cast_is_gold:
                            gold_catches += 1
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
                        for _ in range(8):
                            if runtime.stopped:
                                stop_reason = "Manual stop"
                                return False
                            runtime.press_key("skip", post_delay=0.45)
                            after = runtime.capture()
                            if vision.tool_tab_ready and vision.is_tool_visible(after):
                                break
                            if detector.detect(after) is None:
                                runtime.sleep(0.35)
                                if detector.detect(runtime.capture()) is None:
                                    break
                        if record_harvest and caught_name is None:
                            fallback_info = self._record_catch_info(runtime, harvest_counts, live_fallback=True)
                            caught_name = fallback_info.name
                            caught_radiant = caught_radiant or fallback_info.is_radiant
                        stats_tracker.record_catch(
                            caught_name,
                            is_gold=cast_is_gold,
                            rarity=catch_rarity,
                            is_radiant=caught_radiant,
                            is_new=True,
                            red_pauses=red_pauses,
                            casts=casts,
                            eats=eats,
                            timeouts=bite_timeouts + reel_failures,
                        )
                    elif reel_outcome == "caught":
                        catches += 1
                        if cast_is_gold:
                            gold_catches += 1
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
                        stats_tracker.record_catch(
                            caught_name,
                            is_gold=cast_is_gold,
                            rarity=catch_rarity,
                            is_radiant=caught_radiant,
                            is_new=False,
                            red_pauses=red_pauses,
                            casts=casts,
                            eats=eats,
                            timeouts=bite_timeouts + reel_failures,
                        )
                    else:
                        reel_failures += 1

                    self.info_set("Casts", f"{casts}/{max_casts}")
                    self.info_set("Catches", catches)
                    runtime.sleep(0.55 if (reel_outcome == "caught" and record_harvest) else 0.65)
            finally:
                stats_tracker.finish(
                    status="stopped" if (runtime.stopped or stop_reason == "Manual stop") else "completed",
                    stop_reason=stop_reason or ("Manual stop" if runtime.stopped else ""),
                    casts=casts,
                    catches=catches,
                    gold_catches=gold_catches,
                    eats=eats,
                    timeouts=bite_timeouts + reel_failures,
                    fish=harvest_counts,
                    meta={"auto_aim": aim_enabled, "target_quality": target_quality, "gold_casts": gold_casts},
                )
                adapter.release()

            eat_note_end = f", auto-eat {eats} times" if eats > 0 else ""
            harvest_summary = format_harvest_summary(harvest_counts, catches, fish_rarity=stats_tracker.fish_rarity)
            harvest_note = f"; Catch stats: {harvest_summary}" if harvest_summary else ""
            runtime.log(f"Spot Auto-Fishing finished: casts {casts}, catches {catches} times{eat_note_end}{harvest_note}.")
            return True
