"""《星布谷地》安全自动做菜任务（双层品质保护 + 三段式动画加速 + 三模式后台兼容）。

双层防护机制防止消耗紫色（特优）或金色（顶级）食材：
1. 点击「开始烹饪」前：连续两帧稳态检测右侧全部圆形食材槽外环底色，仅放行普通灰底或蓝色底色；
2. 点击「开始烹饪」后：实时拦截「本次烹饪会使用高品质的食材，是否确认？」弹窗，自动点击「取消」并安全停机。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qfluentwidgets import FluentIcon

from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock, task_time
from src.tasks.BasePPTask import BasePPTask
from src.tasks.ClaimTasks import _return_to_main_hud
from src.vision.cooking_vision import (
    SAFE_CONTINUE_CLICK,
    CookingSkipController,
    CookingVision,
)

GROUP_LIFE = "Life & Navigation"

POST_RETURN_SETTLE_SEC = 0.35
DOUBLE_CHECK_INTERVAL_SEC = 0.14
POST_CLICK_POLL_INTERVAL_SEC = 0.10
STAGE2_POLL_INTERVAL_SEC = 0.05
POST_CLICK_MODAL_WAIT_SEC = 4.5
POST_CLICK_RETRY_AFTER_SEC = 1.8
ROUND_CLEAR_TIMEOUT_SEC = 22.0
START_UI_WAIT_TIMEOUT_SEC = 3.0
SKIP_COOLDOWN_SEC = 0.18
REWARD_COOLDOWN_SEC = 0.40
STAGE2_COOLDOWN_SEC = 0.06

COOK_ROUNDS_OPTIONS: dict[str, int] = {
    "Unlimited (until ingredients run out or high-quality ingredients appear)": 0,
    "Up to 5 rounds": 5,
    "Up to 10 rounds": 10,
    "Up to 20 rounds": 20,
    "Up to 50 rounds": 50,
}


@dataclass(frozen=True)
class AutoCookResult:
    """安全自动做菜运行汇总结果。"""

    succeeded: bool
    rounds: int
    stop_reason: str
    hq_cancels: int
    esc_presses: int


def _slot_block_message(reason: str) -> str:
    messages = {
        "purple_slot": "Purple (Superior) ingredient detected in the right slot; stopped safely to prevent using it.",
        "gold_slot": "Gold (Top-tier) ingredient detected in the right slot; stopped safely to prevent using it.",
        "no_slots": "No ingredient slots detected on the right; stopped safely to prevent using ingredients.",
        "unknown_slot": "Could not confirm the right ingredient slot color as normal or blue quality (missing ingredients, occlusion, or higher quality); stopped safely to prevent using ingredients.",
    }
    return messages.get(reason, "Right ingredient slots did not pass the normal/blue quality check; stopped safely.")


def _dismiss_hq_warning(
    runtime: PPRuntime,
    vision: CookingVision,
    cancel_point: tuple[int, int],
) -> None:
    runtime.click(cancel_point[0], cancel_point[1], post_delay=0.35)
    if runtime.stopped:
        return
    check_frame = runtime.capture(stop_on_bad_frame=False)
    still_open = vision.detect_high_quality_warning(check_frame, allow_structural_fallback=True, runtime=runtime)
    if still_open is not None and not runtime.stopped:
        runtime.click(still_open.cancel_point[0], still_open.cancel_point[1], post_delay=0.35)


def run_auto_cook_loop(
    runtime: PPRuntime,
    vision: CookingVision,
    *,
    max_rounds: int = 0,
    settle_sec: float = POST_RETURN_SETTLE_SEC,
    double_check_sec: float = DOUBLE_CHECK_INTERVAL_SEC,
    poll_sec: float = POST_CLICK_POLL_INTERVAL_SEC,
    start_wait_sec: float = START_UI_WAIT_TIMEOUT_SEC,
    post_click_timeout_sec: float = POST_CLICK_MODAL_WAIT_SEC,
    retry_after_sec: float = POST_CLICK_RETRY_AFTER_SEC,
    round_clear_timeout_sec: float = ROUND_CLEAR_TIMEOUT_SEC,
) -> AutoCookResult:
    """在活动 ``PPRuntime`` 上执行双层防护安全自动做菜状态机。"""
    if not vision.auto_cook_ready:
        runtime.log("Missing Auto-Cook vision templates (assets/vision/exploration/cook_*.png); the task cannot start.")
        return AutoCookResult(False, 0, "missing_templates", 0, 0)

    rounds = 0
    hq_cancels = 0
    esc_presses = 0
    stop_reason = ""
    limit_desc = f"Limit {max_rounds} rounds" if max_rounds > 0 else "Unlimited rounds"
    runtime.log(f"Auto-Cook started ({limit_desc}; only normal/blue slot colors are allowed, and high-quality confirmation popups are cancelled with a safe stop).")

    start_deadline = task_time.monotonic() + max(0.2, start_wait_sec)
    preflight_ctrl = CookingSkipController(
        vision,
        require_menu_gate=False,
        skip_cooldown=SKIP_COOLDOWN_SEC,
        stage2_cooldown=STAGE2_COOLDOWN_SEC,
        reward_cooldown=REWARD_COOLDOWN_SEC,
        runtime=runtime,
    )
    next_esc_at = 0.0
    while not runtime.stopped:
        frame = runtime.capture(stop_on_bad_frame=False)
        hq = vision.detect_high_quality_warning(frame, allow_structural_fallback=False, runtime=runtime)
        if hq is not None:
            hq_cancels += 1
            runtime.log("High-quality ingredient confirmation popup appeared; clicking Cancel and stopping safely.")
            _dismiss_hq_warning(runtime, vision, hq.cancel_point)
            return AutoCookResult(True, rounds, "hq_warning_modal", hq_cancels, esc_presses)

        btn = vision.detect_cook_button(frame, runtime=runtime)
        if btn is not None:
            break

        now = task_time.monotonic()
        decision = preflight_ctrl.step(
            frame,
            now,
            tab_visible=False,
            foreground=True,
            allow_standalone_reward=True,
            check_menu_guards=False,
        )
        if decision.action == "esc":
            if now >= next_esc_at:
                if decision.kind == "skip":
                    runtime.press_key("esc", post_delay=0.08)
                else:
                    post_delay = 0.02 if decision.kind == "stage2" else 0.08
                    runtime.click(SAFE_CONTINUE_CLICK[0], SAFE_CONTINUE_CLICK[1], post_delay=post_delay)
                esc_presses += 1
                now_done = task_time.monotonic()
                preflight_ctrl.on_acted(decision, now_done)
                next_esc_at = now_done + decision.cooldown
                if decision.kind != "stage2":
                    start_deadline = max(start_deadline, now_done + 4.0)
            runtime.sleep(min(poll_sec, STAGE2_POLL_INTERVAL_SEC) if preflight_ctrl.phase == "stage2" else poll_sec)
            continue
        if decision.kind in ("reward_fade", "reward_closing"):
            runtime.sleep(min(poll_sec, STAGE2_POLL_INTERVAL_SEC) if decision.kind == "reward_fade" else poll_sec)
            continue

        if now >= start_deadline:
            runtime.log("Cooking interface and Start Cooking button not detected; open the stove cooking interface and choose a recipe before starting.")
            return AutoCookResult(False, rounds, "cooking_ui_not_found", hq_cancels, esc_presses)
        runtime.sleep(poll_sec)

    while not runtime.stopped:
        if max_rounds > 0 and rounds >= max_rounds:
            stop_reason = "max_rounds_reached"
            runtime.log(f"Completed the configured {rounds} auto-cook rounds; task ended safely.")
            break

        frame1 = runtime.capture(stop_on_bad_frame=False)
        hq1 = vision.detect_high_quality_warning(frame1, allow_structural_fallback=False, runtime=runtime)
        if hq1 is not None:
            hq_cancels += 1
            runtime.log("High-quality ingredient confirmation popup detected; clicking Cancel and stopping safely.")
            _dismiss_hq_warning(runtime, vision, hq1.cancel_point)
            stop_reason = "hq_warning_modal"
            break

        btn1 = vision.detect_cook_button(frame1, runtime=runtime)
        if btn1 is None:
            if double_check_sec > 0:
                runtime.sleep(double_check_sec)
                if runtime.stopped:
                    break
            frame1 = runtime.capture(stop_on_bad_frame=False)
            hq1_retry = vision.detect_high_quality_warning(frame1, allow_structural_fallback=False, runtime=runtime)
            if hq1_retry is not None:
                hq_cancels += 1
                runtime.log("High-quality ingredient confirmation popup detected; clicking Cancel and stopping safely.")
                _dismiss_hq_warning(runtime, vision, hq1_retry.cancel_point)
                stop_reason = "hq_warning_modal"
                break
            btn1 = vision.detect_cook_button(frame1, runtime=runtime)
        if btn1 is None:
            stop_reason = "cooking_ui_closed"
            runtime.log(f"Cooking interface closed or left (completed {rounds} rounds); Auto-Cook stopped safely.")
            break
        if not btn1.enabled:
            stop_reason = "ingredients_exhausted"
            runtime.log(f"Start Cooking button is currently unavailable (ingredients exhausted or recipe requirements not met; completed {rounds} rounds); Auto-Cook stopped safely.")
            break

        report1 = vision.inspect_slots(frame1)
        if not report1.safe_normal_only:
            if report1.blocked_reason == "no_slots":
                runtime.sleep(double_check_sec)
                if runtime.stopped:
                    break
                frame1 = runtime.capture(stop_on_bad_frame=False)
                report1 = vision.inspect_slots(frame1)
            if not report1.safe_normal_only:
                stop_reason = report1.blocked_reason
                runtime.log(f"{_slot_block_message(report1.blocked_reason)} (completed {rounds} rounds)")
                break

        if double_check_sec > 0:
            runtime.sleep(double_check_sec)
            if runtime.stopped:
                break
        frame2 = runtime.capture(stop_on_bad_frame=False)
        hq2 = vision.detect_high_quality_warning(frame2, allow_structural_fallback=False, runtime=runtime)
        if hq2 is not None:
            hq_cancels += 1
            runtime.log("High-quality ingredient confirmation popup detected; clicking Cancel and stopping safely.")
            _dismiss_hq_warning(runtime, vision, hq2.cancel_point)
            stop_reason = "hq_warning_modal"
            break

        btn2 = vision.detect_cook_button(frame2, runtime=runtime)
        if btn2 is None or not btn2.enabled:
            stop_reason = "ingredients_exhausted" if btn2 is not None else "cooking_ui_closed"
            runtime.log(f"Confirmation frame detected the cook button unavailable or the interface closed (completed {rounds} rounds); Auto-Cook stopped safely.")
            break

        report2 = vision.inspect_slots(frame2)
        if not report2.safe_normal_only:
            stop_reason = report2.blocked_reason
            runtime.log(f"{_slot_block_message(report2.blocked_reason)} (completed {rounds} rounds)")
            break

        click_pt = btn2.click_point
        runtime.click(click_pt[0], click_pt[1], post_delay=0.18)

        click_started = task_time.monotonic()
        round_deadline = click_started + max(post_click_timeout_sec, round_clear_timeout_sec)
        click_retries = 0
        left_main_screen = False
        seen_cook_overlay = False
        skip_ctrl = CookingSkipController(
            vision,
            require_menu_gate=True,
            skip_cooldown=SKIP_COOLDOWN_SEC,
            stage2_cooldown=STAGE2_COOLDOWN_SEC,
            reward_cooldown=REWARD_COOLDOWN_SEC,
            runtime=runtime,
        )
        skip_ctrl.arm_from_cook_menu(click_started)
        next_esc_at = 0.0
        round_finished = False
        aborted = False

        while not runtime.stopped:
            now = task_time.monotonic()
            frame = runtime.capture(stop_on_bad_frame=False)

            hq = vision.detect_high_quality_warning(frame, allow_structural_fallback=True, runtime=runtime)
            if hq is not None:
                hq_cancels += 1
                runtime.log(f"High-quality ingredient confirmation fallback triggered (completed {rounds} rounds); clicking Cancel and stopping safely.")
                _dismiss_hq_warning(runtime, vision, hq.cancel_point)
                stop_reason = "hq_warning_modal"
                aborted = True
                break

            btn = vision.detect_cook_button(frame, runtime=runtime)
            if btn is not None and (left_main_screen or seen_cook_overlay):
                rounds += 1
                runtime.log(f"Completed round {rounds} of cooking.", detail=(rounds > 1 and rounds % 5 != 0))
                if settle_sec > 0:
                    runtime.sleep(settle_sec)
                round_finished = True
                break

            if btn is None:
                left_main_screen = True
                decision = skip_ctrl.step(
                    frame,
                    now,
                    tab_visible=False,
                    foreground=True,
                    allow_standalone_reward=True,
                    check_menu_guards=False,
                )
                if decision.action == "esc":
                    seen_cook_overlay = True
                    if now >= next_esc_at:
                        if decision.kind == "skip":
                            runtime.press_key("esc", post_delay=0.08)
                        else:
                            post_delay = 0.02 if decision.kind == "stage2" else 0.08
                            runtime.click(SAFE_CONTINUE_CLICK[0], SAFE_CONTINUE_CLICK[1], post_delay=post_delay)
                        esc_presses += 1
                        now_done = task_time.monotonic()
                        skip_ctrl.on_acted(decision, now_done)
                        next_esc_at = now_done + decision.cooldown
                        if decision.kind != "stage2":
                            round_deadline = max(round_deadline, now_done + 10.0)
                    step_sleep = (
                        min(poll_sec, STAGE2_POLL_INTERVAL_SEC)
                        if skip_ctrl.phase == "stage2"
                        else poll_sec
                    )
                    runtime.sleep(step_sleep)
                    continue
                if decision.kind in ("reward_fade", "reward_closing"):
                    seen_cook_overlay = True
                    step_sleep = (
                        min(poll_sec, STAGE2_POLL_INTERVAL_SEC)
                        if decision.kind == "reward_fade"
                        else poll_sec
                    )
                    runtime.sleep(step_sleep)
                    continue
            else:
                if not btn.enabled:
                    stop_reason = "ingredients_exhausted"
                    runtime.log(f"Start Cooking button became unavailable (completed {rounds} rounds); Auto-Cook stopped safely.")
                    aborted = True
                    break
                if now - click_started >= retry_after_sec:
                    if click_retries < 1:
                        recheck = vision.inspect_slots(frame)
                        if not recheck.safe_normal_only:
                            stop_reason = recheck.blocked_reason
                            runtime.log(f"{_slot_block_message(recheck.blocked_reason)} (completed {rounds} rounds)")
                            aborted = True
                            break
                        click_retries += 1
                        click_started = now
                        runtime.click(btn.click_point[0], btn.click_point[1], post_delay=0.18)
                        continue
                    stop_reason = "cook_start_no_response"
                    runtime.log(
                        f"Did not enter cooking after clicking Start Cooking (backpack may be full or recipe unavailable; completed {rounds} rounds); Auto-Cook stopped safely."
                    )
                    aborted = True
                    break

            if now >= round_deadline:
                stop_reason = "round_timeout"
                runtime.log(f"Timed out waiting for the round result (completed {rounds} rounds); Auto-Cook stopped safely.")
                aborted = True
                break

            if not left_main_screen and now - click_started >= post_click_timeout_sec:
                stop_reason = "cook_start_no_response"
                runtime.log(f"Timed out waiting to enter cooking (completed {rounds} rounds); Auto-Cook stopped safely.")
                aborted = True
                break

            runtime.sleep(poll_sec)

        if aborted or not round_finished:
            break

    if runtime.stopped and not stop_reason:
        stop_reason = "manual_stop"
        runtime.log(f"Auto-Cook stopped manually (completed {rounds} rounds).")

    return AutoCookResult(
        succeeded=stop_reason not in {"cook_start_no_response", "round_timeout"},
        rounds=rounds,
        stop_reason=stop_reason,
        hq_cancels=hq_cancels,
        esc_presses=esc_presses,
    )


class AutoCookTask(BasePPTask):
    """独立任务：安全自动做菜。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Auto-Cook"
        self.description = "Automatically cooks in a loop and skips cutscenes after choosing a recipe at the stove; strictly prevents consuming purple/gold high-quality ingredients and cancels popups with a safe stop"
        self.group_name = GROUP_LIFE
        self.group_icon = FluentIcon.GLOBE
        self.icon = FluentIcon.CAFE
        self.default_config.update(
            {
                "Max Cooking Rounds": "Unlimited (until ingredients run out or high-quality ingredients appear)",
            }
        )
        self.config_description.update(
            {
                "Max Cooking Rounds": "Stops automatically after the selected number of rounds, on high-quality ingredients, or when ingredients run out",
            }
        )
        self.config_type["Max Cooking Rounds"] = {
            "type": "drop_down",
            "options": list(COOK_ROUNDS_OPTIONS.keys()),
        }

    def run(self) -> bool:
        rounds_label = str(self.config.get("Max Cooking Rounds") or "")
        max_rounds = COOK_ROUNDS_OPTIONS.get(rounds_label, 0)
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            vision = CookingVision()
            try:
                res = run_auto_cook_loop(runtime, vision, max_rounds=max_rounds)
                self.info_set("Rounds Completed", res.rounds)
                self.info_set("Stop Reason", res.stop_reason or "Completed")
                if not runtime.stopped and res.stop_reason in {"max_rounds_reached", "ingredients_exhausted"}:
                    returned = _return_to_main_hud(runtime)
                    self.info_set("Return to World", "Confirmed" if returned else "Not Confirmed")
                    return res.succeeded and returned
                return res.succeeded
            finally:
                runtime.release()
