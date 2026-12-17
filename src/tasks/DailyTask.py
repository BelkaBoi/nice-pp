"""一键日常编排任务：串联飞件箱、活动签到、络米足迹、万象收藏、星空街市交游与兑换码。"""

from __future__ import annotations

from typing import Any

from qfluentwidgets import FluentIcon

from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock
from src.tasks.BasePPTask import BasePPTask
from src.tasks.ClaimTasks import (
    GROUP_DAILY,
    _return_to_main_hud,
    parse_redeem_codes,
    run_claim_bazaar_daily,
    run_claim_encyclopedia,
    run_claim_events,
    run_claim_footprints,
    run_claim_mail,
    run_redeem_codes,
)

# 步骤名 -> 方法名（执行顺序）
DAILY_STEPS: dict[str, str] = {
    "Mailbox": "claim_mail",
    "Event Sign-in": "claim_events",
    "Loomi Footprints": "claim_loomi_footprints",
    "Encyclopedia": "claim_collection",
    "Bazaar Social": "claim_bazaar_social",
}


class DailyTask(BasePPTask):
    """一键日常：按勾选顺序逐项领取，每项独立，单项跳过不影响后续步骤。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Daily Routine"
        self.description = "One-stop claims for Mailbox, Event Check-in, Loomi Footprints, Encyclopedia, Bazaar Social, and gift codes"
        self.group_name = GROUP_DAILY
        self.group_icon = FluentIcon.CALENDAR
        self.icon = FluentIcon.CALENDAR
        self.default_config.update({name: True for name in DAILY_STEPS})
        self.default_config["Delete Read Mail After Claiming"] = False
        self.default_config["Use Built-in Launch Gift Codes"] = False
        self.default_config["Gift Codes"] = ""
        self.default_config["Force Retry Redeemed Codes"] = False
        self.config_description.update(
            {
                "Delete Read Mail After Claiming": "Automatically clean read mail after claiming attachments (off by default)",
                "Use Built-in Launch Gift Codes": "Automatically try built-in launch gift codes (already redeemed codes are skipped)",
                "Gift Codes": "Extra custom gift codes, one per line or comma separated; leave empty to skip",
                "Force Retry Redeemed Codes": "Ignore the local redeemed record and resubmit the entered codes (off by default; when on, retries every run)",
            }
        )
        self.config_type["Gift Codes"] = {"type": "text_edit"}
        self._runtime: PPRuntime | None = None

    def _get_runtime(self) -> PPRuntime:
        if self._runtime is None:
            self._runtime = PPRuntime(self, allow_background=True)
        return self._runtime

    def run(self) -> None:
        done: list[str] = []
        skipped: list[str] = []
        with bind_task_clock(self):
            self._runtime = PPRuntime(self, allow_background=True)
            try:
                for step, method in DAILY_STEPS.items():
                    if self._runtime.stopped:
                        break
                    if not self.config.get(step):
                        continue
                    self.info_set("Current Step", step)
                    ok = bool(getattr(self, method)())
                    (done if ok else skipped).append(step)

                use_builtin = bool(self.config.get("Use Built-in Launch Gift Codes", False))
                if not self._runtime.stopped and (use_builtin or self.redeem_codes()):
                    self.info_set("Current Step", "Gift Codes")
                    (done if self.redeem() else skipped).append("Gift Codes")

                if not self._runtime.stopped and (done or use_builtin or self.redeem_codes()):
                    returned = _return_to_main_hud(self._runtime)
                    self.info_set("Return to World", "Confirmed" if returned else "Not Confirmed")
                self.info_set("Done", ", ".join(done) or "None")
                self.info_set("Skipped", ", ".join(skipped) or "None")
                self.log_info(f"Daily routine finished: completed {len(done)} items, skipped {len(skipped)} items", notify=True)
            finally:
                if self._runtime is not None:
                    self._runtime.release()
                    self._runtime = None

    def redeem_codes(self) -> list[str]:
        """把兑换码文本框拆成列表，去空行与重复项。"""
        raw = str(self.config.get("Gift Codes") or "")
        return parse_redeem_codes(raw)

    def claim_mail(self) -> bool:
        return run_claim_mail(
            self._get_runtime(),
            delete_read=self.config.get("Delete Read Mail After Claiming") is True,
        )

    def claim_events(self) -> bool:
        return run_claim_events(self._get_runtime())

    def claim_loomi_footprints(self) -> bool:
        return run_claim_footprints(self._get_runtime())

    def claim_collection(self) -> bool:
        return run_claim_encyclopedia(self._get_runtime())

    def claim_bazaar_social(self) -> bool:
        return run_claim_bazaar_daily(self._get_runtime())

    def redeem(self) -> bool:
        return run_redeem_codes(
            self._get_runtime(),
            use_builtin=bool(self.config.get("Use Built-in Launch Gift Codes", False)),
            custom_codes_raw=str(self.config.get("Gift Codes") or ""),
            force_retry=bool(self.config.get("Force Retry Redeemed Codes", False)),
        )
