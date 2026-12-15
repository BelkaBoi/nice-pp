"""《星布谷地》星空街市绕桥自动钓鱼任务（拱桥三维位姿定位 + H 形四点位循环 + 抢鱼回避）。"""

from __future__ import annotations

from typing import Any

from qfluentwidgets import FluentIcon

from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock
from src.tasks._bazaar_bridge_engine import BazaarBridgeFishingEngine
from src.tasks.BasePPTask import BasePPTask

GROUP_FISHING = "Auto Fishing"

BAZAAR_TARGET_OPTIONS: dict[str, int] = {
    "Unlimited loop (until manual stop, backpack full, or stamina depleted)": 0,
    "Stop after 20 catches": 20,
    "Stop after 50 catches": 50,
    "Stop after 100 catches": 100,
}


class BazaarBridgeFishingTask(BasePPTask):
    """星空街市绕桥自动钓鱼任务：拱桥图集定位、H 形四桥角自动往返钓鱼与他人在钓抢鱼回避。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Galactic Bazaar Bridge Auto-Fishing"
        self.description = "Automatically fishes in a loop at the four bridge corners of the Galactic Bazaar canal; supports avoiding competing anglers, auto-eat at zero hunger, and Fishing Report stats"
        self.group_name = GROUP_FISHING
        self.group_icon = FluentIcon.SEND
        self.icon = FluentIcon.SYNC
        self.default_config.update(
            {
                "Target Catches": "Unlimited loop (until manual stop, backpack full, or stamina depleted)",
                "Avoid Competing Anglers (yield when someone is fishing)": True,
                "Auto-Eat at Zero Hunger": True,
                "Record Fish Species": True,
            }
        )
        self.config_description.update(
            {
                "Target Catches": "Stops automatically after reaching the target count; defaults to unlimited looping until the backpack is full, stamina is depleted, or stopped manually",
                "Avoid Competing Anglers (yield when someone is fishing)": "Yields or moves to the next bridge corner when another player's float or fishing line is detected",
                "Auto-Eat at Zero Hunger": "Presses Z to eat quick-slot food at 0 hunger or low stamina",
                "Record Fish Species": "Records each catch's species, rarity, and Radiant status and syncs them to the Fishing Report",
            }
        )
        self.config_type["Target Catches"] = {"type": "drop_down", "options": list(BAZAAR_TARGET_OPTIONS.keys())}

    def run(self) -> bool:
        params = {
            "max_catches": BAZAAR_TARGET_OPTIONS.get(str(self.config.get("Target Catches") or ""), 0),
            "avoid_competition": bool(self.config.get("Avoid Competing Anglers (yield when someone is fishing)", True)),
            "auto_eat": bool(self.config.get("Auto-Eat at Zero Hunger", True)),
            "record_harvest": bool(self.config.get("Record Fish Species", True)),
        }
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                frame = runtime.capture(stop_on_bad_frame=False)
                if int(frame.max()) == 0:
                    runtime.log("No valid game frame captured; Galactic Bazaar Bridge Auto-Fishing stopped safely.")
                    return False
                self.info_set("Avoid Competition", "On" if params["avoid_competition"] else "Off")
                ok = BazaarBridgeFishingEngine().execute(runtime, params)
                self.info_set("Status", "Completed" if ok else "Stopped")
                return ok
            finally:
                runtime.release()
