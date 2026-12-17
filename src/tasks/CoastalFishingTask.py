"""《星布谷地》海岸巡逻自动钓鱼任务（三模式后台兼容 + 2D 等高线循岸 + ONNX 鱼影与码头避障）。"""

from __future__ import annotations

from typing import Any

from qfluentwidgets import FluentIcon

from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock
from src.tasks._coastal_fishing_engine import CoastalFishingEngine
from src.tasks.BasePPTask import BasePPTask

GROUP_FISHING = "Auto Fishing"

COASTAL_TARGET_OPTIONS: dict[str, int] = {
    "Unlimited patrol (until manual stop, backpack full, or stamina depleted)": 0,
    "Stop after 20 catches": 20,
    "Stop after 50 catches": 50,
    "Stop after 100 catches": 100,
}

COASTAL_QUALITY_OPTIONS: dict[str, str] = {
    "All fish shadows (default, fish at every shadow)": "all",
    "Golden-rim shadows first (fish normal shadows if none)": "gold_priority",
    "Golden-rim shadows only (skip normal fish)": "gold_only",
}

COASTAL_PROFILE_OPTIONS: dict[str, str] = {
    "2D contour smart speed control (Recommended)": "contour_2d",
    "2D contour walking only": "contour_2d_walk",
}


class CoastalFishingTask(BasePPTask):
    """海岸巡逻自动钓鱼任务：最俯视循海岸线自动巡逻、ONNX 鱼影瞄准、木码头主动绕行与 M 地图偏航返海。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Coastal Patrol Auto-Fishing"
        self.description = "Patrols the coastline automatically, detects fish and casts; supports golden-rim priority/only, wooden pier bypass, S-curve turnarounds, and map return when off course"
        self.group_name = GROUP_FISHING
        self.group_icon = FluentIcon.SEND
        self.icon = FluentIcon.GLOBE
        self.default_config.update(
            {
                "Target Catches": "Unlimited patrol (until manual stop, backpack full, or stamina depleted)",
                "Fish Shadow Target Strategy": "All fish shadows (default, fish at every shadow)",
                "Auto-Eat at Zero Hunger": True,
                "Record Fish Species": True,
                "Patrol Speed Strategy": "2D contour smart speed control (Recommended)",
                "Use Map Return When Starting Away from Sea": False,
            }
        )
        self.config_description.update(
            {
                "Target Catches": "Stops automatically after reaching the target count; defaults to unlimited patrol until the backpack is full, stamina is depleted, or stopped manually",
                "Fish Shadow Target Strategy": "Fish every shadow, prioritize golden-rim shadows, or fish golden-rim shadows only",
                "Auto-Eat at Zero Hunger": "Presses Z to eat quick-slot food at 0 hunger or low stamina",
                "Record Fish Species": "Records each catch's species, rarity, and Radiant status and syncs them to the Fishing Report",
                "Patrol Speed Strategy": "Defaults to 2D distance-field contour tracking; slows on curves and sprints on straights",
                "Use Map Return When Starting Away from Sea": "When enabled, finds the coast via the M map when started inland; in the Star Bazaar it leaves to the home planet first",
            }
        )
        self.config_type["Target Catches"] = {"type": "drop_down", "options": list(COASTAL_TARGET_OPTIONS.keys())}
        self.config_type["Fish Shadow Target Strategy"] = {"type": "drop_down", "options": list(COASTAL_QUALITY_OPTIONS.keys())}
        self.config_type["Patrol Speed Strategy"] = {"type": "drop_down", "options": list(COASTAL_PROFILE_OPTIONS.keys())}

    def run(self) -> bool:
        params = {
            "max_catches": COASTAL_TARGET_OPTIONS.get(str(self.config.get("Target Catches") or ""), 0),
            "target_quality": COASTAL_QUALITY_OPTIONS.get(str(self.config.get("Fish Shadow Target Strategy") or ""), "all"),
            "auto_eat": bool(self.config.get("Auto-Eat at Zero Hunger", True)),
            "record_harvest": bool(self.config.get("Record Fish Species", True)),
            "patrol_profile": COASTAL_PROFILE_OPTIONS.get(str(self.config.get("Patrol Speed Strategy") or ""), "contour_2d"),
            "allow_start_map_return": bool(self.config.get("Use Map Return When Starting Away from Sea", False)),
        }
        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                frame = runtime.capture(stop_on_bad_frame=False)
                if int(frame.max()) == 0:
                    runtime.log("No valid game frame captured; Coastal Patrol Auto-Fishing stopped safely.")
                    return False
                self.info_set("Strategy", str(self.config.get("Fish Shadow Target Strategy") or ""))
                engine = CoastalFishingEngine()
                ok = engine.execute(runtime, params)
                reason = getattr(engine, "last_stop_reason", "")
                if ok:
                    self.info_set("Status", "Completed")
                elif reason:
                    self.info_set("Status", f"Stopped: {reason}")
                else:
                    self.info_set("Status", "Stopped")
                return ok
            finally:
                runtime.release()
