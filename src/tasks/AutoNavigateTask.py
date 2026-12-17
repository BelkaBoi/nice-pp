"""《星布谷地》自动寻路任务：前往星空街市或按地图青色信标寻找指定友邻。"""

from __future__ import annotations

from typing import Any

from qfluentwidgets import FluentIcon

from src.navigation.beacon_nav import BeaconNavigator, start_map_tracking, travel_to_bazaar
from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock
from src.tasks.BasePPTask import BasePPTask

GROUP_LIFE = "Life & Navigation"

NAV_MODE_BAZAAR = "Go to Galactic Bazaar (via Elsasani)"
NAV_MODE_AISASHANI = "Navigate to Elsasani only"
NAV_MODE_CUSTOM = "Navigate to custom Neighbor"


class AutoNavigateTask(BasePPTask):
    """3D 青色信标视觉伺服寻路任务（支持 ChildSession 与桌面后台）。"""

    # 连续 3D 行走与视角伺服依赖原始输入，普通桌面运行期间保持同一前台范围。
    requires_foreground_input = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Auto-Navigate"
        self.description = "Closed-loop 3D visual navigation using the map's cyan Find Neighbor beacon; supports traveling to the Galactic Bazaar or any Neighbor"
        self.group_name = GROUP_LIFE
        self.group_icon = FluentIcon.GLOBE
        self.icon = FluentIcon.SEND
        self.default_config.update(
            {
                "Navigation Target": NAV_MODE_BAZAAR,
                "Custom Neighbor Name": "Elsasani",
                "Navigation Timeout (sec)": 70,
            }
        )
        self.config_description.update(
            {
                "Navigation Target": "Choose automatic travel to the Galactic Bazaar, navigate to Elsasani only, or find the custom Neighbor entered below",
                "Custom Neighbor Name": "Only used in Navigate to custom Neighbor mode; enter the exact Neighbor name shown in the game client (English or Chinese)",
                "Navigation Timeout (sec)": "Maximum wait time for a single navigation run (seconds)",
            }
        )
        self.config_type["Navigation Target"] = {
            "type": "drop_down",
            "options": [NAV_MODE_BAZAAR, NAV_MODE_AISASHANI, NAV_MODE_CUSTOM],
        }
        self.config_type["Custom Neighbor Name"] = {"type": "line_edit"}

    def run(self) -> bool:
        mode = str(self.config.get("Navigation Target") or NAV_MODE_BAZAAR)
        custom_npc = str(self.config.get("Custom Neighbor Name") or "").strip() or "Elsasani"
        timeout_s = max(20.0, float(self.config.get("Navigation Timeout (sec)") or 70))

        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True)
            try:
                if mode == NAV_MODE_BAZAAR:
                    self.info_set("Target", "Galactic Bazaar")
                    ok = travel_to_bazaar(runtime, timeout_s=timeout_s)
                    self.info_set("Result", "Arrived at Galactic Bazaar" if ok else "Not reached")
                    return ok

                target_name = "Elsasani" if mode == NAV_MODE_AISASHANI else custom_npc
                self.info_set("Target", target_name)
                runtime.log(f"Starting auto-navigation to Neighbor '{target_name}'...")
                if not start_map_tracking(runtime, target_name, category="Neighbors"):
                    self.info_set("Result", "Map tracking failed")
                    return False

                nav = BeaconNavigator(runtime)
                ok = nav.navigate_to(target_name, timeout_s=timeout_s)
                if ok:
                    runtime.log(f"[Auto-Navigate] Arrived at '{target_name}'.")
                    self.info_set("Result", f"Arrived at {target_name}")
                else:
                    runtime.log(f"[Auto-Navigate] Could not reach '{target_name}' within the time limit; check nearby terrain.")
                    self.info_set("Result", "Navigation timed out")
                return ok
            finally:
                runtime.release()
