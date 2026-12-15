"""剧情「跳过」按钮轻量触发任务（向后兼容历史配置）。

当「常驻辅助」已开启并勾选「自动对话」时自动让位，避免重复按键。
"""

from __future__ import annotations

import re
from typing import Any

from ok import TriggerTask
from qfluentwidgets import FluentIcon

from src.tasks.BasePPTask import BasePPTask

SKIP_PATTERN = re.compile(r"^(?:跳过|skip)$", re.IGNORECASE)


class AutoDialogTask(BasePPTask, TriggerTask):
    """自动对话（兼容旧版）：剧情右上角出现「跳过」时自动点击。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Auto-Skip Story"
        self.description = "Clicks the standalone Skip button when it appears in story scenes (prefer Auto-Dialogue in Resident Assist)"
        self.icon = FluentIcon.CHAT
        self.trigger_interval = 0.5
        self.default_config.update({"_enabled": False})

    def _resident_dialogue_active(self) -> bool:
        executor = getattr(self, "executor", None)
        for task in getattr(executor, "trigger_tasks", ()) or ():
            if (type(task).__name__ == "ResidentAssistTask" and getattr(task, "enabled", False)) and (
                bool(task.config.get("Auto-Dialogue", True))
            ):
                return True
        return False

    def run(self) -> bool:
        if self._resident_dialogue_active():
            return False
        skip = self.ocr(
            box=self.box_of_screen(0.80, 0.0, 1.0, 0.12, name="dialog_skip"),
            match=SKIP_PATTERN,
            log=False,
        )
        if skip:
            self.click_box(skip[0], after_sleep=0.5)
            return True
        return False
