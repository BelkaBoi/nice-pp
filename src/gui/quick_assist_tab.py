"""MaaPetit 风格「快捷辅助」自定义页签。

集成三大区块并与任务执行器双向实时同步：
1. 顶部实时看板：游戏日（06:00 日切）倒计时、格连菜市时段与刷价倒计时、今日渔获摘要；
2. 11 项统一常驻辅助开关面板：总开关 + 三大分组（探索与互动 / 采集与小游戏 / 界面自动领奖）+
   本组全开/全关 + 恢复默认/全部关闭 + 启用项预览胶囊，直接读写 ``ResidentAssistTask.config``；
3. 快捷任务启动面板：一键日常、定点/海岸/街市绕桥钓鱼、自动做菜、自动寻路卡片按钮。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ok import og
from ok.ui.qt.kit import Button, FlowLayout, Label, Pill, Switch
from ok.ui.qt.kit.theme import rgba, theme
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.core.clock import (
    format_countdown,
    get_crop_market_period,
    seconds_until_daily_reset,
    server_day_key,
)
from src.core.fishing_stats import load_fishing_stats
from src.gui.layout import reflow_grid
from src.gui.theme_palette import brand_amber, brand_green, card_frame_qss
from src.runtime.mode import runtime_mode, session_window
from src.tasks.AutoCookTask import AutoCookTask
from src.tasks.AutoNavigateTask import AutoNavigateTask
from src.tasks.BazaarBridgeFishingTask import BazaarBridgeFishingTask
from src.tasks.CoastalFishingTask import CoastalFishingTask
from src.tasks.DailyTask import DailyTask
from src.tasks.FishingTask import FishingTask
from src.tasks.ResidentAssistTask import ASSIST_GROUPS, ASSIST_ITEMS, AssistItemSpec, ResidentAssistTask

_QUICK_TASK_CARDS: tuple[tuple[type, str, str], ...] = (
    (DailyTask, "Daily Routine", "Mailbox / Event check-in / Footprints / Encyclopedia / Bazaar social"),
    (FishingTask, "Spot Auto-Fishing", "Auto-cast at fish shadows from the current waterside with red-line anti-snap"),
    (CoastalFishingTask, "Coastal Patrol Fishing", "Top-down 2D coastal patrol + ONNX fish detection + pier bypass"),
    (BazaarBridgeFishingTask, "Bazaar Bridge Fishing", "Galactic Bazaar bridge four-corner loop + competition avoidance"),
    (AutoCookTask, "Safe Auto-Cooking", "Dual protection prevents consuming purple/gold high-quality ingredients"),
    (AutoNavigateTask, "Auto-Navigate", "Follow the cyan beacon in 3D to Elsasani or any Neighbor"),
)


def _is_task_active(task: Any) -> bool:
    if task is None:
        return False
    return bool(getattr(task, "enabled", False) or getattr(task, "running", False) or start_pending(task))


class _KpiCard(QFrame):
    """顶部实时状态小卡片。"""

    def __init__(self, title: str, accent_kind: str = "green", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent_kind = accent_kind
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(88)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)

        self.title_lbl = Label(title, "caption", self)
        self.value_lbl = QLabel("--", self)
        self.sub_lbl = Label("", "caption", self)
        self.sub_lbl.setWordWrap(True)

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.sub_lbl)
        theme.changed.connect(self._apply_style)
        self._apply_style()

    def _accent(self):
        return brand_amber() if self._accent_kind == "amber" else brand_green()

    def _apply_style(self) -> None:
        accent = self._accent()
        self.setStyleSheet(card_frame_qss(accent, class_name="_KpiCard"))
        self.value_lbl.setStyleSheet(
            f"color: {accent.name()}; font-size: 20px; font-weight: 700; background: transparent; border: none;"
        )

    def set_values(self, value: str, sub: str) -> None:
        self.value_lbl.setText(value)
        self.sub_lbl.setText(sub)


class QuickAssistTab(CustomTab):
    """MaaPetit 风格「快捷辅助」页签（实时看板 + 11 项常驻辅助 + 快捷启动）。"""

    icon = "bolt"

    def __init__(self, *, stats_root: Path | None = None) -> None:
        super().__init__()
        self._stats_root = stats_root
        self._item_switches: dict[str, Switch] = {}
        self._group_badges: dict[str, Pill] = {}
        self._quick_buttons: list[tuple[type, Button, Pill]] = []
        self._grids: list[tuple[QGridLayout, int]] = []
        self._group_headers: list[tuple[QGridLayout, QWidget, QWidget, QWidget, QWidget]] = []
        self._compact: bool | None = None
        self._item_modes: dict[str, Pill] = {}
        self._preview_chips: list[QWidget] = []
        self._last_preview_sig: tuple[bool, tuple[str, ...]] | None = None
        self._cached_stats_key: tuple[str, int, int] | None = None
        self._cached_stats_doc: dict[str, Any] = {}

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._refresh_dynamic_state)

        theme.changed.connect(self._apply_styles)
        self._apply_styles()
        self._refresh_dynamic_state()

    @property
    def name(self) -> str:
        return "Quick Assist"

    @property
    def add_after_default_tabs(self) -> bool:
        return False

    def _get_executor(self) -> Any:
        return self.executor or getattr(og, "executor", None)

    def _resident_task(self) -> ResidentAssistTask | None:
        ex = self._get_executor()
        if ex is None:
            return None
        for t in getattr(ex, "trigger_tasks", ()) or ():
            if isinstance(t, ResidentAssistTask):
                return t
        return None

    def _find_task(self, cls: type) -> Any:
        ex = self._get_executor()
        if ex is None:
            return None
        for pool in (getattr(ex, "onetime_tasks", ()), getattr(ex, "trigger_tasks", ())):
            for t in pool or ():
                if isinstance(t, cls):
                    return t
        return None

    def _build_ui(self) -> None:
        # ── 1. 页头与实时时钟 / 菜市 / 今日渔获 ──────────────────────────────
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.page_title = Label("Petit Planet · Quick Assist", "title", self)
        self.page_title.setWordWrap(True)
        self.page_subtitle = Label("", "caption", self)
        self.page_subtitle.setWordWrap(True)
        title_box.addWidget(self.page_title)
        title_box.addWidget(self.page_subtitle)
        header_row.addLayout(title_box, 1)

        self.mode_pill = Pill("Waiting for device", "neutral", self)
        header_row.addWidget(self.mode_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        self.addLayout(header_row)

        kpi_grid = QGridLayout()
        self._grids.append((kpi_grid, 3))
        kpi_grid.setSpacing(12)
        self.kpi_day = _KpiCard("Current Game Day (06:00 reset)", "green", self)
        self.kpi_market = _KpiCard("Gelin Market · Current Period", "amber", self)
        self.kpi_today_fish = _KpiCard("Today's Catches Overview", "green", self)
        kpi_grid.addWidget(self.kpi_day, 0, 0)
        kpi_grid.addWidget(self.kpi_market, 0, 1)
        kpi_grid.addWidget(self.kpi_today_fish, 0, 2)
        self.addLayout(kpi_grid)

        # ── 2. 常驻辅助总控与 11 项分组开关面板 ──────────────────────────────
        self.assist_card = QFrame(self)
        assist_lay = QVBoxLayout(self.assist_card)
        assist_lay.setContentsMargins(16, 14, 16, 16)
        assist_lay.setSpacing(12)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)
        top_title_col = QVBoxLayout()
        top_title_col.setSpacing(2)
        self.assist_title = Label("Resident Assist Master Control (11 Items)", "strong", self.assist_card)
        self.assist_title.setWordWrap(True)
        self.assist_desc = Label(
            "Check the helpers you need, then turn on the master switch and start the executor. Turning off the master switch keeps your selections.",
            "caption",
            self.assist_card,
        )
        self.assist_desc.setWordWrap(True)
        top_title_col.addWidget(self.assist_title)
        top_title_col.addWidget(self.assist_desc)
        top_bar.addLayout(top_title_col, 1)

        self.enabled_count_pill = Pill("Checked 1/11", "neutral", self.assist_card)
        self.master_switch = Switch(checked=False, parent=self.assist_card)
        self.master_switch.toggled.connect(self._on_master_toggled)
        top_bar.addWidget(self.enabled_count_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.master_switch, 0, Qt.AlignmentFlag.AlignVCenter)
        assist_lay.addLayout(top_bar)

        # 启用项胶囊预览栏
        self.preview_container = QWidget(self.assist_card)
        self.preview_flow = FlowLayout(self.preview_container, spacing=6)
        self.preview_flow.setContentsMargins(0, 0, 0, 0)
        assist_lay.addWidget(self.preview_container)

        # 3 个分组卡片
        for group_name in ASSIST_GROUPS:
            specs = [s for s in ASSIST_ITEMS if s.group == group_name]
            grp_frame = QFrame(self.assist_card)
            grp_frame.setObjectName("assistGroupFrame")
            grp_lay = QVBoxLayout(grp_frame)
            grp_lay.setContentsMargins(12, 10, 12, 12)
            grp_lay.setSpacing(8)

            grp_hdr = QGridLayout()
            grp_hdr.setSpacing(8)
            grp_title = Label(group_name, "strong", grp_frame)
            grp_title.setWordWrap(True)
            grp_hdr.addWidget(grp_title, 0, 0)
            grp_badge = Pill(f"0/{len(specs)}", "neutral", grp_frame)
            self._group_badges[group_name] = grp_badge
            grp_hdr.addWidget(grp_badge, 0, 1)

            btn_all_on = Button("Enable Group", variant="subtle", size="small", parent=grp_frame)
            btn_all_off = Button("Disable Group", variant="subtle", size="small", parent=grp_frame)
            btn_all_on.clicked.connect(lambda _=False, g=group_name: self.set_group_enabled(g, True))
            btn_all_off.clicked.connect(lambda _=False, g=group_name: self.set_group_enabled(g, False))
            grp_hdr.addWidget(btn_all_on, 0, 3)
            grp_hdr.addWidget(btn_all_off, 0, 4)
            grp_hdr.setColumnStretch(2, 1)
            self._group_headers.append((grp_hdr, grp_title, grp_badge, btn_all_on, btn_all_off))
            grp_lay.addLayout(grp_hdr)

            grid = QGridLayout()
            self._grids.append((grid, 2))
            grid.setSpacing(8)
            for idx, spec in enumerate(specs):
                row_widget = self._build_assist_item_tile(spec, grp_frame)
                grid.addWidget(row_widget, idx // 2, idx % 2)
            grp_lay.addLayout(grid)
            assist_lay.addWidget(grp_frame)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)
        self.btn_reset_default = Button("Restore Defaults", variant="secondary", parent=self.assist_card)
        self.btn_disable_all = Button("Disable All", variant="secondary", parent=self.assist_card)
        self.btn_reset_default.clicked.connect(self.reset_assist_defaults)
        self.btn_disable_all.clicked.connect(self.disable_all_assists)
        footer.addWidget(self.btn_reset_default)
        footer.addWidget(self.btn_disable_all)
        assist_lay.addLayout(footer)

        self.add_widget(self.assist_card)

        # ── 3. 快捷任务启动面板 ───────────────────────────────────────────────
        self.quick_card = QFrame(self)
        quick_lay = QVBoxLayout(self.quick_card)
        quick_lay.setContentsMargins(16, 14, 16, 16)
        quick_lay.setSpacing(10)
        quick_title = Label("Quick Task Launch", "strong", self.quick_card)
        quick_title.setWordWrap(True)
        quick_lay.addWidget(quick_title)
        self.quick_hint = Label("", "caption", self.quick_card)
        self.quick_hint.setWordWrap(True)
        quick_lay.addWidget(self.quick_hint)

        quick_grid = QGridLayout()
        self._grids.append((quick_grid, 2))
        quick_grid.setSpacing(10)
        for idx, (task_cls, title, desc) in enumerate(_QUICK_TASK_CARDS):
            tile = QFrame(self.quick_card)
            tile.setObjectName("quickTaskTile")
            t_lay = QHBoxLayout(tile)
            t_lay.setContentsMargins(12, 10, 12, 10)
            t_lay.setSpacing(10)

            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            t_hdr = QHBoxLayout()
            t_hdr.setSpacing(6)
            tile_title = Label(title, "strong", tile)
            tile_title.setWordWrap(True)
            t_hdr.addWidget(tile_title)
            st_pill = Pill("Standby", "neutral", tile)
            t_hdr.addWidget(st_pill)
            t_hdr.addStretch(1)
            text_col.addLayout(t_hdr)
            desc_lbl = Label(desc, "caption", tile)
            desc_lbl.setWordWrap(True)
            text_col.addWidget(desc_lbl)
            t_lay.addLayout(text_col, 1)

            btn = Button("Start", variant="primary", parent=tile)
            btn.setAccessibleName(title)
            btn.setFixedWidth(74)
            btn.clicked.connect(lambda _=False, cls=task_cls: self._toggle_quick_task(cls))
            t_lay.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
            self._quick_buttons.append((task_cls, btn, st_pill))
            quick_grid.addWidget(tile, idx // 2, idx % 2)

        quick_lay.addLayout(quick_grid)
        self.vBoxLayout.insertWidget(2, self.quick_card)

    def resizeEvent(self, event: Any) -> None:
        """窄窗口逐行排列，保留同一组开关及信号连接。"""
        super().resizeEvent(event)
        compact = self.viewport().width() < 800
        if self._compact == compact:
            return
        self._compact = compact
        margin = 12 if compact else 28
        self.vBoxLayout.setContentsMargins(margin, 20, margin, 28)
        for grid, columns in self._grids:
            reflow_grid(grid, 1 if compact else columns)
        for layout, title, badge, btn_on, btn_off in self._group_headers:
            for widget in (title, badge, btn_on, btn_off):
                layout.removeWidget(widget)
            layout.addWidget(title, 0, 0)
            layout.addWidget(badge, 0, 1)
            if compact:
                layout.addWidget(btn_on, 1, 0)
                layout.addWidget(btn_off, 1, 1)
            else:
                layout.addWidget(btn_on, 0, 3)
                layout.addWidget(btn_off, 0, 4)
        self.view.updateGeometry()

    def _build_assist_item_tile(self, spec: AssistItemSpec, parent: QWidget) -> QFrame:
        tile = QFrame(parent)
        tile.setObjectName("assistItemTile")
        lay = QHBoxLayout(tile)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        title_label = Label(spec.title, "strong", tile)
        title_label.setWordWrap(True)
        title_row.addWidget(title_label)
        self._item_modes[spec.key] = Pill("", "neutral", tile)
        title_row.addWidget(self._item_modes[spec.key])
        title_row.addStretch(1)
        text_col.addLayout(title_row)
        desc_lbl = Label(spec.desc, "caption", tile)
        desc_lbl.setWordWrap(True)
        text_col.addWidget(desc_lbl)
        lay.addLayout(text_col, 1)

        sw = Switch(checked=spec.default, parent=tile)
        sw.setAccessibleName(spec.title)
        sw.toggled.connect(lambda checked, k=spec.key: self._on_item_toggled(k, checked))
        self._item_switches[spec.key] = sw
        lay.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        return tile

    def _apply_styles(self) -> None:
        self.assist_card.setStyleSheet(card_frame_qss(brand_green()))
        self.quick_card.setStyleSheet(card_frame_qss())
        surf_alt = theme.color("surface_alt").name()
        bd = theme.color("border").name()
        for child in self.assist_card.findChildren(QFrame, "assistGroupFrame"):
            child.setStyleSheet(f"QFrame#assistGroupFrame {{ background: {surf_alt}; border: 1px solid {bd}; border-radius: 10px; }}")
        ctrl = theme.color("control").name()
        for child in self.assist_card.findChildren(QFrame, "assistItemTile"):
            child.setStyleSheet(f"QFrame#assistItemTile {{ background: {ctrl}; border: 1px solid {bd}; border-radius: 8px; }}")
        for child in self.quick_card.findChildren(QFrame, "quickTaskTile"):
            child.setStyleSheet(f"QFrame#quickTaskTile {{ background: {surf_alt}; border: 1px solid {bd}; border-radius: 10px; }}")
        self._last_preview_sig = None
        self._rebuild_preview_chips()

    # ==================== 双向同步与交互动作 ====================

    def _sync_from_task(self) -> None:
        task = self._resident_task()
        self.assist_card.setEnabled(task is not None)
        if task is not None:
            with QSignalBlocker(self.master_switch):
                self.master_switch.setChecked(bool(getattr(task, "enabled", False) or task.config.get("_enabled", False)))
            for spec in ASSIST_ITEMS:
                sw = self._item_switches[spec.key]
                with QSignalBlocker(sw):
                    sw.setChecked(bool(task.config.get(spec.key, spec.default)))
        self._refresh_assist_badges()

    def _on_master_toggled(self, checked: bool) -> None:
        task = self._resident_task()
        if task is None:
            return
        if checked:
            if hasattr(task, "enable"):
                task.enable()
            else:
                task.config["_enabled"] = True
        else:
            if hasattr(task, "disable"):
                task.disable()
            else:
                task.config["_enabled"] = False
        self._refresh_assist_badges()

    def _on_item_toggled(self, key: str, checked: bool) -> None:
        task = self._resident_task()
        if task is not None:
            task.config[key] = bool(checked)
        self._refresh_assist_badges()

    def set_group_enabled(self, group_name: str, enabled: bool) -> None:
        """批量开启或关闭指定分组内的常驻辅助项。"""
        task = self._resident_task()
        for spec in ASSIST_ITEMS:
            if spec.group != group_name:
                continue
            sw = self._item_switches[spec.key]
            with QSignalBlocker(sw):
                sw.setChecked(enabled)
            if task is not None:
                task.config[spec.key] = bool(enabled)
        self._refresh_assist_badges()

    def reset_assist_defaults(self) -> None:
        """恢复 11 项子开关为推荐默认状态（仅勾选自动对话）。"""
        task = self._resident_task()
        for spec in ASSIST_ITEMS:
            sw = self._item_switches[spec.key]
            with QSignalBlocker(sw):
                sw.setChecked(spec.default)
            if task is not None:
                task.config[spec.key] = bool(spec.default)
        self._refresh_assist_badges()

    def disable_all_assists(self) -> None:
        """一键关闭全部 11 项子开关与总开关。"""
        task = self._resident_task()
        for spec in ASSIST_ITEMS:
            sw = self._item_switches[spec.key]
            with QSignalBlocker(sw):
                sw.setChecked(False)
            if task is not None:
                task.config[spec.key] = False
        with QSignalBlocker(self.master_switch):
            self.master_switch.setChecked(False)
        if task is not None:
            if hasattr(task, "disable"):
                task.disable()
            else:
                task.config["_enabled"] = False
        self._refresh_assist_badges()

    def _refresh_assist_badges(self) -> None:
        total_on = 0
        for group_name in ASSIST_GROUPS:
            specs = [s for s in ASSIST_ITEMS if s.group == group_name]
            on_count = sum(1 for s in specs if self._item_switches[s.key].isChecked())
            total_on += on_count
            pill = self._group_badges[group_name]
            pill.setText(f"{on_count}/{len(specs)}")
        master_on = self.master_switch.isChecked()
        state_prefix = "Running" if master_on else "Checked"
        self.enabled_count_pill.setText(f"{state_prefix} {total_on}/{len(ASSIST_ITEMS)}")
        self._rebuild_preview_chips()

    def _rebuild_preview_chips(self) -> None:
        active_specs = [s for s in ASSIST_ITEMS if self._item_switches[s.key].isChecked()]
        sig = (bool(theme.is_dark()), tuple(s.key for s in active_specs))
        if sig == self._last_preview_sig:
            return
        self._last_preview_sig = sig

        for w in self._preview_chips:
            self.preview_flow.removeWidget(w)
            w.deleteLater()
        self._preview_chips.clear()

        accent = brand_green()
        if not active_specs:
            empty = QLabel("No Resident Assist items selected", self.preview_container)
            empty.setStyleSheet(f"color: {theme.color('text_tertiary').name()}; font-size: 12px;")
            self.preview_flow.addWidget(empty)
            self._preview_chips.append(empty)
            return

        bg = rgba(accent, 0.16 if theme.is_dark() else 0.12)
        bd = rgba(accent, 0.45)
        fg = accent.lighter(130).name() if theme.is_dark() else accent.darker(115).name()
        for spec in active_specs:
            chip = QLabel(spec.title, self.preview_container)
            chip.setStyleSheet(
                f"background: {bg}; border: 1px solid {bd}; color: {fg}; "
                "border-radius: 10px; padding: 2px 9px; font-size: 12px; font-weight: 500;"
            )
            self.preview_flow.addWidget(chip)
            self._preview_chips.append(chip)

    def _toggle_quick_task(self, task_cls: type) -> None:
        task = self._find_task(task_cls)
        if task is None:
            return
        if _is_task_active(task):
            stop_task(task)
        else:
            start_task(task, self)
        self._refresh_quick_buttons()

    def _refresh_quick_buttons(self) -> None:
        executor = self._get_executor()
        manager = getattr(executor, "device_manager", None)
        window = session_window(executor)
        mode = runtime_mode(executor)
        isolated = mode != "desktop_background"
        label, hint = {
            "desktop_background": ("Desktop", "The game window may be covered, but do not minimize it. Movement, camera turns, and some shortcuts briefly take the foreground."),
            "child_session_host": ("Host ChildSession", "Capture and input are forwarded through the ChildSession agent; the host desktop stays isolated."),
            "child_session_internal": ("Inside ChildSession", "Input affects only this ChildSession; no need to start another session."),
        }[mode]
        connected = bool(getattr(window, "exists", False))
        if connected and hasattr(executor, "connected"):
            connected = executor.connected()
        self.mode_pill.setText(f"{label} · {'Connected' if connected else 'Not Connected'}" if manager else "Waiting for device")
        self.mode_pill.set_tone("success" if connected else "neutral")
        self.page_subtitle.setText(hint if manager else "Waiting for the executor and device information")
        self.quick_hint.setText(
            "All tasks run inside the ChildSession; adjust detailed options in the Tasks page." if isolated
            else "Auto-Navigate always uses the foreground. Other tasks briefly borrow it for specific actions; adjust detailed options in the Tasks page."
        )
        for spec in ASSIST_ITEMS:
            self._item_modes[spec.key].setText("ChildSession" if isolated else "Background OK" if spec.bg_capable else "Foreground")
        for task_cls, btn, pill in self._quick_buttons:
            task = self._find_task(task_cls)
            btn.setEnabled(task is not None)
            if task is None:
                state, tone, action = "Unloaded", "neutral", "Start"
            elif task.running:
                paused = task.paused or getattr(executor, "paused", False)
                state, tone, action = ("Paused", "warning", "Stop") if paused else ("Running", "success", "Stop")
            elif start_pending(task):
                state, tone, action = "Pending", "accent", "Cancel"
            elif task.enabled:
                state, tone, action = "Queued", "accent", "Cancel"
            else:
                state, tone, action = "Standby", "neutral", "Start"
            btn.setText(action)
            pill.setText(state)
            pill.set_tone(tone)
            btn.setToolTip(
                "Runs isolated in ChildSession" if isolated else "Task runs in foreground throughout" if task_cls.requires_foreground_input
                else "Runs in background; takes foreground only for required actions"
            )

    def _refresh_dynamic_state(self) -> None:
        day_str = server_day_key()
        reset_rem = format_countdown(seconds_until_daily_reset())
        self.kpi_day.set_values(day_str, f"Time until next 06:00 reset: {reset_rem}")

        market = get_crop_market_period()
        next_session_map = {"Morning Market": "Noon Market", "Noon Market": "Evening Market", "Evening Market": "Next Morning Market"}
        next_label = next_session_map.get(market.label, "next period")
        market_rem = format_countdown(market.remaining_seconds)
        self.kpi_market.set_values(
            market.label,
            f"Next price refresh: {next_label} ({market.next_time_label}) in {market_rem}",
        )

        # 今日渔获汇总（按文件 mtime/size 缓存，避免每秒重复读盘）
        stats_path = (self._stats_root / "fishing_stats.json") if self._stats_root is not None else Path("configs") / "fishing_stats.json"
        try:
            st = stats_path.stat()
            cache_key = (str(stats_path), int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            cache_key = (str(stats_path), 0, 0)
        if cache_key != self._cached_stats_key:
            self._cached_stats_doc = load_fishing_stats(root=self._stats_root)
            self._cached_stats_key = cache_key
        stats = self._cached_stats_doc
        day_doc = (stats.get("days") or {}).get(day_str) or {}
        day_summary = day_doc.get("summary") or {}
        today_catches = int(day_summary.get("catches") or 0)
        today_sessions = int(day_summary.get("sessions") or 0)
        rare_cnt = int(day_summary.get("purple_catches") or 0) + int(day_summary.get("gold_rarity_catches") or 0)
        radiant_cnt = int(day_summary.get("radiant_catches") or 0)
        sub_fish = f"Purple/Gold {rare_cnt} · Radiant {radiant_cnt} · Total {today_sessions} sessions"
        self.kpi_today_fish.set_values(f"{today_catches} catches", sub_fish)

        self._sync_from_task()
        self._refresh_quick_buttons()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._refresh_dynamic_state()
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event: Any) -> None:
        if self._timer.isActive():
            self._timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event: Any) -> None:
        if self._timer.isActive():
            self._timer.stop()
        super().closeEvent(event)
