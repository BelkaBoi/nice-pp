"""MaaPetit 风格「渔获日报与累计总览」自定义页签。

参考 MaaPetit 渔获日报与累计总览界面：
1. 「渔获日报」视图：月份切换 + 7 列月历网格（显示每日总钓获与稀有色点）+ 4 张日 KPI +
   当日渔获明细（按模式胶囊筛选、鱼种搜索、紫/金/焕彩彩色鱼种汇总芯片与场次记录）；
2. 「累计总览」视图：4 张全周期累计 KPI + 全周期鱼种排行榜（搜索 + 全部/紫·金/金色/紫色/焕彩筛选 +
   按数量/品质/最近排序 + 占比进度条）+ 各钓鱼模式统计对比卡片；
3. 支持一键刷新、导出 JSON 与二次确认清空本地渔获台账。
"""

from __future__ import annotations

import calendar
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from ok.ui.qt.kit import Button, ComboBox, FlowLayout, Label, Pill, TabStrip, confirm
from ok.ui.qt.kit.theme import rgba, theme
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QBoxLayout,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.clock import server_day_key
from src.core.fish_rarity import resolve_fish_rarity
from src.core.fishing_stats import clear_fishing_stats, load_fishing_stats
from src.gui.layout import reflow_grid
from src.gui.theme_palette import (
    MODE_COLORS,
    MODE_LABELS,
    PETIT_GOLD,
    PETIT_PURPLE,
    brand_amber,
    brand_green,
    card_frame_qss,
    rarity_chip_qss,
    rarity_color,
)

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MODE_TAB_LABELS = {
    "all": "All",
    "coastal": "Coast",
    "bazaar_bridge": "Bazaar",
    "spot": "Spot",
    "assist": "Assist",
}
_RARITY_ORDER = {"gold": 3, "purple": 2, "normal": 1, None: 0}


def _fmt_duration(seconds: float) -> str:
    sec = max(0, round(seconds))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _fmt_time_hm(iso_str: str) -> str:
    if not iso_str:
        return "--:--"
    try:
        return datetime.fromisoformat(iso_str).strftime("%H:%M")
    except ValueError:
        return iso_str[11:16] if len(iso_str) >= 16 else "--:--"


class _MetricCard(QFrame):
    """通用指标 KPI 卡片。"""

    def __init__(self, title: str, accent_kind: str = "green", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent_kind = accent_kind
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(82)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(3)
        self.title_lbl = Label(title, "caption", self)
        self.title_lbl.setWordWrap(True)
        self.value_lbl = QLabel("0", self)
        self.sub_lbl = Label("", "caption", self)
        self.sub_lbl.setWordWrap(True)
        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.sub_lbl)
        theme.changed.connect(self._apply_style)
        self._apply_style()

    def _accent(self):
        if self._accent_kind == "amber":
            return brand_amber()
        if self._accent_kind == "purple":
            return PETIT_PURPLE
        return brand_green()

    def _apply_style(self) -> None:
        accent = self._accent()
        self.setStyleSheet(card_frame_qss(accent, class_name="_MetricCard"))
        self.value_lbl.setStyleSheet(
            f"color: {accent.name()}; font-size: 20px; font-weight: 700; background: transparent; border: none;"
        )

    def set_values(self, value: str, sub: str = "") -> None:
        self.value_lbl.setText(value)
        self.sub_lbl.setText(sub)


class FishingReportTab(CustomTab):
    """MaaPetit 风格「渔获日报与累计总览」自定义页签。"""

    icon = "calendar"

    def __init__(self, *, stats_root: Path | None = None) -> None:
        super().__init__()
        self._stats_root = stats_root
        today_str = server_day_key()
        self._selected_day: str = today_str
        parts = today_str.split("-")
        self._view_year = int(parts[0])
        self._view_month = int(parts[1])
        self._day_mode_filter = "all"
        self._rank_rarity_filter = "all"
        self._stats: dict[str, Any] = {}

        self._cal_cells: list[QPushButton] = []
        self._day_chip_widgets: list[QWidget] = []
        self._session_rows: list[QWidget] = []
        self._rank_rows: list[QWidget] = []
        self._mode_rows: list[QWidget] = []
        self._metric_grids: list[QGridLayout] = []
        self._compact: bool | None = None

        self._build_ui()
        theme.changed.connect(self._apply_styles)
        self._apply_styles()
        self.refresh_data()

    @property
    def name(self) -> str:
        return "Fishing Report"

    @property
    def add_after_default_tabs(self) -> bool:
        return True

    def _build_ui(self) -> None:
        # ── 顶栏：标题 + 模式切换 TabStrip + 操作按钮 ───────────────────────
        self._header = hdr = QHBoxLayout()
        hdr.setSpacing(10)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        page_title = Label("Run Statistics & Fishing Report", "title", self)
        page_title.setWordWrap(True)
        page_subtitle = Label("Archived daily at the 06:00 game reset · View by date or fishing mode", "caption", self)
        page_subtitle.setWordWrap(True)
        title_col.addWidget(page_title)
        title_col.addWidget(page_subtitle)
        hdr.addLayout(title_col, 1)

        self.view_tabs = TabStrip(look="pill", parent=self)
        self.view_tabs.add_tab("daily", "Report")
        self.view_tabs.add_tab("overview", "Overview")
        self.view_tabs.set_current("daily")
        self.view_tabs.current_changed.connect(self._on_view_tab_changed)
        hdr.addWidget(self.view_tabs)

        self.btn_refresh = Button("Refresh", variant="secondary", size="small", parent=self)
        self.btn_export = Button("Export", variant="secondary", size="small", parent=self)
        self.btn_clear = Button("Clear", variant="subtle", size="small", parent=self)
        self.btn_refresh.clicked.connect(self.refresh_data)
        self.btn_export.clicked.connect(self._export_json)
        self.btn_clear.clicked.connect(self._clear_stats)
        actions = QHBoxLayout()
        actions.addWidget(self.btn_refresh)
        actions.addWidget(self.btn_export)
        actions.addWidget(self.btn_clear)
        hdr.addLayout(actions)
        self.addLayout(hdr)

        self.stack = QStackedWidget(self)
        self.daily_page = self._build_daily_page()
        self.overview_page = self._build_overview_page()
        self.stack.addWidget(self.daily_page)
        self.stack.addWidget(self.overview_page)
        self.add_widget(self.stack)

    def resizeEvent(self, event: Any) -> None:
        """窗口不足以并排显示月历和明细时，按阅读顺序纵向排列。"""
        super().resizeEvent(event)
        compact = self.viewport().width() < 980
        if compact == self._compact:
            return
        self._compact = compact
        direction = QBoxLayout.Direction.TopToBottom if compact else QBoxLayout.Direction.LeftToRight
        for layout in (self._header, self._day_body, self._rank_header):
            layout.setDirection(direction)
        margin = 12 if compact else 28
        self.vBoxLayout.setContentsMargins(margin, 20, margin, 28)
        for card, wide_margins in (
            (self.cal_card, (14, 12, 14, 14)),
            (self.day_detail_card, (16, 14, 16, 16)),
            (self.mode_compare_card, (16, 14, 16, 14)),
            (self.rank_card, (16, 14, 16, 16)),
        ):
            card.layout().setContentsMargins(*(10, 10, 10, 12) if compact else wide_margins)
        for grid in self._metric_grids:
            reflow_grid(grid, 1 if compact else 4)
        reflow_grid(self.mode_grid, 1 if compact else 2)
        self.cal_card.setMaximumWidth(980 if compact else 360)
        # QStackedWidget 的最小宽度还包含隐藏页，切换列数后要一并刷新其尺寸缓存。
        for widget in (self.rank_card, self.mode_compare_card, self.overview_page, self.daily_page, self.stack):
            widget.layout().invalidate()
            widget.layout().activate()
            widget.updateGeometry()
        self.view.updateGeometry()

    def _build_daily_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        # 4 张日 KPI
        kpi_grid = QGridLayout()
        self._metric_grids.append(kpi_grid)
        kpi_grid.setSpacing(10)
        self.day_kpi_catches = _MetricCard("Total Catches Today", "green", page)
        self.day_kpi_rare = _MetricCard("Purple/Gold Rare & Radiant", "purple", page)
        self.day_kpi_casts = _MetricCard("Casts & Hit Efficiency", "amber", page)
        self.day_kpi_duration = _MetricCard("Fishing Sessions & Duration", "green", page)
        kpi_grid.addWidget(self.day_kpi_catches, 0, 0)
        kpi_grid.addWidget(self.day_kpi_rare, 0, 1)
        kpi_grid.addWidget(self.day_kpi_casts, 0, 2)
        kpi_grid.addWidget(self.day_kpi_duration, 0, 3)
        lay.addLayout(kpi_grid)

        # 下方双栏：左月历 + 右当日明细
        self._day_body = body = QHBoxLayout()
        body.setSpacing(14)

        # 左侧月历卡片
        self.cal_card = QFrame(page)
        self.cal_card.setMinimumWidth(330)
        cal_lay = QVBoxLayout(self.cal_card)
        cal_lay.setContentsMargins(14, 12, 14, 14)
        cal_lay.setSpacing(10)

        cal_nav = QHBoxLayout()
        self.btn_prev_month = Button("<", variant="subtle", size="small", parent=self.cal_card)
        self.btn_prev_month.setFixedWidth(32)
        self.btn_next_month = Button(">", variant="subtle", size="small", parent=self.cal_card)
        self.btn_next_month.setFixedWidth(32)
        self.month_lbl = Label("", "strong", self.cal_card)
        self.month_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_today = Button("Today", variant="secondary", size="small", parent=self.cal_card)
        self.btn_prev_month.clicked.connect(lambda: self._shift_month(-1))
        self.btn_next_month.clicked.connect(lambda: self._shift_month(1))
        self.btn_today.clicked.connect(self._jump_today)
        cal_nav.addWidget(self.btn_prev_month)
        cal_nav.addWidget(self.month_lbl, 1)
        cal_nav.addWidget(self.btn_next_month)
        cal_nav.addWidget(self.btn_today)
        cal_lay.addLayout(cal_nav)

        week_row = QGridLayout()
        week_row.setSpacing(4)
        for col, wd in enumerate(_WEEKDAYS):
            lbl = Label(wd, "caption", self.cal_card)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            week_row.addWidget(lbl, 0, col)
        cal_lay.addLayout(week_row)

        self.cal_grid = QGridLayout()
        self.cal_grid.setSpacing(4)
        for i in range(42):
            btn = QPushButton("", self.cal_card)
            btn.setFixedHeight(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, b=btn: self._on_cal_cell_clicked(b))
            self._cal_cells.append(btn)
            self.cal_grid.addWidget(btn, i // 7, i % 7)
        cal_lay.addLayout(self.cal_grid)
        cal_lay.addStretch(1)
        body.addWidget(self.cal_card, 0, Qt.AlignmentFlag.AlignTop)

        # 右侧当日明细卡片
        self.day_detail_card = QFrame(page)
        det_lay = QVBoxLayout(self.day_detail_card)
        det_lay.setContentsMargins(16, 14, 16, 16)
        det_lay.setSpacing(10)

        det_hdr = QHBoxLayout()
        self.selected_day_lbl = Label("", "strong", self.day_detail_card)
        self.selected_day_lbl.setWordWrap(True)
        det_hdr.addWidget(self.selected_day_lbl)
        det_hdr.addStretch(1)
        self.day_search_edit = QLineEdit(self.day_detail_card)
        self.day_search_edit.setPlaceholderText("Filter fish names...")
        self.day_search_edit.setMaximumWidth(180)
        self.day_search_edit.textChanged.connect(self._render_day_detail)
        det_hdr.addWidget(self.day_search_edit)
        det_lay.addLayout(det_hdr)

        self.day_mode_tabs = TabStrip(look="pill", parent=self.day_detail_card)
        for mode_key, mode_label in _MODE_TAB_LABELS.items():
            self.day_mode_tabs.add_tab(mode_key, mode_label)
        self.day_mode_tabs.set_current("all")
        self.day_mode_tabs.current_changed.connect(self._on_day_mode_changed)
        det_lay.addWidget(self.day_mode_tabs)

        det_lay.addWidget(Label("Fish Summary", "caption", self.day_detail_card))
        self.day_chips_box = QWidget(self.day_detail_card)
        self.day_chips_flow = FlowLayout(self.day_chips_box, spacing=6)
        self.day_chips_flow.setContentsMargins(0, 0, 0, 0)
        det_lay.addWidget(self.day_chips_box)

        det_lay.addWidget(Label("Today's Session Details", "caption", self.day_detail_card))
        self.session_list_box = QWidget(self.day_detail_card)
        self.session_list_lay = QVBoxLayout(self.session_list_box)
        self.session_list_lay.setContentsMargins(0, 0, 0, 0)
        self.session_list_lay.setSpacing(6)
        det_lay.addWidget(self.session_list_box)
        det_lay.addStretch(1)

        body.addWidget(self.day_detail_card, 1)
        lay.addLayout(body)
        return page

    def _build_overview_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        kpi_grid = QGridLayout()
        self._metric_grids.append(kpi_grid)
        kpi_grid.setSpacing(10)
        self.ov_kpi_catches = _MetricCard("Total Catches", "green", page)
        self.ov_kpi_species = _MetricCard("Species Recorded", "amber", page)
        self.ov_kpi_rare = _MetricCard("Total Purple/Gold Rares", "purple", page)
        self.ov_kpi_sessions = _MetricCard("Total Sessions & Duration", "green", page)
        kpi_grid.addWidget(self.ov_kpi_catches, 0, 0)
        kpi_grid.addWidget(self.ov_kpi_species, 0, 1)
        kpi_grid.addWidget(self.ov_kpi_rare, 0, 2)
        kpi_grid.addWidget(self.ov_kpi_sessions, 0, 3)
        lay.addLayout(kpi_grid)

        # 各模式对比卡片
        self.mode_compare_card = QFrame(page)
        mc_lay = QVBoxLayout(self.mode_compare_card)
        mc_lay.setContentsMargins(16, 14, 16, 14)
        mc_lay.setSpacing(10)
        mc_lay.addWidget(Label("Fishing Mode Comparison", "strong", self.mode_compare_card))
        self.mode_grid = QGridLayout()
        self.mode_grid.setSpacing(10)
        mc_lay.addLayout(self.mode_grid)
        lay.addWidget(self.mode_compare_card)

        # 全周期鱼种排行榜卡片
        self.rank_card = QFrame(page)
        rk_lay = QVBoxLayout(self.rank_card)
        rk_lay.setContentsMargins(16, 14, 16, 16)
        rk_lay.setSpacing(10)

        self._rank_header = rk_hdr = QHBoxLayout()
        rk_hdr.setSpacing(8)
        rk_hdr.addWidget(Label("All-Time Fish Ranking", "strong", self.rank_card))
        rk_hdr.addStretch(1)

        self.rank_filter_tabs = TabStrip(look="pill", parent=self.rank_card)
        for fk, fl in (("all", "All"), ("rare", "Rare"), ("gold", "Gold"), ("purple", "Purple"), ("radiant", "Radiant")):
            self.rank_filter_tabs.add_tab(fk, fl)
        self.rank_filter_tabs.set_current("all")
        self.rank_filter_tabs.current_changed.connect(self._on_rank_filter_changed)
        rk_hdr.addWidget(self.rank_filter_tabs)

        self.rank_sort_combo = ComboBox(items=["Sort by Count", "Sort by Rarity", "Sort by Name"], parent=self.rank_card)
        self.rank_sort_combo.currentIndexChanged.connect(lambda _: self._render_overview())
        rank_tools = QHBoxLayout()
        rank_tools.addWidget(self.rank_sort_combo)

        self.rank_search_edit = QLineEdit(self.rank_card)
        self.rank_search_edit.setPlaceholderText("Search fish...")
        self.rank_search_edit.setFixedWidth(160)
        self.rank_search_edit.textChanged.connect(lambda _: self._render_overview())
        rank_tools.addWidget(self.rank_search_edit)
        rk_hdr.addLayout(rank_tools)
        rk_lay.addLayout(rk_hdr)

        self.rank_list_box = QWidget(self.rank_card)
        self.rank_list_lay = QVBoxLayout(self.rank_list_box)
        self.rank_list_lay.setContentsMargins(0, 0, 0, 0)
        self.rank_list_lay.setSpacing(6)
        rk_lay.addWidget(self.rank_list_box)
        lay.addWidget(self.rank_card)
        return page

    def _apply_styles(self) -> None:
        self.cal_card.setStyleSheet(card_frame_qss(brand_green()))
        self.day_detail_card.setStyleSheet(card_frame_qss())
        self.mode_compare_card.setStyleSheet(card_frame_qss())
        self.rank_card.setStyleSheet(card_frame_qss())
        if self._stats:
            self._render_calendar()
            self._render_day_detail()
            self._render_overview()

    # ==================== 交互事件与数据渲染 ====================

    def _on_view_tab_changed(self, key: str) -> None:
        self.stack.setCurrentIndex(0 if key == "daily" else 1)

    def _on_day_mode_changed(self, key: str) -> None:
        self._day_mode_filter = key
        self._render_day_detail()

    def _on_rank_filter_changed(self, key: str) -> None:
        self._rank_rarity_filter = key
        self._render_overview()

    def _shift_month(self, delta: int) -> None:
        m = self._view_month + delta
        y = self._view_year
        if m < 1:
            m = 12
            y -= 1
        elif m > 12:
            m = 1
            y += 1
        self._view_year, self._view_month = y, m
        self._render_calendar()

    def _jump_today(self) -> None:
        today = server_day_key()
        parts = today.split("-")
        self._view_year, self._view_month = int(parts[0]), int(parts[1])
        self._selected_day = today
        self._render_calendar()
        self._render_day_detail()

    def _select_day(self, day_key: str) -> None:
        self._selected_day = day_key
        self._render_calendar()
        self._render_day_detail()

    def _on_cal_cell_clicked(self, btn: QPushButton) -> None:
        day_key = btn.property("day_key")
        if isinstance(day_key, str) and day_key:
            self._select_day(day_key)

    def refresh_data(self) -> None:
        """重新从磁盘加载渔获台账并刷新日报与累计总览。"""
        self._stats = load_fishing_stats(root=self._stats_root)
        self._render_calendar()
        self._render_day_detail()
        self._render_overview()

    def _render_calendar(self) -> None:
        self.month_lbl.setText(f"{self._view_year}-{self._view_month:02d}")
        days_map: dict[str, Any] = self._stats.get("days") or {}
        first_wd, num_days = calendar.monthrange(self._view_year, self._view_month)
        today = server_day_key()
        accent = brand_green()

        for i, btn in enumerate(self._cal_cells):
            day_num = i - first_wd + 1
            if day_num < 1 or day_num > num_days:
                btn.setProperty("day_key", "")
                btn.setText("")
                btn.setEnabled(False)
                btn.setStyleSheet("QPushButton { background: transparent; border: none; }")
                continue

            btn.setEnabled(True)
            day_key = f"{self._view_year:04d}-{self._view_month:02d}-{day_num:02d}"
            btn.setProperty("day_key", day_key)
            day_doc = days_map.get(day_key) or {}
            summary = day_doc.get("summary") or {}
            catches = int(summary.get("catches") or 0)
            fish_rar = day_doc.get("fish_rarity") or {}
            has_gold = int(summary.get("gold_rarity_catches") or 0) > 0 or any(v == "gold" for v in fish_rar.values())
            has_purple = int(summary.get("purple_catches") or 0) > 0 or any(v == "purple" for v in fish_rar.values())

            marker = "★" if has_gold else ("◆" if has_purple else "")
            btn.setText(f"{day_num}\n{catches}{marker}" if catches > 0 else f"{day_num}")

            is_sel = day_key == self._selected_day
            is_today = day_key == today
            if is_sel:
                bg = accent.name()
                fg = "#FFFFFF"
                bd = accent.darker(115).name()
            elif catches > 0:
                bg = rgba(accent, 0.16 if theme.is_dark() else 0.12)
                fg = theme.color("text").name()
                bd = PETIT_GOLD.name() if has_gold else (PETIT_PURPLE.name() if has_purple else rgba(accent, 0.4))
            else:
                bg = theme.color("control").name()
                fg = theme.color("text_secondary").name()
                bd = brand_amber().name() if is_today else theme.color("border").name()
            btn.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {bd}; "
                "border-radius: 8px; font-size: 11px; padding: 2px; }}"
            )

    def _render_day_detail(self) -> None:
        days_map: dict[str, Any] = self._stats.get("days") or {}
        day_doc = days_map.get(self._selected_day) or {}
        day_summary = day_doc.get("summary") or {}
        sessions: list[dict[str, Any]] = [s for s in (day_doc.get("sessions") or []) if isinstance(s, dict)]
        if self._day_mode_filter != "all":
            filtered_sessions = [s for s in sessions if s.get("mode") == self._day_mode_filter]
        else:
            filtered_sessions = sessions

        # 计算筛选后的当日聚合数据
        if self._day_mode_filter == "all":
            total_catches = int(day_summary.get("catches") or 0)
            total_casts = int(day_summary.get("casts") or 0)
            total_dur = float(day_summary.get("duration_secs") or 0.0)
            fish_counts = Counter({k: int(v) for k, v in (day_doc.get("fish") or {}).items() if int(v) > 0})
            fish_rarity = dict(day_doc.get("fish_rarity") or {})
            fish_radiant = {k: int(v) for k, v in (day_doc.get("radiant_fish") or {}).items() if int(v) > 0}
            rare_from_summary = int(day_summary.get("purple_catches") or 0) + int(
                day_summary.get("gold_rarity_catches") or 0
            )
            radiant_from_summary = int(day_summary.get("radiant_catches") or 0)
        else:
            total_catches = sum(int(s.get("catches") or 0) for s in filtered_sessions)
            total_casts = sum(int(s.get("casts") or 0) for s in filtered_sessions)
            total_dur = sum(float(s.get("duration_secs") or 0.0) for s in filtered_sessions)
            fish_counts = Counter()
            fish_rarity = {}
            fish_radiant = {}
            rare_from_summary = sum(
                int(s.get("purple_catches") or 0) + int(s.get("gold_rarity_catches") or 0) for s in filtered_sessions
            )
            radiant_from_summary = sum(int(s.get("radiant_catches") or 0) for s in filtered_sessions)
            for s in filtered_sessions:
                for fn, cnt in (s.get("fish") or {}).items():
                    if int(cnt) > 0:
                        fish_counts[fn] += int(cnt)
                for fn, rar in (s.get("fish_rarity") or {}).items():
                    if _RARITY_ORDER.get(rar, 0) > _RARITY_ORDER.get(fish_rarity.get(fn), 0):
                        fish_rarity[fn] = rar
                for fn, rc in (s.get("radiant_fish") or {}).items():
                    if int(rc) > 0:
                        fish_radiant[fn] = fish_radiant.get(fn, 0) + int(rc)

        rare_named = sum(
            cnt for fn, cnt in fish_counts.items() if resolve_fish_rarity(fn, fish_rarity.get(fn)) in ("purple", "gold")
        )
        rare_total = max(rare_from_summary, rare_named)
        radiant_total = max(radiant_from_summary, sum(fish_radiant.values()))
        eff = f"{(total_catches / total_casts * 100):.0f}%" if total_casts > 0 else "--"

        self.day_kpi_catches.set_values(f"{total_catches} catches", f"Total {len(fish_counts)} species")
        self.day_kpi_rare.set_values(f"{rare_total} catches", f"Incl. Radiant {radiant_total} catches")
        self.day_kpi_casts.set_values(f"{total_casts} casts", f"Catch rate {eff}")
        self.day_kpi_duration.set_values(f"{len(filtered_sessions)} sessions", f"Total time {_fmt_duration(total_dur)}")
        self.selected_day_lbl.setText(f"{self._selected_day} Catch Details")

        # 重建鱼种芯片
        for w in self._day_chip_widgets:
            self.day_chips_flow.removeWidget(w)
            w.deleteLater()
        self._day_chip_widgets.clear()

        query = self.day_search_edit.text().strip()
        ordered = sorted(
            fish_counts.items(),
            key=lambda kv: (-_RARITY_ORDER.get(resolve_fish_rarity(kv[0], fish_rarity.get(kv[0])), 0), -kv[1], kv[0]),
        )
        matched_any = False
        for fn, cnt in ordered:
            if query and query not in fn:
                continue
            matched_any = True
            rar = resolve_fish_rarity(fn, fish_rarity.get(fn))
            rad = fish_radiant.get(fn, 0)
            rad_tag = f" ✦{rad}" if rad > 0 else ""
            chip = QLabel(f"{fn} ×{cnt}{rad_tag}", self.day_chips_box)
            chip.setStyleSheet(rarity_chip_qss(rar, is_radiant=(rad > 0)))
            self.day_chips_flow.addWidget(chip)
            self._day_chip_widgets.append(chip)

        if not matched_any:
            empty = QLabel("No matching catches for this day", self.day_chips_box)
            empty.setWordWrap(True)
            empty.setStyleSheet(f"color: {theme.color('text_tertiary').name()}; font-size: 12px;")
            self.day_chips_flow.addWidget(empty)
            self._day_chip_widgets.append(empty)

        # 重建会话明细列表
        for w in self._session_rows:
            self.session_list_lay.removeWidget(w)
            w.deleteLater()
        self._session_rows.clear()

        if not filtered_sessions:
            empty_s = Label("No fishing sessions recorded for this day", "caption", self.session_list_box)
            empty_s.setWordWrap(True)
            self.session_list_lay.addWidget(empty_s)
            self._session_rows.append(empty_s)
            return

        surf_alt = theme.color("surface_alt").name()
        bd = theme.color("border").name()
        for sess in reversed(filtered_sessions[-20:]):
            row = QFrame(self.session_list_box)
            row.setStyleSheet(f".QFrame {{ background: {surf_alt}; border: 1px solid {bd}; border-radius: 8px; }}")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(10, 8, 10, 8)
            rl.setSpacing(8)
            mode_key = str(sess.get("mode") or "spot")
            mode_lbl = MODE_LABELS.get(mode_key, mode_key)
            time_span = f"{_fmt_time_hm(str(sess.get('started_at') or ''))}–{_fmt_time_hm(str(sess.get('ended_at') or ''))}"
            rl.addWidget(Pill(mode_lbl, "neutral", row))
            rl.addWidget(Label(time_span, "caption", row))
            summary = (
                f"Catches {int(sess.get('catches') or 0)} / Casts {int(sess.get('casts') or 0)} · "
                f"{_fmt_duration(float(sess.get('duration_secs') or 0))}"
            )
            summary_label = Label(summary, "body", row)
            summary_label.setWordWrap(True)
            rl.addWidget(summary_label, 1)
            running = sess.get("status") == "running" and mode_key != "assist"
            reason = str(sess.get("stop_reason") or ("In Progress" if running else "Completed"))
            reason_label = Label(reason, "caption", row)
            reason_label.setWordWrap(True)
            rl.addWidget(reason_label, 1)
            self.session_list_lay.addWidget(row)
            self._session_rows.append(row)

    def _render_overview(self) -> None:
        totals: dict[str, Any] = self._stats.get("totals") or {}
        days_map: dict[str, Any] = self._stats.get("days") or {}

        total_catches = int(totals.get("total_catches") or 0)
        total_dur = float(totals.get("total_duration_secs") or 0.0)
        total_sessions = int(totals.get("total_sessions") or 0)
        active_days = int(totals.get("active_days") or len(days_map))
        fish_counts: Counter[str] = Counter()
        fish_rarity: dict[str, str] = {}
        fish_radiant: Counter[str] = Counter()

        totals_fish = totals.get("fish") or {}
        if isinstance(totals_fish, dict) and totals_fish:
            for fn, info in totals_fish.items():
                if not isinstance(info, dict):
                    continue
                cnt = int(info.get("count") or 0)
                if cnt > 0:
                    fish_counts[fn] = cnt
                rar = info.get("rarity")
                if isinstance(rar, str) and rar:
                    fish_rarity[fn] = rar
                rc = int(info.get("radiant_count") or 0)
                if rc > 0:
                    fish_radiant[fn] = rc
        else:
            for day_doc in days_map.values():
                if not isinstance(day_doc, dict):
                    continue
                for fn, cnt in (day_doc.get("fish") or {}).items():
                    if int(cnt) > 0:
                        fish_counts[fn] += int(cnt)
                for fn, rar in (day_doc.get("fish_rarity") or {}).items():
                    if _RARITY_ORDER.get(rar, 0) > _RARITY_ORDER.get(fish_rarity.get(fn), 0):
                        fish_rarity[fn] = rar
                for fn, rc in (day_doc.get("radiant_fish") or {}).items():
                    if int(rc) > 0:
                        fish_radiant[fn] += int(rc)

        gold_cnt = max(
            int(totals.get("total_gold_rarity_catches") or 0),
            sum(c for fn, c in fish_counts.items() if resolve_fish_rarity(fn, fish_rarity.get(fn)) == "gold"),
        )
        purple_cnt = max(
            int(totals.get("total_purple_catches") or 0),
            sum(c for fn, c in fish_counts.items() if resolve_fish_rarity(fn, fish_rarity.get(fn)) == "purple"),
        )
        rad_cnt = max(int(totals.get("total_radiant_catches") or 0), sum(fish_radiant.values()))

        self.ov_kpi_catches.set_values(f"{total_catches} catches", f"Across {active_days} fishing days")
        self.ov_kpi_species.set_values(f"{len(fish_counts)} species", f"Radiant records {rad_cnt} catches")
        self.ov_kpi_rare.set_values(f"{gold_cnt + purple_cnt} catches", f"Gold {gold_cnt} · Purple {purple_cnt}")
        self.ov_kpi_sessions.set_values(f"{total_sessions} sessions", f"Total time {_fmt_duration(total_dur)}")

        # 模式统计对比卡片
        for w in self._mode_rows:
            self.mode_grid.removeWidget(w)
            w.deleteLater()
        self._mode_rows.clear()

        by_mode_src: dict[str, Any] = totals.get("by_mode") or {}
        mode_agg: dict[str, dict[str, float]] = {}
        for mk in ("coastal", "bazaar_bridge", "spot", "assist"):
            b = by_mode_src.get(mk) or {}
            mode_agg[mk] = {
                "sessions": int(b.get("sessions") or 0),
                "casts": int(b.get("casts") or 0),
                "catches": int(b.get("catches") or 0),
                "duration_secs": float(b.get("duration_secs") or 0.0),
            }

        max_mode_catches = max([1, *(int(v["catches"]) for v in mode_agg.values())])
        surf_alt = theme.color("surface_alt").name()
        bd = theme.color("border").name()
        for idx, mk in enumerate(("coastal", "bazaar_bridge", "spot", "assist")):
            mdata = mode_agg[mk]
            mcol = MODE_COLORS[mk]
            tile = QFrame(self.mode_compare_card)
            tile.setStyleSheet(f".QFrame {{ background: {surf_alt}; border: 1px solid {bd}; border-radius: 10px; }}")
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(12, 10, 12, 10)
            tl.setSpacing(6)
            top = QHBoxLayout()
            top.addWidget(Label(MODE_LABELS[mk], "strong", tile))
            top.addStretch(1)
            cnt_lbl = QLabel(f"{int(mdata['catches'])} catches", tile)
            cnt_lbl.setStyleSheet(f"color: {mcol.name()}; font-weight: 700; border: none; background: transparent;")
            top.addWidget(cnt_lbl)
            tl.addLayout(top)
            bar = QProgressBar(tile)
            bar.setRange(0, max_mode_catches)
            bar.setValue(int(mdata["catches"]))
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                f"QProgressBar {{ background: {theme.color('border').name()}; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background: {mcol.name()}; border-radius: 3px; }}"
            )
            tl.addWidget(bar)
            tl.addWidget(
                Label(
                    f"{int(mdata['sessions'])} sessions · {int(mdata['casts'])} casts · {_fmt_duration(mdata['duration_secs'])}",
                    "caption",
                    tile,
                )
            )
            cols = 1 if self._compact else 2
            self.mode_grid.addWidget(tile, idx // cols, idx % cols)
            self._mode_rows.append(tile)

        # 鱼种排行榜
        for w in self._rank_rows:
            self.rank_list_lay.removeWidget(w)
            w.deleteLater()
        self._rank_rows.clear()

        query = self.rank_search_edit.text().strip()
        rows: list[tuple[str, int, str | None, int]] = []
        for fn, cnt in fish_counts.items():
            if query and query not in fn:
                continue
            rar = resolve_fish_rarity(fn, fish_rarity.get(fn))
            rad = int(fish_radiant.get(fn, 0))
            if self._rank_rarity_filter == "rare" and rar not in ("gold", "purple"):
                continue
            if self._rank_rarity_filter == "gold" and rar != "gold":
                continue
            if self._rank_rarity_filter == "purple" and rar != "purple":
                continue
            if self._rank_rarity_filter == "radiant" and rad <= 0:
                continue
            rows.append((fn, cnt, rar, rad))

        sort_idx = self.rank_sort_combo.currentIndex()
        if sort_idx == 1:
            rows.sort(key=lambda r: (-_RARITY_ORDER.get(r[2], 0), -r[1], r[0]))
        elif sort_idx == 2:
            rows.sort(key=lambda r: (r[0], -r[1]))
        else:
            rows.sort(key=lambda r: (-r[1], -_RARITY_ORDER.get(r[2], 0), r[0]))

        if not rows:
            empty_r = Label("No matching fish ranking records", "caption", self.rank_list_box)
            empty_r.setWordWrap(True)
            self.rank_list_lay.addWidget(empty_r)
            self._rank_rows.append(empty_r)
            return

        max_cnt = max(1, max(r[1] for r in rows))
        total_for_pct = max(1, sum(fish_counts.values()))
        for rank_idx, (fn, cnt, rar, rad) in enumerate(rows[:40], 1):
            r_frame = QFrame(self.rank_list_box)
            r_frame.setStyleSheet(f".QFrame {{ background: {surf_alt}; border: 1px solid {bd}; border-radius: 8px; }}")
            rl = QHBoxLayout(r_frame)
            rl.setContentsMargins(10, 7, 10, 7)
            rl.setSpacing(10)

            rk_num = Label(f"#{rank_idx}", "caption", r_frame)
            rk_num.setFixedWidth(28)
            rl.addWidget(rk_num)

            name_chip = QLabel(f"{fn}" + (f" ✦{rad}" if rad > 0 else ""), r_frame)
            name_chip.setStyleSheet(rarity_chip_qss(rar, is_radiant=(rad > 0)))
            rl.addWidget(name_chip)

            bar = QProgressBar(r_frame)
            bar.setRange(0, max_cnt)
            bar.setValue(cnt)
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            c = rarity_color(rar, is_radiant=(rad > 0))
            if rar not in ("gold", "purple") and rad <= 0:
                c = brand_green()
            bar.setStyleSheet(
                f"QProgressBar {{ background: {theme.color('border').name()}; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background: {c.name()}; border-radius: 3px; }}"
            )
            rl.addWidget(bar, 1)

            pct = cnt / total_for_pct * 100.0
            rl.addWidget(Label(f"{cnt} catches ({pct:.1f}%)", "caption", r_frame))
            self.rank_list_lay.addWidget(r_frame)
            self._rank_rows.append(r_frame)

    def _export_json(self) -> None:
        default_name = f"ok_pp_fishing_stats_{server_day_key()}.json"
        target, _ = QFileDialog.getSaveFileName(self, "Export Fishing Statistics JSON", default_name, "JSON Files (*.json)")
        if not target:
            return
        Path(target).write_text(json.dumps(self._stats, ensure_ascii=False, indent=2), encoding="utf-8")

    def _clear_stats(self) -> None:
        if confirm(
            self,
            "Clear Fishing Statistics",
            "Delete all local fishing reports and session history? This action cannot be undone.",
            ok_text="Clear",
            danger=True,
        ):
            clear_fishing_stats(root=self._stats_root)
            self.refresh_data()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.refresh_data()
