"""MaaPetit 风格 Qt 自定义页签（快捷辅助 / 渔获日报）离屏交互单元测试。"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.core.clock import server_day_key
from src.core.fishing_stats import FishingSessionTracker
from src.gui.fishing_report_tab import FishingReportTab
from src.gui.quick_assist_tab import QuickAssistTab
from src.tasks.ResidentAssistTask import ASSIST_ITEMS, ResidentAssistTask


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_fake_resident_task() -> ResidentAssistTask:
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task._enabled = False
    task.config = {"_enabled": False}
    for spec in ASSIST_ITEMS:
        task.config[spec.key] = spec.default

    def _enable():
        task._enabled = True
        task.config["_enabled"] = True

    def _disable():
        task._enabled = False
        task.config["_enabled"] = False

    task.enable = _enable
    task.disable = _disable
    return task


def test_quick_page_tracks_binding_and_queue_without_requesting_frames(qapp, tmp_path):
    from src.tasks.AutoNavigateTask import AutoNavigateTask

    task = AutoNavigateTask.__new__(AutoNavigateTask)
    task._enabled = True
    task._paused = False
    task.running = False
    dm = SimpleNamespace(in_child_session=False, hwnd_window=SimpleNamespace(exists=False, hwnd=0))
    tab = QuickAssistTab(stats_root=tmp_path)
    tab.executor = SimpleNamespace(onetime_tasks=[task], trigger_tasks=[], device_manager=dm, paused=False)
    try:
        tab._refresh_dynamic_state()
        assert "Not Connected" in tab.mode_pill.text()
        _, button, status = next(row for row in tab._quick_buttons if row[0] is AutoNavigateTask)
        assert "Queued" in status.text()
        assert "foreground" in button.toolTip()
        dm.uses_child_session = lambda: True
        dm.hwnd_window.exists = True
        tab._refresh_dynamic_state()
        assert "Host ChildSession" in tab.mode_pill.text() and "Not Connected" in tab.mode_pill.text()
        dm.hwnd_window.is_child_session = True
        dm.hwnd_window.exists = True
        task.running = True
        tab._refresh_dynamic_state()
        assert "Host ChildSession" in tab.mode_pill.text() and "Connected" in tab.mode_pill.text()
        assert "Running" in status.text()
        assert "isolated" in button.toolTip()
        dm.in_child_session = True
        dm.hwnd_window = SimpleNamespace(exists=True, hwnd=10)
        tab.executor.paused = True
        tab._refresh_dynamic_state()
        assert "Inside ChildSession" in tab.mode_pill.text()
        assert "Paused" in status.text()
        tab.executor.connected = lambda: False
        tab._refresh_dynamic_state()
        assert "Not Connected" in tab.mode_pill.text()
    finally:
        tab.close()


def test_quick_page_reflows_without_clipping_or_recreating_unchanged_chips(qapp, tmp_path):
    tab = QuickAssistTab(stats_root=tmp_path)
    tab.executor = SimpleNamespace(onetime_tasks=[], trigger_tasks=[_make_fake_resident_task()])
    try:
        tab.resize(520, 680)
        tab.show()
        qapp.processEvents()
        assert tab.view.width() <= tab.viewport().width()
        assert tab.kpi_market.y() > tab.kpi_day.y()
        chip = tab._preview_chips[0]
        tab._refresh_dynamic_state()
        assert tab._preview_chips[0] is chip
        tab.resize(1080, 780)
        qapp.processEvents()
        assert tab.kpi_market.y() == tab.kpi_day.y()
        assert all(not button.isEnabled() for _, button, _ in tab._quick_buttons)
    finally:
        tab.close()


def test_quick_assist_tab_syncs_resident_task_and_today_stats(qapp, tmp_path):
    """验证快捷辅助页签的分组开关、总开关、默认重置与今日渔获 KPI 联动。"""
    tr = FishingSessionTracker("coastal", root=tmp_path, min_flush_interval_s=0.0)
    tr.casts = 6
    tr.record_catch("蓝鳍金枪鱼", rarity="gold", is_radiant=True)
    tr.record_catch("三色锦鲤", rarity="purple")
    tr.finish(status="completed", stop_reason="验收测试")

    resident = _make_fake_resident_task()
    tab = QuickAssistTab(stats_root=tmp_path)
    tab.executor = SimpleNamespace(onetime_tasks=[], trigger_tasks=[resident])
    tab._refresh_dynamic_state()

    assert tab.kpi_day.value_lbl.text() == server_day_key()
    assert tab.kpi_today_fish.value_lbl.text() == "2 catches"
    assert "Purple/Gold 2" in tab.kpi_today_fish.sub_lbl.text()

    # 总开关开启 -> 同步到 ResidentAssistTask
    tab.master_switch.setChecked(True)
    assert resident.enabled is True

    # 分组全开 -> 探索与互动 4 项全部开启
    tab.set_group_enabled("Exploration & Interaction", True)
    for spec in ASSIST_ITEMS:
        if spec.group == "Exploration & Interaction":
            assert resident.config[spec.key] is True

    # 恢复默认 -> 仅保留默认勾选的自动对话
    tab.reset_assist_defaults()
    assert resident.config["Auto-Dialogue"] is True
    assert resident.config["Auto-Pickup"] is False

    # 全部关闭 -> 总开关与 11 项子开关全关
    tab.disable_all_assists()
    assert resident.enabled is False
    assert all(resident.config[spec.key] is False for spec in ASSIST_ITEMS)
    tab.close()


def test_fishing_report_keeps_month_and_filters_visible_in_narrow_window(qapp, tmp_path):
    tab = FishingReportTab(stats_root=tmp_path)
    try:
        tab.resize(520, 640)
        tab.show()
        for key in ("daily", "overview"):
            tab.view_tabs.set_current(key)
            qapp.processEvents()
            assert tab.view.width() <= tab.viewport().width()
        tab.resize(1120, 760)
        tab.view_tabs.set_current("daily")
        qapp.processEvents()
        assert tab.cal_card.x() < tab.day_detail_card.x()
    finally:
        tab.close()


def test_fishing_report_tab_renders_daily_and_overview_filters(qapp, tmp_path):
    """验证渔获日报月历、模式筛选、累计总览排行榜筛选与排序在隔离数据下零异常渲染。"""
    t1 = FishingSessionTracker("coastal", root=tmp_path, min_flush_interval_s=0.0)
    t1.casts = 10
    t1.record_catch("蓝鳍金枪鱼", rarity="gold", is_radiant=True)
    t1.record_catch("三色锦鲤", rarity="purple")
    t1.record_catch("鲫鱼")
    t1.finish(status="completed", stop_reason="目标达成")

    t2 = FishingSessionTracker("bazaar_bridge", root=tmp_path, min_flush_interval_s=0.0)
    t2.casts = 4
    t2.record_catch("三色锦鲤", rarity="purple")
    t2.finish(status="completed", stop_reason="手动停止")

    tab = FishingReportTab(stats_root=tmp_path)
    tab.show()

    # 1. 日报全模式汇总
    assert tab.day_kpi_catches.value_lbl.text() == "4 catches"
    assert tab.day_kpi_rare.value_lbl.text() == "3 catches"
    assert tab.day_kpi_casts.value_lbl.text() == "14 casts"
    assert tab.day_kpi_duration.value_lbl.text() == "2 sessions"

    # 月历今日格子带钓获数与金星标记
    today_str = server_day_key()
    today_cells = [b for b in tab._cal_cells if b.property("day_key") == today_str]
    assert len(today_cells) == 1
    assert "4★" in today_cells[0].text()

    # 按模式筛选为「街市绕桥」
    tab.day_mode_tabs.set_current("bazaar_bridge")
    assert tab.day_kpi_catches.value_lbl.text() == "1 catches"
    assert tab.day_kpi_duration.value_lbl.text() == "1 sessions"

    # 2. 切换至累计总览并测试品质筛选与排序
    tab.view_tabs.set_current("overview")
    assert tab.stack.currentIndex() == 1
    assert tab.ov_kpi_catches.value_lbl.text() == "4 catches"
    assert tab.ov_kpi_species.value_lbl.text() == "3 species"
    assert tab.ov_kpi_rare.value_lbl.text() == "3 catches"

    tab.rank_filter_tabs.set_current("gold")
    assert len(tab._rank_rows) == 1
    tab.rank_filter_tabs.set_current("radiant")
    assert len(tab._rank_rows) == 1
    tab.rank_filter_tabs.set_current("all")
    assert len(tab._rank_rows) == 3

    for sort_idx in (0, 1, 2):
        tab.rank_sort_combo.setCurrentIndex(sort_idx)
        assert len(tab._rank_rows) == 3

    tab.close()


def test_quick_assist_tab_starts_task_with_parent_and_avoids_verbose_getter(qapp, tmp_path):
    """回归：点击快捷启动按钮必须传递 parent=self 给 start_task，且不调用刷日志的 get_task_by_class。"""
    from unittest.mock import MagicMock, patch

    from src.gui import quick_assist_tab as qat_mod
    from src.tasks.FishingTask import FishingTask

    fake_fishing = FishingTask.__new__(FishingTask)
    fake_fishing._enabled = False
    fake_fishing.running = False

    get_by_cls_spy = MagicMock(side_effect=AssertionError("不应调用刷日志的 get_task_by_class"))
    tab = qat_mod.QuickAssistTab(stats_root=tmp_path)
    tab.executor = SimpleNamespace(
        onetime_tasks=[fake_fishing],
        trigger_tasks=[],
        get_task_by_class=get_by_cls_spy,
    )
    try:
        with patch.object(qat_mod, "start_task") as mock_start, patch.object(qat_mod, "stop_task") as mock_stop:
            tab._refresh_dynamic_state()
            tab._toggle_quick_task(FishingTask)
            mock_start.assert_called_once_with(fake_fishing, tab)
            mock_stop.assert_not_called()
        assert get_by_cls_spy.call_count == 0
    finally:
        tab.close()
