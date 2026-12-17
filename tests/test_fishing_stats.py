"""时钟日切、鱼类稀有度、账户状态持久化与本地渔获台账单元测试（全部隔离在 tmp_path，零副作用）。"""

from __future__ import annotations

import json
from datetime import datetime

from src.core.account_state import (
    default_state_path,
    load_done_redeem_codes,
    mark_redeem_code_done,
)
from src.core.clock import (
    SERVER_TIMEZONE,
    format_countdown,
    get_crop_market_period,
    seconds_until_daily_reset,
    server_day_key,
    server_week_key,
)
from src.core.fish_rarity import normalize_fish_lookup_name, resolve_fish_rarity
from src.core.fishing_stats import (
    FishingSessionTracker,
    clear_fishing_stats,
    load_fishing_stats,
    stats_path,
)
from src.tasks.ClaimTasks import is_terminal_redeem_message


def test_server_clock_daily_reset_and_crop_market():
    """验证 06:00 日切边界与格连菜市早/午/晚市倒计时计算。"""
    before_reset = datetime(2026, 5, 10, 5, 59, 0, tzinfo=SERVER_TIMEZONE)
    at_reset = datetime(2026, 5, 10, 6, 0, 0, tzinfo=SERVER_TIMEZONE)
    noon_market = datetime(2026, 5, 10, 14, 30, 0, tzinfo=SERVER_TIMEZONE)
    night_market = datetime(2026, 5, 10, 22, 0, 0, tzinfo=SERVER_TIMEZONE)

    assert server_day_key(before_reset) == "2026-05-09"
    assert seconds_until_daily_reset(before_reset) == 60
    assert server_day_key(at_reset) == "2026-05-10"
    assert seconds_until_daily_reset(at_reset) == 24 * 3600

    # 2026-05-11 为周一，05:59 仍属前一周，06:00 切入新周
    monday_0559 = datetime(2026, 5, 11, 5, 59, 0, tzinfo=SERVER_TIMEZONE)
    monday_0600 = datetime(2026, 5, 11, 6, 0, 0, tzinfo=SERVER_TIMEZONE)
    assert server_week_key(monday_0559) != server_week_key(monday_0600)

    p_morning = get_crop_market_period(at_reset)
    assert p_morning.label == "Morning Market"
    assert p_morning.next_time_label == "12:00"
    assert p_morning.remaining_seconds == 6 * 3600

    p_noon = get_crop_market_period(noon_market)
    assert p_noon.label == "Noon Market"
    assert p_noon.next_time_label == "20:00"
    assert p_noon.remaining_seconds == 5 * 3600 + 30 * 60

    p_night = get_crop_market_period(night_market)
    assert p_night.label == "Evening Market"
    assert p_night.next_time_label == "06:00"
    assert p_night.remaining_seconds == 8 * 3600

    assert format_countdown(0) == "0m"
    assert format_countdown(61) == "2m"
    assert format_countdown(2 * 3600 + 15 * 60) == "2h 15m"


def test_fish_rarity_lookup_and_normalization():
    """验证图鉴品质查询、繁简归一化与实测底色优先级。"""
    assert resolve_fish_rarity("蓝鳍金枪鱼") == "gold"
    assert resolve_fish_rarity("三色锦鲤") == "purple"
    assert resolve_fish_rarity("普通小鲫鱼") is None
    assert resolve_fish_rarity("未知鱼种", observed_rarity="purple") == "purple"
    # 已知金色图鉴即使实测色偶发误判，仍稳定保留金色
    assert resolve_fish_rarity("蓝鳍金枪鱼", observed_rarity="purple") == "gold"
    assert normalize_fish_lookup_name("  藍鰭金槍魚 ") == "蓝鳍金枪鱼"
    assert normalize_fish_lookup_name("翻车豚") == "翻车鲀"
    assert resolve_fish_rarity("翻车豚") == "gold"


def test_fishing_session_tracker_persistence_and_clear(tmp_path, monkeypatch):
    """验证多模式渔获台账写入、聚合、损坏降级与清空功能（全隔离在 tmp_path）。"""
    monkeypatch.delenv("OK_PP_FISHING_STATS", raising=False)

    t_coastal = FishingSessionTracker("coastal", root=tmp_path, min_flush_interval_s=0.0)
    t_coastal.casts = 8
    t_coastal.record_catch("蓝鳍金枪鱼", rarity="gold", is_radiant=True, is_new=True)
    t_coastal.record_catch("三色锦鲤", rarity="purple")
    t_coastal.finish(status="completed", stop_reason="目标达成")

    t_spot = FishingSessionTracker("spot", root=tmp_path, min_flush_interval_s=0.0)
    t_spot.casts = 3
    t_spot.record_catch("鲫鱼")
    t_spot.finish(status="completed", stop_reason="手动停止")

    doc = load_fishing_stats(root=tmp_path)
    totals = doc["totals"]
    assert totals["total_sessions"] == 2
    assert totals["total_casts"] == 11
    assert totals["total_catches"] == 3
    assert totals["total_gold_rarity_catches"] == 1
    assert totals["total_purple_catches"] == 1
    assert totals["total_radiant_catches"] == 1
    assert totals["total_new_catches"] == 1
    assert set(totals["by_mode"].keys()) == {"coastal", "spot"}
    assert totals["fish"]["蓝鳍金枪鱼"]["count"] == 1
    assert totals["fish"]["蓝鳍金枪鱼"]["rarity"] == "gold"
    assert totals["fish"]["蓝鳍金枪鱼"]["radiant_count"] == 1

    # 文件损坏时安全回落为空台账，不抛异常
    p = stats_path(tmp_path)
    p.write_text("{broken json", encoding="utf-8")
    fallback = load_fishing_stats(root=tmp_path)
    assert fallback["totals"]["total_catches"] == 0

    # 清空并验证磁盘落盘
    cleared = clear_fishing_stats(root=tmp_path)
    assert cleared["totals"]["total_catches"] == 0
    assert json.loads(p.read_text(encoding="utf-8"))["days"] == {}

    # 禁用开关生效时不写盘
    monkeypatch.setenv("OK_PP_FISHING_STATS", "0")
    t_disabled = FishingSessionTracker("assist", root=tmp_path, min_flush_interval_s=0.0)
    t_disabled.record_catch("鲫鱼")
    assert load_fishing_stats(root=tmp_path)["totals"]["total_catches"] == 0


def test_account_state_redeem_codes_and_terminal_messages(tmp_path):
    """验证兑换码已兑换记录去重落盘及终态消息识别。"""
    assert load_done_redeem_codes(root=tmp_path) == set()
    mark_redeem_code_done("PP2026TEST", root=tmp_path)
    mark_redeem_code_done("PP2026TEST", root=tmp_path)
    mark_redeem_code_done("  PP2026GIFT  ", root=tmp_path)
    assert load_done_redeem_codes(root=tmp_path) == {"PP2026TEST", "PP2026GIFT"}
    assert default_state_path(tmp_path).is_file()

    assert is_terminal_redeem_message("兑换成功，奖励已发放至飞件箱") is True
    assert is_terminal_redeem_message("该兑换码已被使用过") is True
    assert is_terminal_redeem_message("兑换码已过期") is True
    assert is_terminal_redeem_message("网络波动，请稍后再试") is False


def test_assist_catch_is_complete_without_explicit_task_shutdown(tmp_path, monkeypatch):
    monkeypatch.delenv("OK_PP_FISHING_STATS", raising=False)
    tracker = FishingSessionTracker("assist", root=tmp_path)
    for n in (1, 2):
        tracker.record_catch("鲑鱼", casts=n)
        doc = load_fishing_stats(root=tmp_path)
        [row] = doc["days"][tracker.day_key]["sessions"]
        assert row["status"] == "completed"
        assert row["ended_at"]
        assert row["catches"] == doc["totals"]["total_catches"] == n
