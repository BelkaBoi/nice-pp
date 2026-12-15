"""《星布谷地》服务器时钟（每日 06:00 日切与格连菜市 12:00 / 20:00 刷价倒计时）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

SERVER_TIMEZONE = timezone(timedelta(hours=8))
DAILY_RESET_HOUR = 6
WEEKLY_RESET_WEEKDAY = 0  # 周一
CROP_MARKET_HOURS = (12, 20)


@dataclass(frozen=True)
class CropMarketPeriod:
    """格连菜市当前时段与距离下次刷价的倒计时信息。"""

    label: str  # "早市" | "午市" | "晚市"
    next_time_label: str  # "12:00" | "20:00" | "06:00"
    remaining_seconds: int


def server_now(now: datetime | None = None) -> datetime:
    """归一化到服务器时区（UTC+8）；无时区时间戳视为服务器当地时间。"""
    if now is None:
        return datetime.now(SERVER_TIMEZONE)
    if now.tzinfo is None:
        return now.replace(tzinfo=SERVER_TIMEZONE)
    return now.astimezone(SERVER_TIMEZONE)


def server_day_start(now: datetime | None = None) -> datetime:
    """返回当前游戏日（以每日 06:00 为起点）的起始时间。"""
    current = server_now(now)
    anchor = current.replace(hour=DAILY_RESET_HOUR, minute=0, second=0, microsecond=0)
    if current < anchor:
        anchor -= timedelta(days=1)
    return anchor


def server_day_key(now: datetime | None = None) -> str:
    """返回以 06:00 为日切锚点的游戏日标识 ``YYYY-MM-DD``。"""
    return server_day_start(now).strftime("%Y-%m-%d")


def next_daily_reset(now: datetime | None = None) -> datetime:
    """返回下一次 06:00 日切时间。"""
    return server_day_start(now) + timedelta(days=1)


def seconds_until_daily_reset(now: datetime | None = None) -> int:
    """返回距离下一次 06:00 日切的剩余秒数。"""
    current = server_now(now)
    return max(0, int((next_daily_reset(current) - current).total_seconds()))


def server_week_key(now: datetime | None = None) -> str:
    """返回以周一 06:00 为起点的 ISO 周标识。"""
    day_start = server_day_start(now)
    iso = day_start.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def get_crop_market_period(now: datetime | None = None) -> CropMarketPeriod:
    """计算格连菜市当前时段与距离下一次价格刷新（12:00 / 20:00 / 06:00）的倒计时。"""
    current = server_now(now)
    day_start = server_day_start(current)
    noon = day_start.replace(hour=12, minute=0, second=0, microsecond=0)
    evening = day_start.replace(hour=20, minute=0, second=0, microsecond=0)
    next_morning = day_start + timedelta(days=1)

    if current < noon:
        return CropMarketPeriod(
            label="Morning Market",
            next_time_label="12:00",
            remaining_seconds=max(0, int((noon - current).total_seconds())),
        )
    if current < evening:
        return CropMarketPeriod(
            label="Noon Market",
            next_time_label="20:00",
            remaining_seconds=max(0, int((evening - current).total_seconds())),
        )
    return CropMarketPeriod(
        label="Evening Market",
        next_time_label="06:00",
        remaining_seconds=max(0, int((next_morning - current).total_seconds())),
    )


def format_countdown(seconds: int) -> str:
    """将剩余秒数格式化为简洁中文倒计时（如 ``2小时15分``、``25分``）。"""
    total_mins = max(0, (int(seconds) + 59) // 60)
    hours, mins = divmod(total_mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m"
    return f"{mins}m"
