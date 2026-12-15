"""星布谷地主题色板与稀有度/模式显示元数据（兼容 ok-script 浅色与深色模式）。"""

from __future__ import annotations

from ok.ui.qt.kit.theme import rgba, theme
from PySide6.QtGui import QColor

# 星布谷地森绿 / 琥珀金品牌主色（对齐 MaaPetit petit.json 风格）
PETIT_GREEN = QColor("#2E8558")
PETIT_GREEN_LIGHT = QColor("#3DA872")
PETIT_AMBER = QColor("#D4942A")
PETIT_AMBER_LIGHT = QColor("#E5A93C")
PETIT_TEAL = QColor("#2A8C94")
PETIT_PURPLE = QColor("#9B5DE5")
PETIT_GOLD = QColor("#D99B16")
PETIT_RADIANT = QColor("#EC4899")

MODE_LABELS: dict[str, str] = {
    "all": "All Modes",
    "coastal": "Coastal Patrol",
    "bazaar_bridge": "Bazaar Bridge",
    "spot": "Spot Fishing",
    "assist": "Resident Reeling",
}

MODE_COLORS: dict[str, QColor] = {
    "coastal": PETIT_TEAL,
    "bazaar_bridge": PETIT_AMBER,
    "spot": PETIT_GREEN,
    "assist": PETIT_PURPLE,
}


def brand_green() -> QColor:
    return PETIT_GREEN_LIGHT if theme.is_dark() else PETIT_GREEN


def brand_amber() -> QColor:
    return PETIT_AMBER_LIGHT if theme.is_dark() else PETIT_AMBER


def rarity_color(rarity: str | None, *, is_radiant: bool = False) -> QColor:
    if is_radiant:
        return PETIT_RADIANT
    if rarity == "gold":
        return PETIT_GOLD
    if rarity == "purple":
        return PETIT_PURPLE
    return theme.color("text_secondary")


def rarity_chip_qss(rarity: str | None, *, is_radiant: bool = False) -> str:
    """生成适配亮/暗主题的鱼种稀有度胶囊样式表。"""
    c = rarity_color(rarity, is_radiant=is_radiant)
    if is_radiant or rarity in ("gold", "purple"):
        bg = rgba(c, 0.18 if theme.is_dark() else 0.13)
        bd = rgba(c, 0.55 if theme.is_dark() else 0.45)
        fg = c.lighter(125).name() if theme.is_dark() else c.darker(115).name()
    else:
        bg = theme.color("control").name()
        bd = theme.color("border").name()
        fg = theme.color("text").name()
    return (
        f"background: {bg}; border: 1px solid {bd}; color: {fg}; "
        "border-radius: 11px; padding: 3px 9px; font-size: 12px; font-weight: 500;"
    )


def card_frame_qss(accent: QColor | None = None, *, class_name: str = "QFrame") -> str:
    """生成带轻微语义描边的圆角面板样式表（使用 ``.ClassName`` 精确匹配，避免级联污染子 QLabel）。"""
    bg = theme.color("surface").name()
    bd = rgba(accent, 0.35 if theme.is_dark() else 0.28) if accent is not None else theme.color("border").name()
    return f".{class_name} {{ background: {bg}; border: 1px solid {bd}; border-radius: 12px; }}"
