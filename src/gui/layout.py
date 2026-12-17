"""页签内可复用的自适应布局。"""

from PySide6.QtWidgets import QGridLayout


def reflow_grid(grid: QGridLayout, columns: int) -> None:
    """仅重新定位卡片，保留控件的焦点、选择和信号连接。"""
    items = [grid.takeAt(0) for _ in range(grid.count())]
    for i, item in enumerate(items):
        grid.addItem(item, i // columns, i % columns)
