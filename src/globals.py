"""GUI 与无头调度器共用的应用初始化入口。"""

from PySide6.QtCore import QObject

from src.core.ok_compat import apply_ok_script_patches


class Globals(QObject):
    """由 ok-script 的 my_app 回调初始化，包括直接调用 run_task 的调度器。"""

    def __init__(self, exit_event):
        super().__init__()
        # CLI 不经过本项目的 GUI / MCP 脚本，也需要相同的停止清理与子会话输入。
        apply_ok_script_patches(include_gui=False)
        self.exit_event = exit_event
