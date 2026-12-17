"""在 ok-script 读取工作目录前统一定位项目资源。"""

import os
from pathlib import Path


def prepare_runtime(*, gui: bool) -> None:
    """框架用工作目录区分实例和配置，快捷方式的起始目录可能不同。"""
    os.chdir(Path(__file__).resolve().parents[1])
    from src.core.ok_compat import apply_ok_script_patches

    apply_ok_script_patches(include_gui=gui)


def start_gui(*, debug: bool) -> None:
    """调试开关只作用于本次运行，避免污染同一进程内共享的配置。"""
    prepare_runtime(gui=True)
    import ok

    from src.config import config

    ok.OK({**config, "debug": debug}).start()
