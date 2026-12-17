"""在项目外启动时验证资源根目录与入口隔离，不启动真实 GUI 或服务。"""

from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("entry", ["main", "main_debug", "start_mcp"])
def test_entry_uses_project_directory_without_mutating_production_config(entry, tmp_path, monkeypatch):
    import main
    import main_debug
    import start_mcp
    from src.config import config

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    with (
        patch("src.core.ok_compat.apply_ok_script_patches") as patches,
        patch("ok.OK") as app,
        patch("ok.cli.main", return_value=0) as cli,
    ):
        if entry == "start_mcp":
            assert start_mcp.main(["--port", "0"]) == 0
            cli.assert_called_once_with(["mcp", "--config", "src.config:config", "--port", "0"])
            app.assert_not_called()
        else:
            (main_debug if entry == "main_debug" else main).main()
            app.return_value.start.assert_called_once_with()
            assert app.call_args.args[0]["debug"] is (entry == "main_debug")
            assert config["debug"] is False
            cli.assert_not_called()
        patches.assert_called_once_with(include_gui=entry != "start_mcp")
        assert Path.cwd() == root


def test_headless_manager_applies_input_and_stop_patches_without_gui():
    from src.globals import Globals

    with patch("src.globals.apply_ok_script_patches") as apply:
        Globals(Event())
    apply.assert_called_once_with(include_gui=False)
