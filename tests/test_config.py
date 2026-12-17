"""配置自检：验证任务可导入、三模式后台与 ChildSession 配置、路径与入口契约完整。"""

import importlib
import json
import os
from unittest.mock import Mock, patch

import pytest
from ok.device.DeviceManager import CHILD_SESSION, DeviceManager

from src.config import GAME_EXE, GAME_HWND_CLASS, _windows_interaction, config, game_key_option, launch_option
from src.core.game_locator import DEFAULT_GOOGLE_PLAY_URI, calculate_pc_exe_path
from src.interaction import PPInteraction


def test_every_registered_task_is_importable():
    for module_name, class_name in config["onetime_tasks"] + config["trigger_tasks"]:
        module = importlib.import_module(module_name)
        assert hasattr(module, class_name), f"{module_name} 里没有 {class_name}"


def test_game_window_and_child_session_contract():
    win = config["windows"]
    assert win["exe"] == [GAME_EXE]
    assert win["hwnd_class"] == GAME_HWND_CLASS
    assert win["calculate_pc_exe_path"] is calculate_pc_exe_path
    # 关闭 StartController 直起客户端，由首位前置任务 LauncherTask 按渠道通过启动器合法拉起
    assert win["start_exe"] is False
    assert config["onetime_tasks"][0] == ["src.tasks.LauncherTask", "LauncherTask"]
    assert launch_option in config["global_configs"]
    assert launch_option.default_config["Launch Mode"] == "Auto Detect"
    assert launch_option.default_config["Google Play URI"] == DEFAULT_GOOGLE_PLAY_URI
    assert launch_option.default_config["Launch Wait Timeout (sec)"] == 180
    assert win["capture_method"][0] == "WGC"
    assert config["supported_resolution"]["ratio"] == "16:9"
    assert config["gui"]["type"] == "qt"

    child_cfg = config["child_session"]
    assert child_cfg["resolution"] == (1920, 1080)
    assert child_cfg["nick"]


def test_template_and_paths_exist():
    assert os.path.isfile(config["gui_icon"])
    assert config["template_matching"]["template_folder"] == os.path.join("assets", "templates")
    with open(config["template_matching"]["coco_feature_json"], encoding="utf-8") as f:
        coco = json.load(f)
    assert {"images", "annotations", "categories"} <= coco.keys()


def test_game_keys_preserve_legacy_bindings():
    defaults = game_key_option.default_config
    for legacy_key in (
        "Forward",
        "Left",
        "Backward",
        "Right",
        "Sprint",
        "Primary Action",
        "Chat",
        "Interact",
        "Vault",
        "Backpack",
        "Map",
        "Loomi Footprints",
        "Event Center",
        "Portable Food",
        "Quick Stow Tool",
        "Tool Ring",
        "Phone",
    ):
        assert legacy_key in defaults


def test_registered_tasks_groups_custom_tabs_and_assets():
    """验证完整任务注册、四大彩色分类、MaaPetit 风格自定义页签与视觉/模型资产就位。"""
    onetime_names = {cls_name for _, cls_name in config["onetime_tasks"]}
    expected_onetime = {
        "LauncherTask",
        "DailyTask",
        "ClaimMailTask",
        "ClaimEventsTask",
        "ClaimFootprintsTask",
        "ClaimEncyclopediaTask",
        "ClaimBazaarDailyTask",
        "RedeemCodesTask",
        "FishingTask",
        "CoastalFishingTask",
        "BazaarBridgeFishingTask",
        "AutoCookTask",
        "AutoNavigateTask",
        "NeighbourChatTask",
        "CloseGameTask",
    }
    assert expected_onetime <= onetime_names

    trigger_names = {cls_name for _, cls_name in config["trigger_tasks"]}
    assert {"ResidentAssistTask", "AutoDialogTask"} <= trigger_names

    assert set(config["task_category_colors"].keys()) >= {"Game Control", "Daily Claims", "Auto Fishing", "Life & Navigation"}
    custom_tabs = config.get("custom_tabs") or []
    tab_classes = {cls_name for _, cls_name in custom_tabs}
    assert tab_classes == {"QuickAssistTab", "FishingReportTab"}
    for mod_name, cls_name in custom_tabs:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, cls_name)

    assert any(opt.name == "Resident Assist Policy" for opt in config["global_configs"])

    # 验证视觉小图、ONNX 模型、图集与内置兑换码资产完整就位
    for rel_path in (
        "assets/models/fish/fish_det.onnx",
        "assets/models/coastal/coastal_seg.onnx",
        "assets/models/coastal/reticle_cls.onnx",
        "assets/data/bazaar_bridge_atlas.npz",
        "assets/data/redeem_codes.json",
    ):
        assert os.path.isfile(rel_path), f"缺少资产文件: {rel_path}"


def test_start_mcp_entry_importable():
    module = importlib.import_module("start_mcp")
    assert callable(module.main)


@pytest.mark.parametrize(
    ("in_child", "saved_capture", "saved_interaction", "expected_capture", "expected_class"),
    [
        (False, "WGC", "PPInteraction", "WGC", "PPInteraction"),
        (False, CHILD_SESSION, CHILD_SESSION, CHILD_SESSION, "ChildSessionInteraction"),
        (True, CHILD_SESSION, CHILD_SESSION, "WGC", "PynputInteraction"),
        (True, "WGC", "PPInteraction", "WGC", "PynputInteraction"),
    ],
)
def test_device_manager_exposes_child_session_and_desktop_modes(
    in_child, saved_capture, saved_interaction, expected_capture, expected_class,
):
    """验证三种运行模式的实际后端选择和子会话内临时配置。"""
    settings = {"preferred": "pc", "capture": saved_capture, "interaction": saved_interaction}
    with (
        patch("ok.child_session.win_api.in_child_session", return_value=(in_child, "test")),
        patch("ok.device.DeviceManager.Config", return_value=settings),
        patch("ok.device.DeviceManager.HwndWindow"),
        patch("ok.device.DeviceManager.Handler"),
    ):
        windows = {**config["windows"], "interaction": _windows_interaction()}
        manager = DeviceManager({**config, "windows": windows}, exit_event=Mock())

    manager.device_dict = {"pc": {"device": "windows"}}
    assert manager.in_child_session is in_child
    assert manager.win_interaction_class.__name__ == expected_class
    assert manager.get_preferred_capture() == expected_capture
    assert (CHILD_SESSION in manager.available_capture_methods({"device": "windows"})) is not in_child
    assert settings == {"preferred": "pc", "capture": saved_capture, "interaction": saved_interaction}
    if not in_child:
        assert windows["interaction"] == [PPInteraction]
