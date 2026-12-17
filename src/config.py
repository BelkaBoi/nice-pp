"""ok-pp 的 ok-script 声明式全局配置。

集中管理游戏目标、启动方式（Google Play / 官方启动器 / 直接启动）、三模式后台运行、
自动路径发现、模板 Split 流水线、OCR 与任务注册；``main.py`` / ``start_mcp.py`` 共用此配置。
"""

import os

from ok import ConfigOption
from ok.child_session import win_api

from src.core.game_locator import DEFAULT_GOOGLE_PLAY_URI, calculate_pc_exe_path
from src.interaction import PPInteraction

# 与 Git tag、pyproject.toml 的 version 保持一致，供界面与问题反馈识别发布版本
version = "0.1.4"

GAME_EXE = "PetitPlanet.exe"
GAME_HWND_CLASS = "UnityWndClass"
REPO_URL = "https://github.com/BelkaBoi/nice-pp"


def _windows_interaction() -> list[type[PPInteraction] | str]:
    """仅向运行在 ChildSession 内的进程声明 Pynput，维持宿主的交互约束。"""
    in_child_session, _ = win_api.in_child_session()
    return ["Pynput"] if in_child_session else [PPInteraction]


game_key_option = ConfigOption(
    "Game Keys",
    {
        # 原有键名保持稳定以兼容历史用户配置
        "Interact": "f",
        "Vault": "space",
        "Backpack": "e",
        "Map": "m",
        "Loomi Footprints": "l",
        "Event Center": "f2",
        "Portable Food": "z",
        "Quick Stow Tool": "r",
        "Tool Ring": "tab",
        "Phone": "esc",
        # 补充《星布谷地》官方固定 PC 快捷键
        "Star Bay": "x",
        "Camera": "c",
        "Memo": "j",
        "Emote": "q",
        "Life Guide": "g",
        "Starsea Voyage": "f3",
        "Show Cursor": "alt",
        "Slow Walk": "lctrl",
        "Forward": "w",
        "Left": "a",
        "Backward": "s",
        "Right": "d",
        "Sprint": "lshift",
        "Primary Action": "left",
        "Chat": "enter",
    },
    description="Keep these in sync with the game's Settings -> Controls; update them too if you changed keybinds",
)

assist_filter_option = ConfigOption(
    "Resident Assist Policy",
    {
        "Auto-Dialogue Advance Key": "Follow Interact Key (Default F)",
        "Auto-Dialogue Choice Strategy": "Auto-select first option (Recommended)",
        "Avoid Neighbor & Function Menus": True,
        "Dialogue Choice Exclusion Keywords": "",
        "Standard Pickup ([F] Pick up)": True,
        "Harvest Mature Crops ([F] Harvest)": False,
        "Pick Up Snowballs ([F] Pick Up Snowball)": False,
        "Auto-Pickup Extra Trigger Keywords (Whitelist)": "",
        "Auto-Pickup Exclusion Keywords (Blacklist)": "",
    },
    description="Controls the Auto-Dialogue and Auto-Pickup advance key, choice protection, and allow/block lists for Resident Assist",
    config_description={
        "Auto-Dialogue Advance Key": "Key used to advance Auto-Dialogue; follows the game Interact key (F) by default, or choose Left Mouse Button or Space",
        "Auto-Dialogue Choice Strategy": "How to handle branch choices: auto-select first option, only single option, or pause",
        "Avoid Neighbor & Function Menus": "When enabled, pauses on gift, outfit, shop, teleport, and food confirmation menus for manual selection",
        "Dialogue Choice Exclusion Keywords": "Custom dialogue choice blacklist (comma/slash/space separated); pauses auto-clicking when any keyword matches",
        "Standard Pickup ([F] Pick up)": "Automatically picks up ground drops without clicking snowballs or starting conversations",
        "Harvest Mature Crops ([F] Harvest)": "Presses F to harvest mature crops when the Harvest prompt appears",
        "Pick Up Snowballs ([F] Pick Up Snowball)": "Automatically picks up snowballs when the Pick Up Snowball prompt appears (off by default to avoid filling the backpack)",
        "Auto-Pickup Extra Trigger Keywords (Whitelist)": "Extra prompt keywords that should trigger Interact (comma/space separated, substring match supported)",
        "Auto-Pickup Exclusion Keywords (Blacklist)": "Prompt keywords that must never trigger automatic interaction (takes priority over the whitelist)",
    },
    config_type={
        "Auto-Dialogue Advance Key": {
            "type": "drop_down",
            "options": ["Follow Interact Key (Default F)", "Left Mouse Button", "Space", "F"],
        },
        "Auto-Dialogue Choice Strategy": {
            "type": "drop_down",
            "options": ["Auto-select first option (Recommended)", "Auto-select only when a single option appears", "Pause when choices appear"],
        },
        "Dialogue Choice Exclusion Keywords": {"type": "line_edit"},
        "Auto-Pickup Extra Trigger Keywords (Whitelist)": {"type": "line_edit"},
        "Auto-Pickup Exclusion Keywords (Blacklist)": {"type": "line_edit"},
    },
)

launch_option = ConfigOption(
    "Launch Mode",
    {
        "Launch Mode": "Auto Detect",
        "Google Play URI": DEFAULT_GOOGLE_PLAY_URI,
        "Launch Wait Timeout (sec)": 180,
    },
    description="Controls whether the game is launched through Google Play Games and the Petit Planet official launcher",
    config_description={
        "Launch Mode": "Detects the channel from Windows installation records. Google Play builds use the registered URI first; other builds prefer the official launcher. Choose manually if detection is inaccurate",
        "Google Play URI": "Google Play Games on PC launch URI (usually no changes needed)",
        "Launch Wait Timeout (sec)": "Maximum wait for the launcher and game window (extended automatically during updates)",
    },
    config_type={
        "Launch Mode": {
            "type": "drop_down",
            "options": ["Auto Detect", "Google Play Launcher", "Official Launcher", "Launch Client Directly"],
        },
    },
)

config = {
    "debug": False,
    "use_gui": True,
    "gui": {
        "type": "qt",
    },
    "custom_tasks": True,
    "config_folder": "configs",
    "screenshots_folder": "screenshots",
    "gui_title": "nice-pp",
    "game_name": "Petit Planet",
    "gui_icon": "icons/icon.png",
    "log_file": "logs/ok-pp.log",
    "error_log_file": "logs/ok-pp_error.log",
    "version": version,
    "global_configs": [game_key_option, launch_option, assist_filter_option],
    "my_app": ["src.globals", "Globals"],
    "start_timeout": 180,
    "wait_until_settle_time": 0.2,
    "ocr": {
        "lib": "onnxocr",
        "auto_simplify": True,
        "params": {"use_openvino": True},
    },
    "windows": {
        "exe": [GAME_EXE],
        "hwnd_class": GAME_HWND_CLASS,
        "calculate_pc_exe_path": calculate_pc_exe_path,
        # 关闭 StartController 直起 PetitPlanet.exe，交由 LauncherTask 按渠道通过启动器合法拉起
        "start_exe": False,
        # 框架只在应用声明可用时选择 Pynput。宿主控 ChildSession 由框架配对远程代理。
        "interaction": _windows_interaction(),
        # WGC 后台被遮挡可稳定截满 16:9 画面，失败时回退 BitBlt_RenderFull
        "capture_method": ["WGC", "BitBlt_RenderFull"],
        "check_hdr": False,
        "force_no_hdr": False,
        "require_bg": True,
    },
    # 启用 ok-script 原生 Windows ChildSession 隔离后台运行（Pro/Enterprise/Education 可选）
    "child_session": {
        "resolution": (1920, 1080),
        "nick": "Petit Planet (Child Session)",
    },
    "window_size": {
        "width": 1200,
        "height": 800,
        "min_width": 600,
        "min_height": 450,
    },
    "supported_resolution": {
        "ratio": "16:9",
        "min_size": (1280, 720),
        "resize_to": [(2560, 1440), (1920, 1080), (1600, 900), (1280, 720)],
    },
    "template_matching": {
        # 优先采用 ok-script 3.x Split 拆分模板目录，并向下兼容已有 COCO 元数据
        "template_folder": os.path.join("assets", "templates"),
        "coco_feature_json": os.path.join("assets", "coco_annotations.json"),
        "default_horizontal_variance": 0.002,
        "default_vertical_variance": 0.002,
        "default_threshold": 0.8,
    },
    "links": {
        "default": {
            "github": REPO_URL,
            "faq": f"{REPO_URL}#readme",
        }
    },
    "about": (
        "<p style='color:red;'><strong>This software is free and open source, for personal learning and automation research only; commercial use is prohibited.</strong></p>"
        "<p>It interacts only through screen recognition and standard mouse/keyboard messages; it does not read memory, modify game files, or inject into processes.</p>"
    ),
    "task_category_colors": {
        "Game Control": "#2E8558",
        "Daily Claims": "#D4942A",
        "Auto Fishing": "#2A8C94",
        "Life & Navigation": "#6D5BD0",
    },
    "custom_tabs": [
        ["src.gui.quick_assist_tab", "QuickAssistTab"],
        ["src.gui.fishing_report_tab", "FishingReportTab"],
    ],
    "onetime_tasks": [
        ["src.tasks.LauncherTask", "LauncherTask"],
        ["src.tasks.DailyTask", "DailyTask"],
        ["src.tasks.ClaimTasks", "ClaimMailTask"],
        ["src.tasks.ClaimTasks", "ClaimEventsTask"],
        ["src.tasks.ClaimTasks", "ClaimFootprintsTask"],
        ["src.tasks.ClaimTasks", "ClaimEncyclopediaTask"],
        ["src.tasks.ClaimTasks", "ClaimBazaarDailyTask"],
        ["src.tasks.ClaimTasks", "RedeemCodesTask"],
        ["src.tasks.FishingTask", "FishingTask"],
        ["src.tasks.CoastalFishingTask", "CoastalFishingTask"],
        ["src.tasks.BazaarBridgeFishingTask", "BazaarBridgeFishingTask"],
        ["src.tasks.AutoCookTask", "AutoCookTask"],
        ["src.tasks.AutoNavigateTask", "AutoNavigateTask"],
        ["src.tasks.NeighbourChatTask", "NeighbourChatTask"],
        ["src.tasks.CloseGameTask", "CloseGameTask"],
        ["ok", "DiagnosisTask"],
        ["src.tasks.LauncherTask", "EnterGameTask"],
    ],
    "trigger_tasks": [
        ["src.tasks.ResidentAssistTask", "ResidentAssistTask"],
        ["src.tasks.AutoDialogTask", "AutoDialogTask"],
    ],
}
