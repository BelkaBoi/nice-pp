"""启动器全自动拉起与接管任务。

面向 Google Play Games on PC 与官方启动器分包渠道，替代直接启动 ``PetitPlanet.exe``：
1. 若游戏窗口已在运行，直接绑定捕获并同步 UI 连接状态；
2. 否则按全局「启动方式」配置自动识别渠道，通过 ``googleplaygames://`` 协议或官方启动器唤起 ``HYP.exe``；
3. 使用独立 ``PrintWindow`` 后台截取启动器画面并调用 OCR 识别右下角「开始游戏 / 更新 / 运行中」，
   直接向 CEF 渲染子窗口发送零抢焦后台点击（全程不劫持 ``DeviceManager``，杜绝启动器退出引发 ``Game Exited`` 误报）；
4. 待 ``PetitPlanet.exe`` 主窗口稳定后，通过标准设备刷新绑定游戏捕获并通知界面点亮已连接状态；
5. 若启用「启动后自动进入游戏」，经统一后台接口自动推进标题进入、处理安全弹窗与热更新顺延，
   以多角落大世界 HUD 模板确认进游完成，并在断连或暂停恢复异常时快速中止或自动重启拉起。
"""

from __future__ import annotations

import os
import re
from typing import Any, NoReturn

import psutil
import pywintypes
import win32con
import win32gui
import win32process
from ok import TaskDisabledException, communicate, og
from ok.child_session.protocol import AgentError
from ok.child_session.win_api import current_session_id
from ok.util.process import execute
from qfluentwidgets import FluentIcon

from src.config import GAME_EXE, GAME_HWND_CLASS, launch_option
from src.core.game_locator import LAUNCHER_WINDOW_EXES, resolve_launch_target
from src.core.google_play_sessions import GooglePlaySessionError, prepare_google_play_session
from src.interaction.window import capture_window_client_bgr, click_window_bg, per_monitor_dpi
from src.tasks.BasePPTask import BasePPTask

# 启动器右下角主操作按钮识别规则（按运行中 -> 更新 -> 开始的优先级判定）
_RUNNING_RE = re.compile(r"(运行中|運行中|running|in\s*progress|already\s+running)", re.IGNORECASE)
_UPDATE_RE = re.compile(
    r"(更新|update|下载|下載|download|获取游戏|獲取遊戲|get\s*game|installing|patching)",
    re.IGNORECASE,
)
_START_RE = re.compile(
    r"(开始游戏|開始遊戲|启动游戏|啟動遊戲|start\s*game|^start$|launch|\bplay\b|enter\s*game)",
    re.IGNORECASE,
)
_LAUNCHER_TITLE_RE = re.compile(r"(petit\s*planet|星布谷地|hoyoplay|米哈游启动器)", re.IGNORECASE)
# HoYoPlay 在未提升权限时弹出 UAC-подобный consent（consent.exe, Secure Desktop），
# 此时主窗口不出现，脚本应明确提示用户确认而不是默默等待。
_CONSENT_TITLE_RE = re.compile(r"(requesting your permission|user account control|是否允许.*更改|授权|权限)", re.IGNORECASE)

_MIN_USABLE_WINDOW_SIZE = (640, 360)
# 子会话内 HoYoPlay 启动器可能以较小尺寸/较长加载出现，放宽窗口尺寸门槛并后台轮询。
_CHILD_LAUNCHER_MIN_WIDTH = 320
# 子会话内启动器窗口连续取不到画面（WGC 抓帧失败）或 OCR 长时间无果时，按默认位置补位点击。
_CHILD_LAUNCHER_BLIND_CLICK_AFTER_S = 8.0
_GAME_WINDOW_STABLE_SECONDS = 3.0
_START_CLICK_COOLDOWN_S = 10.0
_UPDATE_CLICK_COOLDOWN_S = 15.0
_UPDATE_MAX_EXTENSION_S = 900.0
_REFRESH_RETRY_INTERVAL_S = 2.0
_ENTER_CLICK_COOLDOWN_S = 3.0
_POPUP_CLICK_COOLDOWN_S = 2.5
_GAME_DISCONNECT_ABORT_SECONDS = 3.0
_WORLD_HUD_STREAK_REQUIRED = 2
_WORLD_HUD_THRESHOLD = 0.78

WORLD_HUD_FEATURES: tuple[str, ...] = (
    "hud_bag_icon",
    "hud_camera_icon",
    "hud_guide_icon",
)

# 游戏内阶段文本识别规则（按阻断提示 -> 热更新 -> 标题进入 -> 弹窗确认顺序判定）
_INGAME_GP_EXIT_RE = re.compile(r"(即将退出游戏|从\s*google\s*play\s*games\s*打开)", re.IGNORECASE)
_INGAME_LOGIN_BLOCKED_RE = re.compile(
    r"(扫码登录|掃碼登錄|请先登录|請先登錄|手机号登录|手機號登錄|邮箱登录|郵箱登錄|账号密码|帳號密碼|"
    r"验证码|驗證碼|安全验证|安全驗證|人机验证|人機驗證|captcha|verify\s*you\s*are\s*human|scan.*qr|"
    r"sign\s*in|log\s*in|login|phone\s*number|email\s*(?:address|login)?|verification\s*code|"
    r"security\s*verification|qr\s*code)",
    re.IGNORECASE,
)
_INGAME_UPDATING_RE = re.compile(
    r"(下载资源|下載資源|正在下载|正在下載|文件下载|文件下載|下载中|下載中|热更新|熱更新|资源更新|資源更新|"
    r"更新中|资源校验|資源校驗|校验资源|校驗資源|文件校验|文件校驗|校验中|校驗中|解压中|解壓中|文件解压|文件解壓|"
    r"编译着色器|編譯著色器|downloading|updating|verifying|extracting|compiling\s*shaders?|"
    r"checking\s*(?:resources|files)|installing|patching|\bupdate\b)",
    re.IGNORECASE,
)
_INGAME_ENTER_RE = re.compile(
    r"^(?:开始游戏|開始遊戲|进入游戏|進入遊戲|点击进入|點擊進入|点击任意位置进入|點擊任意位置進入|"
    r"tap\s*to\s*(?:enter|start)|start\s*game|enter\s*game|click\s*to\s*enter|"
    r"(?:tap|click|press)\s*anywhere(?:\s*to\s*(?:enter|start))?|touch\s*to\s*(?:enter|start))$",
    re.IGNORECASE,
)
_INGAME_DANGEROUS_CONTEXT_RE = re.compile(
    r"(退出|注销|註銷|登出|删除|刪除|放弃|放棄|离开|離開|解除绑定|解除綁定|其他设备|其他設備|顶号|頂號|"
    r"\bexit\b|\bquit\b|\blogout\b|\bsign\s*out\b|\bdelete\b|\bunbind\b|"
    r"\bcancel\b|logged\s*in\s*elsewhere|\bother\s+device\b)",
    re.IGNORECASE,
)
_INGAME_POPUP_CONFIRM_RE = re.compile(
    r"^(?:确定|確定|确认|確認|领取|領取|全部领取|全部領取|我知道了|知道了|跳过|跳過|重试|重試|"
    r"重新连接|重新連接|ok|confirm|claim|claim\s*all|skip|retry|got\s*it|continue|accept|reconnect|close)$",
    re.IGNORECASE,
)


def _clean_ingame_text(text: str) -> str:
    return re.sub(r"[\s·•●◦▪◆✦]+", " ", (text or "").strip()).strip()


def is_dangerous_ingame_context(text: str) -> bool:
    """判定游戏内弹窗文本是否包含退出、注销、删除或顶号等高风险语义。"""
    cleaned = _clean_ingame_text(text)
    return bool(cleaned and _INGAME_DANGEROUS_CONTEXT_RE.search(cleaned))


def classify_ingame_text(text: str) -> str | None:
    """将游戏内画面 OCR 文本分类为进游状态动作，屏蔽含危险退出/取消词的误点文本。"""
    cleaned = _clean_ingame_text(text)
    if not cleaned:
        return None
    if _INGAME_GP_EXIT_RE.search(cleaned):
        return "google_play_exit"
    if _INGAME_LOGIN_BLOCKED_RE.search(cleaned):
        return "login_required"
    if _INGAME_UPDATING_RE.search(cleaned):
        return "updating"
    if _INGAME_ENTER_RE.match(cleaned):
        return "enter"
    if not _INGAME_DANGEROUS_CONTEXT_RE.search(cleaned) and _INGAME_POPUP_CONFIRM_RE.match(cleaned):
        return "popup_confirm"
    return None


def classify_launcher_button(text: str) -> str | None:
    """将启动器右下角 OCR 识别文本分类为 ``running`` / ``update`` / ``start`` 或 ``None``。"""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return None
    if _RUNNING_RE.search(cleaned):
        return "running"
    if _UPDATE_RE.search(cleaned):
        return "update"
    if _START_RE.search(cleaned):
        return "start"
    return None


def _get_client_size(hwnd: int) -> tuple[int, int]:
    try:
        with per_monitor_dpi():
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
        return max(0, int(right - left)), max(0, int(bottom - top))
    except pywintypes.error:
        return 0, 0


def _find_matching_window(
    exe_names: tuple[str, ...] | list[str],
    *,
    hwnd_class: str | None = None,
    title_pattern: re.Pattern[str] | None = None,
    min_size: tuple[int, int] = _MIN_USABLE_WINDOW_SIZE,
    require_visible: bool = True,
) -> dict[str, Any] | None:
    """枚举满足进程名、类名/标题与最小客户区尺寸要求的顶层窗口。"""
    exe_set = {str(name).casefold() for name in exe_names if name}
    if not exe_set:
        return None

    pid_map: dict[int, str] = {}
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = proc.info.get("name") or ""
            if pname.casefold() in exe_set:
                pid_map[int(proc.info["pid"])] = pname
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not pid_map:
        return None

    candidates: list[tuple[bool, int, dict[str, Any]]] = []

    def _visit(hwnd: int, _lparam: int) -> bool:
        try:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowEnabled(hwnd):
                return True
            visible = bool(win32gui.IsWindowVisible(hwnd))
            if require_visible and not visible:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = pid_map.get(int(pid))
            if not proc_name:
                return True
            cls_name = win32gui.GetClassName(hwnd) or ""
            if hwnd_class and cls_name != hwnd_class:
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            if title_pattern and not title_pattern.search(title):
                return True
            iconic = bool(win32gui.IsIconic(hwnd))
            w, h = _get_client_size(hwnd)
            if not iconic and (w < min_size[0] or h < min_size[1]):
                return True
            candidates.append(
                (
                    not iconic,
                    w * h,
                    {
                        "hwnd": int(hwnd),
                        "pid": int(pid),
                        "process": proc_name,
                        "hwnd_class": cls_name,
                        "title": title,
                        "width": w,
                        "height": h,
                        "iconic": iconic,
                    },
                )
            )
        except pywintypes.error:
            return True
        return True

    try:
        win32gui.EnumWindows(_visit, 0)
    except (pywintypes.error, OSError):
        pass
    return max(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else None


class LauncherTask(BasePPTask):
    """通过 Google Play / 官方启动器全自动拉起并接管《星布谷地》游戏窗口。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "Launch Game"
        self.description = "Detects the launcher, starts Petit Planet, and enters the game main screen automatically"
        self.group_name = "Game Control"
        self.group_icon = FluentIcon.PLAY
        self.icon = FluentIcon.PLAY
        # 启动控制器读取该属性时，仅为尚未绑定的设备加入启动依赖。
        self.enable_after_start = True
        self.default_config.update(
            {
                "Auto Enter Game After Launch": True,
                "Enter Game Timeout (sec)": 180,
            }
        )
        self.config_description.update(
            {
                "Auto Enter Game After Launch": "Automatically clicks the title screen, handles popups, and waits to enter the open world once the window is ready",
                "Enter Game Timeout (sec)": "Maximum wait from the title screen to the game main screen (extended automatically during updates or loading)",
            }
        )

    @property
    def enable_after_start(self) -> bool:
        """已绑定的游戏不再作为其他任务的启动前置，避免打断任务所需的当前界面。"""
        return self._enable_when_unbound and not self._is_game_bound()

    @enable_after_start.setter
    def enable_after_start(self, value: bool) -> None:
        self._enable_when_unbound = value

    def _is_game_bound(self) -> bool:
        executor = getattr(self, "executor", None)
        hwnd = self._hwnd_adapter()
        return bool(executor is not None and executor.connected() and hwnd is not None and hwnd.exists)

    def post_init(self) -> None:
        super().post_init()
        self._install_preflight_guard()

    def _install_preflight_guard(self) -> None:
        """避免 Pynput/PyDirect 在游戏未启动前因 should_capture()=False 卡死在 TaskExecutor.next_frame。"""
        executor = getattr(self, "executor", None)
        if executor is None or getattr(executor, "_ok_pp_launcher_guard", False):
            return
        orig_next_frame = getattr(executor, "next_frame", None)
        can_capture = getattr(executor, "can_capture", None)
        if not callable(orig_next_frame) or not callable(can_capture):
            return

        def _guarded_next_frame(*args, **kwargs):
            if getattr(executor, "current_task", None) is self and not can_capture():
                return None
            return orig_next_frame(*args, **kwargs)

        executor.next_frame = _guarded_next_frame
        executor._ok_pp_launcher_guard = True

    # ==================== 窗口探测与等待辅助 ====================

    def _find_game_window(self) -> dict[str, Any] | None:
        return _find_matching_window([GAME_EXE], hwnd_class=GAME_HWND_CLASS)

    def _find_launcher_window(self) -> dict[str, Any] | None:
        return _find_matching_window(
            LAUNCHER_WINDOW_EXES,
            title_pattern=_LAUNCHER_TITLE_RE,
            require_visible=True,
        )

    def _launch_target_from_config(self) -> tuple[str, str | None, float]:
        cfg = self.get_global_config(launch_option) or {}
        mode = cfg.get("Launch Mode") or launch_option.default_config["Launch Mode"]
        custom_uri = cfg.get("Google Play URI") or launch_option.default_config["Google Play URI"]
        timeout = float(cfg.get("Launch Wait Timeout (sec)") or launch_option.default_config["Launch Wait Timeout (sec)"])
        resolved_mode, target = resolve_launch_target(mode, custom_uri=custom_uri)
        return resolved_mode, target, max(30.0, timeout)

    def _recover_oversized_window(self) -> None:
        """在 1080p 屏幕或子会话下自动适配超出屏幕边界的带边框游戏窗口，避免触发 pos_invalid 暂停。"""
        dm = self._device_manager()
        hwnd_win = getattr(dm, "hwnd_window", None)
        if hwnd_win is None or getattr(hwnd_win, "is_child_session", False):
            return
        hwnd = int(getattr(hwnd_win, "hwnd", 0) or 0)
        if not hwnd or getattr(hwnd_win, "pos_valid", True):
            return
        try:
            if win32gui.IsIconic(hwnd):
                return
        except pywintypes.error:
            return
        executor = getattr(self, "executor", None)
        resize_to = ((getattr(executor, "config", None) or {}).get("supported_resolution") or {}).get("resize_to")
        if not resize_to or not callable(getattr(hwnd_win, "try_resize_to", None)):
            return
        if hwnd_win.try_resize_to(resize_to):
            self.log_info(
                f"Game window exceeds screen bounds; automatically fitted to {getattr(hwnd_win, 'width', 0)}x{getattr(hwnd_win, 'height', 0)}"
            )
            if getattr(executor, "paused", False) and callable(getattr(executor, "start", None)):
                executor.start()

    def _pause_aware_wait(self, seconds: float) -> None:
        """在游戏尚未绑定时执行暂停与取消感知的轻量等待。

        不经 ``TaskExecutor.sleep()``，避免 Pynput/PyDirect 在游戏窗口出现前因
        ``should_capture() == False`` 陷入阻塞。
        """
        remaining = max(0.0, float(seconds))
        if remaining <= 0:
            self._recover_oversized_window()
            return
        executor = getattr(self, "executor", None)
        check_enabled = getattr(executor, "check_enabled", None)
        exit_event = getattr(executor, "exit_event", None)
        deadline = self.active_time() + remaining
        while self.active_time() < deadline:
            self._recover_oversized_window()
            if callable(check_enabled):
                check_enabled()
            step = min(0.1, max(0.01, deadline - self.active_time()))
            if exit_event is not None and callable(getattr(exit_event, "wait", None)):
                if exit_event.wait(step):
                    return
            else:
                self.sleep(step)
                return
        self._recover_oversized_window()

    def _abort_task(self, stage: str, message: str, *, cause: BaseException | None = None) -> NoReturn:
        """记录明确错误日志与界面阶段信息后再中止任务，避免 TaskExecutor 吞掉失败原因。"""
        self.info_set("Current Phase", stage)
        log_err = getattr(self, "log_error", None)
        if callable(log_err):
            log_err(message)
        else:
            self.log_info(message)
        if cause is not None:
            raise TaskDisabledException(message) from cause
        raise TaskDisabledException(message)

    # ==================== 主执行流程 ====================

    def run(self) -> bool:
        succeeded = False
        try:
            for attempt in range(2):
                if self._run_once():
                    succeeded = True
                    return True
                if attempt == 0:
                    self.log_info("Game window or child session disconnected after pause/resume; restarting the launch flow")
            self._abort_task("Game disconnected", "Game window is still disconnected after relaunching Petit Planet; check the launcher or child session state")
        finally:
            if not succeeded:
                # 启动过程中追加的任务同样依赖游戏就绪；锁外禁用，避免重入队列锁。
                with self.executor.lock:
                    dependents = tuple(task for task in self.executor.onetime_task_queue if task is not self)
                for task in dependents:
                    task.disable()

    def _run_once(self) -> bool:
        dm = self._device_manager()
        # 模式 A（宿主控 ChildSession）：经子会话 Agent 全自动完成启动器/游戏拉起与接管
        if dm is not None and callable(getattr(dm, "uses_child_session", None)) and dm.uses_child_session():
            return self._run_child_session_host(dm)

        # 已运行快路径：游戏窗口已存在时直接绑定并刷新连接状态，不重新唤起启动器
        if self._find_game_window() is not None:
            self.log_info("Petit Planet is already running; binding the game window directly")
            self._attach_game_capture(timeout=20.0, require_stable=False)
            return True

        resolved_mode, target, timeout = self._launch_target_from_config()
        if not target:
            self._abort_task(
                "Launch target not found",
                "Could not find the Petit Planet client or launcher automatically; open the game once manually or configure Launch Mode",
            )

        self.info_set("Launch Mode", resolved_mode)
        self.log_info(f"Starting game launch (mode={resolved_mode})")
        if resolved_mode == "google_play":
            self._prepare_google_play_session(current_session_id())
        if not execute(target):
            self._abort_task(
                "Failed to start launcher",
                f"Cannot execute launch target (mode={resolved_mode}); check the game and launcher installation",
            )

        if resolved_mode == "direct":
            self._attach_game_capture(timeout=timeout, require_stable=True)
            return self._maybe_enter_game()

        # 启动器模式（google_play / launcher）：独立后台截帧识别并点击「开始游戏」
        launcher_win = self._wait_for_launcher_or_game(timeout=min(90.0, timeout))
        if launcher_win is not None:
            self._drive_launcher_to_start_game(launcher_win, timeout=timeout)

        self._attach_game_capture(timeout=timeout, require_stable=True)
        return self._maybe_enter_game()

    def _prepare_google_play_session(self, target_session: int) -> None:
        """避免协议请求被其他会话仍存活的 Google Play 用户后端接走。"""
        self.info_set("Current Phase", "Checking Google Play session usage")
        try:
            closed = prepare_google_play_session(
                target_session,
                lambda condition: self.wait_until(
                    condition, time_out=5.0, settle_time=0, raise_if_not_found=False
                ),
            )
        except GooglePlaySessionError as exc:
            self._abort_task("Google Play session conflict", str(exc), cause=exc)
        if closed:
            self.log_info(f"Closed {closed} idle Google Play user backends in other sessions; system services remain running")

    def _wait_for_launcher_or_game(self, *, timeout: float) -> dict[str, Any] | None:
        """等待星布谷地启动器窗口出现；若游戏窗口提前直接出现则返回 ``None``。"""
        self.info_set("Current Phase", "Waiting for launcher window")
        for _ in self.loop(time_out=timeout, yield_frame=False, raise_if_time_out=False, interval=0.0):
            if self._find_game_window() is not None:
                return None
            launcher_win = self._find_launcher_window()
            if launcher_win is not None:
                if launcher_win.get("iconic"):
                    win32gui.ShowWindow(launcher_win["hwnd"], win32con.SW_RESTORE)
                    self._pause_aware_wait(0.5)
                    launcher_win = self._find_launcher_window() or launcher_win
                self.log_info(
                    f"Launcher window found: process={launcher_win['process']} "
                    f"class={launcher_win['hwnd_class']} size={launcher_win['width']}x{launcher_win['height']}"
                )
                return launcher_win
            self._pause_aware_wait(0.5)
        self._abort_task(
            "Launcher wait timed out",
            "Timed out waiting for the Petit Planet launcher window; check that Google Play Games or the launcher opened normally",
        )

    def _drive_launcher_to_start_game(self, launcher_win: dict[str, Any], *, timeout: float) -> None:
        """独立抓取启动器画面，通过 OCR 识别并后台点击「开始游戏 / 更新」。

        全程不改写 ``DeviceManager`` 捕获目标，避免启动器点击后自动关闭时被
        ``HwndWindow`` 监控误判为 ``Game Exited``。
        """
        self.info_set("Current Phase", "Driving launcher and clicking Start Game")

        last_click_at = {"start": -float("inf"), "update": -float("inf")}
        start_at = self.active_time()
        deadline = start_at + timeout
        max_deadline = start_at + max(timeout, _UPDATE_MAX_EXTENSION_S)
        cur_launcher = launcher_win

        while self.active_time() < deadline:
            if self._find_game_window() is not None:
                self.log_info("Petit Planet game window detected")
                return

            top_hwnd = int(cur_launcher.get("hwnd") or 0)
            frame = capture_window_client_bgr(top_hwnd) if top_hwnd else None
            if frame is None:
                refreshed = self._find_launcher_window()
                if refreshed is not None:
                    cur_launcher = refreshed
                self._pause_aware_wait(0.5)
                continue

            # 右下角主按钮区域（覆盖「开始游戏」「更新游戏」「运行中」等主动作胶囊按钮）
            ocr_boxes = (
                self.ocr(
                    x=0.65,
                    y=0.76,
                    to_x=0.96,
                    to_y=0.97,
                    frame=frame,
                    name="launcher_action_roi",
                    log=False,
                )
                or []
            )

            matched_action: tuple[str, Any] | None = None
            for box in ocr_boxes:
                action = classify_launcher_button(getattr(box, "name", ""))
                if action is not None:
                    matched_action = (action, box)
                    break

            now = self.active_time()
            if matched_action is None:
                self._pause_aware_wait(0.6)
                continue

            action, box = matched_action
            self.info_set("Launcher Button", action)
            if action == "running":
                self.log_info("Launcher shows the game is running; waiting for the game main window")
                self._pause_aware_wait(1.0)
                continue

            if action == "update":
                # 更新期间动态顺延超时，避免下载资源时误报超时
                deadline = min(max_deadline, max(deadline, now + 60.0))
                if now - last_click_at["update"] >= _UPDATE_CLICK_COOLDOWN_S:
                    self.log_info(f"Launcher needs an update; clicking button in background: {getattr(box, 'name', '')}")
                    self._click_launcher_box(cur_launcher, box, frame_shape=frame.shape[:2])
                    last_click_at["update"] = now
                self._pause_aware_wait(1.0)
                continue

            if action == "start" and now - last_click_at["start"] >= _START_CLICK_COOLDOWN_S:
                self.log_info(f"Recognized launcher button '{getattr(box, 'name', '')}'; clicking in background")
                self._click_launcher_box(cur_launcher, box, frame_shape=frame.shape[:2])
                last_click_at["start"] = now
                self._pause_aware_wait(1.0)
                continue

            self._pause_aware_wait(0.6)

        self._abort_task("Launcher wait timed out", "Timed out waiting for the launcher to start Petit Planet; check login or update prompts in the launcher")

    def _click_launcher_box(
        self,
        launcher_win: dict[str, Any],
        box: Any,
        *,
        frame_shape: tuple[int, int] | None = None,
    ) -> None:
        """将识别框中心映射回启动器客户区坐标，发送纯后台点击（自动路由 CEF 渲染子窗口）。"""
        top_hwnd = int(launcher_win.get("hwnd") or 0)
        if not top_hwnd:
            return
        cx, cy = self._box_center_in_client(top_hwnd, box, frame_shape=frame_shape)
        click_window_bg(top_hwnd, cx, cy)

    def _box_center_in_client(
        self,
        top_hwnd: int,
        box: Any,
        *,
        frame_shape: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        """将抓帧坐标系下的识别框中心换算到目标顶层窗口客户区物理像素坐标。"""
        if callable(getattr(box, "center", None)):
            bx, by = box.center()
        else:
            bx = float(getattr(box, "x", 0)) + float(getattr(box, "width", 0)) * 0.5
            by = float(getattr(box, "y", 0)) + float(getattr(box, "height", 0)) * 0.5
        cw, ch = _get_client_size(top_hwnd)
        fh, fw = frame_shape if frame_shape is not None else (0, 0)
        if cw > 0 and ch > 0 and fw > 0 and fh > 0 and (cw != fw or ch != fh):
            return round(bx * cw / fw), round(by * ch / fh)
        return round(bx), round(by)

    def _needs_capture_upgrade(self, dm: Any) -> bool:
        """检查游戏冷启动前是否曾因窗口不存在从 WGC 临时回退到 BitBlt，若是则需升回 WGC。"""
        preferred_cap = dm.get_preferred_capture() if callable(getattr(dm, "get_preferred_capture", None)) else None
        if preferred_cap != "WGC":
            return False
        cur_method = getattr(dm, "capture_method", None)
        return cur_method is not None and type(cur_method).__name__ != "WindowsGraphicsCaptureMethod"

    def _sync_connected_device_ui(self, dm: Any, game_win: dict[str, Any]) -> None:
        """将已就绪的游戏连接状态与分辨率同步回写到 DeviceManager 并通知 UI 顶栏刷新。"""
        preferred = dm.get_preferred_device() if callable(getattr(dm, "get_preferred_device", None)) else None
        hwnd_win = getattr(dm, "hwnd_window", None)
        width = int(game_win.get("width", 0) or getattr(hwnd_win, "width", 0))
        height = int(game_win.get("height", 0) or getattr(hwnd_win, "height", 0))
        if isinstance(preferred, dict):
            preferred["connected"] = True
            if width > 0 and height > 0:
                preferred["width"] = width
                preferred["height"] = height
                preferred["resolution"] = f"{width}x{height}"
        communicate.adb_devices.emit(True)

    def _verify_game_capture(self, *, timeout: float = 20.0) -> dict[str, int]:
        """首帧与连接均就绪后才校验尺寸，避免把无画面当作分辨率为零。"""
        self.info_set("Current Phase", "Waiting for first game frame")
        disconnected_since: float | None = None
        for _ in self.loop(time_out=timeout, yield_frame=False, raise_if_time_out=False):
            # 直接取当前后端的新帧，避免 next_frame 在 should_capture 为 False 时阻塞于 sleep。
            frame = self.executor.method.get_frame()
            self.executor.check_enabled()
            if not self._is_game_window_alive() or not self.executor.connected():
                now = self.active_time()
                if disconnected_since is None:
                    disconnected_since = now
                elif now - disconnected_since >= _GAME_DISCONNECT_ABORT_SECONDS:
                    self._abort_task("Game disconnected", "Game window or child session disconnected; restart the game")
                self._pause_aware_wait(0.3)
                continue
            disconnected_since = None
            if frame is None or frame.shape[0] <= 0 or frame.shape[1] <= 0:
                self._pause_aware_wait(0.3)
                continue

            supported = self.executor.config.get("supported_resolution", {})
            # 复用同一有效帧，且读取显式布尔结果，不依赖仅弹告警的 check_resolution 返回值。
            valid, resolution = self.executor.check_frame_and_resolution(
                supported.get("ratio"), supported.get("min_size"), frame=frame
            )
            if not valid:
                self._abort_task("Resolution error", f"Game resolution does not meet requirements: {resolution}")
            if not self._is_game_window_alive() or not self.executor.connected():
                self._abort_task("Game disconnected", "Game window or child session disconnected; restart the game")
            return {"width": frame.shape[1], "height": frame.shape[0]}

        self._abort_task("Capture failed", "No valid game frame captured; check the game window or child session capture state")

    def _attach_game_capture(self, *, timeout: float, require_stable: bool) -> None:
        """等待游戏主窗口稳定，通过标准设备刷新绑定 ``PetitPlanet.exe`` 并刷新 UI 连接状态。"""
        dm = self._device_manager()
        if dm is None:
            self._abort_task("Binding failed", "DeviceManager is not ready; cannot bind the game window")

        self.info_set("Current Phase", "Waiting for game main window")
        self._recover_oversized_window()
        stable_size: tuple[int, int] | None = None
        stable_since: float | None = None
        game_win: dict[str, Any] | None = None
        for _ in self.loop(time_out=timeout, yield_frame=False, raise_if_time_out=False, interval=0.0):
            game_win = self._find_game_window()
            if game_win is None or game_win.get("iconic"):
                stable_size = None
                stable_since = None
                self._pause_aware_wait(0.3)
                continue
            cur_size = (game_win["width"], game_win["height"])
            if not require_stable:
                break
            now = self.active_time()
            if cur_size != stable_size:
                stable_size = cur_size
                stable_since = now
            elif stable_since is not None and now - stable_since >= _GAME_WINDOW_STABLE_SECONDS:
                break
            self._pause_aware_wait(0.3)
        else:
            self._abort_task("Waiting for game timed out", "Timed out waiting for the Petit Planet game window")

        # 游戏启动前若曾从 WGC 临时回退到 BitBlt，在窗口稳定后触发一次标准刷新升回 WGC
        if self._needs_capture_upgrade(dm):
            dm.do_refresh(True)
            self._pause_aware_wait(0.3)

        # 走标准单路径 do_refresh，避免与 RefreshAdb 线程并发互踩导致 device['connected'] 滞留 False
        last_refresh_at = -float("inf")
        for _ in self.loop(time_out=20.0, yield_frame=False, raise_if_time_out=False, interval=0.0):
            if self.executor.connected():
                break
            now = self.active_time()
            if now - last_refresh_at >= _REFRESH_RETRY_INTERVAL_S:
                dm.do_refresh(True)
                last_refresh_at = now
            self._pause_aware_wait(0.25)
        else:
            self._abort_task("Binding failed", "Failed to bind Petit Planet game window capture; check permissions or window state")

        if self.runtime_mode == "child_session_internal":
            hwnd_win = getattr(dm, "hwnd_window", None)
            if hwnd_win is not None and callable(getattr(hwnd_win, "bring_to_front", None)):
                hwnd_win.bring_to_front()

        start_controller = getattr(getattr(og, "app", None), "start_controller", None)
        if start_controller is not None and hasattr(start_controller, "resize_to_requested_size"):
            start_controller.resize_to_requested_size()

        self._sync_connected_device_ui(dm, self._verify_game_capture())
        self.info_set("Current Phase", "Game Ready")
        self.log_info("Petit Planet game window bound and ready")

    # ==================== 模式 A：宿主控 ChildSession 全自动接管 ====================

    @staticmethod
    def _agent_game_window_spec() -> dict[str, Any]:
        return {"exe": [GAME_EXE], "hwnd_class": GAME_HWND_CLASS, "title": None}

    @staticmethod
    def _agent_launcher_window_spec() -> dict[str, Any]:
        # 子会话 Agent 的 GameWindow 按“标题子串”精确匹配；HoYoPlay 窗口标题常为
        # “HoYoPlay”或本地化文案，不含 “Petit Planet”，因此仅按启动器进程名匹配。
        return {"exe": list(LAUNCHER_WINDOW_EXES), "hwnd_class": None, "title": None}

    @staticmethod
    def _agent_has_game_window(client: Any) -> bool:
        try:
            windows = (client.call("top_windows") or {}).get("windows") or []
        except AgentError:
            return False
        for win in windows:
            if win.get("class") == GAME_HWND_CLASS and "petitplanet" in str(win.get("title") or "").casefold():
                return True
        return False

    @staticmethod
    def _agent_has_consent_dialog(client: Any) -> bool:
        """返回子会话中是否存在 HoYoPlay 的权限提升（consent）对话框。"""
        try:
            windows = (client.call("top_windows") or {}).get("windows") or []
        except AgentError:
            return False
        for win in windows:
            cls = str(win.get("class") or "")
            title = str(win.get("title") or "")
            if "consent" in cls.casefold() or _CONSENT_TITLE_RE.search(title):
                return True
        return False

    def _run_child_session_host(self, dm: Any) -> bool:
        """在宿主控 ChildSession 模式下，经子会话 Agent 自动完成协议/启动器点击与游戏绑定。"""
        resolved_mode, target, timeout = self._launch_target_from_config()
        client = dm.child_session_client()
        if client.try_call("ping") is None:
            self.info_set("Current Phase", "Connecting to child session agent")
            communicate.child_session_connect.emit()
            exit_event = getattr(getattr(self, "executor", None), "exit_event", None)
            if not client.wait_until_reachable(timeout, exit_event):
                self._abort_task("Child session not ready", "Child session agent is not ready; start it in the Child Session tab and complete login first")

        game_spec = self._agent_game_window_spec()
        try:
            client.call("configure", window=game_spec)
            info = client.call("window_info")
        except AgentError as exc:
            self._abort_task("Child session communication failed", f"Failed to communicate with child session agent: {exc}", cause=exc)

        if info.get("exists"):
            self.log_info("Petit Planet is already running in the child session; binding the game window directly")
            self._attach_child_session_game(dm, client, timeout=20.0, require_stable=False)
            return True

        if not target:
            self._abort_task(
                "Launch target not found",
                "Could not find the Petit Planet client or launcher automatically; check the installation or configure Launch Mode",
            )

        self.info_set("Launch Mode", resolved_mode)
        self.log_info(f"Launching game in child session (mode={resolved_mode})")
        if resolved_mode == "google_play":
            try:
                target_session = client.call("ping")["session"]
            except AgentError as exc:
                self._abort_task("Child session communication failed", f"Failed to read child session ID: {exc}", cause=exc)
            self._prepare_google_play_session(target_session)
        launch_kwargs: dict[str, Any] = {"path": target, "args": ""}
        if "://" not in target:
            launch_kwargs["cwd"] = os.path.dirname(target)
        try:
            client.call("launch", **launch_kwargs)
        except AgentError as exc:
            self._abort_task("Failed to start launcher", f"Failed to execute launch target in child session: {exc}", cause=exc)

        if resolved_mode in ("google_play", "launcher"):
            self._drive_child_session_launcher(client, timeout=timeout)

        self._attach_child_session_game(dm, client, timeout=timeout, require_stable=True)
        return self._maybe_enter_game()

    def _click_child_launcher_default(self, client: Any, info: dict[str, Any]) -> None:
        """在子会话启动器无画面/OCR 无果时，按 HoYoPlay 右下角主动作按钮典型位置补位点击。"""
        cw = int(info.get("width") or 0)
        ch = int(info.get("height") or 0)
        if cw <= 0 or ch <= 0:
            return
        cx = round(cw * 0.80)
        cy = round(ch * 0.88)
        self.log_info(
            "Child session launcher capture unavailable or OCR found no action button; "
            f"clicking default Start Game position ({cx}, {cy})"
        )
        client.try_call("front")
        client.try_call("click", x=cx, y=cy, key="left", down_time=0.05)

    def _drive_child_session_launcher(self, client: Any, *, timeout: float) -> None:
        """在子会话中临时追踪启动器窗口，通过 OCR 与子会话内真实点击完成「开始游戏 / 更新」。

        HoYoPlay 在未提升权限时会先弹出 consent（UAC 风格，窗口在 Secure Desktop），
        直到用户确认前主窗口不会出现。这里检测此类窗口并向用户提示，而不是静默超时；
        同时为启动器窗口使用更宽松的尺寸阈值，并在长时间 OCR 无果时按默认按钮位置补位点击。
        """
        game_spec = self._agent_game_window_spec()
        consent_logged_at: float | None = None
        try:
            client.call("configure", window=self._agent_launcher_window_spec())
            self.info_set("Current Phase", "Waiting for child session launcher window")
            launcher_ready = False
            agent_lost_since: float | None = None
            for _ in self.loop(time_out=min(90.0, timeout), yield_frame=False, raise_if_time_out=False, interval=0.0):
                if self._agent_has_game_window(client):
                    return
                raw_info = client.try_call("window_info")
                if raw_info is None:
                    now = self.active_time()
                    if agent_lost_since is None:
                        agent_lost_since = now
                    elif now - agent_lost_since >= _GAME_DISCONNECT_ABORT_SECONDS and client.try_call("ping") is None:
                        self._abort_task("Child session disconnected", "Child session agent disconnected; start the child session and retry")
                    self._pause_aware_wait(0.5)
                    continue
                agent_lost_since = None
                info = raw_info or {}
                if info.get("exists") and int(info.get("width") or 0) >= _CHILD_LAUNCHER_MIN_WIDTH:
                    launcher_ready = True
                    self.log_info(
                        f"Child session launcher window found: size={info.get('width')}x{info.get('height')}"
                    )
                    break
                now = self.active_time()
                if (
                    consent_logged_at is None or now - consent_logged_at >= 30.0
                ) and self._agent_has_consent_dialog(client):
                    consent_logged_at = now
                    self.log_info(
                        "HoYoPlay is waiting for permission elevation in the child session; "
                        "please confirm the consent dialog so the launcher window can open."
                    )
                self._pause_aware_wait(0.5)
            if not launcher_ready:
                self._abort_task("Launcher wait timed out", "Timed out waiting for the child session launcher window; check Google Play Games or launcher status")

            self.info_set("Current Phase", "Driving child session launcher and clicking Start Game")
            last_click_at = {"start": -float("inf"), "update": -float("inf")}
            clicked_start = False
            agent_lost_since = None
            ocr_stall_since: float | None = None
            frame_missing_since: float | None = None
            start_at = self.active_time()
            deadline = start_at + timeout
            max_deadline = start_at + max(timeout, _UPDATE_MAX_EXTENSION_S)

            while self.active_time() < deadline:
                if self._agent_has_game_window(client):
                    self.log_info("Petit Planet game window detected in the child session")
                    return

                raw_info = client.try_call("window_info")
                if raw_info is None:
                    now = self.active_time()
                    if agent_lost_since is None:
                        agent_lost_since = now
                    elif now - agent_lost_since >= _GAME_DISCONNECT_ABORT_SECONDS and client.try_call("ping") is None:
                        self._abort_task("Child session disconnected", "Child session agent disconnected; start the child session and retry")
                    self._pause_aware_wait(0.5)
                    continue
                agent_lost_since = None
                info = raw_info or {}
                if not info.get("exists"):
                    if clicked_start:
                        self.log_info("Child session launcher minimized; waiting for the game main window")
                        return
                    self._pause_aware_wait(0.5)
                    continue

                try:
                    frame = client.frame()
                except AgentError:
                    frame = None
                if frame is None:
                    # 启动器窗口存在但抓不到画面（WGC 对 CEF 窗口可能失败）：别无限等帧，
                    # 超过阈值后按窗口客户区默认位置补位点击一次「开始游戏」。
                    now = self.active_time()
                    if frame_missing_since is None:
                        frame_missing_since = now
                    elif not clicked_start and now - frame_missing_since >= _CHILD_LAUNCHER_BLIND_CLICK_AFTER_S:
                        frame_missing_since = now
                        self._click_child_launcher_default(client, info)
                        last_click_at["start"] = now
                        clicked_start = True
                    self._pause_aware_wait(0.5)
                    continue
                frame_missing_since = None

                ocr_boxes = (
                    self.ocr(
                        x=0.65,
                        y=0.76,
                        to_x=0.96,
                        to_y=0.97,
                        frame=frame,
                        name="launcher_action_roi",
                        log=False,
                    )
                    or []
                )
                matched_action: tuple[str, Any] | None = None
                for box in ocr_boxes:
                    action = classify_launcher_button(getattr(box, "name", ""))
                    if action is not None:
                        matched_action = (action, box)
                        break

                now = self.active_time()
                if matched_action is None:
                    # 长时间 OCR 无果：按 HoYoPlay 右下角主动作按钮典型位置补位点击一次，
                    # 避免旋转动画/文字样式差异导致 OCR 永远识别不到「开始游戏」。
                    if clicked_start:
                        self._pause_aware_wait(0.6)
                        continue
                    if ocr_stall_since is None:
                        ocr_stall_since = now
                    elif now - ocr_stall_since >= 12.0:
                        ocr_stall_since = now
                        self._click_child_launcher_default(client, info)
                        last_click_at["start"] = now
                        clicked_start = True
                    self._pause_aware_wait(0.6)
                    continue

                action, box = matched_action
                self.info_set("Launcher Button", action)
                if action == "running":
                    self._pause_aware_wait(1.0)
                    continue

                cw = int(info.get("width") or frame.shape[1])
                ch = int(info.get("height") or frame.shape[0])
                fh, fw = frame.shape[:2]
                if callable(getattr(box, "center", None)):
                    bx, by = box.center()
                else:
                    bx = box.x + box.width * 0.5
                    by = box.y + box.height * 0.5
                cx = round(bx * cw / fw) if fw > 0 else round(bx)
                cy = round(by * ch / fh) if fh > 0 else round(by)

                if action == "update":
                    deadline = min(max_deadline, max(deadline, now + 60.0))
                    if now - last_click_at["update"] >= _UPDATE_CLICK_COOLDOWN_S:
                        self.log_info(f"Child session launcher needs an update; clicking button: {getattr(box, 'name', '')}")
                        client.try_call("front")
                        client.try_call("click", x=cx, y=cy, key="left", down_time=0.05)
                        last_click_at["update"] = now
                    self._pause_aware_wait(1.0)
                    continue

                if action == "start" and now - last_click_at["start"] >= _START_CLICK_COOLDOWN_S:
                    self.log_info(f"Recognized child session launcher button '{getattr(box, 'name', '')}'; clicking ({cx}, {cy})")
                    client.try_call("front")
                    client.try_call("click", x=cx, y=cy, key="left", down_time=0.05)
                    last_click_at["start"] = now
                    clicked_start = True
                    self._pause_aware_wait(1.0)
                    continue

                self._pause_aware_wait(0.6)

            self._abort_task("Launcher wait timed out", "Timed out waiting for the child session launcher to start Petit Planet")
        finally:
            # 无论成功或失败，始终把子会话 Agent 恢复追踪游戏主窗口
            client.try_call("configure", window=game_spec)

    def _attach_child_session_game(self, dm: Any, client: Any, *, timeout: float, require_stable: bool) -> None:
        """等待子会话内游戏主窗口稳定，刷新宿主连接并确保游戏在子会话内置前。"""
        self.info_set("Current Phase", "Waiting for game main window in child session")
        stable_size: tuple[int, int] | None = None
        stable_since: float | None = None
        agent_lost_since: float | None = None
        for _ in self.loop(time_out=timeout, yield_frame=False, raise_if_time_out=False, interval=0.0):
            raw_info = client.try_call("window_info")
            if raw_info is None:
                stable_size = None
                stable_since = None
                now = self.active_time()
                if agent_lost_since is None:
                    agent_lost_since = now
                elif now - agent_lost_since >= _GAME_DISCONNECT_ABORT_SECONDS and client.try_call("ping") is None:
                    self._abort_task("Child session disconnected", "Child session agent disconnected; start the child session and retry")
                self._pause_aware_wait(0.3)
                continue
            agent_lost_since = None
            info = raw_info or {}
            w, h = int(info.get("width") or 0), int(info.get("height") or 0)
            if not info.get("exists") or w < _MIN_USABLE_WINDOW_SIZE[0] or h < _MIN_USABLE_WINDOW_SIZE[1]:
                stable_size = None
                stable_since = None
                self._pause_aware_wait(0.3)
                continue
            if not require_stable:
                break
            now = self.active_time()
            if (w, h) != stable_size:
                stable_size = (w, h)
                stable_since = now
            elif stable_since is not None and now - stable_since >= _GAME_WINDOW_STABLE_SECONDS:
                break
            self._pause_aware_wait(0.3)
        else:
            self._abort_task("Waiting for game timed out", "Timed out waiting for the Petit Planet game window in the child session")

        last_refresh_at = -float("inf")
        for _ in self.loop(time_out=20.0, yield_frame=False, raise_if_time_out=False, interval=0.0):
            hwnd_win = getattr(dm, "hwnd_window", None)
            if hwnd_win is not None and callable(getattr(hwnd_win, "do_update_window_size", None)):
                hwnd_win.do_update_window_size()
            if self.executor.connected():
                break
            now = self.active_time()
            if now - last_refresh_at >= _REFRESH_RETRY_INTERVAL_S:
                dm.do_refresh(True)
                last_refresh_at = now
            self._pause_aware_wait(0.25)
        else:
            self._abort_task("Binding failed", "Failed to bind Petit Planet game capture in the child session")

        client.try_call("front")
        if self.runtime_mode == "child_session_internal":
            hwnd_win = getattr(dm, "hwnd_window", None)
            if hwnd_win is not None and callable(getattr(hwnd_win, "bring_to_front", None)):
                hwnd_win.bring_to_front()

        self._sync_connected_device_ui(dm, self._verify_game_capture())
        self.info_set("Current Phase", "Game Ready")
        self.log_info("Petit Planet game window in the child session bound and ready")

    # ==================== 启动后自动进入游戏大世界 ====================

    def _enter_game_timeout(self) -> float:
        cfg = getattr(self, "config", None) or {}
        try:
            timeout = float(cfg.get("Enter Game Timeout (sec)", 180) or 180)
        except (TypeError, ValueError):
            timeout = 180.0
        return max(30.0, timeout)

    def _maybe_enter_game(self) -> bool:
        cfg = getattr(self, "config", None) or {}
        if not cfg.get("Auto Enter Game After Launch", True):
            return True
        entry = self.get_task_by_class(EnterGameTask)
        executor = self.executor
        executor.check_enabled()
        entry.entry_timeout = self._enter_game_timeout()
        entry.info_clear()
        with executor.lock:
            entry.dependent_tasks = tuple(task for task in executor.onetime_task_queue if task is not entry)
            entry._enabled = True
            if entry in executor.onetime_task_queue:
                executor.onetime_task_queue.remove(entry)
            executor.onetime_task_queue.insert(0, entry)
        communicate.task.emit(entry)
        self.info_set("Current Phase", "Game bound; auto-enter scheduled")
        return True

    def _is_game_window_alive(self) -> bool:
        """检查目标游戏窗口（或子会话内游戏窗口）当前是否仍存活，避免断连后死等进游超时。"""
        dm = self._device_manager()
        if dm is not None and callable(getattr(dm, "uses_child_session", None)) and dm.uses_child_session():
            client = dm.child_session_client()
            info = client.try_call("window_info") if client is not None else None
            return bool(isinstance(info, dict) and info.get("exists"))
        return self._find_game_window() is not None

    def _is_in_game_world(self, frame: Any = None) -> bool:
        """通过多个独立角落的常驻大世界 HUD 模板特征判定当前是否已进入游戏主世界。"""
        if frame is None:
            frame = self.next_frame()
        if frame is None:
            return False
        hits = 0
        for feature_name in WORLD_HUD_FEATURES:
            if self.find_one(feature_name, frame=frame, threshold=_WORLD_HUD_THRESHOLD) is not None:
                hits += 1
                if hits >= 2:
                    return True
        return False

    def _enter_game(self, *, timeout: float) -> bool:
        """经统一 BasePPTask 后台接口推进标题画面、弹窗与加载，直至稳定进入大世界 HUD。

        返回 ``True`` 表示已进入大世界；若在暂停恢复后发现游戏窗口已断开则返回 ``False``，
        交由上层重新执行拉起流程。未暂停期间持续断连则直接抛出 ``TaskDisabledException`` 结束任务。
        """
        self.info_set("Current Phase", "Waiting to enter game")
        start_at = self.active_time()
        deadline = start_at + max(1.0, float(timeout))
        max_deadline = start_at + max(float(timeout), _UPDATE_MAX_EXTENSION_S)
        world_streak = 0
        disconnected_since: float | None = None
        seen_pause_start = getattr(getattr(self, "executor", None), "pause_start", None)
        seen_task_paused_total = float(getattr(self, "_active_time_paused_total", 0.0))
        last_click_at = {"enter": -float("inf"), "popup_confirm": -float("inf")}

        for frame in self.loop(time_out=max_deadline - start_at, yield_frame=True, raise_if_time_out=False):
            now = self.active_time()
            if now >= deadline:
                break
            cur_pause_start = getattr(getattr(self, "executor", None), "pause_start", None)
            cur_task_paused_total = float(getattr(self, "_active_time_paused_total", 0.0))
            resumed_from_pause = (
                (cur_pause_start is not None and cur_pause_start != seen_pause_start)
                or cur_task_paused_total != seen_task_paused_total
            )
            if frame is None:
                alive = self._is_game_window_alive()
                now = self.active_time()
                if alive:
                    disconnected_since = None
                    if resumed_from_pause:
                        seen_pause_start = cur_pause_start
                        seen_task_paused_total = cur_task_paused_total
                    # 不经 TaskExecutor.sleep()，避免 Pynput/PyDirect 在失焦或断连时死等 should_capture()
                    self._pause_aware_wait(0.3)
                    continue
                if resumed_from_pause:
                    self.info_set("Current Phase", "Game disconnected; preparing to restart")
                    return False
                if disconnected_since is None:
                    disconnected_since = now
                elif now - disconnected_since >= _GAME_DISCONNECT_ABORT_SECONDS:
                    self._abort_task("Game disconnected", "Petit Planet game window or child session disconnected; click Launch Game again")
                self._pause_aware_wait(0.3)
                continue

            disconnected_since = None
            if resumed_from_pause:
                seen_pause_start = cur_pause_start
                seen_task_paused_total = cur_task_paused_total

            if self._is_in_game_world(frame):
                world_streak += 1
                if world_streak >= _WORLD_HUD_STREAK_REQUIRED:
                    self.info_set("Current Phase", "Entered Game")
                    self.log_info("Successfully entered the Petit Planet open world")
                    return True
                self.sleep(0.35)
                continue

            world_streak = 0

            # 1. 先检查中央至底部状态栏区域的阻断提示、热更新（如 y≈0.88~0.93「文件下载中」）与高风险弹窗上下文
            popup_boxes = (
                self.ocr(0.18, 0.22, 0.82, 0.95, frame=frame, name="ingame_popup_roi", log=False) or []
            )
            confirm_box: Any = None
            updating_detected = False
            dangerous_context = False
            for box in popup_boxes:
                text = getattr(box, "name", "")
                action = classify_ingame_text(text)
                if action == "google_play_exit":
                    self._abort_task(
                        "Channel Check Prompt",
                        "Google Play direct-launch exit prompt detected; ensure Launch Mode is set to Google Play Launcher or Auto Detect",
                    )
                if action == "login_required":
                    self._abort_task("Manual Login Required", "Account login or human verification screen detected; complete login manually and retry")
                if action == "updating":
                    updating_detected = True
                elif is_dangerous_ingame_context(text):
                    dangerous_context = True
                elif action == "popup_confirm" and confirm_box is None:
                    confirm_box = box

            if updating_detected:
                deadline = min(max_deadline, max(deadline, now + 60.0))
                self.info_set("Current Phase", "Updating in-game resources")
                self.sleep(1.0)
                continue

            if dangerous_context:
                self.info_set("Current Phase", "Risk popup detected; waiting to handle")
                self.sleep(0.8)
                continue

            # 2. 底部中央标题/开门进入区域（覆盖「开始游戏」→「进入游戏」两段式流程）
            enter_boxes = (
                self.ocr(0.30, 0.72, 0.70, 0.92, frame=frame, name="ingame_enter_roi", log=False) or []
            )
            clicked = False
            for box in enter_boxes:
                if classify_ingame_text(getattr(box, "name", "")) == "enter":
                    if now - last_click_at["enter"] >= _ENTER_CLICK_COOLDOWN_S:
                        self.log_info(f"Recognized enter-game entry '{getattr(box, 'name', '')}'; clicking in background")
                        self.click_box(box, down_time=0.05, after_sleep=0.5)
                        last_click_at["enter"] = now
                    else:
                        self.sleep(0.4)
                    clicked = True
                    break
            if clicked:
                continue

            if confirm_box is not None and now - last_click_at["popup_confirm"] >= _POPUP_CLICK_COOLDOWN_S:
                self.log_info(f"Recognized in-game popup button '{getattr(confirm_box, 'name', '')}'; clicking in background")
                self.click_box(confirm_box, down_time=0.05, after_sleep=0.5)
                last_click_at["popup_confirm"] = now
                continue

            self.sleep(0.5)

        self._abort_task("Enter game timed out", "Timed out waiting to enter the Petit Planet main screen; check game loading or login state")


class EnterGameTask(LauncherTask):
    """独立执行进游依赖，避免启动绑定任务被登录、更新或 HUD 识别长期占用。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "Enter Game"
        self.description = "Enters the open world from the title screen; can be scheduled automatically by Launch Game after starting the game"
        self.enable_after_start = False
        self.default_config.pop("Auto Enter Game After Launch")
        self.config_description.pop("Auto Enter Game After Launch")
        self.entry_timeout: float | None = None
        self.dependent_tasks: tuple[BasePPTask, ...] = ()

    def run(self) -> bool:
        succeeded = False
        try:
            if not self._enter_game(timeout=self.entry_timeout or self._enter_game_timeout()):
                self._abort_task("Game disconnected", "Game disconnected while entering; restart the game")
            succeeded = True
            return True
        finally:
            if not succeeded:
                # 启动依赖失败或取消时，不能让原队列在错误界面继续点击。
                for task in self.dependent_tasks:
                    task.disable()
            self.entry_timeout = None
            self.dependent_tasks = ()
