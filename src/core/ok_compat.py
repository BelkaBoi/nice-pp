"""ok-script 3.0.26 运行期兼容补丁模块。

在不修改第三方虚拟环境源码的前提下，集中兜底已定位的上游框架问题：
1. ChildSessionWindow.info：消除子会话断开时 RunBar 在 Qt 主线程触发的 2 秒同步 TCP 阻塞卡顿；
2. ChildSession 自启守护与稳定性：挂载增强版 StartupAppsLogonGuard（Run + Startup 目录 + 第三方登录计划任务 + 崩溃自愈）、
   RDP 硬件 GPU 策略及 RdpView 残留握手态自动重建；
3. MainWindow 窗口几何：修复最大化状态被 bring_to_front / 双击托盘还原并塌缩至最小尺寸（600x450），
   并将窗口几何保存改为 Qt 主线程防抖定时器；
4. ConnectionPopover 布局：修复切换截图方式后 OptionCard 垂直压扁，并支持矮窗口内平滑滚动；
5. F9 热键与执行器停机：修复按 F9 仅挂起不停止单次任务且未释放按住键鼠（导致角色继续移动或再按 F9 误恢复）的问题。

所有补丁均具备幂等保护；待上游 ok-script 合入对应修复并升级后可按项安全移除。
"""

from __future__ import annotations

import atexit
import os
import threading
import time
import winreg
from contextlib import suppress
from pathlib import Path
from typing import Any

import pywintypes
from comtypes import COMError
from ok import Logger

from src.core.startup_guard import StartupAppsLogonGuard, restore_pending_startup_guard

logger = Logger.get_logger(__name__)

_PATCHED_FLAG = "_ok_pp_compat_patched"
_CHILD_INFO_FAIL_BACKOFF_S = 2.5
_RDP_TERMINAL_SERVICES_POLICY = r"SOFTWARE\Policies\Microsoft\Windows NT\Terminal Services"
_startup_guard_restored = False
_rdp_gpu_policy_attempted = False


def _is_patched(target: Any) -> bool:
    """仅检查目标类/模块自身 __dict__，避免子类继承父类标记导致跳过补丁。"""
    return bool(getattr(target, "__dict__", {}).get(_PATCHED_FLAG, False))


class _FaultTolerantStartupGuard(StartupAppsLogonGuard):
    """为 ChildSessionTab 提供的容错包装：守护自身异常仅记录告警，绝不阻塞子会话连接。"""

    def __init__(self, *args: Any, **kwargs: Any):
        try:
            super().__init__(*args, **kwargs)
        except Exception:
            timer = getattr(self, "_timer", None)
            if timer is not None:
                timer.cancel()
            atexit.unregister(self.restore)
            # 若初始化在写入部分注册表/计划任务后才失败，尽力清理半途备份
            try:
                restore_kwargs: dict[str, Any] = {}
                if hasattr(self, "_backup_path"):
                    restore_kwargs["backup_path"] = self._backup_path
                if hasattr(self, "_backup_hive"):
                    restore_kwargs["backup_hive"] = self._backup_hive
                if hasattr(self, "_reg"):
                    restore_kwargs["reg_module"] = self._reg
                if hasattr(self, "_task_store"):
                    restore_kwargs["task_store"] = self._task_store
                if restore_kwargs:
                    restore_pending_startup_guard(**restore_kwargs)
            except (OSError, pywintypes.com_error):
                logger.exception("Failed to clean up incomplete startup guard backup; keeping it for recovery next time")
            self._lock = getattr(self, "_lock", None) or threading.Lock()
            self._restored = True
            self._timer = None
            logger.exception("Child session startup guard initialization failed; skipped gracefully (does not affect child session launch)")


def _enable_rdp_hardware_gpu_policy() -> None:
    """尽力启用 Windows RDP 会话硬件 GPU 枚举策略（需管理员权限，失败静默忽略）。"""
    global _rdp_gpu_policy_attempted
    _rdp_gpu_policy_attempted = True
    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_LOCAL_MACHINE,
            _RDP_TERMINAL_SERVICES_POLICY,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            winreg.SetValueEx(key, "bEnumerateHWBeforeSW", 0, winreg.REG_DWORD, 1)
    except OSError as exc:
        logger.debug(f"Failed to write RDP hardware GPU policy (normal without administrator rights): {exc}")


def _patch_child_session_window_nonblocking() -> bool:
    """消除子会话断开时 ChildSessionWindow.info 在 Qt 主线程或持锁期间阻塞于同步 TCP。"""
    from ok.child_session.protocol import AgentError
    from ok.device.capture_methods import child_session as cs_mod

    cls = cs_mod.ChildSessionWindow
    if _is_patched(cls):
        return False

    orig_stop = getattr(cls, "stop", None)

    def _ensure_compat_state_locked(self: Any) -> None:
        if not hasattr(self, "_ok_pp_fail_until"):
            self._ok_pp_fail_until = 0.0
        if not hasattr(self, "_ok_pp_bg_refreshing"):
            self._ok_pp_bg_refreshing = False
        if not hasattr(self, "_ok_pp_cache_gen"):
            self._ok_pp_cache_gen = 0

    def _fetch_and_store(self: Any) -> dict[str, Any]:
        with self._lock:
            _ensure_compat_state_locked(self)
            req_gen = int(self._ok_pp_cache_gen)

        # 网络调用必须在锁外执行，避免代理断开时 2 秒 TCP 超时卡死同时读取缓存的 GUI 主线程
        failed = False
        try:
            fresh = self.client.call("window_info")
            data = dict(fresh) if isinstance(fresh, dict) else {}
        except AgentError as exc:
            logger.debug(f"child session window_info failed: {exc}")
            data = {}
            failed = True
        now = time.monotonic()
        with self._lock:
            _ensure_compat_state_locked(self)
            # 若请求飞行期间已触发 clear_cache() / stop()，丢弃陈旧响应防止写回过期 exists=True
            if int(self._ok_pp_cache_gen) != req_gen:
                return dict(self._info)
            self._info = data
            self._info_time = now
            self._ok_pp_fail_until = (now + _CHILD_INFO_FAIL_BACKOFF_S) if failed else 0.0
            return dict(self._info)

    def _async_probe_worker(self: Any) -> None:
        try:
            _fetch_and_store(self)
        finally:
            with self._lock:
                self._ok_pp_bg_refreshing = False

    def _nonblocking_info(self: Any, refresh: bool = False) -> dict[str, Any]:
        ttl = float(getattr(cs_mod, "INFO_TTL", 1.0))
        now = time.monotonic()
        should_spawn_bg = False

        with self._lock:
            _ensure_compat_state_locked(self)
            cached = dict(self._info)
            age = now - float(self._info_time)
            in_backoff = now < float(self._ok_pp_fail_until) and not self._info

            if not refresh and (age <= ttl or in_backoff):
                return cached

            if not refresh and threading.current_thread() is threading.main_thread():
                exit_event = getattr(self, "app_exit_event", None)
                exiting = bool(exit_event is not None and exit_event.is_set())
                if not self._ok_pp_bg_refreshing and not exiting:
                    self._ok_pp_bg_refreshing = True
                    should_spawn_bg = True
                result = cached
            else:
                result = None

        if should_spawn_bg:
            try:
                threading.Thread(
                    target=_async_probe_worker,
                    args=(self,),
                    name="ChildSessionInfoProbe",
                    daemon=True,
                ).start()
            except RuntimeError as exc:
                with self._lock:
                    self._ok_pp_bg_refreshing = False
                logger.debug(f"Failed to start child session async probe thread: {exc}")
            return result

        if result is not None:
            return result

        return _fetch_and_store(self)

    def _clear_cache(self: Any) -> None:
        with self._lock:
            _ensure_compat_state_locked(self)
            self._ok_pp_cache_gen = int(self._ok_pp_cache_gen) + 1
            self._info = {}
            self._info_time = 0.0
            self._ok_pp_fail_until = 0.0

    def _patched_stop(self: Any) -> None:
        _clear_cache(self)
        if callable(orig_stop):
            orig_stop(self)

    cls.info = _nonblocking_info
    cls.clear_cache = _clear_cache
    cls.stop = _patched_stop
    setattr(cls, _PATCHED_FLAG, True)
    return True


def _patch_child_session_host_and_tab(*, include_gui: bool) -> bool:
    """升级子会话自启守护、RDP 硬件 GPU 策略、ChildSessionTab 缓存清理与 RdpView 自动重建。"""
    from ok.child_session import host as cs_host
    from ok.child_session import win_api as cs_win_api

    changed = False

    if not _is_patched(cs_host):
        cs_host.StartupAppsLogonGuard = _FaultTolerantStartupGuard
        setattr(cs_host, _PATCHED_FLAG, True)
        changed = True

    if not _is_patched(cs_win_api):
        orig_enable = cs_win_api.enable

        def _patched_enable(enabled: bool = True) -> bool:
            ok_result = orig_enable(enabled)
            if ok_result and enabled:
                _enable_rdp_hardware_gpu_policy()
            return ok_result

        cs_win_api.enable = _patched_enable
        setattr(cs_win_api, _PATCHED_FLAG, True)
        changed = True

    if not include_gui:
        return changed

    # 启动期仅同步自愈一次历史崩溃遗留的自启守护备份，避免多次调用补丁入口重复访问注册表
    global _startup_guard_restored
    if not _startup_guard_restored:
        _startup_guard_restored = True
        try:
            restore_pending_startup_guard()
        except (OSError, pywintypes.com_error) as exc:
            logger.warning(f"Failed to restore leftover child session startup guard backup at startup: {exc}")

    from ok.ui.qt.child_session import child_session_tab as tab_mod
    from ok.ui.qt.child_session import rdp_view as rdp_mod

    tab_cls = tab_mod.ChildSessionTab
    if not _is_patched(tab_cls):
        orig_start_session = tab_cls.start_session
        orig_stop_session = tab_cls.stop_session
        orig_on_disconnected = tab_cls._on_disconnected
        orig_update_audio = tab_cls._update_audio

        def _clear_window_cache(tab: Any) -> None:
            dm = getattr(tab, "device_manager", None)
            hwnd_win = getattr(dm, "hwnd_window", None)
            clear_fn = getattr(hwnd_win, "clear_cache", None)
            if callable(clear_fn):
                clear_fn()

        def _patched_start_session(self: Any, *args: Any, **kwargs: Any) -> Any:
            # 对已提前开启过子会话的机器，也在首次启动子会话时尽力补齐 RDP 硬件 GPU 策略
            if not _rdp_gpu_policy_attempted:
                _enable_rdp_hardware_gpu_policy()
            return orig_start_session(self, *args, **kwargs)

        def _patched_stop_session(self: Any) -> Any:
            try:
                return orig_stop_session(self)
            finally:
                _clear_window_cache(self)

        def _patched_on_disconnected(self: Any, reason: int) -> Any:
            try:
                return orig_on_disconnected(self, reason)
            finally:
                _clear_window_cache(self)

        def _patched_update_audio(self: Any) -> None:
            # 未连接且此前已处于非静音态时，避免每 700ms 在主线程重复枚举系统全部音频会话
            connected = bool(getattr(getattr(self, "view", None), "is_connected", False))
            if not connected and getattr(self, "_ok_pp_last_audio_muted", None) is False:
                return
            desired_muted = connected and not self._audible()
            orig_update_audio(self)
            self._ok_pp_last_audio_muted = desired_muted

        tab_cls.start_session = _patched_start_session
        tab_cls.stop_session = _patched_stop_session
        tab_cls._on_disconnected = _patched_on_disconnected
        tab_cls._update_audio = _patched_update_audio
        setattr(tab_cls, _PATCHED_FLAG, True)
        changed = True

    rdp_cls = rdp_mod.RdpView
    if not _is_patched(rdp_cls):
        orig_connect = rdp_cls.connect_session

        def _destroy_rdp_control(view: Any) -> None:
            set_filter = getattr(view, "_set_app_filter", None)
            if callable(set_filter):
                try:
                    set_filter(False)
                except RuntimeError as exc:
                    logger.debug(f"Failed to remove event filter from destroyed RDP control: {exc}")
            # 销毁原生控件前必须先断开 COM 事件订阅，防止旧控件同步发出 OnDisconnected 干扰新会话启动
            event_conn = getattr(view, "_event_connection", None)
            view._event_connection = None
            if event_conn is not None:
                disconnect_fn = getattr(event_conn, "disconnect", None)
                if callable(disconnect_fn):
                    try:
                        disconnect_fn()
                    except COMError as exc:
                        logger.debug(f"Failed to disconnect RDP COM event subscription: {exc}")
            events = getattr(view, "_events", None)
            view._events = None
            if events is not None and hasattr(events, "view"):
                events.view = None
            view._session_active = False
            view.is_connected = False
            view._rdp = None
            hwnd = getattr(view, "_hwnd", None)
            view._hwnd = None
            view._parent_hwnd = None
            view._last_native_rect = None
            view._applied_region = None
            view._applied_ratio = None
            view._native_visible = False
            if hwnd:
                try:
                    rdp_mod._user32().DestroyWindow(rdp_mod.wintypes.HWND(hwnd))
                except OSError as exc:
                    logger.debug(f"Failed to destroy native RDP window: {exc}")

        def _patched_connect_session(
            self: Any,
            width: int,
            height: int,
            user_name: str | None = None,
            password: str | None = None,
        ) -> Any:
            rebuilt = False
            # Connected == 2 表示控件滞留在未完成的旧握手态，需重建 AtlAxWin 控件再连
            if self._rdp is not None and not self.is_connected:
                try:
                    if int(getattr(self._rdp, "Connected", 0)) == 2:
                        logger.info("Detected leftover RDP control handshake state; rebuilding control")
                        _destroy_rdp_control(self)
                        rebuilt = True
                except (COMError, RuntimeError):
                    _destroy_rdp_control(self)
                    rebuilt = True
            try:
                return orig_connect(self, width, height, user_name, password)
            except Exception as first_exc:
                if rebuilt:
                    raise
                logger.warning(f"RDP initial connection failed; rebuilding control and retrying once: {first_exc}")
                _destroy_rdp_control(self)
                return orig_connect(self, width, height, user_name, password)

        rdp_cls.connect_session = _patched_connect_session
        setattr(rdp_cls, _PATCHED_FLAG, True)
        changed = True

    return changed


def _patch_main_window_geometry() -> bool:
    """修复 MainWindow 最大化状态丢失、还原塌缩至最小尺寸及跨线程写配置。"""
    from ok.ui.qt import MainWindow as mw_mod
    from PySide6.QtCore import QPoint, QSize, Qt, QTimer
    from PySide6.QtGui import QGuiApplication

    cls = mw_mod.MainWindow
    if _is_patched(cls):
        return False

    def _is_maximized_state(win: Any) -> bool:
        return bool(win.isMaximized() or (win.windowState() & Qt.WindowState.WindowMaximized))

    def _target_screen_geometry(win: Any, x: int, y: int, w: int, h: int) -> Any:
        target = QGuiApplication.screenAt(QPoint(x + w // 2, y + h // 2))
        if target is None:
            target = QGuiApplication.screenAt(QPoint(x, y))
        if target is not None:
            return target.availableGeometry()
        return win.screen().availableGeometry()

    def _patched_set_window_size(self: Any, width: int, height: int, min_width: int, min_height: int) -> None:
        raw_w = self.ok_config.get("window_width")
        raw_h = self.ok_config.get("window_height")
        raw_x = self.ok_config.get("window_x")
        raw_y = self.ok_config.get("window_y")
        saved_w = int(raw_w) if raw_w is not None else -1
        saved_h = int(raw_h) if raw_h is not None else -1
        has_saved = saved_w > 0 and saved_h > 0 and raw_x is not None and raw_y is not None

        if has_saved:
            saved_x = int(raw_x)
            saved_y = int(raw_y)
            screen = _target_screen_geometry(self, saved_x, saved_y, saved_w, saved_h)
            width, height, min_width, min_height = mw_mod.fit_window_size(
                width, height, min_width, min_height, screen.width(), screen.height()
            )
            self.setMinimumSize(QSize(min_width, min_height))
            normal_w, normal_h, _, _ = mw_mod.fit_window_size(
                saved_w, saved_h, min_width, min_height, screen.width(), screen.height()
            )
            max_x = screen.left() + max(0, screen.width() - normal_w)
            max_y = screen.top() + max(0, screen.height() - normal_h)
            normal_x = max(screen.left(), min(saved_x, max_x))
            normal_y = max(screen.top(), min(saved_y, max_y))
        else:
            screen = self.screen().availableGeometry()
            width, height, min_width, min_height = mw_mod.fit_window_size(
                width, height, min_width, min_height, screen.width(), screen.height()
            )
            self.setMinimumSize(QSize(min_width, min_height))
            normal_w, normal_h = width, height
            normal_x = screen.left() + (screen.width() - normal_w) // 2
            normal_y = screen.top() + (screen.height() - normal_h) // 2

        # 无论是否以最大化启动，都必须先设定合理的 normal geometry，防止后续还原塌缩成 min_width x min_height
        self.setGeometry(normal_x, normal_y, normal_w, normal_h)
        if bool(self.ok_config.get("window_maximized")):
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        self.apply_navigation_state()

    def _patched_bring_to_front(self: Any) -> None:
        was_maximized = _is_maximized_state(self)
        if self.isMinimized():
            if was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        elif was_maximized:
            self.showMaximized()
        else:
            self.show()

        self.raise_()
        self.activateWindow()
        if self.windowHandle():
            self.windowHandle().requestActivate()

        if os.name == "nt":
            try:
                import win32con
                import win32gui

                hwnd = int(self.winId())
                # 仅最小化时才调用 ShowWindow 还原；若原为最大化态应恢复最大化，避免误取消最大化
                if win32gui.IsIconic(hwnd):
                    show_cmd = win32con.SW_SHOWMAXIMIZED if was_maximized else win32con.SW_RESTORE
                    win32gui.ShowWindow(hwnd, show_cmd)
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            except (OSError, pywintypes.error) as exc:
                logger.debug(f"bring_to_front native activation failed: {exc}")

    def _patched_on_tray_icon_activated(self: Any, reason: Any) -> None:
        from PySide6.QtWidgets import QSystemTrayIcon

        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            logger.info("main window on_tray_icon_activated Trigger")
        elif reason == QSystemTrayIcon.ActivationReason.MiddleClick:
            logger.info("main window on_tray_icon_activated MiddleClick")
        elif reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            restore_maximized = _is_maximized_state(self) or (
                not self.isVisible() and bool(self.ok_config.get("window_maximized"))
            )
            if restore_maximized:
                self.showMaximized()
            else:
                self.showNormal()
            self.raise_()
            self.activateWindow()

    def _patched_post_geometry_update(self: Any) -> None:
        if not getattr(self, "shown", False):
            return
        timer = getattr(self, "_ok_pp_geometry_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self.update_ok_config)
            self._ok_pp_geometry_timer = timer
        timer.start(1000)

    def _patched_update_ok_config(self: Any) -> None:
        if not self.isVisible() or self.isMinimized():
            return
        if _is_maximized_state(self):
            self.ok_config["window_maximized"] = True
        else:
            self.ok_config["window_maximized"] = False
            geometry = self.geometry()
            self.ok_config["window_x"] = geometry.x()
            self.ok_config["window_y"] = geometry.y()
            self.ok_config["window_width"] = geometry.width()
            self.ok_config["window_height"] = geometry.height()
        logger.info(f"Window geometry updated in ok_config {self.ok_config}")

    cls.set_window_size = _patched_set_window_size
    cls.bring_to_front = _patched_bring_to_front
    cls.on_tray_icon_activated = _patched_on_tray_icon_activated
    cls._post_geometry_update = _patched_post_geometry_update
    cls.update_ok_config = _patched_update_ok_config
    setattr(cls, _PATCHED_FLAG, True)
    return True


def _patch_connection_popover_layout() -> bool:
    """修复切换截图方式后 ConnectionPopover 选项卡片被压扁，并支持矮窗口平滑滚动。"""
    from ok.ui.qt.kit import options as opt_mod
    from ok.ui.qt.kit import popover as pop_mod
    from ok.ui.qt.shell import connection as conn_mod
    from PySide6.QtCore import QSize, Qt, QTimer
    from PySide6.QtWidgets import QFrame, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

    changed = False

    def _refresh_layout_item(widget: QWidget) -> None:
        """重建父布局中对应 QWidgetItemV2，清除 Qt6 对相同宽度的陈旧 heightForWidth 缓存。"""
        parent = widget.parentWidget()
        if parent is None:
            return
        parent_layout = parent.layout()
        if parent_layout is None or not hasattr(parent_layout, "insertWidget"):
            return
        idx = parent_layout.indexOf(widget)
        if idx < 0:
            return
        stretch = parent_layout.stretch(idx) if hasattr(parent_layout, "stretch") else 0
        parent_layout.takeAt(idx)
        parent_layout.insertWidget(idx, widget, stretch)
        parent_layout.invalidate()

    card_cls = opt_mod.OptionCard
    if not _is_patched(card_cls):
        orig_set_text = card_cls.set_text

        def _patched_set_text(self: Any, title: str, description: str | None = None) -> None:
            orig_set_text(self, title, description)
            self.updateGeometry()
            _refresh_layout_item(self)

        card_cls.set_text = _patched_set_text
        setattr(card_cls, _PATCHED_FLAG, True)
        changed = True

    group_cls = opt_mod.OptionGroup
    if not _is_patched(group_cls):
        orig_set_options = group_cls.set_options

        def _patched_set_options(self: Any, options: Any, current: int = 0) -> None:
            orig_set_options(self, options, current)
            # 动态加入可见父布局的新卡片需立即 show()，并阻止父布局在矮窗口中将其压扁
            for card in self.cards:
                card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
                if not card.isVisibleTo(self):
                    card.show()
                card.updateGeometry()
            self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
            self._layout.invalidate()
            self._layout.activate()
            self.updateGeometry()
            _refresh_layout_item(self)

        group_cls.set_options = _patched_set_options
        setattr(group_cls, _PATCHED_FLAG, True)
        changed = True

    pop_cls = pop_mod.Popover
    if not _is_patched(pop_cls):
        orig_reposition = pop_cls.reposition

        def _patched_reposition(self: Any) -> None:
            scroll = getattr(self, "_ok_pp_options_scroll", None)
            if scroll is not None and hasattr(scroll, "sync_content_height"):
                scroll.sync_content_height()
                _refresh_layout_item(scroll)
            layout = self.layout()
            if layout is not None:
                layout.invalidate()
                layout.activate()
            orig_reposition(self)
            if scroll is not None and hasattr(scroll, "sync_content_height"):
                scroll.sync_content_height()

        pop_cls.reposition = _patched_reposition
        setattr(pop_cls, _PATCHED_FLAG, True)
        changed = True

    conn_cls = conn_mod.ConnectionPopover
    if not _is_patched(conn_cls):

        class _OptionsScrollArea(QScrollArea):
            """内容未超限时按自然高度完全展开，窗口较矮时提供纵向滚动防止压缩内部卡片。"""

            def __init__(self, parent: QWidget | None = None):
                super().__init__(parent)
                self.setWidgetResizable(True)
                self.setFrameShape(QFrame.Shape.NoFrame)
                self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                self.setStyleSheet("QScrollArea { background: transparent; border: none; }")
                self.viewport().setAutoFillBackground(False)
                policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
                policy.setHeightForWidth(True)
                self.setSizePolicy(policy)

            def _content_height(self, width: int) -> int:
                inner = self.widget()
                if inner is None or inner.layout() is None:
                    return 0
                inner_layout = inner.layout()
                inner_layout.invalidate()
                inner_layout.activate()
                target_w = max(120, int(width))
                if inner_layout.hasHeightForWidth():
                    return int(inner_layout.totalHeightForWidth(target_w))
                return int(inner_layout.totalSizeHint().height())

            def sync_content_height(self) -> None:
                inner = self.widget()
                if inner is None:
                    return
                viewport_w = self.viewport().width()
                target_w = viewport_w if viewport_w > 0 else max(200, conn_mod.POPOVER_WIDTH - 40)
                content_h = self._content_height(target_w)
                if content_h > 0 and inner.minimumHeight() != content_h:
                    inner.setMinimumHeight(content_h)

            def resizeEvent(self, event: Any) -> None:
                super().resizeEvent(event)
                self.sync_content_height()

            def hasHeightForWidth(self) -> bool:
                return True

            def heightForWidth(self, width: int) -> int:
                return self._content_height(width)

            def sizeHint(self) -> QSize:
                width = self.width() if self.width() > 0 else max(200, conn_mod.POPOVER_WIDTH - 36)
                return QSize(width, self._content_height(width))

            def minimumSizeHint(self) -> QSize:
                width = self.width() if self.width() > 0 else max(200, conn_mod.POPOVER_WIDTH - 36)
                return QSize(min(width, 200), min(self._content_height(width), 140))

        orig_init = conn_cls.__init__
        orig_refresh_state = conn_cls._refresh_device_state

        def _wrap_options_in_scroll_area(popover: Any) -> None:
            layout = popover.layout()
            if layout is None or hasattr(popover, "_ok_pp_options_scroll"):
                return
            idx_cap = layout.indexOf(popover.capture_group)
            idx_int = layout.indexOf(popover.interaction_group)
            if idx_cap < 0 or idx_int < 0 or idx_cap > idx_int:
                return
            start_idx = max(0, idx_cap - 1)
            items = [layout.takeAt(start_idx) for _ in range(idx_int - start_idx + 1)]

            container = QWidget(popover)
            container.setStyleSheet("background: transparent;")
            inner = QVBoxLayout(container)
            inner.setContentsMargins(0, 0, 2, 0)
            inner.setSpacing(10)
            for item in items:
                widget = item.widget()
                if widget is not None:
                    inner.addWidget(widget)
                elif item.layout() is not None:
                    inner.addLayout(item.layout())
                elif item.spacerItem() is not None:
                    inner.addSpacerItem(item.spacerItem())

            scroll = _OptionsScrollArea(popover)
            scroll.setWidget(container)
            layout.insertWidget(start_idx, scroll, 1)
            popover._ok_pp_options_scroll = scroll

        def _patched_init(self: Any, parent: QWidget) -> None:
            orig_init(self, parent)
            _wrap_options_in_scroll_area(self)

        def _patched_refresh_device_state(self: Any) -> None:
            orig_refresh_state(self)
            scroll = getattr(self, "_ok_pp_options_scroll", None)
            if scroll is not None:
                inner = scroll.widget()
                if inner is not None and inner.layout() is not None:
                    inner.layout().invalidate()
                    inner.layout().activate()
                scroll.updateGeometry()
            if self.isVisible():
                self.reposition()
                QTimer.singleShot(0, self, self.reposition)

        conn_cls.__init__ = _patched_init
        conn_cls._refresh_device_state = _patched_refresh_device_state
        setattr(conn_cls, _PATCHED_FLAG, True)
        changed = True

    return changed


def _release_executor_inputs(executor: Any, *, end_scope: bool = True) -> None:
    """释放当前任务输入；暂停保留前台范围，停止与销毁时才结束范围。"""
    if executor is None:
        return
    task = getattr(executor, "current_task", None)
    end_task_scope = getattr(task, "end_foreground_scope", None)
    if end_scope and callable(end_task_scope):
        try:
            end_task_scope()
        except Exception as exc:  # noqa: BLE001 - 第三方窗口清理异常不得阻断后续释放
            logger.error(f"Failed to end task foreground scope: {exc!r}")
    release_task = getattr(task, "release_all_inputs", None)
    if callable(release_task):
        try:
            release_task()
            return
        except Exception as exc:  # noqa: BLE001 - 继续使用交互层兜底清理
            # 任务级清理失败时继续尝试交互层兜底，不能让异常掩盖原始执行结果。
            logger.error(f"Failed to release task keys: {exc!r}")
    candidates: list[Any] = []
    inter = getattr(executor, "interaction", None)
    if inter is not None:
        candidates.append(inter)
    dm = getattr(executor, "device_manager", None)
    dm_inter = getattr(dm, "interaction", None)
    if dm_inter is not None and dm_inter not in candidates:
        candidates.append(dm_inter)
    for target in candidates:
        end_interaction_scope = getattr(target, "end_foreground_scope", None)
        if end_scope and callable(end_interaction_scope):
            try:
                end_interaction_scope()
            except Exception as exc:  # noqa: BLE001 - 单个后端清理失败不能阻断其他后端
                logger.error(f"Failed to end interaction foreground scope: {exc!r}")
        release_fn = getattr(target, "release_all", None)
        if callable(release_fn):
            try:
                release_fn()
            except Exception as exc:  # noqa: BLE001 - keep the original stop reason and continue cleanup
                logger.error(f"Failed to release interaction keys: {exc!r}")


def _patch_session_input() -> bool:
    """补齐子会话内相对移动，并将远程输入失败交还任务处理。"""
    from ok.child_session import host as cs_host
    from ok.device.interaction_methods.child_session import ChildSessionInteraction
    from ok.device.interaction_methods.pynput import PynputInteraction

    changed = False
    if not _is_patched(ChildSessionInteraction):
        def _call(self: Any, cmd: str, **kwargs: Any) -> dict:
            # AgentClient 已负责网络边界校验，吞掉 AgentError 会把未执行的动作当作成功。
            return self.client.call(cmd, **kwargs)

        ChildSessionInteraction._call = _call
        setattr(ChildSessionInteraction, _PATCHED_FLAG, True)
        changed = True

    if not _is_patched(PynputInteraction):
        def _move_relative(self: Any, dx: int, dy: int) -> bool:
            from src.interaction.window import send_mouse_relative

            if not self.clickable():
                return False
            return send_mouse_relative(dx, dy)

        def _input_text(self: Any, text: str) -> bool:
            # 框架的 Pynput 后端继承了空实现。只在本会话目标可交互时输入。
            from pynput import keyboard

            if not self.clickable():
                return False
            keyboard.Controller().type(text)
            return True

        PynputInteraction.move_relative = _move_relative
        PynputInteraction.input_text = _input_text
        setattr(PynputInteraction, _PATCHED_FLAG, True)
        changed = True
    if not _is_patched(cs_host.agent_script):
        def _agent_script() -> str:
            return str(Path(__file__).with_name("child_session_agent.py"))

        setattr(_agent_script, _PATCHED_FLAG, True)
        cs_host.agent_script = _agent_script
        changed = True
    return changed


def _patch_executor_stop_and_release() -> bool:
    """暂停或停止任务时立即释放所有长按键鼠并唤醒睡眠中的执行器，消除卡键与停机延迟。"""
    from ok.task import TaskExecutor as te_mod

    cls = te_mod.TaskExecutor
    if _is_patched(cls):
        return False

    orig_pause = cls.pause
    orig_start = cls.start
    orig_stop_current = cls.stop_current_task

    def _patched_pause(self: Any, task: Any = None) -> Any:
        result = orig_pause(self, task=task)
        if result and task is None and not getattr(self, "debug_mode", False):
            self._pp_pause_since = time.monotonic()
        if task is not None or getattr(self, "paused", False):
            # 前台任务恢复后仍属于同一任务范围；暂停只松开输入，不丢弃原焦点记录。
            _release_executor_inputs(self, end_scope=False)
        return result

    def _patched_start(self: Any) -> Any:
        # 在唤醒任务线程前结算暂停，不能将第一次观察到恢复的时刻当作恢复时刻。
        since = getattr(self, "_pp_pause_since", None)
        if since is not None:
            self._pp_paused_total = getattr(self, "_pp_paused_total", 0.0) + time.monotonic() - since
            self._pp_pause_since = None
        return orig_start(self)

    def _patched_stop_current_task(self: Any) -> Any:
        try:
            return orig_stop_current(self)
        finally:
            _release_executor_inputs(self)
            wake_fn = getattr(self, "_wake_executor", None)
            if callable(wake_fn):
                with suppress(Exception):
                    wake_fn()

    cls.pause = _patched_pause
    cls.start = _patched_start
    cls.stop_current_task = _patched_stop_current_task
    setattr(cls, _PATCHED_FLAG, True)
    return True


def _child_session_launch_task(executor: Any) -> Any | None:
    """在 ChildSession 模式下挑选 RunBar/F9 启动应执行的任务。

    游戏窗口未运行 -> ``Launch Game``（自动经启动器拉起并点击「开始游戏」）；
    游戏已运行 -> ``Enter Game``（直接进入大世界）。否则返回 ``None``。
    """
    try:
        import ok

        dm = getattr(ok.og, "device_manager", None)
        if dm is None or not (callable(getattr(dm, "uses_child_session", None)) and dm.uses_child_session()):
            return None
        client = dm.child_session_client() if callable(getattr(dm, "child_session_client", None)) else None
        if client is None:
            return None
        info = client.try_call("window_info")
        game_running = bool(isinstance(info, dict) and info.get("exists"))
    except (AttributeError, OSError, ConnectionError):
        game_running = False

    from src.tasks.LauncherTask import EnterGameTask, LauncherTask

    wanted = EnterGameTask if game_running else LauncherTask
    for task in getattr(executor, "onetime_tasks", ()) or ():
        if isinstance(task, wanted):
            return task
    return None


def _patch_mcp_runner_cleanup() -> bool:
    """MCP run 结束时释放输入：run_code/harness 可能没有 BasePPTask 的 release_all_inputs。"""
    from ok.core.mcp_runner import McpTaskRunner

    cls = McpTaskRunner
    if _is_patched(cls):
        return False

    orig_run_task = cls._run_task

    def _patched_run_task(self: Any, run_id: Any, load: Any, directory: Any) -> Any:
        try:
            return orig_run_task(self, run_id, load, directory)
        finally:
            _release_executor_inputs(getattr(self, "executor", None))

    cls._run_task = _patched_run_task
    setattr(cls, _PATCHED_FLAG, True)
    return True


def _patch_run_bar_hotkey_stop() -> bool:
    """修复 RunBar F9 热键在任务运行期间仅暂停不停止当前单次任务的问题。"""
    from ok.ui.qt.shell import run_bar as rb_mod

    cls = rb_mod.RunBar
    if _is_patched(cls):
        return False

    orig_toggle = cls.toggle_executor

    def _patched_toggle_executor(self: Any) -> None:
        from ok import og

        state = self._compute_state()
        self._state = state
        if state.button == "disabled":
            return

        executor = getattr(og, "executor", None)
        if state.button == "cancel":
            orig_toggle(self)
            _release_executor_inputs(executor)
            return

        if state.button == "start" and executor is not None:
            launch_task = _child_session_launch_task(executor)
            if launch_task is not None:
                controller = getattr(getattr(og, "app", None), "start_controller", None)
                if controller is not None and callable(getattr(controller, "start", None)):
                    logger.info(f"ChildSession Start: routing to {launch_task.name}")
                    controller.start(launch_task)
                    return

        if state.button == "pause" and executor is not None:
            onetime_tasks = tuple(getattr(executor, "onetime_tasks", ()) or ())
            cur_task = getattr(executor, "current_task", None)
            queue = getattr(executor, "onetime_task_queue", None)
            has_running_onetime = bool(
                cur_task is not None and cur_task in onetime_tasks and getattr(cur_task, "enabled", False)
            )
            queued_items = list(queue) if queue else []
            if has_running_onetime or queued_items:
                # 同步清空待执行单次队列并彻底停掉当前单次任务，避免后续按 F9 时误恢复旧任务
                for queued_task in queued_items:
                    if queued_task is cur_task:
                        continue
                    disable_fn = getattr(queued_task, "disable", None)
                    if callable(disable_fn):
                        with suppress(Exception):
                            disable_fn()
                if isinstance(queue, list):
                    queue.clear()
                elif hasattr(queue, "clear"):
                    with suppress(Exception):
                        queue.clear()
                stop_fn = getattr(executor, "stop_current_task", None)
                if callable(stop_fn):
                    stop_fn()
                logger.info("Hotkey/run bar stopped the current one-time task and released all keys.")
            pause_fn = getattr(executor, "pause", None)
            if callable(pause_fn):
                pause_fn()
            _release_executor_inputs(executor)
            refresh_fn = getattr(self, "refresh", None)
            if callable(refresh_fn):
                refresh_fn()
            return

        orig_toggle(self)

    cls.toggle_executor = _patched_toggle_executor
    setattr(cls, _PATCHED_FLAG, True)
    return True


def apply_ok_script_patches(*, include_gui: bool = True) -> dict[str, bool]:
    """幂等挂载所有 ok-script 3.0.26 运行期兼容补丁，返回各项补丁本次是否新挂载。"""
    results: dict[str, bool] = {}

    patch_steps: list[tuple[str, Any]] = [
        ("child_session_nonblocking_info", _patch_child_session_window_nonblocking),
        ("child_session_host_and_tab", lambda: _patch_child_session_host_and_tab(include_gui=include_gui)),
        ("executor_stop_and_release", _patch_executor_stop_and_release),
        ("mcp_runner_cleanup", _patch_mcp_runner_cleanup),
        ("session_input", _patch_session_input),
    ]
    if include_gui:
        patch_steps.extend(
            [
                ("main_window_geometry", _patch_main_window_geometry),
                ("connection_popover_layout", _patch_connection_popover_layout),
                ("run_bar_hotkey_stop", _patch_run_bar_hotkey_stop),
            ]
        )

    for name, fn in patch_steps:
        try:
            results[name] = bool(fn())
        except Exception as exc:  # noqa: BLE001 - 单项补丁失败不应阻断其余兼容补丁
            results[name] = False
            logger.warning(f"Applying ok-script compatibility patch {name} failed: {exc!r}")

    return results
