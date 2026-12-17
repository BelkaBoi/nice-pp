"""ok-script 运行期兼容补丁与子会话自启守护的零副作用单元测试。"""

from __future__ import annotations

import atexit
import threading
import time
import winreg
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from unittest.mock import MagicMock, patch

import pytest
from ok.child_session.protocol import AgentError

import src.core.ok_compat as ok_compat_mod
from src.core.ok_compat import _FaultTolerantStartupGuard, apply_ok_script_patches
from src.core.startup_guard import (
    DEFAULT_BACKUP_PATH,
    RegistryOverride,
    StartupAppsLogonGuard,
    build_default_overrides,
    is_eligible_logon_task,
    restore_pending_startup_guard,
)


def test_session_input_propagates_agent_errors_without_host_input(monkeypatch):
    from ok.device.interaction_methods.child_session import ChildSessionInteraction

    monkeypatch.delattr(ChildSessionInteraction, ok_compat_mod._PATCHED_FLAG, raising=False)
    monkeypatch.setattr(ChildSessionInteraction, "_call", ChildSessionInteraction._call)
    ok_compat_mod._patch_session_input()
    client = SimpleNamespace(call=MagicMock(side_effect=AgentError("mock disconnected")))
    interaction = ChildSessionInteraction(SimpleNamespace(), client=client)
    with pytest.raises(AgentError, match="mock disconnected"):
        interaction.move_relative(12, -8)
    client.call.assert_called_once_with("move_relative", dx=12, dy=-8)


@pytest.mark.parametrize("clickable", [False, True])
def test_pynput_text_requires_clickable_session(monkeypatch, clickable):
    from ok.device.interaction_methods.pynput import PynputInteraction

    ok_compat_mod._patch_session_input()
    interaction = PynputInteraction.__new__(PynputInteraction)
    interaction.clickable = MagicMock(return_value=clickable)
    keyboard = MagicMock()
    monkeypatch.setattr("pynput.keyboard.Controller", lambda: keyboard)
    assert interaction.input_text("TEST") is clickable
    assert keyboard.type.call_count == int(clickable)


@pytest.mark.parametrize("clickable", [False, True])
def test_real_pynput_type_supports_relative_movement_in_its_own_session(monkeypatch, clickable):
    from ok.device.interaction_methods.pynput import PynputInteraction

    from src.interaction import window
    from src.tasks.BasePPTask import BasePPTask

    ok_compat_mod._patch_session_input()
    interaction = PynputInteraction.__new__(PynputInteraction)
    interaction.clickable = MagicMock(return_value=clickable)
    send_relative = MagicMock(return_value=True)
    monkeypatch.setattr(window, "send_mouse_relative", send_relative)
    task = BasePPTask.__new__(BasePPTask)
    task._executor = SimpleNamespace(interaction=interaction, device_manager=SimpleNamespace(in_child_session=True))
    task.sleep = MagicMock()
    assert task.move_mouse_relative(12, -8, steps=1) is clickable
    assert send_relative.call_count == int(clickable)
    if clickable:
        send_relative.assert_called_once_with(12, -8)


@pytest.fixture(autouse=True)
def _isolate_real_registry_startup_restore(monkeypatch):
    """隔离 ok_compat 启动期注册表恢复，确保全部单元测试绝对零真实系统副作用。"""
    mock_restore = MagicMock(return_value=True)
    monkeypatch.setattr(ok_compat_mod, "restore_pending_startup_guard", mock_restore)
    return mock_restore


# ==================== 内存注册表与计划任务桩（零真实系统副作用） ====================


class _FakeRegKey:
    """严格镜像 winreg.PyHKEY 接口：仅提供上下文管理器与大写 Close()，故意不定义小写 close()。"""

    def __init__(self, reg: _FakeWinreg, hive: int, path: str):
        self._reg = reg
        self.hive = hive
        self.path = path
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.Close()

    def Close(self) -> None:
        self.closed = True


class _FakeWinreg:
    HKEY_CURRENT_USER = winreg.HKEY_CURRENT_USER
    HKEY_LOCAL_MACHINE = winreg.HKEY_LOCAL_MACHINE
    KEY_READ = winreg.KEY_READ
    KEY_WRITE = winreg.KEY_WRITE
    KEY_SET_VALUE = winreg.KEY_SET_VALUE
    REG_DWORD = winreg.REG_DWORD
    REG_BINARY = winreg.REG_BINARY
    REG_SZ = winreg.REG_SZ

    def __init__(self) -> None:
        # (hive, norm_path) -> {value_name: (value, value_type)}
        self.store: dict[tuple[int, str], dict[str, tuple[object, int]]] = {}

    @staticmethod
    def _norm(path: str) -> str:
        return path.strip("\\").lower()

    def _resolve_root(self, key: int | _FakeRegKey, sub_key: str) -> tuple[int, str]:
        if isinstance(key, _FakeRegKey):
            combined = f"{key.path}\\{sub_key}" if key.path and sub_key else (key.path or sub_key)
            return key.hive, self._norm(combined)
        return int(key), self._norm(sub_key)

    def CreateKeyEx(self, key: int | _FakeRegKey, sub_key: str, reserved: int = 0, access: int = 0) -> _FakeRegKey:
        hive, norm = self._resolve_root(key, sub_key)
        self.store.setdefault((hive, norm), {})
        return _FakeRegKey(self, hive, norm)

    def OpenKey(self, key: int | _FakeRegKey, sub_key: str, reserved: int = 0, access: int = 0) -> _FakeRegKey:
        hive, norm = self._resolve_root(key, sub_key)
        if (hive, norm) not in self.store:
            # 允许父路径存在子键时打开父路径
            prefix = f"{norm}\\" if norm else ""
            if not any(h == hive and p.startswith(prefix) for h, p in self.store):
                raise FileNotFoundError(sub_key)
            self.store.setdefault((hive, norm), {})
        return _FakeRegKey(self, hive, norm)

    def QueryValueEx(self, key: _FakeRegKey, name: str) -> tuple[object, int]:
        bucket = self.store.get((key.hive, key.path), {})
        if name not in bucket:
            raise FileNotFoundError(name)
        return bucket[name]

    def SetValueEx(self, key: _FakeRegKey, name: str, reserved: int, value_type: int, value: object) -> None:
        self.store.setdefault((key.hive, key.path), {})[name] = (value, int(value_type))

    def DeleteValue(self, key: _FakeRegKey, name: str) -> None:
        bucket = self.store.get((key.hive, key.path), {})
        if name not in bucket:
            raise FileNotFoundError(name)
        del bucket[name]

    def EnumValue(self, key: _FakeRegKey, index: int) -> tuple[str, object, int]:
        items = list(self.store.get((key.hive, key.path), {}).items())
        if index >= len(items):
            raise OSError("no more values")
        name, (value, value_type) = items[index]
        return name, value, value_type

    def EnumKey(self, key: _FakeRegKey, index: int) -> str:
        prefix = f"{key.path}\\" if key.path else ""
        children: list[str] = []
        for hive, path in self.store:
            if hive != key.hive or not path.startswith(prefix):
                continue
            rest = path[len(prefix) :]
            if rest and "\\" not in rest:
                children.append(rest)
        children = sorted(set(children))
        if index >= len(children):
            raise OSError("no more subkeys")
        return children[index]

    def DeleteKey(self, key: _FakeRegKey, sub_key: str) -> None:
        hive, norm = self._resolve_root(key, sub_key)
        if (hive, norm) not in self.store:
            raise FileNotFoundError(sub_key)
        del self.store[(hive, norm)]


class _FakeTaskStore:
    def __init__(self, states: dict[str, bool]):
        self.states = dict(states)

    def list_eligible_tasks(self) -> list[str]:
        return [path for path, enabled in self.states.items() if enabled]

    def is_enabled(self, task_path: str) -> bool | None:
        return self.states.get(task_path)

    def set_enabled(self, task_path: str, enabled: bool) -> None:
        if task_path not in self.states:
            raise FileNotFoundError(task_path)
        self.states[task_path] = bool(enabled)


# ==================== 1. StartupAppsLogonGuard 测试 ====================


def test_is_eligible_logon_task_matches_user_and_filters_system():
    user_sid = "S-1-5-21-1000-2000-3000-1001"

    clash_xml = f"""<?xml version="1.0" encoding="UTF-16"?>
    <Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
      <Triggers><LogonTrigger><Enabled>true</Enabled></LogonTrigger></Triggers>
      <Principals><Principal id="Author"><UserId>{user_sid}</UserId></Principal></Principals>
    </Task>"""
    assert is_eligible_logon_task(r"\Clash Verge", clash_xml, user_sid=user_sid) is True

    group_xml = """<?xml version="1.0" encoding="UTF-16"?>
    <Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
      <Triggers>
        <SessionStateChangeTrigger>
          <Enabled>true</Enabled>
          <StateChange>RemoteConnect</StateChange>
        </SessionStateChangeTrigger>
      </Triggers>
      <Principals>
        <Principal id="Author">
          <GroupId>S-1-5-32-545</GroupId>
          <LogonType>InteractiveToken</LogonType>
        </Principal>
      </Principals>
    </Task>"""
    assert is_eligible_logon_task(r"\ProxyHelper", group_xml, user_sid=user_sid) is True

    # 排除断连/锁屏类 SessionStateChangeTrigger 与 \Windows 根路径
    disconnect_xml = group_xml.replace(
        "<StateChange>RemoteConnect</StateChange>",
        "<StateChange>SessionLock</StateChange>",
    )
    assert is_eligible_logon_task(r"\LockCleaner", disconnect_xml, user_sid=user_sid) is False
    assert is_eligible_logon_task(r"\Windows", clash_xml, user_sid=user_sid) is False

    # 排除系统路径、SYSTEM SID、禁用的触发器以及 ok-pp 自身任务
    assert is_eligible_logon_task(r"\Microsoft\Windows\SomeTask", clash_xml, user_sid=user_sid) is False
    assert is_eligible_logon_task(r"\ok-pp-auto", clash_xml, user_sid=user_sid) is False

    system_xml = clash_xml.replace(user_sid, "S-1-5-18")
    assert is_eligible_logon_task(r"\SystemTool", system_xml, user_sid=user_sid) is False

    disabled_trig_xml = clash_xml.replace("<Enabled>true</Enabled>", "<Enabled>false</Enabled>")
    assert is_eligible_logon_task(r"\DisabledProxy", disabled_trig_xml, user_sid=user_sid) is False


def test_startup_guard_disables_and_restores_registry_startup_folder_and_tasks(tmp_path: Path):
    fake_reg = _FakeWinreg()
    user_startup = tmp_path / "user_startup"
    common_startup = tmp_path / "common_startup"
    user_startup.mkdir()
    common_startup.mkdir()
    (user_startup / "ClashVerge.lnk").write_bytes(b"lnk")
    (user_startup / "AlreadyDisabled.lnk").write_bytes(b"lnk")
    (user_startup / "ok-script-child-session-demo.lnk").write_bytes(b"agent")
    (user_startup / "desktop.ini").write_text("x", encoding="utf-8")

    approved_path = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder"
    with fake_reg.CreateKeyEx(fake_reg.HKEY_CURRENT_USER, approved_path) as key:
        fake_reg.SetValueEx(key, "AlreadyDisabled.lnk", 0, fake_reg.REG_BINARY, b"\x03" + b"\x00" * 11)

    overrides = build_default_overrides(
        reg_module=fake_reg,
        user_startup_dir=user_startup,
        common_startup_dir=common_startup,
    )
    override_names = [item.name for item in overrides]
    assert "DisableCurrentUserRun" in override_names
    assert "DisableLocalMachineRun" in override_names
    assert "ClashVerge.lnk" in override_names
    assert "AlreadyDisabled.lnk" not in override_names
    assert "ok-script-child-session-demo.lnk" not in override_names
    assert "desktop.ini" not in override_names

    tasks = _FakeTaskStore({r"\Clash Verge": True, r"\AlreadyOff": False})
    guard = StartupAppsLogonGuard(
        timeout=0,
        overrides=overrides,
        reg_module=fake_reg,
        task_store=tasks,
    )
    policy_path = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
    try:
        # 生效期间：注册表与计划任务均被临时禁用
        with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, policy_path) as k:
            assert fake_reg.QueryValueEx(k, "DisableCurrentUserRun")[0] == 1
        with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, approved_path) as k:
            val, _ = fake_reg.QueryValueEx(k, "ClashVerge.lnk")
            assert isinstance(val, bytes) and val[0] == 3
        assert tasks.states[r"\Clash Verge"] is False
    finally:
        guard.restore()

    # 恢复后：新增的注册表项被删除，计划任务恢复启用，原有 AlreadyDisabled 保持不动
    with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, policy_path) as k, pytest.raises(FileNotFoundError):
        fake_reg.QueryValueEx(k, "DisableCurrentUserRun")
    with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, approved_path) as k:
        with pytest.raises(FileNotFoundError):
            fake_reg.QueryValueEx(k, "ClashVerge.lnk")
        assert fake_reg.QueryValueEx(k, "AlreadyDisabled.lnk")[0] == b"\x03" + b"\x00" * 11
    assert tasks.states[r"\Clash Verge"] is True
    assert tasks.states[r"\AlreadyOff"] is False


def test_startup_guard_crash_recovery_respects_user_manual_change():
    fake_reg = _FakeWinreg()
    policy_path = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
    with fake_reg.CreateKeyEx(fake_reg.HKEY_CURRENT_USER, policy_path) as k:
        fake_reg.SetValueEx(k, "DisableCurrentUserRun", 0, fake_reg.REG_DWORD, 0)

    tasks = _FakeTaskStore({r"\ProxyAuto": True})
    overrides = [
        RegistryOverride(fake_reg.HKEY_CURRENT_USER, policy_path, "DisableCurrentUserRun", 1, fake_reg.REG_DWORD),
        RegistryOverride(fake_reg.HKEY_LOCAL_MACHINE, policy_path, "DisableLocalMachineRun", 1, fake_reg.REG_DWORD),
    ]
    # 模拟进程崩溃（不调用 guard.restore），测试结束注销 atexit 避免残留回调
    _guard = StartupAppsLogonGuard(timeout=0, overrides=overrides, reg_module=fake_reg, task_store=tasks)
    atexit.unregister(_guard.restore)
    assert tasks.states[r"\ProxyAuto"] is False

    # 模拟用户在守护期间手动修改了 HKCU 键值（改为 2），恢复时不得覆盖用户改动
    with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, policy_path) as k:
        fake_reg.SetValueEx(k, "DisableCurrentUserRun", 0, fake_reg.REG_DWORD, 2)

    assert restore_pending_startup_guard(backup_path=DEFAULT_BACKUP_PATH, reg_module=fake_reg, task_store=tasks) is True
    with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, policy_path) as k:
        assert fake_reg.QueryValueEx(k, "DisableCurrentUserRun")[0] == 2
    with fake_reg.OpenKey(fake_reg.HKEY_LOCAL_MACHINE, policy_path) as k, pytest.raises(FileNotFoundError):
        fake_reg.QueryValueEx(k, "DisableLocalMachineRun")
    assert tasks.states[r"\ProxyAuto"] is True


def test_startup_guard_rolls_back_backup_on_task_disable_failure():
    """无权限禁用高权限计划任务失败时，必须立即回滚备份键，防止后续误重新启用。"""
    fake_reg = _FakeWinreg()

    class _DeniedTaskStore(_FakeTaskStore):
        def set_enabled(self, task_path: str, enabled: bool) -> None:
            if not enabled:
                raise PermissionError("Access is denied")
            super().set_enabled(task_path, enabled)

    tasks = _DeniedTaskStore({r"\ElevatedProxy": True})
    guard = StartupAppsLogonGuard(timeout=0, overrides=[], reg_module=fake_reg, task_store=tasks)
    try:
        assert guard.disabled_tasks == []
        assert guard.failed_tasks == [r"\ElevatedProxy"]
        # 失败项的备份子键必须已被即时回滚，不得残留
        backup_prefix = DEFAULT_BACKUP_PATH.lower() + "\\"
        remaining = [p for _h, p in fake_reg.store if p.startswith(backup_prefix)]
        assert remaining == []

        # 用户此后手动禁用该任务，restore() 绝不能因残留备份将其重新启用
        tasks.states[r"\ElevatedProxy"] = False
    finally:
        guard.restore()

    assert tasks.states[r"\ElevatedProxy"] is False


def test_startup_guard_restore_handles_deleted_target_parent_key():
    """目标注册表父键在守护期间被外部删除时，恢复应视为已由外部修改并安全清理备份。"""
    fake_reg = _FakeWinreg()
    policy_path = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
    overrides = [
        RegistryOverride(fake_reg.HKEY_CURRENT_USER, policy_path, "DisableCurrentUserRun", 1, fake_reg.REG_DWORD),
    ]
    guard = StartupAppsLogonGuard(timeout=0, overrides=overrides, task_paths=[], reg_module=fake_reg)
    atexit.unregister(guard.restore)

    # 模拟目标父键被外部清理删除
    fake_reg.store.pop((fake_reg.HKEY_CURRENT_USER, policy_path.lower()), None)

    assert restore_pending_startup_guard(backup_path=DEFAULT_BACKUP_PATH, reg_module=fake_reg) is True
    backup_prefix = DEFAULT_BACKUP_PATH.lower() + "\\"
    assert [p for _h, p in fake_reg.store if p.startswith(backup_prefix)] == []


def test_fault_tolerant_startup_guard_swallows_init_errors():
    with patch("src.core.startup_guard.StartupAppsLogonGuard.__init__", side_effect=RuntimeError("boom")):
        guard = _FaultTolerantStartupGuard()
        # 绝不抛异常，且 restore() 安全幂等
        guard.restore()


def test_fault_tolerant_startup_guard_rolls_back_partial_writes_on_mid_init_error(monkeypatch):
    """若守护在已写入部分注册表覆盖项后半途抛错，降级时应回滚已写入项。"""
    fake_reg = _FakeWinreg()
    policy_path = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
    overrides = [
        RegistryOverride(fake_reg.HKEY_CURRENT_USER, policy_path, "DisableCurrentUserRun", 1, fake_reg.REG_DWORD),
    ]

    class _ExplodingStore:
        def list_eligible_tasks(self) -> list[str]:
            raise RuntimeError("scheduler crashed")

        def is_enabled(self, task_path: str) -> bool | None:
            return None

        def set_enabled(self, task_path: str, enabled: bool) -> None:
            pass

    monkeypatch.setattr(ok_compat_mod, "restore_pending_startup_guard", restore_pending_startup_guard)
    guard = _FaultTolerantStartupGuard(
        timeout=0,
        overrides=overrides,
        reg_module=fake_reg,
        task_store=_ExplodingStore(),
    )
    assert guard._restored is True
    with fake_reg.OpenKey(fake_reg.HKEY_CURRENT_USER, policy_path) as k, pytest.raises(FileNotFoundError):
        fake_reg.QueryValueEx(k, "DisableCurrentUserRun")


# ==================== 2. ChildSessionWindow 非阻塞补丁测试 ====================


def test_child_session_window_info_never_blocks_main_thread_and_backs_off():
    apply_ok_script_patches(include_gui=False)
    from ok.device.capture_methods.child_session import ChildSessionWindow

    call_count = {"n": 0}
    started = threading.Event()
    release = threading.Event()

    def _slow_failing_call(cmd, **_kwargs):
        assert cmd == "window_info"
        call_count["n"] += 1
        started.set()
        release.wait(1.0)
        raise AgentError("cannot reach child-session agent: WinError 10061")

    client = SimpleNamespace(call=MagicMock(side_effect=_slow_failing_call))
    exit_event = threading.Event()
    win = ChildSessionWindow(client, exit_event)

    # 主线程调用 info() 必须立刻返回，不等待后台 TCP 失败
    t0 = time.monotonic()
    info = win.info()
    elapsed = time.monotonic() - t0
    assert info == {}
    assert elapsed < 0.08
    assert started.wait(0.5)

    # 后台探针尚未返回时，再次在主线程调用仍零阻塞且不重复起线程
    t1 = time.monotonic()
    assert win.info() == {}
    assert time.monotonic() - t1 < 0.05
    assert call_count["n"] == 1

    # 放行失败后进入退避冷却期，紧接着调用不立即重打拒绝端口
    release.set()
    time.sleep(0.05)
    assert win.info() == {}
    assert call_count["n"] == 1

    # 显式 clear_cache() 与后台同步 refresh=True 可立即获取最新状态
    win.clear_cache()
    client.call = MagicMock(return_value={"exists": True, "width": 1920, "height": 1080})
    refreshed = win.info(refresh=True)
    assert refreshed["exists"] is True
    assert win.width == 1920
    win.stop()
    assert win._info == {}


def test_child_session_window_clear_cache_discards_inflight_stale_response():
    """飞行中的旧 window_info 响应若晚于 clear_cache() 返回，不得将过期 exists=True 写回缓存。"""
    apply_ok_script_patches(include_gui=False)
    from ok.device.capture_methods.child_session import ChildSessionWindow

    entered = threading.Event()
    release = threading.Event()

    def _slow_stale_call(cmd, **_kwargs):
        assert cmd == "window_info"
        entered.set()
        release.wait(1.0)
        return {"exists": True, "width": 1920, "height": 1080}

    client = SimpleNamespace(call=MagicMock(side_effect=_slow_stale_call))
    win = ChildSessionWindow(client, threading.Event())

    # 主线程触发异步探测
    assert win.info() == {}
    assert entered.wait(0.5)

    # 模拟停止子会话清空缓存后再放行陈旧响应
    win.clear_cache()
    release.set()
    time.sleep(0.05)

    assert win._info == {}
    assert win.exists is False


# ==================== 3. MainWindow 几何补丁测试 ====================


def test_main_window_geometry_and_bring_to_front_preserve_maximized(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon, QWidget

    app = QApplication.instance() or QApplication([])
    apply_ok_script_patches(include_gui=True)
    from ok.ui.qt.MainWindow import MainWindow

    class _DummyWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.ok_config = {
                "window_x": 120,
                "window_y": 80,
                "window_width": 1200,
                "window_height": 800,
                "window_maximized": True,
            }
            self.shown = True
            self.nav_applied = False

        def apply_navigation_state(self):
            self.nav_applied = True

    win = _DummyWindow()
    try:
        MainWindow.set_window_size(win, 1200, 800, 600, 450)
        assert win.nav_applied is True
        assert bool(win.windowState() & Qt.WindowState.WindowMaximized)
        # 取消最大化后不应塌缩到 min_width x min_height (600x450)
        normal_rect = win.normalGeometry()
        if normal_rect.isValid():
            assert normal_rect.width() >= 600
            assert normal_rect.height() >= 450

        # 已最大化窗口执行 bring_to_front 时，绝对不能调用 win32gui.ShowWindow(..., SW_RESTORE)
        show_calls: list[tuple[int, int]] = []
        fake_win32gui = SimpleNamespace(
            IsIconic=lambda _hwnd: False,
            ShowWindow=lambda hwnd, cmd: show_calls.append((hwnd, cmd)),
            BringWindowToTop=lambda _hwnd: None,
            SetForegroundWindow=lambda _hwnd: None,
        )
        with patch.dict("sys.modules", {"win32gui": fake_win32gui}):
            MainWindow.bring_to_front(win)
        assert show_calls == []
        assert bool(win.windowState() & Qt.WindowState.WindowMaximized)

        # 双击托盘恢复已最大化窗口时走 showMaximized() 而非 showNormal()
        win.showMaximized = MagicMock()
        win.showNormal = MagicMock()
        MainWindow.on_tray_icon_activated(win, QSystemTrayIcon.ActivationReason.DoubleClick)
        win.showMaximized.assert_called_once()
        win.showNormal.assert_not_called()

        # 最小化状态调用 update_ok_config 不得覆盖保存的窗口配置
        before_cfg = dict(win.ok_config)
        win.isMinimized = MagicMock(return_value=True)
        MainWindow.update_ok_config(win)
        assert win.ok_config == before_cfg

        # 最大化态再被最小化时，bring_to_front 应发送 SW_SHOWMAXIMIZED 而非 SW_RESTORE
        show_calls.clear()
        iconic_win32gui = SimpleNamespace(
            IsIconic=lambda _hwnd: True,
            ShowWindow=lambda hwnd, cmd: show_calls.append((hwnd, cmd)),
            BringWindowToTop=lambda _hwnd: None,
            SetForegroundWindow=lambda _hwnd: None,
        )
        with patch.dict("sys.modules", {"win32gui": iconic_win32gui}):
            MainWindow.bring_to_front(win)
        import win32con

        assert len(show_calls) == 1 and show_calls[0][1] == win32con.SW_SHOWMAXIMIZED

        # 贴左上角 (0, 0) 与左置副屏负坐标应被识别为有效保存位置（不再被 >0 过滤掉）
        from PySide6.QtCore import QRect

        win.setWindowState(Qt.WindowState.WindowNoState)
        win.ok_config.update(
            {
                "window_x": -1200,
                "window_y": 0,
                "window_width": 900,
                "window_height": 600,
                "window_maximized": False,
            }
        )
        fake_left_screen = SimpleNamespace(availableGeometry=lambda: QRect(-1920, 0, 1920, 1040))
        with patch("PySide6.QtGui.QGuiApplication.screenAt", return_value=fake_left_screen):
            MainWindow.set_window_size(win, 1200, 800, 600, 450)
        assert win.geometry().x() == -1200
        assert win.geometry().y() == 0
        assert win.geometry().width() == 900
        assert win.geometry().height() == 600
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


# ==================== 4. ConnectionPopover 切换防压扁测试 ====================


def test_connection_popover_switch_capture_preserves_card_heights(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    app = QApplication.instance() or QApplication([])
    apply_ok_script_patches(include_gui=True)
    from ok.ui.qt.kit import theme as kit_theme
    from ok.ui.qt.shell.connection import ConnectionPopover

    host = QWidget()
    host.resize(1200, 760)
    kit_theme.install(host)
    anchor = QPushButton("Conn", host)
    anchor.setGeometry(12, 8, 220, 40)
    host.show()

    pop = ConnectionPopover(host)
    try:
        wgc_captures = [
            ("WGC", "速度快，支持 HDR（不支持 AutoHDR）", None),
            ("BitBlt_RenderFull", "慢，兼容性最好", None),
            ("ChildSession", "游戏在子会话中运行，不占用你的鼠标键盘", None),
        ]
        wgc_interactions = [
            ("PPInteraction", "", None),
            ("Pynput", "前台，兼容性最好", None),
            ("PyDirect", "前台，Pynput 备选", None),
        ]
        child_interactions = [("ChildSession", "转发输入至子会话", None)]

        # 1. 以矮态 ChildSession（1 张交互卡）初次弹出，锁定同宽初始缓存后再切 WGC（3 张交互卡）
        pop.capture_group.set_options(wgc_captures, 2)
        pop.interaction_group.set_options(child_interactions, 0)
        pop.popup(anchor, above=False)
        app.processEvents()
        cs_pop_height = pop.height()

        # 2. 切到 WGC（动态扩展为 3 张卡片，必须穿透 Qt6 QWidgetItemV2 过期 heightForWidth 缓存）
        pop.capture_group.set_options(wgc_captures, 0)
        pop.interaction_group.set_options(wgc_interactions, 0)
        pop.reposition()
        app.processEvents()
        assert pop.height() > cs_pop_height, f"切回 WGC 后弹窗未展开: cs={cs_pop_height}, wgc={pop.height()}"

        for group in (pop.capture_group, pop.interaction_group):
            for card in group.cards:
                assert card.height() >= 34, f"卡片被压扁: height={card.height()}"
                assert card.title_label.height() >= 12, f"标题被压扁: {card.title_label.height()}"
                if card.description_label.isVisible():
                    assert card.description_label.height() >= 12, f"描述被压扁: {card.description_label.height()}"

        # 3. 切回 ChildSession 再切 WGC 往返切换校验
        pop.capture_group.set_options(wgc_captures, 2)
        pop.interaction_group.set_options(child_interactions, 0)
        pop.reposition()
        app.processEvents()

        pop.capture_group.set_options(wgc_captures, 0)
        pop.interaction_group.set_options(wgc_interactions, 0)
        pop.reposition()
        app.processEvents()

        for group in (pop.capture_group, pop.interaction_group):
            for card in group.cards:
                assert card.height() >= 34, f"往返切换后卡片被压扁: height={card.height()}"
                assert card.title_label.height() >= 12, f"标题被压扁: {card.title_label.height()}"
                if card.description_label.isVisible():
                    assert card.description_label.height() >= 12, f"描述被压扁: {card.description_label.height()}"

        # 4. 缩矮主窗口至 460px，验证滚动区承接裁剪，内部卡片仍不被压扁
        host.resize(800, 460)
        pop.reposition()
        app.processEvents()
        assert pop.height() <= host.height() - 16
        for card in pop.capture_group.cards + pop.interaction_group.cards:
            assert card.height() >= 34, f"矮窗口下卡片仍被压扁: height={card.height()}"
    finally:
        pop.close_popover()
        pop.close()
        pop.deleteLater()
        host.close()
        host.deleteLater()
        app.processEvents()


def test_apply_ok_script_patches_is_idempotent(_isolate_real_registry_startup_restore, monkeypatch):
    monkeypatch.setattr(ok_compat_mod, "_startup_guard_restored", False)
    apply_ok_script_patches(include_gui=True)
    second = apply_ok_script_patches(include_gui=True)
    assert all(applied is False for applied in second.values())
    # 启动期崩溃自愈仅应触发一次，不得随幂等调用重复访问注册表
    assert _isolate_real_registry_startup_restore.call_count == 1


def test_rdp_view_rebuilds_control_when_stuck_in_connecting_state(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    apply_ok_script_patches(include_gui=True)
    from ok.ui.qt.child_session import rdp_view as rdp_mod

    view = rdp_mod.RdpView()
    try:
        stale_rdp = SimpleNamespace(Connected=2)
        stale_conn = SimpleNamespace(disconnect=MagicMock())
        stale_events = SimpleNamespace(view=view)
        view._rdp = stale_rdp
        view._event_connection = stale_conn
        view._events = stale_events
        view._hwnd = 12345
        view.is_connected = False
        view._set_app_filter = MagicMock()

        destroyed_hwnds: list[int] = []
        fake_user32 = SimpleNamespace(DestroyWindow=lambda h: destroyed_hwnds.append(int(h.value)))

        def _fake_create():
            view._rdp = SimpleNamespace(
                Server="",
                DesktopWidth=0,
                DesktopHeight=0,
                ColorDepth=32,
                AdvancedSettings9=SimpleNamespace(
                    SmartSizing=False,
                    EnableCredSspSupport=False,
                    AuthenticationLevel=0,
                    RedirectDrives=True,
                    RedirectPrinters=True,
                ),
                SecuredSettings3=SimpleNamespace(KeyboardHookMode=0),
                QueryInterface=lambda _iface: SimpleNamespace(Property={}),
                Connect=MagicMock(),
            )

        view._create_control = MagicMock(side_effect=_fake_create)
        view._sync_native_window = MagicMock()
        with (
            patch.object(rdp_mod, "_user32", return_value=fake_user32),
            patch.object(rdp_mod, "_mstsc", return_value=SimpleNamespace(IMsRdpExtendedSettings=object())),
            patch.object(rdp_mod.win_api, "ensure_localhost_rdp_cert_trusted"),
        ):
            view.connect_session(1920, 1080)

        view._set_app_filter.assert_called_once_with(False)
        stale_conn.disconnect.assert_called_once()
        assert stale_events.view is None
        assert destroyed_hwnds == [12345]
        view._create_control.assert_called_once()
        assert view._rdp is not stale_rdp
        view._rdp.Connect.assert_called_once()

        # 若因 Connected == 2 已重建过一次控件后仍连接失败，不再重复无意义销毁重建
        view._rdp = SimpleNamespace(Connected=2)
        view.is_connected = False
        view._create_control.reset_mock()

        def _failing_create():
            _fake_create()
            view._rdp.Connect = MagicMock(side_effect=RuntimeError("connect failed"))

        view._create_control.side_effect = _failing_create
        with (
            patch.object(rdp_mod, "_user32", return_value=fake_user32),
            patch.object(rdp_mod, "_mstsc", return_value=SimpleNamespace(IMsRdpExtendedSettings=object())),
            patch.object(rdp_mod.win_api, "ensure_localhost_rdp_cert_trusted"),
            pytest.raises(RuntimeError, match="connect failed"),
        ):
            view.connect_session(1920, 1080)
        view._create_control.assert_called_once()
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


def test_child_session_launch_task_routes_by_game_state():
    """ChildSession 下 RunBar/F9 Start 应路由：无游戏 -> Launch Game，有游戏 -> Enter Game。"""
    import ok as ok_mod

    from src.tasks.LauncherTask import EnterGameTask, LauncherTask

    launcher_task = object.__new__(LauncherTask)
    launcher_task.name = "Launch Game"
    enter_task = object.__new__(EnterGameTask)
    enter_task.name = "Enter Game"
    executor = SimpleNamespace(onetime_tasks=[launcher_task, enter_task])

    for running, expected in ((False, "Launch Game"), (True, "Enter Game")):
        dm = SimpleNamespace(
            uses_child_session=MagicMock(return_value=True),
            child_session_client=MagicMock(
                return_value=SimpleNamespace(try_call=MagicMock(return_value={"exists": running}))
            ),
        )
        with patch.object(ok_mod.og, "device_manager", dm):
            selected = ok_compat_mod._child_session_launch_task(executor)
        assert selected is not None
        assert selected.name == expected


def test_child_session_launch_task_returns_none_outside_child_session():
    """非 ChildSession 模式必须返回 None，走框架默认 start() 逻辑。"""
    import ok as ok_mod

    from src.tasks.LauncherTask import LauncherTask

    launcher_task = object.__new__(LauncherTask)
    launcher_task.name = "Launch Game"
    executor = SimpleNamespace(onetime_tasks=[launcher_task])
    dm = SimpleNamespace(uses_child_session=MagicMock(return_value=False))
    with patch.object(ok_mod.og, "device_manager", dm):
        assert ok_compat_mod._child_session_launch_task(executor) is None


def test_mcp_runner_cleanup_releases_inputs_without_task_helper(monkeypatch):
    """MCP run_code/harness 没有 release_all_inputs 时，终态清理仍必须释放交互层按键。"""
    from ok.core.mcp_runner import McpTaskRunner

    def _failing_run(self, run_id, load, directory):
        raise RuntimeError("run failed")

    monkeypatch.delattr(McpTaskRunner, ok_compat_mod._PATCHED_FLAG, raising=False)
    monkeypatch.setattr(McpTaskRunner, "_run_task", _failing_run)
    assert ok_compat_mod._patch_mcp_runner_cleanup() is True

    release_all = MagicMock()
    end_foreground_scope = MagicMock()
    runner = SimpleNamespace(
        executor=SimpleNamespace(
            current_task=None,
            interaction=SimpleNamespace(release_all=release_all, end_foreground_scope=end_foreground_scope),
            device_manager=None,
        )
    )
    with pytest.raises(RuntimeError, match="run failed"):
        McpTaskRunner._run_task(runner, "run-1", None, None)
    end_foreground_scope.assert_called_once_with()
    release_all.assert_called_once_with()


def test_executor_pause_and_run_bar_f9_stop_onetime_and_release_inputs(monkeypatch):
    """回归：按 F9 / RunBar 暂停时彻底停掉运行中与排队的单次任务，并立即释放全部键鼠。"""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    apply_ok_script_patches(include_gui=True)

    from ok import og
    from ok.task.TaskExecutor import TaskExecutor
    from ok.ui.qt.shell.run_bar import RunBar, RunState

    release_all = MagicMock()
    running_task = SimpleNamespace(enabled=True, disable=MagicMock(), unpause=MagicMock())
    queued_task = SimpleNamespace(enabled=True, disable=MagicMock(), unpause=MagicMock())

    def _disable_running():
        running_task.enabled = False

    def _disable_queued():
        queued_task.enabled = False

    running_task.disable.side_effect = _disable_running
    queued_task.disable.side_effect = _disable_queued

    fake_executor = SimpleNamespace(
        paused=False,
        interaction=SimpleNamespace(release_all=release_all),
        device_manager=SimpleNamespace(interaction=None),
        onetime_tasks=[running_task, queued_task],
        onetime_task_queue=[queued_task],
        current_task=running_task,
        _wake_executor=MagicMock(),
        reset_scene=MagicMock(),
        pause_start=0.0,
    )
    fake_executor.stop_current_task = lambda: TaskExecutor.stop_current_task(fake_executor)
    fake_executor.pause = lambda task=None: TaskExecutor.pause(fake_executor, task=task)

    fake_bar = SimpleNamespace(
        _compute_state=lambda: RunState("pause", "暂停", task=running_task, queued=1),
        _state=None,
        refresh=MagicMock(),
    )

    with patch.object(og, "executor", fake_executor):
        RunBar.toggle_executor(fake_bar)

    assert running_task.enabled is False
    assert queued_task.enabled is False
    assert fake_executor.onetime_task_queue == []
    assert fake_executor.paused is True
    assert release_all.call_count >= 1
    fake_bar.refresh.assert_called_once()


def test_cleanup_errors_do_not_stop_fallback_release_or_mask_run_error():
    task = SimpleNamespace(
        end_foreground_scope=MagicMock(side_effect=RuntimeError("scope failed")),
        release_all_inputs=MagicMock(side_effect=RuntimeError("task release failed")),
    )
    release_all = MagicMock()
    interaction = SimpleNamespace(end_foreground_scope=MagicMock(), release_all=release_all)
    executor = SimpleNamespace(current_task=task, interaction=interaction, device_manager=None)

    with pytest.raises(RuntimeError, match="run failed"):
        try:
            raise RuntimeError("run failed")
        finally:
            ok_compat_mod._release_executor_inputs(executor)

    task.end_foreground_scope.assert_called_once_with()
    task.release_all_inputs.assert_called_once_with()
    interaction.end_foreground_scope.assert_called_once_with()
    release_all.assert_called_once_with()


def test_executor_pause_does_not_erase_active_time_after_resume(monkeypatch):
    from threading import RLock

    from ok.task.TaskExecutor import TaskExecutor

    from src.tasks.BasePPTask import BasePPTask

    ok_compat_mod._patch_executor_stop_and_release()
    now = [10.0]
    monkeypatch.setattr(ok_compat_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ok_compat_mod.time, "time", lambda: 1000 + now[0])
    executor = SimpleNamespace(
        lock=RLock(), _start_thread_locked=MagicMock(), _wake_executor=MagicMock(),
        paused=False, current_task=None, pause_start=1000, pause_end_time=1000, reset_scene=MagicMock(),
    )
    task = BasePPTask.__new__(BasePPTask)
    task._executor = executor
    before = task.active_time()
    now[0] += 1
    TaskExecutor.pause(executor)
    now[0] += 30
    assert task.active_time() - before == 1
    TaskExecutor.start(executor)
    now[0] += 4
    assert task.active_time() - before == 5


def test_executor_pause_releases_inputs_without_ending_foreground_scope(monkeypatch):
    from ok.task.TaskExecutor import TaskExecutor

    ok_compat_mod._patch_executor_stop_and_release()
    release = MagicMock()
    monkeypatch.setattr(ok_compat_mod, "_release_executor_inputs", release)
    executor = SimpleNamespace(
        paused=False,
        current_task=None,
        reset_scene=MagicMock(),
        _wake_executor=MagicMock(),
        pause_start=0.0,
    )

    assert TaskExecutor.pause(executor) is True

    release.assert_called_once_with(executor, end_scope=False)
