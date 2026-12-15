"""子会话登录期自启程序防护模块。

用于在 Windows ChildSession 登录期间临时屏蔽会导致宿主桌面弹窗或重复拉起的自启源：
1. 注册表 Run 策略（HKCU / HKLM ``DisableCurrentUserRun``、``DisableLocalMachineRun``）；
2. 当前用户与公共 Startup 文件夹（通过 ``Explorer\\StartupApproved\\StartupFolder`` 标记临时禁用）；
3. Windows Task Scheduler 中归属当前用户的第三方 ``LogonTrigger`` / ``SessionStateChangeTrigger`` 计划任务
   （拦截如 Clash Verge 等以计划任务方式在用户登录时自启并通过单实例 IPC 唤醒宿主窗口的软件）。

所有改动在写入前先持久化备份至注册表；守护结束、显式 ``restore()``、进程退出或下次启动检测到崩溃残留时自动恢复，
且恢复前会校验目标值是否被外部手动改过，避免覆盖用户自身修改。
"""

from __future__ import annotations

import atexit
import os
import threading
import time
import uuid
import winreg
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pywintypes
from ok import Logger

logger = Logger.get_logger(__name__)

# Explorer 在子会话登录后最长约 2 分钟内仍可能延迟触发自启项，默认守护 3 分钟
DEFAULT_HOLD_SECONDS = 180.0
DEFAULT_BACKUP_PATH = r"Software\ok-pp\ChildSessionStartupGuardBackup"

_POLICY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
_APPROVED_PATH = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder"
_TASK_XML_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_FILETIME_EPOCH_OFFSET = 116_444_736_000_000_000
_SYSTEM_SIDS = frozenset({"s-1-5-18", "s-1-5-19", "s-1-5-20"})
_INTERACTIVE_USER_GROUPS = frozenset({"s-1-5-32-545", r"builtin\users", "users"})
_INTERACTIVE_LOGON_TYPES = frozenset({"interactivetoken", "interactivetokenorpassword"})
_NON_LOGON_SESSION_STATES = frozenset({"consoledisconnect", "remotedisconnect", "sessionlock"})

_HIVE_TO_NAME = {
    winreg.HKEY_CURRENT_USER: "HKCU",
    winreg.HKEY_LOCAL_MACHINE: "HKLM",
}
_NAME_TO_HIVE = {name: hive for hive, name in _HIVE_TO_NAME.items()}

_GUARD_LOCK = threading.Lock()


@dataclass(frozen=True)
class RegistryOverride:
    """单条待临时写入的注册表覆盖项。"""

    hive: int
    path: str
    name: str
    value: int | bytes
    value_type: int


class LogonTaskStore(Protocol):
    """计划任务读写协议，便于单测使用内存桩替换真实 Windows Task Scheduler COM 接口。"""

    def list_eligible_tasks(self) -> list[str]: ...

    def is_enabled(self, task_path: str) -> bool | None: ...

    def set_enabled(self, task_path: str, enabled: bool) -> None: ...


def _windows_filetime_now() -> bytes:
    """生成当前 UTC 时间对应的 8 字节 Windows FILETIME。"""
    ft = int(time.time() * 10_000_000) + _FILETIME_EPOCH_OFFSET
    return ft.to_bytes(8, "little", signed=False)


def _make_startup_disabled_bytes() -> bytes:
    """构造 Windows 任务管理器格式的 12 字节 StartupApproved 禁用标记。"""
    return b"\x03\x00\x00\x00" + _windows_filetime_now()


def _is_excluded_startup_file(filename: str) -> bool:
    """跳过系统描述文件以及子会话代理自身快捷方式。"""
    lower = filename.lower()
    return lower == "desktop.ini" or lower.startswith("ok-script-child-session-")


def _is_excluded_task_path(task_path: str) -> bool:
    """排除 Windows 系统目录与本框架/管理器自身的计划任务。"""
    normalized = (task_path or "").strip()
    if not normalized.startswith("\\"):
        normalized = "\\" + normalized
    lower = normalized.lower()
    if (
        lower == "\\microsoft" or lower.startswith(("\\microsoft\\", "\\windows\\")) or lower == "\\windows"
    ):
        return True
    leaf = normalized.rsplit("\\", 1)[-1].lower()
    excluded_prefixes = (
        "ok-script",
        "ok_script",
        "ok-pp",
        "ok_pp",
        "okmanager_childagent_",
        "ok-manager",
        "ok_manager",
    )
    return leaf.startswith(excluded_prefixes)


def _current_user_identity() -> tuple[str, set[str]]:
    """返回当前登录用户的 ``(sid_lower, account_names_lower)``，无权限或非 Windows 时尽力降级。"""
    user_sid = ""
    names: set[str] = set()
    username = (os.environ.get("USERNAME") or "").strip()
    domain = (os.environ.get("USERDOMAIN") or os.environ.get("COMPUTERNAME") or "").strip()
    if username:
        names.add(username.lower())
        if domain:
            names.add(f"{domain}\\{username}".lower())
    try:
        import win32api
        import win32security

        sam_name = win32api.GetUserNameEx(win32api.NameSamCompatible)
        if sam_name:
            names.add(str(sam_name).lower())
            if "\\" in sam_name:
                names.add(str(sam_name).split("\\", 1)[1].lower())
        sid_obj, _, _ = win32security.LookupAccountName(None, sam_name or username)
        user_sid = str(win32security.ConvertSidToStringSid(sid_obj)).lower()
    except (ImportError, pywintypes.error) as exc:
        logger.debug(f"Failed to read current Windows identity; using environment identity: {exc}")
    return user_sid, names


def _resolve_account_sid(account_name: str) -> str:
    """尽力将 ``DOMAIN\\User`` 等账号名解析为字符串 SID，失败时返回空串。"""
    try:
        import win32security

        sid_obj, _, _ = win32security.LookupAccountName(None, account_name)
        return str(win32security.ConvertSidToStringSid(sid_obj)).lower()
    except (ImportError, pywintypes.error):
        return ""


def is_eligible_logon_task(
    task_path: str,
    xml_text: str,
    *,
    user_sid: str,
    account_names: Iterable[str] = (),
    sid_resolver: Any = None,
) -> bool:
    """判定计划任务是否会在当前用户子会话登录时触发且属于可临时屏蔽的第三方任务。"""
    if _is_excluded_task_path(task_path):
        return False
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return False

    ns = {"t": _TASK_XML_NS}
    principals = root.findall("t:Principals/t:Principal", ns)
    if len(principals) != 1:
        return False

    principal = principals[0]
    raw_user = (principal.findtext("t:UserId", default="", namespaces=ns) or "").strip()
    raw_group = (principal.findtext("t:GroupId", default="", namespaces=ns) or "").strip()
    logon_type = (principal.findtext("t:LogonType", default="", namespaces=ns) or "").strip().lower()

    user_sid_l = (user_sid or "").strip().lower()
    names_l = {str(n).strip().lower() for n in account_names if str(n).strip()}

    matches_current_user = False
    if raw_user:
        raw_user_l = raw_user.lower()
        if raw_user_l in _SYSTEM_SIDS:
            return False
        if user_sid_l and raw_user_l == user_sid_l or raw_user_l in names_l:
            matches_current_user = True
        elif not raw_user_l.startswith("s-1-"):
            resolver = sid_resolver or _resolve_account_sid
            resolved_sid = (resolver(raw_user) or "").lower()
            if user_sid_l and resolved_sid == user_sid_l:
                matches_current_user = True
    elif raw_group and raw_group.lower() in _INTERACTIVE_USER_GROUPS and logon_type in _INTERACTIVE_LOGON_TYPES:
        matches_current_user = True

    if not matches_current_user:
        return False

    triggers = root.find("t:Triggers", ns)
    if triggers is None:
        return False
    for trig in triggers:
        tag = trig.tag.rsplit("}", 1)[-1]
        if tag not in ("LogonTrigger", "SessionStateChangeTrigger"):
            continue
        if tag == "SessionStateChangeTrigger":
            state_change = (trig.findtext("t:StateChange", default="", namespaces=ns) or "").strip().lower()
            if state_change in _NON_LOGON_SESSION_STATES:
                continue
        enabled_text = (trig.findtext("t:Enabled", default="true", namespaces=ns) or "true").strip().lower()
        if enabled_text != "false":
            return True
    return False


class WindowsLogonTaskStore:
    """基于 ``Schedule.Service`` COM 接口的 Windows 计划任务读写器。"""

    def __init__(self) -> None:
        self._tls = threading.local()

    def _connect(self) -> tuple[Any, bool]:
        import pythoncom
        import win32com.client

        com_inited = False
        try:
            pythoncom.CoInitialize()
            com_inited = True
        except Exception as exc:
            hresult = getattr(exc, "hresult", None)
            if hresult != _RPC_E_CHANGED_MODE and getattr(exc, "args", [None])[0] != _RPC_E_CHANGED_MODE:
                raise
        service = win32com.client.Dispatch("Schedule.Service")
        service.Connect()
        return service, com_inited

    @staticmethod
    def _uninit(com_inited: bool) -> None:
        if not com_inited:
            return
        try:
            import pythoncom

            pythoncom.CoUninitialize()
        except (ImportError, pywintypes.com_error) as exc:
            logger.debug(f"Failed to release Task Scheduler COM session: {exc}")

    @contextmanager
    def session(self) -> Iterator[None]:
        """在当前线程内复用单次 ``Schedule.Service`` COM 会话，确保所有 COM 对象先于 CoUninitialize 释放。"""
        if getattr(self._tls, "service", None) is not None:
            yield
            return
        com_inited = False
        try:
            service, com_inited = self._connect()
            self._tls.service = service
            del service
            yield
        finally:
            self._tls.service = None
            self._uninit(com_inited)

    def _run_in_session(self, fn: Any) -> Any:
        with self.session():
            return fn(self._tls.service)

    def list_eligible_tasks(self) -> list[str]:
        user_sid, account_names = _current_user_identity()
        if not user_sid and not account_names:
            return []

        def _scan(service: Any) -> list[str]:
            found: list[str] = []
            self._collect(service.GetFolder("\\"), user_sid, account_names, found)
            return sorted(set(found), key=str.casefold)

        try:
            return self._run_in_session(_scan)
        except pywintypes.com_error as exc:
            logger.debug(f"Failed to enumerate logon scheduled tasks (skipped): {exc}")
            return []

    def _collect(self, folder: Any, user_sid: str, account_names: set[str], out: list[str]) -> None:
        try:
            tasks = folder.GetTasks(1)
        except pywintypes.com_error:
            tasks = ()
        for task in tasks:
            try:
                if not bool(task.Enabled):
                    continue
                path = str(task.Path)
                if is_eligible_logon_task(path, str(task.Xml), user_sid=user_sid, account_names=account_names):
                    out.append(path)
            except pywintypes.com_error as exc:
                logger.debug(f"Failed to read logon scheduled task; skipping entry: {exc}")
                continue

        try:
            subfolders = folder.GetFolders(0)
        except pywintypes.com_error:
            subfolders = ()
        for child in subfolders:
            try:
                child_path = str(child.Path)
                if not _is_excluded_task_path(child_path + "\\"):
                    self._collect(child, user_sid, account_names, out)
            except pywintypes.com_error as exc:
                logger.debug(f"Failed to read scheduled task subfolder; skipping folder: {exc}")
                continue

    def is_enabled(self, task_path: str) -> bool | None:
        try:
            return self._run_in_session(lambda service: bool(service.GetFolder("\\").GetTask(task_path).Enabled))
        except pywintypes.com_error:
            return None

    def set_enabled(self, task_path: str, enabled: bool) -> None:
        def _apply(service: Any) -> None:
            task = service.GetFolder("\\").GetTask(task_path)
            task.Enabled = bool(enabled)

        self._run_in_session(_apply)


def _startup_folder_path(*, common: bool) -> Path | None:
    """获取当前用户或公共 Startup 目录路径。"""
    try:
        from win32com.shell import shell, shellcon

        csidl = shellcon.CSIDL_COMMON_STARTUP if common else shellcon.CSIDL_STARTUP
        raw = shell.SHGetFolderPath(0, csidl, None, 0)
        return Path(raw) if raw else None
    except (ImportError, pywintypes.com_error, pywintypes.error):
        return None


def _add_startup_folder_overrides(
    overrides: list[RegistryOverride],
    hive: int,
    folder: Path | None,
    *,
    reg_module: Any = winreg,
) -> None:
    """扫描 Startup 目录，对尚未被用户手动禁用的条目追加 ``StartupApproved`` 禁用项。"""
    if folder is None or not folder.is_dir():
        return

    existing_states: dict[str, bytes] = {}
    try:
        with reg_module.OpenKey(hive, _APPROVED_PATH, 0, reg_module.KEY_READ) as approved:
            idx = 0
            while True:
                try:
                    name, value, _ = reg_module.EnumValue(approved, idx)
                except OSError:
                    break
                idx += 1
                if isinstance(value, (bytes, bytearray)):
                    existing_states[str(name).lower()] = bytes(value)
    except OSError:
        pass

    try:
        entries = list(folder.iterdir())
    except OSError:
        return

    for entry in entries:
        if not entry.is_file():
            continue
        name = entry.name
        if _is_excluded_startup_file(name):
            continue
        state = existing_states.get(name.lower())
        # Windows 任务管理器以首字节奇数表示已禁用；用户本就禁用的项不触碰
        if state and (state[0] & 1) == 1:
            continue
        overrides.append(
            RegistryOverride(
                hive=hive,
                path=_APPROVED_PATH,
                name=name,
                value=_make_startup_disabled_bytes(),
                value_type=reg_module.REG_BINARY,
            )
        )


def build_default_overrides(
    *,
    reg_module: Any = winreg,
    user_startup_dir: Path | None = None,
    common_startup_dir: Path | None = None,
) -> list[RegistryOverride]:
    """构建默认注册表与 Startup 目录覆盖列表。"""
    overrides = [
        RegistryOverride(
            hive=reg_module.HKEY_CURRENT_USER,
            path=_POLICY_PATH,
            name="DisableCurrentUserRun",
            value=1,
            value_type=reg_module.REG_DWORD,
        ),
        RegistryOverride(
            hive=reg_module.HKEY_LOCAL_MACHINE,
            path=_POLICY_PATH,
            name="DisableLocalMachineRun",
            value=1,
            value_type=reg_module.REG_DWORD,
        ),
    ]
    user_dir = user_startup_dir if user_startup_dir is not None else _startup_folder_path(common=False)
    common_dir = common_startup_dir if common_startup_dir is not None else _startup_folder_path(common=True)
    _add_startup_folder_overrides(overrides, reg_module.HKEY_CURRENT_USER, user_dir, reg_module=reg_module)
    _add_startup_folder_overrides(overrides, reg_module.HKEY_LOCAL_MACHINE, common_dir, reg_module=reg_module)
    return overrides


def _read_value(key: Any, name: str, *, reg_module: Any = winreg) -> tuple[bool, Any, int]:
    try:
        value, value_type = reg_module.QueryValueEx(key, name)
        return True, value, int(value_type)
    except FileNotFoundError:
        return False, None, 0


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (bytes, bytearray)) and isinstance(right, (bytes, bytearray)):
        return bytes(left) == bytes(right)
    return left == right


def _enum_subkey_names(key: Any, *, reg_module: Any = winreg) -> list[str]:
    names: list[str] = []
    idx = 0
    while True:
        try:
            names.append(str(reg_module.EnumKey(key, idx)))
        except OSError:
            break
        idx += 1
    return names


def _restore_single_backup(
    backup_key: Any,
    *,
    reg_module: Any = winreg,
    task_store: LogonTaskStore | None = None,
) -> None:
    has_task, task_path, _ = _read_value(backup_key, "Task", reg_module=reg_module)
    if has_task and isinstance(task_path, str) and task_path:
        store = task_store or WindowsLogonTaskStore()
        if store.is_enabled(task_path) is False:
            store.set_enabled(task_path, True)
        return

    has_hive, hive_name, _ = _read_value(backup_key, "Hive", reg_module=reg_module)
    has_path, target_path, _ = _read_value(backup_key, "Path", reg_module=reg_module)
    has_name, value_name, _ = _read_value(backup_key, "Name", reg_module=reg_module)
    has_applied, applied_val, _ = _read_value(backup_key, "Applied", reg_module=reg_module)
    if not (has_hive and has_path and has_name and has_applied):
        return

    hive = _NAME_TO_HIVE.get(str(hive_name))
    if hive is None:
        return

    try:
        with reg_module.OpenKey(
            hive,
            str(target_path),
            0,
            reg_module.KEY_READ | reg_module.KEY_SET_VALUE,
        ) as target_key:
            cur_exists, cur_val, _ = _read_value(target_key, str(value_name), reg_module=reg_module)
            if not cur_exists or not _values_equal(cur_val, applied_val):
                return
            has_prev, prev_val, prev_type = _read_value(backup_key, "Previous", reg_module=reg_module)
            if has_prev:
                reg_module.SetValueEx(target_key, str(value_name), 0, prev_type, prev_val)
            else:
                try:
                    reg_module.DeleteValue(target_key, str(value_name))
                except FileNotFoundError:
                    pass
    except FileNotFoundError:
        # 目标父键已被外部删除，等同于当前值不再等于 Applied，不重建父键并允许清理备份项
        return


def restore_pending_startup_guard(
    *,
    backup_path: str = DEFAULT_BACKUP_PATH,
    backup_hive: int = winreg.HKEY_CURRENT_USER,
    reg_module: Any = winreg,
    task_store: LogonTaskStore | None = None,
) -> bool:
    """恢复注册表备份中尚未归还的自启设置与计划任务（崩溃自愈入口）。"""
    all_restored = True
    effective_store = task_store
    with _GUARD_LOCK:
        try:
            with reg_module.OpenKey(
                backup_hive,
                backup_path,
                0,
                reg_module.KEY_READ | reg_module.KEY_WRITE,
            ) as root_backup:
                subkeys = _enum_subkey_names(root_backup, reg_module=reg_module)
                if subkeys and effective_store is None:
                    effective_store = WindowsLogonTaskStore()
                for subkey_name in subkeys:
                    try:
                        with reg_module.OpenKey(root_backup, subkey_name, 0, reg_module.KEY_READ) as entry_key:
                            _restore_single_backup(entry_key, reg_module=reg_module, task_store=effective_store)
                        reg_module.DeleteKey(root_backup, subkey_name)
                    except OSError as exc:
                        logger.warning(f"Restoring startup guard backup {subkey_name} failed; keeping it for retry next time: {exc}")
                        all_restored = False
                    except pywintypes.com_error as exc:
                        logger.warning(f"Restoring startup guard backup {subkey_name} threw an exception; keeping it for retry next time: {exc}")
                        all_restored = False
        except FileNotFoundError:
            return True
        except OSError as exc:
            logger.debug(f"Failed to read startup guard backup root key: {exc}")
            return False
    return all_restored


class StartupAppsLogonGuard:
    """子会话登录期自启程序守护（兼容 ``ok.child_session.host.StartupAppsLogonGuard`` 签名）。"""

    def __init__(
        self,
        timeout: float = DEFAULT_HOLD_SECONDS,
        *,
        overrides: Iterable[RegistryOverride] | None = None,
        task_paths: Iterable[str] | None = None,
        backup_path: str = DEFAULT_BACKUP_PATH,
        backup_hive: int = winreg.HKEY_CURRENT_USER,
        reg_module: Any = winreg,
        task_store: LogonTaskStore | None = None,
    ):
        self._lock = threading.Lock()
        self._restored = False
        self._timer: threading.Timer | None = None
        self._backup_path = backup_path
        self._backup_hive = backup_hive
        self._reg = reg_module
        self._task_store: LogonTaskStore = task_store if task_store is not None else WindowsLogonTaskStore()
        self.applied_overrides: list[str] = []
        self.disabled_tasks: list[str] = []
        self.failed_tasks: list[str] = []

        # 先恢复历史崩溃可能遗留的未归还备份，再读取当前真实基准状态并施加本次保护
        restore_pending_startup_guard(
            backup_path=self._backup_path,
            backup_hive=self._backup_hive,
            reg_module=self._reg,
            task_store=self._task_store,
        )

        with _GUARD_LOCK:
            target_overrides = (
                list(overrides)
                if overrides is not None
                else build_default_overrides(reg_module=self._reg)
            )
            for item in target_overrides:
                self._try_apply_override(item)

            target_tasks = (
                list(task_paths)
                if task_paths is not None
                else self._task_store.list_eligible_tasks()
            )
            if target_tasks:
                session_fn = getattr(self._task_store, "session", None)
                if callable(session_fn):
                    try:
                        with session_fn():
                            for path in target_tasks:
                                self._try_disable_task(path)
                    except pywintypes.com_error as exc:
                        logger.debug(f"Failed to open Task Scheduler session (skipped): {exc}")
                else:
                    for path in target_tasks:
                        self._try_disable_task(path)

        if self.applied_overrides or self.disabled_tasks:
            logger.info(
                f"Child session startup guard active: registry/startup folders={len(self.applied_overrides)} entries, "
                f"logon scheduled tasks={len(self.disabled_tasks)} entries ({self.disabled_tasks})"
            )

        atexit.register(self.restore)
        if timeout and timeout > 0:
            self._timer = threading.Timer(float(timeout), self.restore)
            self._timer.daemon = True
            self._timer.start()

    def _create_backup_key(self) -> tuple[str, Any]:
        subkey_name = uuid.uuid4().hex
        subkey = f"{self._backup_path}\\{subkey_name}"
        handle = self._reg.CreateKeyEx(
            self._backup_hive,
            subkey,
            0,
            self._reg.KEY_READ | self._reg.KEY_SET_VALUE,
        )
        return subkey_name, handle

    def _delete_backup_key(self, subkey_name: str) -> None:
        """目标写入失败时回滚刚刚落盘的孤立备份键，防止后续误恢复或键积累。"""
        try:
            with self._reg.OpenKey(
                self._backup_hive,
                self._backup_path,
                0,
                self._reg.KEY_READ | self._reg.KEY_WRITE,
            ) as root_backup:
                self._reg.DeleteKey(root_backup, subkey_name)
        except OSError:
            pass

    def _try_apply_override(self, item: RegistryOverride) -> None:
        hive_name = _HIVE_TO_NAME.get(item.hive)
        if hive_name is None:
            return
        backup_name: str | None = None
        try:
            with self._reg.CreateKeyEx(
                item.hive,
                item.path,
                0,
                self._reg.KEY_READ | self._reg.KEY_SET_VALUE,
            ) as key:
                exists, previous, prev_type = _read_value(key, item.name, reg_module=self._reg)
                if exists and _values_equal(previous, item.value):
                    return
                # 必须先落盘完整备份再改目标键，防止中途进程崩溃导致无法还原
                backup_name, backup_handle = self._create_backup_key()
                with backup_handle as backup:
                    if exists:
                        self._reg.SetValueEx(backup, "Previous", 0, prev_type, previous)
                    self._reg.SetValueEx(backup, "Applied", 0, item.value_type, item.value)
                    self._reg.SetValueEx(backup, "Path", 0, self._reg.REG_SZ, item.path)
                    self._reg.SetValueEx(backup, "Name", 0, self._reg.REG_SZ, item.name)
                    self._reg.SetValueEx(backup, "Hive", 0, self._reg.REG_SZ, hive_name)
                self._reg.SetValueEx(key, item.name, 0, item.value_type, item.value)
                self.applied_overrides.append(f"{hive_name}\\{item.path}\\{item.name}")
        except OSError as exc:
            if backup_name is not None:
                self._delete_backup_key(backup_name)
            logger.debug(f"Writing startup override {hive_name}\\{item.path}\\{item.name} failed (skipped): {exc}")

    def _try_disable_task(self, task_path: str) -> None:
        backup_name: str | None = None
        try:
            if self._task_store.is_enabled(task_path) is not True:
                return
            backup_name, backup_handle = self._create_backup_key()
            with backup_handle as backup:
                self._reg.SetValueEx(backup, "Task", 0, self._reg.REG_SZ, task_path)
            self._task_store.set_enabled(task_path, False)
            self.disabled_tasks.append(task_path)
        except (OSError, pywintypes.com_error) as exc:
            if backup_name is not None:
                self._delete_backup_key(backup_name)
            self.failed_tasks.append(task_path)
            logger.debug(f"Temporarily disabling logon scheduled task {task_path} failed: {exc}")

    def restore(self) -> None:
        with self._lock:
            if self._restored:
                return
            self._restored = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()
        atexit.unregister(self.restore)
        restore_pending_startup_guard(
            backup_path=self._backup_path,
            backup_hive=self._backup_hive,
            reg_module=self._reg,
            task_store=self._task_store,
        )
