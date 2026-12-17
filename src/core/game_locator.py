"""《星布谷地》（Petit Planet）客户端、启动器与发行渠道动态发现模块。

按以下优先级自动定位本机 ``PetitPlanet.exe``，不硬编码任何个人盘符或用户路径：
1. 环境变量 ``OK_PP_GAME_EXE``（指向可执行文件或所在目录）
2. 调用方传入的 ``running_path``（运行中进程路径或已保存路径）
3. Windows ``UserAssist`` 最近运行记录
4. Windows 卸载注册表与 HoYoPlay / PetitPlanet Launcher 注册表项
5. ``%LOCALAPPDATA%\\PetitPlanet Launcher\\config.ini`` 启动器配置

通过同一安装目录的 Windows 卸载项识别 Google Play Games on PC 渠道标记，
用于决定是否经 ``googleplaygames://`` 协议与官方启动器拉起游戏（不修改任何游戏文件）。
"""

from __future__ import annotations

import codecs
import configparser
import os
import re
import struct
from collections.abc import Iterator
from pathlib import Path

GAME_EXE_NAME = "PetitPlanet.exe"
LAUNCHER_EXE_NAMES = ("launcher.exe", "hyp.exe")
LAUNCHER_WINDOW_EXES = ("HYP.exe", "launcher.exe")
ENV_GAME_EXE = "OK_PP_GAME_EXE"
DEFAULT_GOOGLE_PLAY_PACKAGE = "com.HoYoverse.Planet"
GOOGLE_PLAY_URI_TEMPLATE = "googleplaygames://launch/?pid=2&id={package}"
DEFAULT_GOOGLE_PLAY_URI = GOOGLE_PLAY_URI_TEMPLATE.format(package=DEFAULT_GOOGLE_PLAY_PACKAGE)

# 常见相对布局：直接位于目录内、Petit Planet Game 子目录、或启动器 games 子目录
_RELATIVE_GAME_CANDIDATES = (
    Path(GAME_EXE_NAME),
    Path("Petit Planet Game") / GAME_EXE_NAME,
    Path("games") / "Petit Planet Game" / GAME_EXE_NAME,
)

# 已知注册表键（HKCU），分别对应国际服/国服 HoYoPlay 与独立启动器
_KNOWN_LAUNCHER_REG_KEYS = (
    (r"Software\PetitPlanet Launcher", ""),
    (r"Software\PetitPlanet Launcher", "InstallPath"),
    (r"Software\Cognosphere\HYP\1_0", "InstallPath"),
    (r"Software\miHoYo\HYP\1_1", "InstallPath"),
    (r"Software\miHoYo\HYP\1_1\hyg_cn", "GameInstallPath"),
)

# 启动模式中文/英文映射归一化
_LAUNCH_MODE_ALIASES = {
    "auto": "auto",
    "auto detect": "auto",
    "自动识别": "auto",
    "google_play": "google_play",
    "google play launcher": "google_play",
    "google play 启动器": "google_play",
    "launcher": "launcher",
    "official launcher": "launcher",
    "官方启动器": "launcher",
    "direct": "direct",
    "launch client directly": "direct",
    "直接启动客户端": "direct",
}


def _clean_path_text(raw: str | os.PathLike[str] | None) -> str:
    """去除引号、展开环境变量，并截断注册表命令行参数后缀。"""
    if raw is None:
        return ""
    text = os.path.expandvars(str(raw).strip().strip('"'))
    if not text:
        return ""
    exe_idx = text.casefold().find(".exe")
    if exe_idx >= 0:
        return text[: exe_idx + 4].strip('"')
    return text


def resolve_game_exe_from_path(raw_path: str | os.PathLike[str] | None) -> str | None:
    """从文件或目录路径解析 ``PetitPlanet.exe`` 的真实绝对路径。"""
    cleaned = _clean_path_text(raw_path)
    if not cleaned:
        return None
    target = Path(cleaned)
    if target.is_file() and target.name.casefold() == GAME_EXE_NAME.casefold():
        return str(target.resolve())

    base_dir = target.parent if target.suffix.casefold() == ".exe" else target
    search_roots = (base_dir, base_dir.parent) if base_dir.parent != base_dir else (base_dir,)
    for root in search_roots:
        for rel in _RELATIVE_GAME_CANDIDATES:
            candidate = root / rel
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def _find_from_env() -> str | None:
    """从环境变量 ``OK_PP_GAME_EXE`` 定位游戏路径。"""
    return resolve_game_exe_from_path(os.environ.get(ENV_GAME_EXE))


def _find_from_user_assist() -> str | None:
    """从 Windows Explorer UserAssist 读取最近运行过的 ``PetitPlanet.exe``。"""
    try:
        import winreg
    except ImportError:
        return None

    user_assist_key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\UserAssist"
    suffix = f"\\{GAME_EXE_NAME.casefold()}"
    candidates: list[tuple[int, str]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, user_assist_key) as root:
            for index in range(winreg.QueryInfoKey(root)[0]):
                guid = winreg.EnumKey(root, index)
                try:
                    with winreg.OpenKey(root, rf"{guid}\Count") as count_key:
                        for value_index in range(winreg.QueryInfoKey(count_key)[1]):
                            encoded_path, data, _ = winreg.EnumValue(count_key, value_index)
                            decoded = os.path.expandvars(codecs.decode(encoded_path, "rot_13"))
                            if not decoded.casefold().endswith(suffix):
                                continue
                            candidate = Path(decoded)
                            if not candidate.is_file():
                                continue
                            # UserAssist 二进制记录偏移 60 字节处为 FILETIME（64 位小端整数）
                            last_run = (
                                struct.unpack_from("<Q", data, 60)[0]
                                if isinstance(data, bytes) and len(data) >= 68
                                else 0
                            )
                            candidates.append((last_run, str(candidate.resolve())))
                except OSError:
                    continue
    except OSError:
        return None

    return max(candidates, default=(0, None))[1]


def _read_registry_str(key, value_name: str, winreg) -> str:
    try:
        val, _ = winreg.QueryValueEx(key, value_name)
        return str(val) if val else ""
    except OSError:
        return ""


def _is_petit_planet_registry_entry(subkey_name: str, display_name: str) -> bool:
    merged = f"{subkey_name} {display_name}".casefold()
    return "petit planet" in merged or "petitplanet" in merged or "星布谷地" in merged


def _find_from_registry() -> str | None:
    """从 Windows 卸载注册表与官方启动器注册表项定位游戏路径。"""
    try:
        import winreg
    except ImportError:
        return None

    # 1. 已知启动器键优先，查询成本低
    for subkey, value_name in _KNOWN_LAUNCHER_REG_KEYS:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                raw = _read_registry_str(key, value_name, winreg)
                if found := resolve_game_exe_from_path(raw):
                    return found
        except OSError:
            continue

    for entry in _launcher_entries():
        for field in _INSTALL_FIELDS:
            if found := resolve_game_exe_from_path(entry[field]):
                return found
    return None


_INSTALL_FIELDS = ("InstallPath", "InstallLocation", "LauncherPath", "DisplayIcon", "UninstallString")


def _launcher_entries() -> Iterator[dict[str, str]]:
    """只返回星布谷地的卸载记录，避免把其他 HoYoPlay 产品的渠道用于本游戏。"""
    import winreg

    uninstall_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    views = (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY)
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in views:
            try:
                with winreg.OpenKey(hive, uninstall_key, 0, winreg.KEY_READ | view) as root:
                    for index in range(winreg.QueryInfoKey(root)[0]):
                        try:
                            subkey_name = winreg.EnumKey(root, index)
                            with winreg.OpenKey(root, subkey_name) as subkey:
                                display_name = _read_registry_str(subkey, "DisplayName", winreg)
                                if not _is_petit_planet_registry_entry(subkey_name, display_name):
                                    continue
                                yield {
                                    field: _read_registry_str(subkey, field, winreg)
                                    for field in (*_INSTALL_FIELDS, "Channel")
                                }
                        except OSError:
                            continue
            except OSError:
                continue


def _find_from_launcher_ini(local_app_data: Path | None = None) -> str | None:
    """从官方启动器 ``config.ini`` 读取下载/安装目录并解析游戏路径。"""
    root = local_app_data
    if root is None:
        raw_local = os.environ.get("LOCALAPPDATA", "").strip()
        if not raw_local:
            return None
        root = Path(raw_local)

    config_path = root / "PetitPlanet Launcher" / "config.ini"
    if not config_path.is_file():
        return None

    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(config_path, encoding="utf-8-sig")
    except (OSError, configparser.Error):
        return None

    game_dir = parser.get("Download", "gameDir", fallback="").strip().strip('"')
    return resolve_game_exe_from_path(game_dir)


def calculate_pc_exe_path(running_path: str | None = None) -> str | None:
    """``ok-script`` 回调：自动计算并返回 ``PetitPlanet.exe`` 的本地路径。

    Args:
        running_path: ``DeviceManager`` 传入的当前运行进程路径或历史保存路径，未发现时为 ``None``。

    Returns:
        真实存在的 ``PetitPlanet.exe`` 绝对路径；无法定位时返回 ``None``。
    """
    return (
        _find_from_env()
        or resolve_game_exe_from_path(running_path)
        or _find_from_user_assist()
        or _find_from_registry()
        or _find_from_launcher_ini()
    )


def find_launcher_exe(game_exe: str | os.PathLike[str] | None = None) -> str | None:
    """根据游戏路径向上定位官方启动器（``launcher.exe`` / ``hyp.exe``）。"""
    resolved = resolve_game_exe_from_path(game_exe) if game_exe else calculate_pc_exe_path(None)
    if not resolved:
        return None
    game_path = Path(resolved)
    for folder in game_path.parents[:4]:
        for name in LAUNCHER_EXE_NAMES:
            candidate = folder / name
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def read_game_channel_info(game_exe: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """仅采信能定位到同一客户端的启动器注册表记录，不读取游戏目录内的文件内容。"""
    resolved = resolve_game_exe_from_path(game_exe) if game_exe else calculate_pc_exe_path(None)
    if not resolved:
        return {}
    for entry in _launcher_entries():
        channel = re.fullmatch(r"(\d+)_(\d+)", entry["Channel"].strip())
        if not channel:
            continue
        for field in ("InstallPath", "InstallLocation", "LauncherPath"):
            if not (raw := entry.get(field)):
                continue
            path = Path(_clean_path_text(raw))
            root = path.parent if path.suffix.casefold() == ".exe" else path
            if not root.is_absolute() or Path(resolved) not in (
                root.resolve() / relative for relative in _RELATIVE_GAME_CANDIDATES
            ):
                continue
            info = {"channel": channel[1], "sub_channel": channel[2]}
            if channel[2] == "6":
                info["package_name"] = DEFAULT_GOOGLE_PLAY_PACKAGE
            return info
    return {}


def is_google_play_channel(game_exe: str | os.PathLike[str] | None = None) -> bool:
    """判断本机安装的游戏客户端是否属于 Google Play Games on PC 渠道。"""
    return read_game_channel_info(game_exe).get("sub_channel") == "6"


def is_protocol_registered(scheme: str = "googleplaygames") -> bool:
    """只读检查 Windows 注册表是否已注册指定的自定义 URL 协议。"""
    try:
        import winreg
    except ImportError:
        return False

    clean = scheme.strip().rstrip(":/")
    if not clean:
        return False

    for root, subkey in (
        (winreg.HKEY_CLASSES_ROOT, rf"{clean}\shell\open\command"),
        (winreg.HKEY_CURRENT_USER, rf"Software\Classes\{clean}\shell\open\command"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "")
                if str(val).strip():
                    return True
        except OSError:
            continue
    return False


def get_google_play_launch_uri(
    game_exe: str | os.PathLike[str] | None = None,
    *,
    require_registered: bool = True,
) -> str | None:
    """构造 Google Play Games on PC 的合法启动协议 URL。"""
    if require_registered and not is_protocol_registered("googleplaygames"):
        return None
    return DEFAULT_GOOGLE_PLAY_URI


def normalize_launch_mode(mode: str | None) -> str:
    """将配置中的中英文启动模式归一化为 ``auto`` / ``google_play`` / ``launcher`` / ``direct``。"""
    if not mode:
        return "auto"
    return _LAUNCH_MODE_ALIASES.get(str(mode).strip().casefold(), "auto")


def _validated_google_play_uri(uri: str) -> str | None:
    """自定义参数只交给 Google Play 的游戏启动协议。"""
    if not uri:
        return DEFAULT_GOOGLE_PLAY_URI
    return uri if re.fullmatch(r"googleplaygames://launch/?\?[^\s#]+", uri, re.IGNORECASE) else None


def resolve_launch_target(
    mode: str = "auto",
    *,
    game_exe: str | os.PathLike[str] | None = None,
    custom_uri: str = "",
) -> tuple[str, str | None]:
    """根据启动模式与本机渠道检测结果，返回 ``(实际生效模式, 启动目标路径或协议 URL)``。"""
    normalized = normalize_launch_mode(mode)
    resolved_exe = resolve_game_exe_from_path(game_exe) if game_exe else calculate_pc_exe_path(None)
    uri_override = (custom_uri or "").strip()

    if normalized == "direct":
        return "direct", resolved_exe

    if normalized == "google_play":
        return "google_play", _validated_google_play_uri(uri_override)

    if normalized == "launcher":
        return "launcher", find_launcher_exe(resolved_exe)

    # auto：优先检测是否为 Google Play Games 渠道；否则优先走官方启动器；最后降级为直接启动
    if resolved_exe and is_google_play_channel(resolved_exe) and is_protocol_registered("googleplaygames"):
        return "google_play", _validated_google_play_uri(uri_override)

    if launcher_exe := find_launcher_exe(resolved_exe):
        return "launcher", launcher_exe

    return "direct", resolved_exe
