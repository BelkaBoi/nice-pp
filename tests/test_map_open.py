"""open_map 的地图打开回退行为单元测试（全 mock 隔离，零真实窗口/键鼠副作用）。"""

from __future__ import annotations

import numpy as np
import pytest

from src.navigation.beacon_nav import open_map


class _FakeRuntime:
    """记录按键/点击并可按状态切换 find_text 结果的假 PPRuntime。"""

    def __init__(self) -> None:
        self.stopped = False
        self.keys: list[str] = []
        self._map_open = False
        self._click_hits: dict[tuple, bool] = {}
        self.frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

    def capture(self) -> np.ndarray:
        return self.frame

    def press_key(self, key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        self.keys.append(key)

    def click_text(self, target, roi=None, post_delay: float = 0.0, exact: bool = False):
        key = tuple(target) if isinstance(target, (tuple, list)) else (target,)
        return object() if self._click_hits.get(key, False) else None

    def find_text(self, target, roi=None, frame=None, exact: bool = False):
        if not self._map_open:
            return None
        targets = target if isinstance(target, (tuple, list)) else (target,)
        for t in targets:
            if t in ("区域负荷显示", "区域负荷", "Area Load", "Area Load Display", "Region Load", "Region Load Display"):
                return object()
        return None


def test_open_map_returns_true_when_already_open():
    rt = _FakeRuntime()
    rt._map_open = True
    assert open_map(rt) is True
    assert rt.keys == []


def test_open_map_uses_m_hotkey_first():
    rt = _FakeRuntime()
    rt._map_open = False

    def _open_after_map():
        rt._map_open = True

    def _press(key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        rt.keys.append(key)
        if key == "map":
            _open_after_map()

    rt.press_key = _press
    assert open_map(rt) is True
    assert rt.keys == ["map"]


def test_open_map_retries_m_before_phone_menu():
    rt = _FakeRuntime()
    rt._map_open = False

    def _press(key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        rt.keys.append(key)
        if len(rt.keys) == 2 and key == "map":
            rt._map_open = True

    rt.press_key = _press
    assert open_map(rt) is True
    assert rt.keys == ["map", "map"]


def test_open_map_falls_back_to_m_when_phone_menu_fails():
    """手机菜单点「地图」失败后必须关闭手机菜单再用 M 快捷键，且反复验证。"""
    rt = _FakeRuntime()
    rt._map_open = False
    rt._click_hits[("地图", "Map")] = False

    keys: list[str] = []

    def _press(key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        keys.append(key)

    rt.press_key = _press
    assert open_map(rt) is False
    # 两次 M 前导 + 两次手机菜单失败回退（每个回退先 Esc 关菜单再按 M）
    assert keys == ["map", "map", "phone", "phone", "map", "phone", "phone", "map"]


@pytest.mark.parametrize("map_opens_via_phone", [True, False])
def test_open_map_phone_menu_click_hit_skips_m_fallback(map_opens_via_phone):
    """手机菜单点击「地图」成功时不额外按 M 回退；点击后地图仍未打开则继续循环验证。"""
    rt = _FakeRuntime()
    rt._map_open = False
    rt._click_hits[("地图", "Map")] = True

    keys: list[str] = []

    def _press(key: str, *, post_delay: float = 0.0, **kwargs) -> None:
        keys.append(key)
        if map_opens_via_phone and key == "phone" and len([k for k in keys if k == "phone"]) == 1:
            rt._map_open = True

    rt.press_key = _press
    if map_opens_via_phone:
        assert open_map(rt) is True
        # 前两次仍优先 M；第三次走手机菜单，点中「地图」后地图打开
        assert keys == ["map", "map", "phone"]
    else:
        # 手机菜单点中「地图」但地图仍未识别：循环继续直到 4 次尝试结束
        assert open_map(rt) is False
        assert keys.count("map") == 2
        assert keys.count("phone") == 2