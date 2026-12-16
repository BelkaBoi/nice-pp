"""地图选中友邻名称 ROI 的离线回归测试（零真实 OCR / 鼠标副作用）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.navigation.beacon_nav import (
    MAP_PORTRAIT_XS,
    MAP_PORTRAIT_Y,
    MAP_SELECTED_NAME_FALLBACK_ROI,
    MAP_SELECTED_NAME_ROI,
    _select_map_target,
)


class _FakeNavRuntime:
    stopped = False

    def __init__(self, frame: np.ndarray, hits: dict[tuple[int, int, int, int], Any]) -> None:
        self._frame = frame
        self._hits = hits
        self.clicks: list[tuple[int, int]] = []
        self.queried_rois: list[tuple[int, int, int, int]] = []

    def capture(self) -> np.ndarray:
        return self._frame

    def click_text(self, *args: Any, **kwargs: Any) -> None:
        return None

    def click(self, x: int, y: int, post_delay: float = 0.0) -> bool:
        self.clicks.append((x, y))
        return True

    def find_text(
        self,
        patterns: Any,
        *,
        roi: Any = None,
        frame: Any = None,
        exact: bool = False,
        regex: bool = False,
    ) -> Any:
        self.queried_rois.append(roi)
        return self._hits.get(roi)


def _map_frame() -> np.ndarray:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for cx in MAP_PORTRAIT_XS:
        frame[MAP_PORTRAIT_Y - 22 : MAP_PORTRAIT_Y + 22, cx - 22 : cx + 22] = 255
    return frame


def test_selected_name_falls_back_to_expanded_roi():
    runtime = _FakeNavRuntime(_map_frame(), {MAP_SELECTED_NAME_FALLBACK_ROI: object()})

    assert _select_map_target(runtime, "Yunguo") is True
    assert runtime.queried_rois[:2] == [MAP_SELECTED_NAME_ROI, MAP_SELECTED_NAME_FALLBACK_ROI]
    assert len(runtime.clicks) == 1


def test_selected_name_primary_roi_short_circuits():
    runtime = _FakeNavRuntime(_map_frame(), {MAP_SELECTED_NAME_ROI: object()})

    assert _select_map_target(runtime, "Glenn") is True
    assert MAP_SELECTED_NAME_FALLBACK_ROI not in runtime.queried_rois


def test_selected_name_absent_scans_every_slot():
    runtime = _FakeNavRuntime(_map_frame(), {})

    assert _select_map_target(runtime, "Mors") is False
    assert len(runtime.clicks) == len(MAP_PORTRAIT_XS)
    assert runtime.queried_rois.count(MAP_SELECTED_NAME_FALLBACK_ROI) == len(MAP_PORTRAIT_XS)
