"""《星布谷地》3D 青色信标视觉伺服寻路与星空街市传送模块（三模式后台兼容）。

利用游戏内置「地图 → 寻找友邻」青色靶心信标：
- 比例闭环相对转镜（``runtime.move_camera``）居中追踪信标，并自动校正垂直鼠标反转极性；
- 自动切换冲刺、遇低矮障碍自动跳跃、卡阻时结合左右近海方位执行避海侧绕脱困；
- 检测到 ``[F] <目标名>`` 立即停步，支持自动与艾莎莎尼对话传送至星空街市。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from ok import Logger

from src.runtime.pp_runtime import find_text_multiline
from src.runtime.task_clock import task_time
from src.vision.jump_vision import has_jump_prompt as _has_jump_prompt
from src.vision.paths import vision_path

logger = Logger.get_logger(__name__)

MAP_HEADER_ROI = (900, 12, 260, 72)
MAP_TABS_ROI = (50, 500, 440, 88)
MAP_PORTRAITS_ROI = (30, 570, 1020, 125)
MAP_PORTRAIT_Y = 628
MAP_PORTRAIT_XS = (107, 211, 315, 418, 521, 625, 729, 833, 937)
MAP_SELECTED_NAME_ROI = (990, 425, 270, 75)
# 带亲密度/每日互动面板时名字整体上移（实测云果名字在 y≈345），原 ROI 只覆盖按钮文字，需要一份上扩的回退区
MAP_SELECTED_NAME_FALLBACK_ROI = (980, 250, 295, 300)
MAP_TRACK_BTN_ROI = (990, 485, 270, 90)
MAP_TRACK_BTN_FALLBACK = (1135, 527)
MAP_CLOSE_PT = (1222, 40)

BEACON_SEARCH_ROI = (20, 40, 1240, 610)
BEACON_THRESHOLD = 0.82
BEACON_MIN_PATCH_STD = 32.0
BEACON_PITCH_MIN_Y = 175
BEACON_PITCH_MAX_Y = 310
BEACON_PITCH_TARGET_Y = 235
BEACON_BEHIND_Y = 555

SPRINT_GLOW_ROI = (1205, 655, 43, 40)
INTERACT_F_ROI = (830, 340, 50, 180)
INTERACT_F_THRESHOLD = 0.84

DIALOGUE_CHOICE_ROI = (800, 230, 440, 290)
DIALOGUE_BUBBLE_ROI = (360, 535, 560, 145)
BAZAAR_HUD_ROI = (1040, 0, 220, 105)

_NPC_TEMPLATES: dict[str, tuple[str, ...]] = {
    "艾莎莎尼": ("nav", "npc_aisashani.png"),
    "Elsasani": ("nav", "npc_aisashani.png"),
}
_NPC_KEY_ALIASES: dict[str, str] = {
    "艾莎莎尼": "艾莎莎尼",
    "elsasani": "艾莎莎尼",
    "esassani": "艾莎莎尼",
    "elsa": "艾莎莎尼",
}
_NPC_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "艾莎莎尼": ("艾莎莎尼", "Elsasani", "Esassani", "Elsa"),
    "elsasani": ("Elsasani", "艾莎莎尼", "Esassani", "Elsa"),
    "esassani": ("Esassani", "Elsasani", "艾莎莎尼", "Elsa"),
}
_MAP_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "友邻": ("友邻", "Neighbors", "Neighbor"),
    "neighbors": ("Neighbors", "Neighbor", "友邻"),
    "neighbor": ("Neighbor", "Neighbors", "友邻"),
    "设施": ("设施", "Facilities", "Facility"),
    "facilities": ("Facilities", "Facility", "设施"),
    "facility": ("Facility", "Facilities", "设施"),
    "房屋": ("房屋", "Houses", "House", "Homes", "Home"),
    "houses": ("Houses", "House", "Homes", "Home", "房屋"),
    "house": ("House", "Houses", "Homes", "Home", "房屋"),
}
_TRACKING_BANNER_KEYWORDS = ("正在寻找", "Tracking", "Finding", "Searching", "Seeking", "Looking for")
_TRACK_CANCEL_KEYWORDS = (
    "取消寻找",
    "取消追踪",
    "取消",
    "Cancel Tracking",
    "Stop Tracking",
    "Cancel Find",
    "Stop",
    "Cancel",
)
_TRACK_START_KEYWORDS = (
    "寻找友邻",
    "寻找设施",
    "寻找房屋",
    "寻找",
    "追踪",
    "Find Neighbor",
    "Find Neighbors",
    "Find Facility",
    "Find House",
    "Find",
    "Track",
    "Tracking",
    "Locate",
)


def _category_keywords(category: str) -> tuple[str, ...]:
    if not category:
        return ()
    return _MAP_CATEGORY_KEYWORDS.get(category, _MAP_CATEGORY_KEYWORDS.get(category.casefold(), (category,)))


def _target_keywords(name: str) -> tuple[str, ...]:
    if not name:
        return ()
    aliases = _NPC_TARGET_ALIASES.get(name.casefold(), (name,))
    keywords: list[str] = []
    for alias in aliases:
        if alias and alias not in keywords:
            keywords.append(alias)
        if len(alias) >= 3 and any("\u4e00" <= ch <= "\u9fff" for ch in alias):
            for part in (alias[:2], alias[-2:]):
                if part and part not in keywords:
                    keywords.append(part)
    return tuple(keywords)


def _load_bgr(*parts: str) -> np.ndarray | None:
    path = vision_path(*parts)
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _circular_mask(h: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) / 2.0 - 0.8
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2).astype(np.uint8) * 255


def _match_template(
    frame: np.ndarray,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float,
    mask: np.ndarray | None = None,
    min_patch_std: float = 0.0,
) -> tuple[int, int, float] | None:
    if tpl is None:
        return None
    rx, ry, rw, rh = roi
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    if mask is not None:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    else:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
    for _ in range(4):
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        if score < threshold:
            return None
        lx, ly = int(max_loc[0]), int(max_loc[1])
        if min_patch_std > 0.0:
            patch = crop[ly : ly + th, lx : lx + tw]
            if float(np.std(patch)) < min_patch_std:
                y0, y1 = max(0, ly - th // 2), min(res.shape[0], ly + th // 2 + 1)
                x0, x1 = max(0, lx - tw // 2), min(res.shape[1], lx + tw // 2 + 1)
                res[y0:y1, x0:x1] = 0.0
                continue
        return (rx + lx + tw // 2, ry + ly + th // 2, score)
    return None


def is_in_bazaar(runtime: Any, frame: np.ndarray | None = None) -> bool:
    """右上角出现 `街市导览` / `Bazaar Guide` 时判定当前位于星空街市。"""
    img = runtime.capture() if frame is None else frame
    return find_text_multiline(runtime, ("街市导览", "Bazaar Guide"), roi=BAZAAR_HUD_ROI, frame=img) is not None


def _is_map_open(runtime: Any, frame: np.ndarray) -> bool:
    if runtime.find_text(
        ("区域负荷显示", "区域负荷", "Area Load", "Area Load Display", "Region Load", "Region Load Display"),
        roi=MAP_HEADER_ROI,
        frame=frame,
    ) is not None:
        return True
    return runtime.find_text(
        ("友邻", "设施", "房屋", "Neighbors", "Neighbor", "Facilities", "Facility", "Houses", "House", "Homes"),
        roi=MAP_TABS_ROI,
        frame=frame,
    ) is not None


def _slot_has_portrait(frame: np.ndarray, cx: int, cy: int = MAP_PORTRAIT_Y) -> bool:
    bg = frame[675:705, 860:1040].mean(axis=(0, 1))
    patch = frame[cy - 22 : cy + 22, cx - 22 : cx + 22]
    if patch.size == 0:
        return False
    diff = np.linalg.norm(patch.astype(np.float32) - bg, axis=2)
    return float(np.mean(diff > 30.0)) >= 0.25


def open_map(runtime: Any) -> bool:
    """打开星球大地图（优先 M 快捷键，手机菜单失败时显式关闭菜单再按 M）。"""
    for attempt in range(4):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if _is_map_open(runtime, frame):
            return True
        if attempt < 2:
            runtime.press_key("map", post_delay=0.9, allow_brief_focus=True)
            continue

        # 手机菜单路线：打开手机并点击「地图」应用
        runtime.press_key("phone", post_delay=0.8, allow_brief_focus=True)
        if runtime.click_text(("地图", "Map"), roi=(90, 140, 410, 440), post_delay=0.9) is not None:
            continue
        # 手机菜单失败（OCR 未命中/布局不同）：先关闭手机菜单，再按 M 快捷键直接打开地图
        runtime.press_key("phone", post_delay=0.5, allow_brief_focus=True)
        runtime.press_key("map", post_delay=0.9, allow_brief_focus=True)
    return _is_map_open(runtime, runtime.capture())


def _is_already_tracking_on_hud(runtime: Any, frame: np.ndarray, target_name: str) -> bool:
    if _is_map_open(runtime, frame) or not target_name:
        return False
    banner_roi = (15, 130, 280, 130)
    if runtime.find_text(_TRACKING_BANNER_KEYWORDS, roi=banner_roi, frame=frame) is None:
        return False
    return runtime.find_text(_target_keywords(target_name), roi=banner_roi, frame=frame) is not None


def _close_map_safe(runtime: Any, *, max_attempts: int = 3) -> bool:
    for _ in range(max(1, int(max_attempts))):
        if getattr(runtime, "stopped", False):
            return False
        frame = runtime.capture()
        if frame is None or not _is_map_open(runtime, frame):
            return True
        runtime.press_key("map", post_delay=0.45, allow_brief_focus=True)
        if getattr(runtime, "stopped", False):
            return False
        after_m = runtime.capture()
        if after_m is None or not _is_map_open(runtime, after_m):
            return True
        runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.45)
    final_f = runtime.capture()
    return final_f is None or not _is_map_open(runtime, final_f)


def _hit_xy(hit: object) -> tuple[int, int] | None:
    if hit is None:
        return None
    center = getattr(hit, "center", None)
    if isinstance(center, (tuple, list)) and len(center) == 2:
        return (round(float(center[0])), round(float(center[1])))
    box = getattr(hit, "box", None)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return (
            round(float(box[0]) + float(box[2]) * 0.5),
            round(float(box[1]) + float(box[3]) * 0.5),
        )
    cx, cy = getattr(hit, "cx", None), getattr(hit, "cy", None)
    if cx is not None and cy is not None:
        return (round(float(cx)), round(float(cy)))
    if isinstance(hit, (tuple, list)) and len(hit) == 2:
        return (round(float(hit[0])), round(float(hit[1])))
    return None


def _selected_name_matches(runtime: Any, frame: np.ndarray | None, target_name: str) -> bool:
    """判断右侧信息面板是否已选中目标友邻。

    社交信息面板的高度随亲密度/每日互动项变化，名字会整体上移或下移；
    先查原 ROI 保证既有布局不变，未命中再查上扩的回退区。
    """
    if frame is None:
        return False
    keywords = _target_keywords(target_name)
    if runtime.find_text(keywords, roi=MAP_SELECTED_NAME_ROI, frame=frame) is not None:
        return True
    return runtime.find_text(keywords, roi=MAP_SELECTED_NAME_FALLBACK_ROI, frame=frame) is not None


def _select_map_target(runtime: Any, target_name: str, *, category: str = "友邻") -> bool:
    frame = runtime.capture()
    if category and callable(getattr(runtime, "click_text", None)):
        runtime.click_text(_category_keywords(category), roi=MAP_TABS_ROI, post_delay=0.45, frame=frame)
        frame = runtime.capture()

    tpl_key = _NPC_KEY_ALIASES.get(target_name.casefold(), target_name)
    tpl_parts = _NPC_TEMPLATES.get(tpl_key) or _NPC_TEMPLATES.get(target_name)
    if tpl_parts:
        tpl = _load_bgr(*tpl_parts)
        hit = _match_template(frame, tpl, MAP_PORTRAITS_ROI, threshold=0.80)
        if hit is not None:
            runtime.click(hit[0], hit[1], post_delay=0.6)
            check = runtime.capture()
            if _selected_name_matches(runtime, check, target_name):
                return True

    frame = runtime.capture()
    for sx in MAP_PORTRAIT_XS:
        if runtime.stopped:
            return False
        if not _slot_has_portrait(frame, sx):
            continue
        runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.45)
        check = runtime.capture()
        if _selected_name_matches(runtime, check, target_name):
            return True
    return False


def _click_cancel_track_btn(runtime: Any, frame: np.ndarray | None) -> bool:
    if frame is None:
        return False
    hit = runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=frame)
    if hit is None:
        return False
    click_text_fn = getattr(runtime, "click_text", None)
    if (callable(click_text_fn)) and (
        click_text_fn(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.55, frame=frame) is not None
    ):
        return True
    pt = _hit_xy(hit) or MAP_TRACK_BTN_FALLBACK
    runtime.click(pt[0], pt[1], post_delay=0.55)
    return True


def start_map_tracking(
    runtime: Any,
    target_name: str,
    *,
    category: str = "友邻",
    map_already_open: bool = False,
) -> bool:
    """打开地图并启动指定友邻/设施的青色信标追踪。"""
    if map_already_open:
        cur = runtime.capture()
        if cur is None or not _is_map_open(runtime, cur):
            if cur is not None and _is_already_tracking_on_hud(runtime, cur, target_name):
                return True
            if not open_map(runtime):
                runtime.log("Could not open the map; auto-navigation cannot start.")
                return False
    else:
        initial = runtime.capture()
        if _is_already_tracking_on_hud(runtime, initial, target_name):
            return True
        if not open_map(runtime):
            runtime.log("Could not open the map; auto-navigation cannot start.")
            return False

    if not _select_map_target(runtime, target_name, category=category):
        runtime.log(f"Not found in map category '{category}': target '{target_name}'.")
        _close_map_safe(runtime)
        return False

    btn_frame = runtime.capture()
    if runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=btn_frame) is None:
        click_text_fn = getattr(runtime, "click_text", None)
        clicked = (
            click_text_fn(_TRACK_START_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.9, frame=btn_frame)
            if callable(click_text_fn)
            else None
        )
        if clicked is None:
            runtime.click(MAP_TRACK_BTN_FALLBACK[0], MAP_TRACK_BTN_FALLBACK[1], post_delay=0.9)

    try:
        closed = _close_map_safe(runtime)
    except Exception:
        if not getattr(runtime, "stopped", False):
            try:
                cancel_map_tracking(runtime, target_name=target_name, category=category, map_already_open=True)
            except Exception:
                logger.exception("Tracking rollback failed after map close failure")
        raise
    if not closed:
        if not getattr(runtime, "stopped", False):
            try:
                cancel_map_tracking(runtime, target_name=target_name, category=category, map_already_open=True)
            except Exception:
                logger.exception("Tracking rollback failed while the map remained open")
        return False
    return True


def cancel_map_tracking(
    runtime: Any,
    *,
    target_name: str | None = None,
    category: str = "友邻",
    map_already_open: bool = False,
) -> bool:
    """在大地图中取消当前追踪信标并安全关闭地图。"""
    if getattr(runtime, "stopped", False):
        return False
    if map_already_open:
        cur = runtime.capture()
        if (cur is None or not _is_map_open(runtime, cur)) and not open_map(runtime):
            return False
    elif not open_map(runtime):
        return False

    canceled = False
    try:
        frame = runtime.capture()
        if _click_cancel_track_btn(runtime, frame):
            canceled = True
        if not canceled and target_name and _select_map_target(runtime, target_name, category=category):
            canceled = _click_cancel_track_btn(runtime, runtime.capture())
        if not canceled:
            frame = runtime.capture()
            if category and callable(getattr(runtime, "click_text", None)):
                runtime.click_text(_category_keywords(category), roi=MAP_TABS_ROI, post_delay=0.45, frame=frame)
                frame = runtime.capture()
            if frame is not None:
                for sx in MAP_PORTRAIT_XS:
                    if getattr(runtime, "stopped", False):
                        break
                    if not _slot_has_portrait(frame, sx):
                        continue
                    runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.4)
                    if _click_cancel_track_btn(runtime, runtime.capture()):
                        canceled = True
                        break
    finally:
        if not getattr(runtime, "stopped", False):
            _close_map_safe(runtime)
    return canceled


def _is_sprinting(frame: np.ndarray) -> bool:
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if h < ry + rh or w < rx + rw or rw <= 0 or rh <= 0:
        return False

    pad = 12
    ox0, oy0 = max(0, rx - pad), max(0, ry - pad)
    ox1, oy1 = min(w, rx + rw + pad), min(h, ry + rh + pad)
    ext_hsv = cv2.cvtColor(frame[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2HSV)
    ix0, iy0 = rx - ox0, ry - oy0
    ix1, iy1 = ix0 + rw, iy0 + rh

    eh, es, ev = ext_hsv[:, :, 0], ext_hsv[:, :, 1], ext_hsv[:, :, 2]
    gold_all = (eh >= 15) & (eh <= 36) & (es >= 75) & (ev >= 155)
    gold_hi = (eh >= 15) & (eh <= 36) & (es >= 135) & (ev >= 200)

    inner_gold_m = gold_all[iy0:iy1, ix0:ix1]
    inner_gold = float(np.mean(inner_gold_m))
    if inner_gold < 0.08 or inner_gold >= 0.92:
        return False
    inner_s = es[iy0:iy1, ix0:ix1]
    inner_v = ev[iy0:iy1, ix0:ix1]
    if float(np.std(inner_v)) < 12.0 and float(np.std(inner_s)) < 18.0:
        return False

    outer_count = int(gold_all.size) - int(inner_gold_m.size)
    if outer_count <= 0:
        return False
    outer_mask = np.ones(gold_all.shape, dtype=bool)
    outer_mask[iy0:iy1, ix0:ix1] = False
    outer_gold_m = gold_all & outer_mask
    outer_gold = float(np.count_nonzero(outer_gold_m)) / float(outer_count)
    inner_hi_m = gold_hi[iy0:iy1, ix0:ix1]
    inner_hi = float(np.mean(inner_hi_m))
    outer_hi = float(np.count_nonzero(gold_hi & outer_mask)) / float(outer_count)
    hi_boost = inner_hi >= 0.08 and (inner_hi - outer_hi) >= 0.08

    if outer_gold >= 0.20:
        if hi_boost:
            return True
        if (inner_gold - outer_gold) < 0.08:
            return False
        in_s_med = float(np.median(inner_s[inner_gold_m]))
        out_s_med = float(np.median(es[outer_gold_m]))
        in_v_med = float(np.median(inner_v[inner_gold_m]))
        out_v_med = float(np.median(ev[outer_gold_m]))
        return (in_s_med - out_s_med) >= 18.0 or (in_v_med - out_v_med) >= 16.0

    return (inner_gold - outer_gold) >= 0.08 or hi_boost


def _ocean_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (
        (hsv[:, :, 0] >= 94)
        & (hsv[:, :, 0] <= 114)
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 95)
    )


def _shoreline_water_metrics(frame: np.ndarray) -> tuple[float, float, float]:
    ocean = _ocean_mask(frame[440:700, :])
    left_w = float(np.mean(ocean[:, 20:540]))
    right_w = float(np.mean(ocean[:, 740:1260]))
    total_w = float(np.mean(ocean[:, 20:1260]))
    return (left_w, right_w, total_w)


def _water_side_bias(frame: np.ndarray) -> int:
    left_w, right_w, total_w = _shoreline_water_metrics(frame)
    if total_w >= 0.10:
        if left_w - right_w >= 0.04:
            return 1
        if right_w - left_w >= 0.04:
            return -1
    if left_w - right_w >= 0.06:
        return 1
    if right_w - left_w >= 0.06:
        return -1
    ocean_mid = _ocean_mask(frame[280:460, :])
    ml = float(np.mean(ocean_mid[:, 40:540]))
    mr = float(np.mean(ocean_mid[:, 740:1240]))
    if ml < 0.45 and mr < 0.45:
        if ml - mr >= 0.07:
            return 1
        if mr - ml >= 0.07:
            return -1
    return 0


def _scene_motion(prev: np.ndarray | None, curr: np.ndarray) -> float:
    """用侧方场景角点判断进度，排除水面动画及固定 HUD 对运动共识的干扰。"""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    strips = (
        (prev[240:620, 60:450], curr[240:620, 60:450]),
        # 右下餐食、工具环属于固定 HUD，在低纹理沙滩上会主导 RANSAC 的静止共识。
        (prev[240:500, 830:1220], curr[240:500, 830:1220]),
    )
    scores: list[float] = []
    for p_crop, c_crop in strips:
        mask = (~(_ocean_mask(p_crop) | _ocean_mask(c_crop))).astype(np.uint8) * 255
        p_gray = cv2.cvtColor(p_crop, cv2.COLOR_BGR2GRAY)
        c_gray = cv2.cvtColor(c_crop, cv2.COLOR_BGR2GRAY)
        points = cv2.goodFeaturesToTrack(
            p_gray, maxCorners=120, qualityLevel=0.02, minDistance=8, blockSize=7, mask=mask,
        )
        if points is None or len(points) < 6:
            continue
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(p_gray, c_gray, points, None)
        valid = status[:, 0] != 0
        before, after = points[valid, 0], tracked[valid, 0]
        if len(before) < 6:
            continue
        _, inliers = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if inliers is None or np.count_nonzero(inliers) < 6:
            continue
        shifts = np.linalg.norm(after - before, axis=1)
        scores.append(float(np.median(shifts[inliers[:, 0] != 0])))
    return float(sum(scores) / len(scores)) if scores else 99.0


def _sky_band_ratios(frame: np.ndarray) -> tuple[float, float]:
    hsv = cv2.cvtColor(frame[60:380, 120:1160], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    return (float(np.mean(sky[:140, :])), float(np.mean(sky[140:, :])))


def _compute_pitch_dy(frame: np.ndarray, by: int, err_x: float, pitch_sign: int) -> int:
    sky_top, sky_mid = _sky_band_ratios(frame)
    if sky_mid >= 0.48:
        step = int(max(32, min(85, (sky_mid - 0.30) * 140.0)))
        return step * pitch_sign
    if by < BEACON_PITCH_MIN_Y and sky_top < 0.28 and sky_mid < 0.15:
        step = int(max(18, min(85, (BEACON_PITCH_TARGET_Y - by) * 0.42)))
        return -step * pitch_sign
    if BEACON_PITCH_MAX_Y < by <= BEACON_BEHIND_Y and abs(err_x) <= 210 and sky_top >= 0.35:
        step = int(max(18, min(85, (by - BEACON_PITCH_TARGET_Y) * 0.40)))
        return step * pitch_sign
    return 0


def _is_dialogue_open(frame: np.ndarray) -> bool:
    rx, ry, rw, rh = DIALOGUE_BUBBLE_ROI
    roi = frame[ry : ry + rh, rx : rx + rw]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cream = (r >= 220) & (g >= 210) & (b >= 175) & (r >= b)
    return float(np.mean(cream)) >= 0.55


class BeaconNavigator:
    """追踪《星布谷地》青色靶心信标的 3D 视觉伺服导航器。"""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self._beacon_tpl = _load_bgr("nav", "beacon_bullseye.png")
        self._beacon_mask = (
            _circular_mask(*self._beacon_tpl.shape[:2]) if self._beacon_tpl is not None else None
        )
        self._f_tpl = _load_bgr("exploration", "interact_f.png")

    def detect_beacon(self, frame: np.ndarray) -> tuple[int, int, float] | None:
        return _match_template(
            frame,
            self._beacon_tpl,
            BEACON_SEARCH_ROI,
            threshold=BEACON_THRESHOLD,
            mask=self._beacon_mask,
            min_patch_std=BEACON_MIN_PATCH_STD,
        )

    def detect_target_interact(self, frame: np.ndarray, target_name: str) -> bool:
        f_hit = _match_template(frame, self._f_tpl, INTERACT_F_ROI, threshold=INTERACT_F_THRESHOLD)
        if f_hit is None:
            return False
        _, fy, _ = f_hit
        pill_roi = (862, max(0, fy - 24), 250, 48)
        if not target_name:
            return True
        return self.runtime.find_text(_target_keywords(target_name), roi=pill_roi, frame=frame) is not None

    def _tap_key(self, adapter: Any, key_name: str, hold_s: float = 0.05) -> None:
        if self.runtime.stopped:
            return
        adapter.hold(key_name, hold_s)

    def _flank_unstick(
        self,
        adapter: Any,
        direction: int,
        back_s: float,
        side_s: float,
        target_name: str,
        *,
        pitch_nudge_dy: int = 0,
        clear_shoreline_water: bool = False,
        max_back_s: float = 0.0,
        allow_post_back_reorient: bool = True,
    ) -> tuple[bool, int]:
        hard_back_limit = max(back_s, max_back_s) if clear_shoreline_water else back_s
        actual_dir = 1 if direction >= 0 else -1

        adapter.release()
        try:
            adapter.key_down("backward")
            back_start = task_time.monotonic()
            dry_since: float | None = None
            while True:
                if self.runtime.stopped:
                    return (False, actual_dir)
                elapsed = task_time.monotonic() - back_start
                if elapsed >= hard_back_limit:
                    break
                frame = self.runtime.capture()
                if self.detect_target_interact(frame, target_name):
                    return (True, actual_dir)
                if clear_shoreline_water:
                    _, _, water_tot = _shoreline_water_metrics(frame)
                    if water_tot < 0.05:
                        if dry_since is None:
                            dry_since = task_time.monotonic()
                        elif elapsed >= back_s and task_time.monotonic() - dry_since >= 0.70:
                            break
                    else:
                        dry_since = None
                elif elapsed >= back_s:
                    break
                self.runtime.sleep(0.10)
            adapter.key_up("backward")

            if pitch_nudge_dy != 0:
                self.runtime.move_camera(0, pitch_nudge_dy)
                self.runtime.sleep(0.06)

            if allow_post_back_reorient:
                post_frame = self.runtime.capture()
                if self.detect_target_interact(post_frame, target_name):
                    return (True, actual_dir)
                post_bias = _water_side_bias(post_frame)
                if post_bias != 0:
                    actual_dir = post_bias

            side_key = "right" if actual_dir >= 0 else "left"
            adapter.key_down(side_key)
            side_start = task_time.monotonic()
            prev_side_frame = self.runtime.capture()
            prev_side_at = side_start
            side_stall_ticks = 0
            while task_time.monotonic() - side_start < side_s:
                if self.runtime.stopped:
                    return (False, actual_dir)
                frame = self.runtime.capture()
                if self.detect_target_interact(frame, target_name):
                    return (True, actual_dir)
                if _has_jump_prompt(frame):
                    self._tap_key(adapter, "jump")
                now = task_time.monotonic()
                if now - prev_side_at >= 0.30:
                    if _scene_motion(prev_side_frame, frame) < 1.8:
                        side_stall_ticks += 1
                        if side_stall_ticks >= 3:
                            break
                    else:
                        side_stall_ticks = 0
                    prev_side_frame = frame
                    prev_side_at = now
                self.runtime.sleep(0.10)
            adapter.key_up(side_key)

            self.runtime.move_camera(-190 if actual_dir >= 0 else 190, 0)
            self.runtime.sleep(0.08)
        finally:
            adapter.release()
        return (False, actual_dir)

    def navigate_to(
        self,
        target_name: str,
        *,
        timeout_s: float = 65.0,
        arrival_check_fn: Callable[[np.ndarray], bool] | None = None,
    ) -> bool:
        if self._beacon_tpl is None:
            self.runtime.log("Missing navigation beacon template (nav/beacon_bullseye.png); auto-navigation cannot run.")
            return False

        adapter = self.runtime._foreground_input()
        deadline = task_time.monotonic() + max(15.0, float(timeout_s))
        nav_started_at = task_time.monotonic()
        last_arrival_chk_at = 0.0
        last_err_x: float = 0.0
        pitch_sign: int = 1
        pending_pitch: tuple[int, int] | None = None
        wrong_pitch_streak = 0
        last_sprint_toggle = 0.0
        last_jump_at = 0.0
        last_unstick_at = 0.0
        prev_motion_frame: np.ndarray | None = None
        prev_motion_at = 0.0
        free_motion_since: float | None = None
        stall_ticks = 0
        flank_attempts = 0
        last_flank_dir = 0
        same_dir_fails = 0
        lost_sweeps = 0
        behind_ticks = 0
        walking_forward = False

        try:
            while not self.runtime.stopped and task_time.monotonic() < deadline:
                frame = self.runtime.capture()

                if self.detect_target_interact(frame, target_name):
                    adapter.release()
                    return True

                now = task_time.monotonic()
                if (
                    callable(arrival_check_fn)
                    and (now - nav_started_at) >= 3.0
                    and (now - last_arrival_chk_at) >= 0.8
                ):
                    last_arrival_chk_at = now
                    if arrival_check_fn(frame):
                        adapter.release()
                        return True
                if _has_jump_prompt(frame) and now - last_jump_at >= 0.55:
                    self._tap_key(adapter, "jump")
                    last_jump_at = now

                beacon = self.detect_beacon(frame)
                if beacon is None:
                    if walking_forward:
                        adapter.key_up("forward")
                        walking_forward = False
                    lost_sweeps += 1
                    if lost_sweeps > 12:
                        if self.runtime.find_text(_TRACKING_BANNER_KEYWORDS, roi=(15, 130, 260, 120), frame=frame) is None:
                            return self.detect_target_interact(frame, target_name)
                        lost_sweeps = 0
                    sweep_dy = 0
                    if lost_sweeps in (1, 2):
                        sweep_dy = -90 * pitch_sign
                    elif lost_sweeps in (4, 5):
                        sweep_dy = 90 * pitch_sign
                    self.runtime.move_camera(280, sweep_dy)
                    self.runtime.sleep(0.14)
                    prev_motion_frame = None
                    pending_pitch = None
                    continue
                lost_sweeps = 0
                bx, by, _ = beacon
                err_x = float(bx - 640)

                if pending_pitch is not None:
                    sent_dy, prev_by = pending_pitch
                    pending_pitch = None
                    if abs(err_x) <= 200 and 110 <= prev_by <= 515:
                        delta_by = by - prev_by
                        expected_dir = -1 if (sent_dy * pitch_sign) > 0 else 1
                        if delta_by * expected_dir <= -18:
                            wrong_pitch_streak += 1
                            if wrong_pitch_streak >= 2:
                                pitch_sign = -pitch_sign
                                wrong_pitch_streak = 0
                        elif delta_by * expected_dir >= 10:
                            wrong_pitch_streak = 0

                if abs(err_x) > 240 or by > BEACON_BEHIND_Y:
                    if walking_forward:
                        adapter.key_up("forward")
                        walking_forward = False
                    if by > BEACON_BEHIND_Y:
                        behind_ticks += 1
                        dx = 300 if err_x >= 0 else -300
                        dy = 75 * pitch_sign if behind_ticks == 1 else 0
                    else:
                        behind_ticks = 0
                        dx = int(max(-360, min(360, err_x * 0.45)))
                        if abs(dx) < 90:
                            dx = 120 if err_x >= 0 else -120
                        dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                    self.runtime.move_camera(dx, dy)
                    last_err_x = err_x
                    prev_motion_frame = None
                    free_motion_since = None
                    self.runtime.sleep(0.11)
                    continue
                behind_ticks = 0

                dx = 0
                if abs(err_x) > 34:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 220) else 0.34
                    cand_dx = int(max(-190, min(190, err_x * gain)))
                    if abs(cand_dx) >= 12:
                        dx = cand_dx
                dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                if dx != 0 or dy != 0:
                    self.runtime.move_camera(dx, dy)
                    if abs(dy) >= 24 and abs(dx) <= 90 and 115 <= by <= 510:
                        pending_pitch = (dy, by)
                last_err_x = err_x

                if not walking_forward:
                    adapter.key_down("forward")
                    walking_forward = True
                    prev_motion_frame = frame
                    prev_motion_at = now
                    free_motion_since = None
                    stall_ticks = 0

                if (
                    not _is_sprinting(frame)
                    and now - last_sprint_toggle >= 1.8
                    and now - last_unstick_at >= 3.0
                    and flank_attempts == 0
                    and by < 275
                ):
                    self._tap_key(adapter, "lshift", hold_s=0.04)
                    last_sprint_toggle = now

                if now - prev_motion_at >= 0.30:
                    motion = _scene_motion(prev_motion_frame, frame)
                    prev_motion_frame = frame
                    prev_motion_at = now
                    if motion < 2.2:
                        stall_ticks += 1
                        free_motion_since = None
                    else:
                        stall_ticks = 0
                        if motion > 4.5:
                            if free_motion_since is None:
                                free_motion_since = now
                            elif now - free_motion_since >= 7.0:
                                flank_attempts = 0
                                same_dir_fails = 0
                        else:
                            free_motion_since = None

                    _, _, shore_water = _shoreline_water_metrics(frame)
                    water_bias = _water_side_bias(frame)
                    in_pier_water = shore_water >= 0.10
                    near_pier = in_pier_water or water_bias != 0

                    if stall_ticks == 3 and not near_pier:
                        self._tap_key(adapter, "jump")
                        last_jump_at = now
                    elif stall_ticks >= (4 if near_pier else 5):
                        flank_attempts += 1
                        force_flip = same_dir_fails >= 2 and last_flank_dir != 0
                        if force_flip:
                            direction = -last_flank_dir
                        elif water_bias != 0:
                            direction = water_bias
                        elif last_flank_dir != 0:
                            direction = -last_flank_dir
                        else:
                            direction = 1

                        speed_scale = 0.65 if _is_sprinting(frame) else 1.0
                        if in_pier_water:
                            back_s = (1.75, 2.25, 2.50, 2.75)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = (2.85, 3.35, 3.60, 3.90)[min(flank_attempts - 1, 3)] * speed_scale
                            side_s = (1.65, 2.35, 1.95, 2.90)[min(flank_attempts - 1, 3)] * speed_scale
                        elif near_pier:
                            back_s = (1.20, 1.70, 2.00, 2.20)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.55, 2.25, 1.90, 2.80)[min(flank_attempts - 1, 3)] * speed_scale
                        else:
                            back_s = (0.70, 1.05, 1.30, 1.15)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.25, 1.85, 1.65, 2.35)[min(flank_attempts - 1, 3)] * speed_scale

                        sky_top, sky_mid = _sky_band_ratios(frame)
                        if sky_mid >= 0.42:
                            pitch_nudge = 85 * pitch_sign
                        elif by < 140 and sky_top < 0.25 and sky_mid < 0.15:
                            pitch_nudge = -45 * pitch_sign
                        else:
                            pitch_nudge = 0
                        walking_forward = False
                        arrived, used_dir = self._flank_unstick(
                            adapter,
                            direction,
                            back_s,
                            side_s,
                            target_name,
                            pitch_nudge_dy=pitch_nudge,
                            clear_shoreline_water=in_pier_water,
                            max_back_s=max_back_s,
                            allow_post_back_reorient=not force_flip,
                        )
                        if arrived:
                            return True
                        if used_dir == last_flank_dir:
                            same_dir_fails += 1
                        else:
                            last_flank_dir = used_dir
                            same_dir_fails = 1
                        last_unstick_at = task_time.monotonic()
                        stall_ticks = 0
                        prev_motion_frame = None
                        free_motion_since = None
                        continue

                self.runtime.sleep(0.10)
        finally:
            adapter.release()
        return False


def _wait_for_bazaar_hud(runtime: Any, *, timeout_s: float = 35.0) -> bool:
    deadline = task_time.monotonic() + max(0.5, float(timeout_s))
    while not getattr(runtime, "stopped", False):
        frame = runtime.capture()
        if frame is not None and is_in_bazaar(runtime, frame):
            return True
        if task_time.monotonic() >= deadline:
            return False
        runtime.sleep(0.5)
    return False


def travel_to_bazaar(runtime: Any, *, timeout_s: float = 70.0) -> bool:
    """寻路找到艾莎莎尼并通过对话传送前往星空街市。"""
    frame = runtime.capture()
    if is_in_bazaar(runtime, frame):
        runtime.log("Already in the Galactic Bazaar; no need to teleport again.")
        return True

    runtime.log("Starting auto-navigation to the Galactic Bazaar (map tracking -> Elsasani -> dialogue teleport)...")
    if not start_map_tracking(runtime, "Elsasani", category="Neighbors"):
        return False

    nav = BeaconNavigator(runtime)
    if not nav.navigate_to("Elsasani", timeout_s=timeout_s):
        runtime.log("Auto-navigation could not get close to Elsasani; check whether complex terrain is blocking the way.")
        return False

    runtime.press_key("interact", post_delay=0.95)
    selected_bazaar = False
    for _ in range(16):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if is_in_bazaar(runtime, frame):
            runtime.log("Arrived at the Galactic Bazaar.")
            return True

        opt = runtime.find_text(
            (
                "去星空街市",
                "星空街市",
                "逛街",
                "Go to Galactic Bazaar",
                "Go to the Galactic Bazaar",
                "Galactic Bazaar",
                "Visit Galactic Bazaar",
                "Visit the Bazaar",
                "Go to the Bazaar",
                "Head to the Bazaar",
                "Take Me to the Bazaar",
                "Stroll Around",
                "Let's go",
                "街市",
                "Bazaar",
            ),
            roi=DIALOGUE_CHOICE_ROI,
            frame=frame,
        )
        if opt is not None:
            runtime.click_box(opt.box, post_delay=0.95)
            selected_bazaar = True
            continue
        if (
            not selected_bazaar
            and runtime.find_text(
                (
                    "有其他的事",
                    "没什么事",
                    "再见",
                    "Anything else",
                    "Nothing",
                    "See you",
                    "Maybe later",
                    "Not now",
                    "That's all",
                    "No thanks",
                ),
                roi=DIALOGUE_CHOICE_ROI,
                frame=frame,
            )
            is not None
        ):
            runtime.click(980, 326, post_delay=0.95)
            selected_bazaar = True
            continue

        if _is_dialogue_open(frame):
            runtime.press_key("interact", post_delay=0.7)
            continue

        if selected_bazaar:
            if _wait_for_bazaar_hud(runtime, timeout_s=35.0):
                runtime.log("Successfully teleported to the Galactic Bazaar.")
                return True
            break

        if nav.detect_target_interact(frame, "Elsasani"):
            runtime.press_key("interact", post_delay=0.9)
        else:
            runtime.sleep(0.5)

    arrived = is_in_bazaar(runtime, runtime.capture())
    if arrived:
        runtime.log("Successfully teleported to the Galactic Bazaar.")
    else:
        runtime.log("Did not detect arrival at the Galactic Bazaar after talking to Elsasani; check the screen state.")
    return arrived
