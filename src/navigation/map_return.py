"""M 地图多环 2D 定位、360° 环海方位识别与偏航内陆返海助手（三模式后台兼容）。"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from ok import Logger

from src.navigation import beacon_nav as _bn
from src.navigation.models import NavigationError

logger = Logger.get_logger(__name__)

MAP_VIEWPORT_ROI: tuple[int, int, int, int] = (96, 30, 899, 485)
MAP_OCR_ROI: tuple[int, int, int, int] = (0, 55, 1280, 500)
OVERHEAD_NAME_ROI: tuple[int, int, int, int] = (540, 240, 200, 150)
HOME_BTN_ROI_1280: tuple[int, int, int, int] = (847, 17, 43, 46)
HOME_BTN_RING_1280: tuple[int, int, int, int] = (820, 5, 95, 80)
HOME_OCR_ROI_1280: tuple[int, int, int, int] = (820, 5, 160, 80)
MAP_NAME_TO_FEET_DY: float = 32.0
VIEWPORT_MOVE_MAD_MIN: float = 1.5
LOWER_COAST_START_FRAC: float = 0.48
LOWER_COAST_MIN_RATIO: float = 0.08
LOWER_COAST_CONFIRM_FRAMES: int = 2
NEAR_COAST_DIRECT_MAX_PX: float = 260.0
YAW_PX_PER_DEG: float = 8.0
DIRECT_WALK_MAX_S: float = 3.8
DIRECT_WALK_STEP_S: float = 0.25
DIRECT_WALK_STALL_MAD_MIN: float = 1.5
DIRECT_WALK_STALL_TICKS: int = 4
ARRIVAL_SCAN_STEPS: int = 12

_SWIPE_BY_DIR: dict[str, tuple[int, int, int, int]] = {
    "west": (280, 320, 960, 320),
    "east": (960, 320, 280, 320),
    "north": (640, 180, 640, 490),
    "south": (640, 480, 640, 140),
}
_DIR_DELTA = {"west": (-1, 0), "east": (1, 0), "north": (0, -1), "south": (0, 1)}
_DIR_CN = {"west": "West", "east": "East", "north": "North", "south": "South"}
_SPIRAL_DIRS = ("south", "west", "north", "east")
_ARROW_GLYPHS = {
    "west": ("◀", "◁", "←"),
    "east": ("▶", "▷", "→"),
    "north": ("▲", "△", "↑"),
    "south": ("▼", "▽", "↓"),
}
_ALL_GLYPHS = ("◀", "◁", "←", "▶", "▷", "→", "▲", "△", "↑", "▼", "▽", "↓")
_UI_EXCLUDE = (
    "星海星", "区域负荷", "区域", "负荷", "友邻", "设施", "房屋", "返回", "主页", "地图", "追踪", "传送",
    "定位", "筛选", "图例", "缩放", "关闭", "视角", "拾取", "对话", "交谈", "钓鱼", "抛竿", "收竿", "跳跃",
    "奔跑", "背包", "确认", "取消", "跳过", "继续", "正在", "回家", "提示", "设置", "体力", "力气", "已满",
    "距离", "UID", "CN", "Tab", "Esc", "Shift", "Alt", "Ctrl",
    "Star Bay", "Area Load", "Region Load", "Area", "Load", "Neighbors", "Neighbor", "Facilities", "Facility",
    "Houses", "House", "Homes", "Return", "Home", "Map", "Track", "Tracking", "Teleport", "Locate", "Location",
    "Filter", "Legend", "Zoom", "Close", "View", "Pick up", "Pick Up", "Talk", "Chat", "Dialogue", "Fish",
    "Fishing", "Cast", "Reel", "Jump", "Run", "Sprint", "Backpack", "Bag", "Confirm", "Cancel", "Skip",
    "Continue", "Finding", "Searching", "Tip", "Notice", "Settings", "Stamina", "Energy", "Full", "Distance",
)
_LANDMARK_NPC_EXCLUDE = (
    "的家", "驿站", "广场", "码头", "沙滩", "海湾", "商店", "工坊", "营地", "咖啡", "菜市", "街市",
    "艾莎莎尼", "格连", "莫白", "墨尔斯", "云果", "幻雪", "塔法", "络米", "绵朵莉", "伊佐奇",
    "Station", "Plaza", "Square", "Pier", "Dock", "Wharf", "Beach", "Bay", "Shop", "Store", "Workshop",
    "Camp", "Cafe", "Café", "Market", "Bazaar", "Elsasani", "Esassani", "Glenn", "Mobai", "Mors", "Yunguo",
    "Isaki", "Hexia", "Taffeh", "Manna", "Dorjelang", "Msafiri", "Tika", "Rebella", "Medowlyn", "Harpeno",
    "Heyu", "Frostia", "Nalo", "Aleo", "Civilla", "Goodman", "Riffe", "Fella", "Loomi", "Loomix", "StarDash",
)
_STRIP_CHARS = "[]()【】<>《》·•:：,，.。!！?？-_+/\\|◀◁←▶▷→▲△↑▼▽↓"


def _scale_roi(roi: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = roi
    x0 = max(0, min(w - 1, round(rx * w / 1280.0)))
    y0 = max(0, min(h - 1, round(ry * h / 720.0)))
    x1 = max(x0 + 1, min(w, round((rx + rw) * w / 1280.0)))
    y1 = max(y0 + 1, min(h, round((ry + rh) * h / 720.0)))
    return (x0, y0, x1, y1)


def _hit_center(hit: Any) -> tuple[float, float] | None:
    if hit is None:
        return None
    center = getattr(hit, "center", None)
    if isinstance(center, (tuple, list)) and len(center) == 2:
        return (float(center[0]), float(center[1]))
    box = getattr(hit, "box", None)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return (float(box[0]) + float(box[2]) * 0.5, float(box[1]) + float(box[3]) * 0.5)
    cx, cy = getattr(hit, "cx", None), getattr(hit, "cy", None)
    if cx is not None and cy is not None:
        return (float(cx), float(cy))
    return (float(hit[0]), float(hit[1])) if isinstance(hit, (tuple, list)) and len(hit) == 2 else None


def _clean_token(text: Any) -> str:
    return " ".join(str(text or "").split()).strip(_STRIP_CHARS)


def _is_excluded_name(token: str, *, max_len: int = 32) -> bool:
    if not (2 <= len(token) <= max_len) or token.isdigit() or not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in token):
        return True
    low = token.casefold()
    return any(ex.casefold() in low for ex in _UI_EXCLUDE) or any(
        ex.casefold() in low for ex in _LANDMARK_NPC_EXCLUDE
    )


def _is_excluded_map_pos(cx: float, cy: float) -> bool:
    return (cx < 240.0 and cy < 68.0) or (cx < 490.0 and cy > 480.0) or (cx < 58.0 and cy >= 112.0)


def _has_map_runtime(runtime: Any) -> bool:
    return all(callable(getattr(runtime, attr, None)) for attr in ("find_text", "press_key", "click"))


def _res(
    found: bool,
    reason: str,
    xy: tuple[float, float] | None,
    mode: str | None,
    name: str | None,
    swipes: list[str],
    *,
    frame: np.ndarray | None = None,
    map_open: bool = False,
) -> dict[str, Any]:
    return {
        "found": found,
        "reason": reason,
        "xy": xy,
        "mode": mode,
        "player_name": name,
        "swipes": swipes,
        "frame": frame,
        "map_open": map_open,
    }


def _safe_ocr(runtime: Any, roi: tuple[int, int, int, int], frame: np.ndarray | None) -> tuple[Any, ...]:
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or frame is None or getattr(frame, "size", 0) == 0:
        return ()
    return tuple(ocr_fn(roi=roi, frame=frame) or ())


def _orange_home_mask(patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 0] >= 11) & (hsv[:, :, 0] <= 28) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 175)


def is_star_sea_island(bgr: np.ndarray | None, *, runtime: Any | None = None) -> bool:
    """识别星海航行岛右上角「回家」橙黄按钮，避免在星海岛误走主星球地图返海。"""
    if bgr is not None and getattr(bgr, "ndim", 0) == 3 and bgr.shape[2] >= 3 and bgr.shape[0] >= 180 and bgr.shape[1] >= 320:
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = _scale_roi(HOME_BTN_ROI_1280, w, h)
        bx0, by0, bx1, by1 = _scale_roi(HOME_BTN_RING_1280, w, h)
        mask = _orange_home_mask(bgr[y0:y1, x0:x1])
        area = int(mask.size)
        if area > 0 and float(np.mean(mask)) >= 0.22:
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
            if (max_cc / float(area)) >= 0.14:
                rhit = _orange_home_mask(bgr[by0:by1, bx0:bx1])
                if max(0, int(np.count_nonzero(rhit)) - int(np.count_nonzero(mask))) / float(max(1, rhit.size - area)) <= 0.08:
                    return True
    find_fn = getattr(runtime, "find_text", None) if runtime is not None else None
    if bgr is not None and callable(find_fn):
        return find_fn(("回家", "Home", "Return Home", "Go Home"), roi=HOME_OCR_ROI_1280, frame=bgr) is not None
    return False


def _heading_from_arrow_contour(cnt: np.ndarray, local_cx: float, local_cy: float) -> float | None:
    peri = float(cv2.arcLength(cnt, True))
    if peri < 6.0:
        return None
    poly_pts: np.ndarray | None = None
    for eps in (0.09, 0.06, 0.12):
        approx = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2).astype(np.float32)
        if 3 <= len(approx) <= 5:
            poly_pts = approx
            break
    if poly_pts is None:
        poly_pts = cnt.reshape(-1, 2).astype(np.float32)
    if len(poly_pts) < 3:
        return None

    dists = np.hypot(poly_pts[:, 0] - local_cx, poly_pts[:, 1] - local_cy)
    order = np.argsort(-dists)
    peaks: list[tuple[float, float, float]] = []
    for idx in order:
        vx, vy, rd = float(poly_pts[idx, 0]), float(poly_pts[idx, 1]), float(dists[idx])
        if all(math.hypot(vx - px, vy - py) >= 3.5 for _, px, py in peaks):
            peaks.append((rd, vx, vy))
    if len(peaks) < 2:
        return None
    d_max, tip_x, tip_y = peaks[0]
    d_second = peaks[1][0]
    if d_max < 4.0 or (d_second > 0.0 and (d_max / d_second) < 1.05):
        return None

    raw_pts = cnt.reshape(-1, 2).astype(np.float32)
    near_m = np.hypot(raw_pts[:, 0] - tip_x, raw_pts[:, 1] - tip_y) <= 3.5
    if np.any(near_m):
        sub_pts = raw_pts[near_m]
        sub_d = np.hypot(sub_pts[:, 0] - local_cx, sub_pts[:, 1] - local_cy)
        best_r = float(np.max(sub_d))
        top_pts = sub_pts[sub_d >= best_r - 0.5]
        tip_x = float(np.mean(top_pts[:, 0]))
        tip_y = float(np.mean(top_pts[:, 1]))
    dx, dy = tip_x - local_cx, tip_y - local_cy
    if math.hypot(dx, dy) < 2.0:
        return None
    return round((math.degrees(math.atan2(dx, -dy))) % 360.0, 1)


def _find_map_player_arrow_candidates(bgr: np.ndarray | None) -> list[tuple[float, float, float, float | None]]:
    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3 or bgr.shape[0] < 120 or bgr.shape[1] < 160:
        return []
    img = bgr if bgr.shape[:2] == (720, 1280) else cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    hsv, lab = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hh, ss, vv, aa, bb_l = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 1], lab[:, :, 2]
    rx, ry, rw, rh = MAP_VIEWPORT_ROI
    roi_m = np.zeros((720, 1280), dtype=bool)
    roi_m[ry : ry + rh, rx : rx + rw] = True
    roi_m[480:, :490] = False
    roi_m[:95, :240] = False
    orange = (roi_m & (hh >= 6) & (hh <= 21) & (ss >= 160) & (vv >= 175) & (aa >= 139) & (bb_l >= 162)).astype(np.uint8) * 255
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    cands: list[tuple[float, float, float, float | None]] = []
    for idx in range(1, n_cc):
        x, y, bw, bh, area = (int(stats[idx, k]) for k in range(5))
        if not (35 <= area <= 650 and 6 <= bw <= 42 and 6 <= bh <= 42):
            continue
        if max(bw, bh) / float(min(bw, bh)) > 2.1 or not (0.34 <= area / float(bw * bh) <= 0.86):
            continue
        sub = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if float(cv2.contourArea(cnt)) / max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0) < 0.72:
            continue
        if not (3 <= len(cv2.approxPolyDP(cnt, 0.09 * float(cv2.arcLength(cnt, True)), True)) <= 6):
            continue
        ys, xs = np.nonzero(sub)
        ms, mv = float(np.median(ss[y + ys, x + xs])), float(np.median(vv[y + ys, x + xs]))
        ma, mb = float(np.median(aa[y + ys, x + xs])), float(np.median(bb_l[y + ys, x + xs]))
        if ms >= 175.0 and mv >= 185.0 and ma >= 142.0 and mb >= 168.0:
            lcx, lcy = float(xs.mean()), float(ys.mean())
            heading = _heading_from_arrow_contour(cnt, lcx, lcy)
            cands.append(((ma - 128.0) * ms * min(float(area), 240.0), x + lcx, y + lcy, heading))
    return cands if 1 <= len(cands) <= 3 else []


def detect_map_player_arrow(bgr: np.ndarray | None) -> tuple[float, float] | None:
    cands = _find_map_player_arrow_candidates(bgr)
    if not cands:
        return None
    _, cx, cy, _ = max(cands, key=lambda it: it[0])
    return (round(cx, 1), round(cy, 1))


def estimate_map_player_heading_deg(
    map_frame: np.ndarray | None,
    player_xy: tuple[float, float] | None = None,
) -> float | None:
    cands = _find_map_player_arrow_candidates(map_frame)
    if not cands:
        return None
    if player_xy is not None:
        px, py = float(player_xy[0]), float(player_xy[1])
        near = [c for c in cands if math.hypot(c[1] - px, c[2] - py) <= 140.0]
        if near:
            chosen = min(near, key=lambda c: math.hypot(c[1] - px, c[2] - py))
            return chosen[3]
        return None
    return max(cands, key=lambda it: it[0])[3]


def find_nearest_map_coast_bearing(
    map_frame: np.ndarray | None,
    player_xy: tuple[float, float] | None,
) -> dict[str, Any] | None:
    if map_frame is None or player_xy is None or getattr(map_frame, "ndim", 0) != 3 or map_frame.shape[2] < 3:
        return None
    if map_frame.shape[0] < 120 or map_frame.shape[1] < 160:
        return None
    px, py = float(player_xy[0]), float(player_xy[1])
    img = map_frame if map_frame.shape[:2] == (720, 1280) else cv2.resize(map_frame, (1280, 720), interpolation=cv2.INTER_AREA)

    rx, ry, rw, rh = MAP_VIEWPORT_ROI
    crop = img[ry : ry + rh, rx : rx + rw]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_minus_r = crop[:, :, 0].astype(np.int16) - crop[:, :, 2].astype(np.int16)
    blue = (hh >= 86) & (hh <= 126) & (ss >= 55) & (vv >= 85) & (b_minus_r >= 18)

    ui_mask = np.zeros((rh, rw), dtype=bool)
    ui_tl_x, ui_tl_y = max(0, 240 - rx), max(0, 95 - ry)
    ui_mask[:ui_tl_y, :ui_tl_x] = True
    ui_bl_x, ui_bl_y = max(0, 490 - rx), max(0, 480 - ry)
    ui_mask[ui_bl_y:, :ui_bl_x] = True
    blue_u8 = (blue & (~ui_mask)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    blue_u8 = cv2.morphologyEx(blue_u8, cv2.MORPH_OPEN, kernel)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(blue_u8, connectivity=8)
    if n_cc <= 1:
        return None
    exterior = np.zeros((rh, rw), dtype=np.uint8)
    for idx in range(1, n_cc):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        touches_border = (x <= 1) or (y <= 1) or ((x + bw) >= rw - 1) or ((y + bh) >= rh - 1)
        if touches_border:
            exterior[labels == idx] = 255

    ext_px = int(np.count_nonzero(exterior))
    if ext_px < 180:
        return None

    eroded = cv2.erode(exterior, kernel)
    edge_mask = (exterior > 0) & (eroded == 0)
    ys, xs = np.nonzero(edge_mask if np.any(edge_mask) else (exterior > 0))
    px_r, py_r = px - float(rx), py - float(ry)
    d2 = (xs.astype(np.float32) - px_r) ** 2 + (ys.astype(np.float32) - py_r) ** 2
    best_i = int(np.argmin(d2))
    nx = float(xs[best_i]) + float(rx)
    ny = float(ys[best_i]) + float(ry)
    dx, dy = nx - px, ny - py
    dist = math.hypot(dx, dy)
    bearing_deg = round((math.degrees(math.atan2(dx, -dy))) % 360.0, 1)
    if bearing_deg < 45.0 or bearing_deg >= 315.0:
        cardinal = "north"
    elif bearing_deg < 135.0:
        cardinal = "east"
    elif bearing_deg < 225.0:
        cardinal = "south"
    else:
        cardinal = "west"
    return {
        "coast_xy": (round(nx, 1), round(ny, 1)),
        "dx": round(dx, 1),
        "dy": round(dy, 1),
        "distance_px": round(dist, 1),
        "bearing_deg": bearing_deg,
        "direction": cardinal,
        "direction_cn": _DIR_CN[cardinal],
        "ocean_ratio": round(float(ext_px) / float(max(1, rw * rh)), 4),
    }


def make_coast_visible_checker(
    ocean_fn: Callable[[np.ndarray], np.ndarray | None],
    *,
    min_lower_ratio: float = LOWER_COAST_MIN_RATIO,
    lower_start_frac: float = LOWER_COAST_START_FRAC,
    confirm_frames: int = LOWER_COAST_CONFIRM_FRAMES,
) -> Callable[[np.ndarray], bool]:
    need = max(1, int(confirm_frames))
    streak = 0

    def _check(frame: np.ndarray | None) -> bool:
        nonlocal streak
        if frame is None or getattr(frame, "size", 0) == 0 or getattr(frame, "ndim", 0) < 2:
            streak = 0
            return False
        oc = ocean_fn(frame)
        if oc is None or getattr(oc, "size", 0) == 0 or getattr(oc, "ndim", 0) < 2:
            streak = 0
            return False
        oh, ow = int(oc.shape[0]), int(oc.shape[1])
        y0 = max(0, min(oh - 1, round(oh * float(lower_start_frac))))
        lower_oc = oc[y0:, :] > 0
        if lower_oc.size == 0:
            streak = 0
            return False
        if frame.ndim == 3 and frame.shape[2] >= 3:
            fy0 = max(0, min(frame.shape[0] - 1, round(frame.shape[0] * float(lower_start_frac))))
            lower_bgr = frame[fy0:, :]
            if lower_bgr.shape[:2] != lower_oc.shape:
                lower_bgr = cv2.resize(lower_bgr, (ow, lower_oc.shape[0]), interpolation=cv2.INTER_NEAREST)
            lhsv = cv2.cvtColor(lower_bgr, cv2.COLOR_BGR2HSV)
            sky_like = (lhsv[:, :, 0] >= 92) & (lhsv[:, :, 0] <= 122) & (lhsv[:, :, 1] <= 115) & (lhsv[:, :, 2] >= 210)
            lower_oc = lower_oc & (~sky_like)
        ratio = float(np.mean(lower_oc))
        if ratio >= float(min_lower_ratio):
            streak += 1
            return streak >= need
        streak = 0
        return False

    return _check


def detect_offscreen_player_dir(runtime: Any, map_frame: np.ndarray | None, *, player_name: str | None = None) -> str | None:
    hits = _safe_ocr(runtime, (0, 55, 1280, 445), map_frame)
    if not hits or map_frame is None:
        return None
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    target = _clean_token(player_name) if player_name else ""
    lead = target[0] if target else ""
    fallback: str | None = None
    for hit in hits:
        raw, pt = "".join(str(getattr(hit, "text", "") or "").split()), _hit_center(hit)
        if not raw or pt is None:
            continue
        cx, cy = float(pt[0] * sx), float(pt[1] * sy)
        edge: str | None = None
        if cx <= 72.0 or (cx <= 115.0 and any(g in raw for g in _ARROW_GLYPHS["west"])):
            edge = "west"
        elif cx >= 1208.0 or (cx >= 1165.0 and any(g in raw for g in _ARROW_GLYPHS["east"])):
            edge = "east"
        elif cy <= 96.0 or (cy <= 112.0 and any(g in raw for g in _ARROW_GLYPHS["north"])):
            edge = "north"
        elif cy >= 468.0 or (cy >= 455.0 and any(g in raw for g in _ARROW_GLYPHS["south"])):
            edge = "south"
        if edge is None:
            continue
        if target and (target in raw or lead in raw):
            return edge
        if fallback is None and any(g in raw for g in _ALL_GLYPHS):
            fallback = edge
    return fallback


def _extract_overhead_player_name(runtime: Any, frame: np.ndarray | None) -> str | None:
    return next((t for h in _safe_ocr(runtime, OVERHEAD_NAME_ROI, frame) if not _is_excluded_name(t := _clean_token(getattr(h, "text", "")), max_len=24)), None)


def _scan_map_player(runtime: Any, map_frame: np.ndarray, *, cached_name: str | None) -> tuple[tuple[float, float] | None, str | None, str | None]:
    arrow_xy = detect_map_player_arrow(map_frame)
    sx, sy = 1280.0 / float(max(1, map_frame.shape[1])), 720.0 / float(max(1, map_frame.shape[0]))
    hits = _safe_ocr(runtime, MAP_OCR_ROI, map_frame)
    clean_cached = _clean_token(cached_name) if cached_name else ""
    if clean_cached:
        for hit in hits:
            tok, pt = _clean_token(getattr(hit, "text", "")), _hit_center(hit)
            if tok and clean_cached in tok and pt is not None and not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy):
                return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)
        if not hits and callable(getattr(runtime, "find_text", None)):
            pt = _hit_center(runtime.find_text(clean_cached, roi=MAP_OCR_ROI, frame=map_frame))
            if pt is not None and not _is_excluded_map_pos(pt[0] * sx, pt[1] * sy):
                return ((round(pt[0] * sx, 1), round(pt[1] * sy + MAP_NAME_TO_FEET_DY, 1)), "name", clean_cached)

    if not clean_cached and arrow_xy is not None and hits:
        near = []
        for hit in hits:
            tok, pt = _clean_token(getattr(hit, "text", "")), _hit_center(hit)
            if pt is None or _is_excluded_name(tok, max_len=32):
                continue
            cx, cy = float(pt[0] * sx), float(pt[1] * sy)
            if not _is_excluded_map_pos(cx, cy):
                dist = math.hypot(cx - arrow_xy[0], cy - arrow_xy[1])
                if dist <= 125.0:
                    near.append((dist, tok, cx, cy))
        if near:
            _, tok, cx, cy = min(near, key=lambda it: it[0])
            return ((round(cx, 1), round(cy + MAP_NAME_TO_FEET_DY, 1)), "name", tok)
    return (arrow_xy, "arrow", clean_cached or None) if arrow_xy is not None else (None, None, clean_cached or None)


def _viewport_mad(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    if prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    x0, y0, x1, y1 = _scale_roi(MAP_VIEWPORT_ROI, prev_bgr.shape[1], prev_bgr.shape[0])
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _close_map_safely(runtime: Any) -> bool:
    for _ in range(2):
        if getattr(runtime, "stopped", False):
            return False
        cur = runtime.capture()
        if cur is None or not _bn._is_map_open(runtime, cur):
            return True
        runtime.press_key("map", post_delay=0.38, allow_brief_focus=True)
        if getattr(runtime, "stopped", False):
            return False
        after_m = runtime.capture()
        if after_m is None or not _bn._is_map_open(runtime, after_m):
            return True
        runtime.click(_bn.MAP_CLOSE_PT[0], _bn.MAP_CLOSE_PT[1], post_delay=0.32)
    final_f = runtime.capture()
    return final_f is None or not _bn._is_map_open(runtime, final_f)


def locate_player_on_map_4way(
    runtime: Any,
    *,
    player_name: str | None = None,
    max_swipes: int = 16,
    close_on_finish: bool = False,
) -> dict[str, Any]:
    name = _clean_token(player_name) if player_name else None
    pre = runtime.capture()
    if is_star_sea_island(pre, runtime=runtime):
        return _res(False, "star_sea", None, None, name, [])
    if not _has_map_runtime(runtime):
        return _res(False, "no_map_ocr", None, None, name, [])
    already_open = pre is not None and _bn._is_map_open(runtime, pre)
    if not already_open and not name:
        name = _extract_overhead_player_name(runtime, pre)
    if not already_open and not _bn.open_map(runtime):
        return _res(False, "map_open_failed", None, None, name, [])

    swipes: list[str] = []
    limit = max(0, int(max_swipes))
    swipe_fn = getattr(runtime, "swipe", None)
    off_x, off_y = 0, 0
    bounds: dict[str, int | None] = {"west": None, "east": None, "north": None, "south": None}
    cur: np.ndarray | None = None
    map_still_open = True
    raised = False

    def _can_move(direction: str) -> bool:
        b = bounds[direction]
        if b is None:
            return True
        if direction == "west":
            return off_x > b
        if direction == "east":
            return off_x < b
        if direction == "north":
            return off_y > b
        return off_y < b

    def _record_edge(direction: str) -> None:
        bounds[direction] = off_x if direction in ("west", "east") else off_y

    def _step_and_scan(direction: str) -> tuple[str, tuple[float, float] | None, str | None]:
        nonlocal cur, off_x, off_y, name, map_still_open
        if getattr(runtime, "stopped", False):
            return ("stopped", None, None)
        if len(swipes) >= limit:
            return ("budget", None, None)
        if cur is None or not _bn._is_map_open(runtime, cur):
            map_still_open = False
            return ("map_closed", None, None)
        x1, y1, x2, y2 = _SWIPE_BY_DIR[direction]
        swipe_fn(x1, y1, x2, y2, duration_ms=320, post_delay=0.28)
        swipes.append(direction)
        if getattr(runtime, "stopped", False):
            return ("stopped", None, None)
        nxt = runtime.capture()
        if nxt is None or not _bn._is_map_open(runtime, nxt):
            map_still_open = False
            return ("map_closed", None, None)
        moved = _viewport_mad(cur, nxt) >= VIEWPORT_MOVE_MAD_MIN
        cur = nxt
        if moved:
            off_x += _DIR_DELTA[direction][0]
            off_y += _DIR_DELTA[direction][1]
        else:
            _record_edge(direction)
        hit_xy, hit_mode, name = _scan_map_player(runtime, nxt, cached_name=name)
        if hit_xy is not None:
            return ("found", hit_xy, hit_mode)
        return ("ok" if moved else "edge", None, None)

    try:
        cur = pre if already_open else runtime.capture()
        if cur is None or not _bn._is_map_open(runtime, cur):
            map_still_open = False
            return _res(False, "map_open_failed", None, None, name, swipes)
        xy, mode, name = _scan_map_player(runtime, cur, cached_name=name)
        if xy is not None:
            return _res(True, "ok", xy, mode, name, swipes, frame=cur, map_open=not close_on_finish)
        if not callable(swipe_fn) or limit <= 0:
            return _res(False, "not_found", None, None, name, swipes, frame=cur, map_open=not close_on_finish)

        hint_dir = detect_offscreen_player_dir(runtime, cur, player_name=name)
        if hint_dir in _SWIPE_BY_DIR:
            for _ in range(3):
                if not _can_move(hint_dir):
                    break
                st, xy, mode = _step_and_scan(hint_dir)
                if st == "found":
                    return _res(True, "ok", xy, mode, name, swipes, frame=cur, map_open=not close_on_finish)
                if st in ("stopped", "map_closed"):
                    return _res(
                        False,
                        st,
                        None,
                        None,
                        name,
                        swipes,
                        frame=cur if map_still_open else None,
                        map_open=map_still_open and not close_on_finish,
                    )
                if st != "ok":
                    break

        seg_idx = 0
        idle_legs = 0
        while len(swipes) < limit and idle_legs < 4:
            direction = _SPIRAL_DIRS[seg_idx % 4]
            leg_steps = min(4, (seg_idx // 2) + 1)
            seg_idx += 1
            moved_in_leg = False
            for _ in range(leg_steps):
                if len(swipes) >= limit or not _can_move(direction):
                    break
                st, xy, mode = _step_and_scan(direction)
                if st == "found":
                    return _res(True, "ok", xy, mode, name, swipes, frame=cur, map_open=not close_on_finish)
                if st in ("stopped", "map_closed"):
                    return _res(
                        False,
                        st,
                        None,
                        None,
                        name,
                        swipes,
                        frame=cur if map_still_open else None,
                        map_open=map_still_open and not close_on_finish,
                    )
                if st == "ok":
                    moved_in_leg = True
                else:
                    break
            idle_legs = 0 if moved_in_leg else (idle_legs + 1)
        return _res(False, "not_found", None, None, name, swipes, frame=cur, map_open=map_still_open and not close_on_finish)
    except Exception:
        raised = True
        raise
    finally:
        if (close_on_finish or raised) and map_still_open and not getattr(runtime, "stopped", False):
            _close_map_safely(runtime)


def _frame_motion_mad(prev_bgr: np.ndarray | None, curr_bgr: np.ndarray | None) -> float:
    if prev_bgr is None or curr_bgr is None or prev_bgr.shape != curr_bgr.shape or prev_bgr.ndim != 3:
        return 999.0
    h, w = prev_bgr.shape[:2]
    y0, y1 = int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.72))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 1, int(w * 0.82))
    pg = cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(pg, cg))) if pg.size > 0 else 0.0


def _shortest_signed_angle_deg(target_deg: float, current_deg: float) -> float:
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def _resolve_yaw_px_per_deg(px_per_deg: float | None) -> float:
    if isinstance(px_per_deg, (int, float)) and not isinstance(px_per_deg, bool):
        val = float(px_per_deg)
        if math.isfinite(val) and val > 0.0:
            return val
    return YAW_PX_PER_DEG


def _walk_toward_map_bearing(
    runtime: Any,
    adapter: Any,
    *,
    delta_deg: float,
    coast_visible_fn: Callable[[np.ndarray], bool],
    max_walk_s: float = DIRECT_WALK_MAX_S,
    step_s: float = DIRECT_WALK_STEP_S,
    px_per_deg: float | None = None,
) -> bool:
    eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
    rem_dx = round(float(delta_deg) * eff_px_per_deg)
    while rem_dx != 0 and not getattr(runtime, "stopped", False):
        chunk = max(-240, min(240, rem_dx))
        runtime.move_camera(chunk, 0)
        rem_dx -= chunk
        runtime.sleep(0.06)
    if getattr(runtime, "stopped", False):
        return False

    max_steps = max(1, round(max(0.5, float(max_walk_s)) / max(0.05, float(step_s))))
    prev_f = runtime.capture()
    if prev_f is not None and coast_visible_fn(prev_f):
        return True
    stall_ticks = 0
    adapter.key_down("forward")
    try:
        for _ in range(max_steps):
            if getattr(runtime, "stopped", False):
                return False
            runtime.sleep(step_s)
            if getattr(runtime, "stopped", False):
                return False
            cur_f = runtime.capture()
            if cur_f is None or getattr(cur_f, "size", 0) == 0:
                continue
            if coast_visible_fn(cur_f):
                return True
            mad = _frame_motion_mad(prev_f, cur_f)
            prev_f = cur_f
            if mad < DIRECT_WALK_STALL_MAD_MIN:
                stall_ticks += 1
                if stall_ticks >= DIRECT_WALK_STALL_TICKS:
                    return False
            else:
                stall_ticks = 0
    finally:
        try:
            adapter.key_up("forward")
        finally:
            adapter.release()
    return False


def return_to_coast_via_map(
    runtime: Any,
    adapter: Any,
    *,
    player_name: str | None = None,
    segment_fn: Callable[[np.ndarray], Any] | None = None,
    label: str = "Coastal Patrol Auto-Fishing",
    target_npc: str = "Elsasani",
    timeout_s: float = 65.0,
    max_swipes: int = 16,
    px_per_deg: float | None = None,
) -> tuple[str | None, bool, str | None]:
    """多环滑图定位 + 360° 环海就近直行返海（远距/受阻时回退 NPC 信标追踪）。"""
    from src.vision.coastal_vision import detect_ocean_side, extend_ocean_with_surf, segment_open_ocean

    adapter.release()
    map_open = False
    tracking_started = False
    updated_name: str | None = player_name
    seg_call = segment_fn if callable(segment_fn) else segment_open_ocean

    def _ocean_of(fr: np.ndarray) -> np.ndarray:
        res = seg_call(fr)
        return res[0] if isinstance(res, tuple) else res

    try:
        loc = locate_player_on_map_4way(runtime, player_name=player_name, max_swipes=max_swipes, close_on_finish=False)
        map_open = bool(loc.get("map_open", False))
        updated_name = loc.get("player_name") or player_name
        if getattr(runtime, "stopped", False) or loc.get("reason") == "no_map_ocr":
            return (None, False, updated_name)
        if loc.get("reason") == "star_sea":
            runtime.log(f"[{label}] Detected current location on a Starsea Voyage island; skipping home-planet M map return to sea.", detail=True)
            return (None, False, updated_name)

        bearing: dict[str, Any] | None = None
        heading_deg: float | None = None
        delta_deg: float | None = None
        arrived = False

        if loc.get("found") and loc.get("xy") is not None:
            lx, ly = loc["xy"]
            map_fr = loc.get("frame")
            path_s = "→".join(_DIR_CN.get(d, d) for d in loc.get("swipes", ())) or "current viewport"
            mode_cn = "nickname" if loc.get("mode") == "name" else "heading arrow"
            bearing = find_nearest_map_coast_bearing(map_fr, (lx, ly))
            heading_deg = estimate_map_player_heading_deg(map_fr, (lx, ly))
            if bearing is not None and heading_deg is not None:
                delta_deg = _shortest_signed_angle_deg(bearing["bearing_deg"], heading_deg)
            if bearing is not None:
                coast_note = (
                    f", nearest coast is to the {bearing['direction_cn']} side"
                    f" (bearing {bearing['bearing_deg']:.0f}°, distance {bearing['distance_px']:.0f}px)"
                )
            else:
                coast_note = ", no open-sea edge is visible in the current viewport; falling back to NPC coast tracking"

            if (
                bearing is not None
                and float(bearing["distance_px"]) <= NEAR_COAST_DIRECT_MAX_PX
                and delta_deg is not None
            ):
                runtime.log(
                    f"[{label}] M map located character via {mode_cn} (({lx:.0f}, {ly:.0f}), path: {path_s}{coast_note}, "
                    f"current heading {heading_deg:.0f}°, turn {delta_deg:+.0f}°); walking directly back toward the coast with priority."
                )
                closed_ok = True
                if map_open:
                    closed_ok = _close_map_safely(runtime)
                    map_open = not closed_ok
                if closed_ok:
                    direct_checker = make_coast_visible_checker(_ocean_of)
                    arrived = _walk_toward_map_bearing(
                        runtime,
                        adapter,
                        delta_deg=delta_deg,
                        coast_visible_fn=direct_checker,
                        max_walk_s=min(DIRECT_WALK_MAX_S, max(1.0, float(timeout_s))),
                        px_per_deg=px_per_deg,
                    )
                if getattr(runtime, "stopped", False):
                    return (None, False, updated_name)
                if not arrived:
                    runtime.log(
                        f"[{label}] Direct coast walk blocked or no near-shore water visible; falling back to tracking '{target_npc}' to return to the shore.",
                        detail=True,
                    )
            else:
                runtime.log(
                    f"[{label}] M map located character via {mode_cn} (({lx:.0f}, {ly:.0f}), path: {path_s}{coast_note}), "
                    f"reusing current map tracking for '{target_npc}' to return to the shore."
                )
        else:
            runtime.log(
                f"[{label}] Multi-ring M map scan did not locate the character ({loc.get('reason')}); tracking '{target_npc}' to return to the shore.",
                detail=True,
            )

        if not arrived:
            tracking_started = bool(_bn.start_map_tracking(runtime, target_npc, map_already_open=map_open))
            if not tracking_started:
                return (None, False, updated_name)
            map_open = False

            coast_visible = make_coast_visible_checker(_ocean_of)
            try:
                arrived = _bn.BeaconNavigator(runtime).navigate_to(
                    target_npc, timeout_s=timeout_s, arrival_check_fn=coast_visible
                )
            except NavigationError as exc:
                runtime.log(f"[{label}] Map return-to-sea navigation interrupted ({exc}); falling back to local coast search.", detail=True)
                return (None, False, updated_name)
            finally:
                adapter.release()

        if not arrived or getattr(runtime, "stopped", False):
            return (None, False, updated_name)

        for _ in range(5):
            if getattr(runtime, "stopped", False):
                return (None, False, updated_name)
            runtime.move_camera(0, 180)
            runtime.sleep(0.06)
        eff_px_per_deg = _resolve_yaw_px_per_deg(px_per_deg)
        step_mag = max(120, min(280, round((360.0 / float(ARRIVAL_SCAN_STEPS)) * eff_px_per_deg)))
        if delta_deg is not None:
            scan_step_dx = step_mag if delta_deg >= 0.0 else -step_mag
        elif bearing is not None:
            scan_step_dx = -step_mag if bearing.get("direction") in ("west", "north") else step_mag
        else:
            scan_step_dx = step_mag
        for idx in range(ARRIVAL_SCAN_STEPS):
            if getattr(runtime, "stopped", False):
                return (None, False, updated_name)
            chk = runtime.capture()
            if chk is not None and getattr(chk, "size", 0) > 0:
                raw_oc = _ocean_of(chk)
                eff_oc = extend_ocean_with_surf(chk, raw_oc) if chk.ndim == 3 and raw_oc.shape == chk.shape[:2] else raw_oc
                side = detect_ocean_side(chk, ocean_mask=eff_oc)
                if side in ("left", "right"):
                    return (side, True, updated_name)
            if idx < ARRIVAL_SCAN_STEPS - 1:
                runtime.move_camera(scan_step_dx, 0)
                runtime.sleep(0.08)
        return (None, False, updated_name)
    finally:
        adapter.release()
        if not getattr(runtime, "stopped", False):
            if tracking_started:
                try:
                    _bn.cancel_map_tracking(runtime, target_name=target_npc)
                except Exception:
                    logger.exception("Failed to cancel map tracking at the end of coast return")
            elif map_open:
                try:
                    _close_map_safely(runtime)
                except Exception:
                    logger.exception("Failed to close the map at the end of coast return")


__all__ = [
    "LOWER_COAST_CONFIRM_FRAMES",
    "LOWER_COAST_MIN_RATIO",
    "LOWER_COAST_START_FRAC",
    "MAP_OCR_ROI",
    "MAP_VIEWPORT_ROI",
    "NEAR_COAST_DIRECT_MAX_PX",
    "VIEWPORT_MOVE_MAD_MIN",
    "detect_map_player_arrow",
    "detect_offscreen_player_dir",
    "estimate_map_player_heading_deg",
    "find_nearest_map_coast_bearing",
    "is_star_sea_island",
    "locate_player_on_map_4way",
    "make_coast_visible_checker",
    "return_to_coast_via_map",
]
