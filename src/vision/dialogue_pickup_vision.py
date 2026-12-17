"""《星布谷地》对话气泡/选项胶囊检测器与 `[F]` 交互拾取过滤器。

脱离常驻调度循环独立封装，供 ``ResidentAssistTask``、``AutoDialogTask`` 及单元测试复用：
- ``DialogueDetector``：零 OCR 毫秒级识别奶油色对话气泡、右上引号水印、右侧选项胶囊、
  底部三点等待波浪（`○ ○ ○`）、水滴继续图标及打字中状态；
- ``PickupDetector``：快速模板匹配裸 `[F] 拾取`（防误点 `拾取雪球` 等扩展文本），
  并支持按「拾取 / 采摘 / 拾取雪球」开关与自定义白/黑名单做 OCR 精准过滤。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.runtime.task_clock import task_time
from src.vision.paths import vision_path

BUBBLE_INTERIOR_ROI = (360, 535, 560, 145)
QUOTE_ROI = (890, 512, 52, 42)
CHOICE_ROI = (780, 60, 475, 455)
ARROW_ROI = (615, 682, 50, 36)
DOTS_ROI = (605, 662, 70, 33)

MIN_BUBBLE_CREAM_RATIO = 0.62
MIN_BUBBLE_TEXT_RATIO = 0.003

QUOTE_SQ_THRESHOLD = 0.95
QUOTE_CC_THRESHOLD = 0.88
ARROW_SQ_THRESHOLD = 0.91
ARROW_CC_THRESHOLD = 0.72
DOTS_SQ_THRESHOLD = 0.91
DOTS_CC_THRESHOLD = 0.75

INTERACT_F_ROI = (830, 340, 50, 180)
PICKUP_PILL_X = 865
PICKUP_PILL_W = 220
INTERACT_F_CC_THRESHOLD = 0.84
INTERACT_F_SQ_THRESHOLD = 0.86
PICKUP_TEXT_CC_THRESHOLD = 0.86
PICKUP_TEXT_SQ_THRESHOLD = 0.88

PICKUP_LABEL_PICK = "拾取"
PICKUP_LABEL_HARVEST = "采摘"
PICKUP_LABEL_SNOWBALL = "拾取雪球"
PICKUP_LABELS_PICK: tuple[str, ...] = (PICKUP_LABEL_PICK, "Pick up", "Pick Up")
PICKUP_LABELS_HARVEST: tuple[str, ...] = (PICKUP_LABEL_HARVEST, "Harvest", "Gather")
PICKUP_LABELS_SNOWBALL: tuple[str, ...] = (PICKUP_LABEL_SNOWBALL, "Pick Up Snowball", "Pick up Snowball")
DEFAULT_PICKUP_EXACT_LABELS: tuple[str, ...] = PICKUP_LABELS_PICK

# 仅作用于末尾退出项的收尾关键词：避免普通剧情菜单末尾带“没什么事/下次再说”时误拦顶部推进选项
DIALOGUE_CLOSING_CHOICE_KEYWORDS: tuple[str, ...] = (
    "没什么事",
    "有其他的事",
    "下次再说",
    "先不了",
    "再见",
    "Nothing",
    "Anything else",
    "Maybe later",
    "Not now",
    "See you",
    "Goodbye",
    "No thanks",
    "That's all",
    "I'll get back to you",
    "get back to you",
    "Talk later",
)

DEFAULT_DIALOGUE_CHOICE_BLACKLIST: tuple[str, ...] = (
    # 友邻日常互动菜单 / Neighbor menu
    "聊一聊",
    "闲聊",
    "聊天",
    "Chat",
    "Talk",
    "Small talk",
    "送礼",
    "赠礼",
    "送礼物",
    "送份礼物",
    "赠送礼物",
    "Give Gift",
    "Send Gift",
    "Give a gift",
    "Send a gift",
    "Gift",
    "友邻服饰",
    "换装",
    "Neighbor Outfit",
    "Neighbor Clothing",
    "Outfit",
    "Suggest Outfit",
    "Dress Up",
    "Change Outfit",
    "搬家",
    "定居",
    "Move",
    "Settle Down",
    "Settle",
    "邀请入住",
    "Invite to Stay",
    "Invite to Live",
    "一起散步",
    "邀你同行",
    "Take a Walk",
    "Walk Together",
    "Walk with Me",
    "合影",
    "Take a Photo",
    "Photo",
    # 功能 NPC / 商店 / 传送菜单
    "星海旅行",
    "星海航行",
    "去星海",
    "去星空街市",
    "星空街市",
    "返回星球",
    "逛街",
    "商店",
    "购买",
    "出售",
    "菜价",
    "开石",
    "扩建",
    "改造",
    "兑换",
    "Starsea Voyage",
    "Starsea Travel",
    "Go to Starsea",
    "Go to Galactic Bazaar",
    "To Galactic Bazaar",
    "Galactic Bazaar",
    "Return to Planet",
    "Back to Planet",
    "Stroll Around",
    "Look Around",
    "Browse",
    "Shop",
    "Store",
    "Buy",
    "Purchase",
    "Sell",
    "Crop Prices",
    "Produce Prices",
    "Market Prices",
    "Break Rocks",
    "Crush Stone",
    "Expand",
    "Renovate",
    "Remodel",
    "Exchange",
    "Redeem",
    # 常见收尾项
    *DIALOGUE_CLOSING_CHOICE_KEYWORDS,
    # 进食确认对话，防止误点继续食用浪费食物
    "继续食用",
    "确定食用",
    "确认食用",
    "Continue Eating",
    "Confirm Eating",
    "Eat Anyway",
    "Yes, eat",
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;；]+")
_PICKUP_SEP_RE = re.compile(r"[\s·•:：]+")
_CHOICE_NORM_RE = re.compile(r"[\s·•:：，,。.!！?？~～]+")


def _split_keywords(raw: str) -> list[str]:
    parts = [part.strip() for part in _KEYWORD_SPLIT_RE.split(raw) if part.strip()]
    tokens: list[str] = []
    for part in parts:
        if _CJK_CHAR_RE.search(part):
            tokens.extend(part.split())
        else:
            tokens.append(part)
    return tokens


def _normalize_pickup_text(text: str) -> str:
    return _PICKUP_SEP_RE.sub("", text or "").casefold()


def _normalize_choice_text(text: str) -> str:
    return _CHOICE_NORM_RE.sub("", text or "").casefold()


def parse_pickup_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """解析逗号/顿号分隔的拾取过滤关键词为去重元组（英文短语保留空格）。"""
    if raw is None:
        return ()
    tokens = _split_keywords(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_pickup_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def parse_dialogue_choice_keywords(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """解析逗号/顿号分隔的对话选项排除词为去重元组（英文短语保留空格）。"""
    if raw is None:
        return ()
    tokens = _split_keywords(raw) if isinstance(raw, str) else list(raw)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            continue
        cleaned = _normalize_choice_text(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def match_dialogue_choice_blacklist(texts: Iterable[str], blacklist: Iterable[str]) -> str | None:
    """返回首个命中的对话选项黑名单词，未命中返回 ``None``。"""
    norm_rules = [(_normalize_choice_text(kw), kw) for kw in blacklist if isinstance(kw, str)]
    norm_rules = [(nkw, raw) for nkw, raw in norm_rules if nkw]
    if not norm_rules:
        return None
    for text in texts:
        if not isinstance(text, str):
            continue
        norm = _normalize_choice_text(text)
        if not norm:
            continue
        for nkw, raw in norm_rules:
            if nkw in norm:
                return raw
    return None


def choice_menu_roi(
    choice_boxes: Iterable[tuple[int, int, int, int]],
    fallback: tuple[int, int, int, int] = CHOICE_ROI,
    *,
    pad: int = 6,
) -> tuple[int, int, int, int]:
    """基于检测到的对话选项胶囊列表构造紧凑 OCR ROI。"""
    boxes = [b for b in choice_boxes if b and len(b) == 4 and b[2] > 0 and b[3] > 0]
    if not boxes:
        return fallback
    x0 = max(0, min(b[0] for b in boxes) - pad)
    y0 = max(0, min(b[1] for b in boxes) - pad)
    x1 = min(1280, max(b[0] + b[2] for b in boxes) + pad)
    y1 = min(720, max(b[1] + b[3] for b in boxes) + pad)
    if x1 <= x0 or y1 <= y0:
        return fallback
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


@dataclass(frozen=True)
class PickupHit:
    """交互拾取命中结果。"""

    kind: str  # "template" | "ocr"
    label: str
    y: int
    cc_score: float = 1.0
    sq_score: float = 1.0
    box: tuple[int, int, int, int] | None = None


class PickupDetector:
    """毫秒级 `[F]` 交互拾取检测与白/黑名单过滤器。"""

    def __init__(
        self,
        image_root: Path | None = None,
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._image_root = vision_path("exploration") if image_root is None else Path(image_root)
        self._f_tpl = self._load_bgr("interact_f.png")
        self._pickup_tpl = self._load_bgr("pickup_text.png")
        self._exact_labels: tuple[str, ...] = ()
        self._blacklist: tuple[str, ...] = ()
        self._extra_whitelist: tuple[str, ...] = ()
        self._last_rejected_sig: np.ndarray | None = None
        self._last_rejected_at: float = 0.0
        self.configure_filter(
            exact_labels=exact_labels,
            blacklist=blacklist,
            extra_whitelist=extra_whitelist,
        )

    def configure_filter(
        self,
        *,
        exact_labels: Iterable[str] = DEFAULT_PICKUP_EXACT_LABELS,
        blacklist: Iterable[str] = (),
        extra_whitelist: Iterable[str] = (),
    ) -> None:
        self._exact_labels = parse_pickup_keywords(exact_labels)
        self._blacklist = parse_pickup_keywords(blacklist)
        self._extra_whitelist = parse_pickup_keywords(extra_whitelist)
        self.reset_cache()

    @property
    def exact_labels(self) -> tuple[str, ...]:
        return self._exact_labels

    @property
    def blacklist(self) -> tuple[str, ...]:
        return self._blacklist

    @property
    def extra_whitelist(self) -> tuple[str, ...]:
        return self._extra_whitelist

    def is_blacklisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        return bool(norm) and any(bad in norm for bad in self._blacklist)

    def is_whitelisted(self, label: str) -> bool:
        norm = _normalize_pickup_text(label)
        if not norm or self.is_blacklisted(norm):
            return False
        if norm in self._exact_labels:
            return True
        return any(kw in norm for kw in self._extra_whitelist)

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._f_tpl is not None or self._pickup_tpl is not None

    @staticmethod
    def _match_bgr(crop: np.ndarray, tpl: np.ndarray) -> tuple[float, float, int, int]:
        if crop.shape[0] < tpl.shape[0] or crop.shape[1] < tpl.shape[1]:
            return (0.0, 0.0, 0, 0)
        cc_map = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
        _, cc_val, _, cc_loc = cv2.minMaxLoc(cc_map)
        lx, ly = int(cc_loc[0]), int(cc_loc[1])
        patch = crop[ly : ly + tpl.shape[0], lx : lx + tpl.shape[1]]
        sq_val = float(cv2.matchTemplate(patch, tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
        return (1.0 - sq_val, float(cc_val), lx, ly)

    @staticmethod
    def _has_trailing_pill_text(crop: np.ndarray, lx: int, ly: int, th: int) -> bool:
        """检查 `拾取` 右侧炭灰胶囊内是否仍有后续文字（用于区分 `拾取` 与 `拾取雪球`）。"""
        x1 = lx + 58
        x2 = min(crop.shape[1], lx + 124)
        if x2 - x1 < 8:
            return False
        top = crop[max(0, ly + 1) : min(crop.shape[0], ly + 5), x1:x2]
        bot = crop[max(0, ly + th - 5) : min(crop.shape[0], ly + th - 1), x1:x2]
        mid = crop[max(0, ly + 5) : min(crop.shape[0], ly + th - 5), x1:x2]
        if top.size == 0 or bot.size == 0 or mid.size == 0:
            return False

        def _charcoal_cols(band: np.ndarray) -> np.ndarray:
            b = band[:, :, 0].astype(np.int16)
            g = band[:, :, 1].astype(np.int16)
            r = band[:, :, 2].astype(np.int16)
            mask = (np.abs(b - 43) <= 22) & (np.abs(g - 46) <= 22) & (np.abs(r - 54) <= 22)
            return mask.mean(axis=0) >= 0.5

        in_pill_cols = _charcoal_cols(top) & _charcoal_cols(bot)
        if not np.any(in_pill_cols):
            return False
        pill_mid = mid[:, in_pill_cols]
        cream_ink = (
            (pill_mid[:, :, 0] >= 160)
            & (pill_mid[:, :, 1] >= 180)
            & (pill_mid[:, :, 2] >= 185)
        )
        return int(cream_ink.sum()) >= 12

    @staticmethod
    def _pill_sig(frame: np.ndarray, fy: int) -> np.ndarray:
        y1 = max(0, fy - 20)
        y2 = min(720, fy + 20)
        crop = frame[y1:y2, 875:1055]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (36, 10), interpolation=cv2.INTER_AREA).astype(np.int16)

    def reset_cache(self) -> None:
        self._last_rejected_sig = None
        self._last_rejected_at = 0.0

    @staticmethod
    def _pill_row_hits(row_hits: list[Any]) -> list[Any]:
        if len(row_hits) <= 1:
            return row_hits
        pill_hits = [row_hits[0]]
        prev_box = getattr(row_hits[0], "box", None)
        for hit in row_hits[1:]:
            box = getattr(hit, "box", None)
            if prev_box and len(prev_box) >= 4 and box and len(box) >= 4:
                gap = box[0] - (prev_box[0] + prev_box[2])
                if gap > 24:
                    break
            pill_hits.append(hit)
            prev_box = box
        return pill_hits

    def detect(self, frame: np.ndarray | None, runtime: Any | None = None) -> PickupHit | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._exact_labels and not self._extra_whitelist:
            return None

        fy = 445
        f_matched = False
        if self._f_tpl is not None:
            fx, fy0, fw, fh = INTERACT_F_ROI
            sq_f, cc_f, _, ly = self._match_bgr(frame[fy0 : fy0 + fh, fx : fx + fw], self._f_tpl)
            if cc_f < INTERACT_F_CC_THRESHOLD or sq_f < INTERACT_F_SQ_THRESHOLD:
                self.reset_cache()
                return None
            fy = fy0 + ly + self._f_tpl.shape[0] // 2
            f_matched = True

        if self._pickup_tpl is not None and self.is_whitelisted(PICKUP_LABEL_PICK):
            ry = max(0, fy - 26)
            rh = min(52, 720 - ry)
            crop = frame[ry : ry + rh, PICKUP_PILL_X : PICKUP_PILL_X + PICKUP_PILL_W]
            sq_p, cc_p, lx_p, ly_p = self._match_bgr(crop, self._pickup_tpl)
            if (
                cc_p >= PICKUP_TEXT_CC_THRESHOLD
                and sq_p >= PICKUP_TEXT_SQ_THRESHOLD
                and not self._has_trailing_pill_text(crop, lx_p, ly_p, self._pickup_tpl.shape[0])
            ):
                self.reset_cache()
                return PickupHit(
                    "template",
                    PICKUP_LABEL_PICK,
                    fy,
                    cc_score=cc_p,
                    sq_score=sq_p,
                    box=(PICKUP_PILL_X, ry, PICKUP_PILL_W, rh),
                )

        if f_matched and runtime is not None:
            now = task_time.monotonic()
            sig = self._pill_sig(frame, fy)
            if (
                self._last_rejected_sig is not None
                and (now - self._last_rejected_at) < 1.5
                and float(np.abs(sig - self._last_rejected_sig).mean()) < 4.5
            ):
                return None
            ocr_y = max(0, fy - 24)
            ocr_h = min(48, 720 - ocr_y)
            hits = runtime.ocr(roi=(875, ocr_y, 195, ocr_h), frame=frame)
            row_hits = [
                h
                for h in hits
                if getattr(h, "text", "").strip()
                and (
                    not getattr(h, "box", None)
                    or len(h.box) < 4
                    or abs((h.box[1] + h.box[3] / 2.0) - fy) <= 18.0
                )
            ]
            row_hits.sort(
                key=lambda h: h.box[0] if getattr(h, "box", None) and len(h.box) >= 4 else 0
            )
            pill_hits = self._pill_row_hits(row_hits)
            combined_label = _normalize_pickup_text("".join(h.text for h in pill_hits))
            if combined_label and (
                self.is_blacklisted(combined_label)
                or any(self.is_blacklisted(h.text) for h in pill_hits)
            ):
                self._last_rejected_sig = sig
                self._last_rejected_at = now
                return None
            if combined_label and self.is_whitelisted(combined_label):
                self.reset_cache()
                return PickupHit("ocr", combined_label, fy, box=pill_hits[0].box if pill_hits else None)
            self._last_rejected_sig = sig
            self._last_rejected_at = now
        return None


@dataclass(frozen=True)
class DialogueHit:
    """对话状态检测结果。"""

    kind: str  # "choice" | "teardrop" | "typing" | "waiting"
    template: str
    sq_score: float
    cc_score: float
    box: tuple[int, int, int, int] | None = None
    choice_count: int = 0
    choice_boxes: tuple[tuple[int, int, int, int], ...] = ()
    has_gold_choice: bool = False


class DialogueDetector:
    """毫秒级背景无关的《星布谷地》对话气泡与分支选项检测器。"""

    def __init__(self, image_root: Path | None = None) -> None:
        self._image_root = vision_path("dialogue") if image_root is None else Path(image_root)
        self._quote_template: tuple[str, np.ndarray, np.ndarray] | None = None
        self._arrow_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._dots_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._load_templates()

    def _load_one(self, filename: str) -> tuple[str, np.ndarray, np.ndarray] | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3:
            return None
        if raw.shape[2] == 4:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.ascontiguousarray(raw[:, :, 3])
        else:
            bgr = np.ascontiguousarray(raw[:, :, :3])
            alpha = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        return (filename, bgr, alpha)

    def _load_templates(self) -> None:
        self._quote_template = self._load_one("bubble_quote.png")
        for name in ("continue_cream.png", "continue_gold.png"):
            item = self._load_one(name)
            if item is not None:
                self._arrow_templates.append(item)
        item = self._load_one("continue_dots.png")
        if item is not None:
            self._dots_templates.append(item)

    @property
    def ready(self) -> bool:
        return bool(self._quote_template or self._arrow_templates or self._dots_templates)

    @staticmethod
    def _match_masked(crop: np.ndarray, bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
        if crop.shape[0] < bgr.shape[0] or crop.shape[1] < bgr.shape[1]:
            return (0.0, 0.0)
        sq_res = cv2.matchTemplate(crop, bgr, cv2.TM_SQDIFF_NORMED, mask=alpha)
        sq_score = 1.0 - float(cv2.minMaxLoc(sq_res)[0])
        cc_res = cv2.matchTemplate(crop, bgr, cv2.TM_CCOEFF_NORMED, mask=alpha)
        cc_res = np.nan_to_num(cc_res, nan=0.0, posinf=0.0, neginf=0.0)
        cc_score = float(cv2.minMaxLoc(cc_res)[1])
        return (sq_score, cc_score)

    def _match_bubble_quote(self, frame: np.ndarray) -> tuple[float, float] | None:
        if self._quote_template is None:
            return None
        qx, qy, qw, qh = QUOTE_ROI
        crop = frame[qy : qy + qh, qx : qx + qw]
        _, bgr, alpha = self._quote_template
        sq, cc = self._match_masked(crop, bgr, alpha)
        if sq >= QUOTE_SQ_THRESHOLD and cc >= QUOTE_CC_THRESHOLD:
            return (sq, cc)
        return None

    @staticmethod
    def _has_cream_bubble_body(frame: np.ndarray) -> bool:
        x, y, w, h = BUBBLE_INTERIOR_ROI
        box = frame[y : y + h, x : x + w]
        b = box[:, :, 0].astype(np.int16)
        g = box[:, :, 1].astype(np.int16)
        r = box[:, :, 2].astype(np.int16)
        cream = (
            (b >= 190)
            & (b <= 238)
            & (g >= 215)
            & (g <= 252)
            & (r >= 220)
            & (r <= 254)
            & (r >= b + 10)
        )
        if float(cream.mean()) < MIN_BUBBLE_CREAM_RATIO:
            return False
        ink = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236)) > 35
        return float(ink.mean()) >= MIN_BUBBLE_TEXT_RATIO

    @staticmethod
    def _has_interaction_keycap(frame: np.ndarray, x: int, y: int, height: int) -> bool:
        """对话淡出会先恢复世界交互键帽，不能把旁边的 NPC 名称当作选项。"""
        center_y = y + height // 2
        crop = frame[max(0, center_y - 13) : center_y + 13, max(0, x - 32) : x - 7]
        b, g, r = (channel.astype(np.int16) for channel in cv2.split(crop))
        dark = (
            (b >= 25) & (b <= 95) & (g >= 30) & (g <= 105) & (r >= 35) & (r <= 115)
            & ((np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)) <= 45)
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        for index in range(1, count):
            kx, ky, kw, kh, area = map(int, stats[index])
            if not (12 <= kw <= 28 and 12 <= kh <= 28 and area / (kw * kh) >= 0.45):
                continue
            patch = crop[ky : ky + kh, kx : kx + kw]
            ink = np.all(patch > 180, axis=2)
            if 0.04 <= float(ink.mean()) <= 0.50:
                return True
        return False

    @staticmethod
    def _find_choice_pills_typed(frame: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        """检测右侧对话选项胶囊，返回 `(priority, x, y, w, h)`（priority=0 为金色任务选项，1 为常规选项）。

        兼容 2~3 字短选项（宽 >= 58px）、1080p 缩放轻微色差及白天亮背景下半透明炭灰叠色。
        """
        cx, cy, cw, ch = CHOICE_ROI
        roi = frame[cy : cy + ch, cx : cx + cw]
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        found: list[tuple[int, int, int, int, int]] = []

        # 1. 金色任务/剧情推进胶囊（标准填充 BGR≈[106, 211, 244]，容差放宽至 ±12 并保留暖金差值约束）
        gold = (
            (np.abs(b - 106) <= 12)
            & (np.abs(g - 211) <= 12)
            & (np.abs(r - 244) <= 12)
            & ((r - b) >= 115)
            & ((g - b) >= 85)
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            # 识别区边缘会截断场景物件，残留色块不能作为完整胶囊证据。
            if x <= 0 or y <= 0 or x + w >= cw or y + h >= ch:
                continue
            if w >= 58 and 28 <= h <= 100 and area / float(w * h) >= 0.45:
                patch = roi[y : y + h, x : x + w]
                dark = (patch[:, :, 0] < 125) & (patch[:, :, 1] < 125) & (patch[:, :, 2] < 135)
                if float(dark.mean()) >= 0.012:
                    found.append((0, int(x + cx), int(y + cy), int(w), int(h)))

        # 2. 炭灰常规选项胶囊（兼容深色与亮背景半透明叠色后的中性深灰）
        max_c = np.maximum(np.maximum(b, g), r)
        min_c = np.minimum(np.minimum(b, g), r)
        charcoal = (
            (np.abs(b - 42) <= 14) & (np.abs(g - 46) <= 14) & (np.abs(r - 53) <= 14)
        ) | (
            (b >= 22)
            & (b <= 86)
            & (g >= 26)
            & (g <= 90)
            & (r >= 32)
            & (r <= 96)
            & ((max_c - min_c) <= 22)
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(charcoal.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if x <= 0 or y <= 0 or x + w >= cw or y + h >= ch:
                continue
            if w >= 58 and 28 <= h <= 100 and area / float(w * h) >= 0.45:
                patch = roi[y : y + h, x : x + w]
                white = (patch[:, :, 0] > 185) & (patch[:, :, 1] > 185) & (patch[:, :, 2] > 185)
                if float(white.mean()) >= 0.012:
                    gx, gy = int(x + cx), int(y + cy)
                    # 排除与已检出金色胶囊高度重叠的边界阴影
                    if any(abs(gx - fx) <= 18 and abs(gy - fy) <= 18 for _, fx, fy, _, _ in found):
                        continue
                    found.append((1, gx, gy, int(w), int(h)))

        # 3. 过滤异常孤立散块：同一组胶囊通常右对齐或靠右侧排列（x + w >= 920）
        found = [
            item for item in found
            if (item[1] + item[3]) >= 900
            and not DialogueDetector._has_interaction_keycap(frame, item[1], item[2], item[4])
        ]
        found.sort(key=lambda item: (item[0], item[2]))
        return found

    @classmethod
    def _find_choice_pills(cls, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        return [(x, y, w, h) for _, x, y, w, h in cls._find_choice_pills_typed(frame)]

    def _has_waiting_dots(self, frame: np.ndarray) -> bool:
        crop = frame[666:688, 610:672]
        b = crop[:, :, 0].astype(np.int16)
        g = crop[:, :, 1].astype(np.int16)
        r = crop[:, :, 2].astype(np.int16)
        diff = np.maximum(np.maximum(np.abs(b - 212), np.abs(g - 234)), np.abs(r - 236))
        count, _, stats, _ = cv2.connectedComponentsWithStats((diff > 25).astype(np.uint8))
        dots = [
            (stats[i][0], stats[i][1], stats[i][2], stats[i][3])
            for i in range(1, count)
            if 8 <= stats[i][2] <= 18 and 8 <= stats[i][3] <= 18 and stats[i][4] >= 50
        ]
        if len(dots) >= 3:
            ys = [d[1] for d in dots]
            if max(ys) - min(ys) <= 4:
                return True

        dx, dy, dw, dh = DOTS_ROI
        dots_crop = frame[dy : dy + dh, dx : dx + dw]
        for _, bgr, alpha in self._dots_templates:
            sq, cc = self._match_masked(dots_crop, bgr, alpha)
            if sq >= DOTS_SQ_THRESHOLD and cc >= DOTS_CC_THRESHOLD:
                return True
        return False

    def _find_arrow_hit(self, frame: np.ndarray) -> DialogueHit | None:
        """匹配气泡底部中央的水滴继续图标。

        每日播报沿用同一继续图标，但气泡是深色半透明底 + 奶油色字，无法通过奶油气泡体判定；
        该图标是本项目唯一稳定的“可点击推进”证据，因此单独抽出供两条气泡路径复用。
        """
        ax, ay, aw, ah = ARROW_ROI
        arrow_crop = frame[ay : ay + ah, ax : ax + aw]
        best_arrow: DialogueHit | None = None
        for name, bgr, alpha in self._arrow_templates:
            sq, cc = self._match_masked(arrow_crop, bgr, alpha)
            if sq >= ARROW_SQ_THRESHOLD and cc >= ARROW_CC_THRESHOLD:
                hit = DialogueHit("teardrop", name, sq, cc)
                if best_arrow is None or (hit.cc_score, hit.sq_score) > (best_arrow.cc_score, best_arrow.sq_score):
                    best_arrow = hit
        return best_arrow

    def detect(self, frame: np.ndarray | None, *, include_waiting: bool = False) -> DialogueHit | None:
        if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        if not self._has_cream_bubble_body(frame):
            # 深色气泡（每日播报）没有奶油体与引号水印，只以继续图标为证据，避免在世界暗背景上误判。
            return self._find_arrow_hit(frame)
        quote_scores = self._match_bubble_quote(frame)
        if self._quote_template is not None and quote_scores is None:
            return None
        typed_pills = self._find_choice_pills_typed(frame)
        if typed_pills:
            pills = [(x, y, w, h) for _, x, y, w, h in typed_pills]
            return DialogueHit(
                "choice",
                f"choice_{len(pills)}",
                1.0,
                1.0,
                box=pills[0],
                choice_count=len(pills),
                choice_boxes=tuple(pills),
                has_gold_choice=(typed_pills[0][0] == 0),
            )
        if self._has_waiting_dots(frame):
            if include_waiting:
                return DialogueHit("waiting", "continue_dots.png", 1.0, 1.0)
            return None

        best_arrow = self._find_arrow_hit(frame)
        if best_arrow is not None:
            return best_arrow

        if quote_scores is not None:
            return DialogueHit("typing", "bubble_quote.png", quote_scores[0], quote_scores[1])
        return None
