"""《星布谷地》11 项统一常驻辅助触发任务（三模式后台兼容）。

按统一节拍复用单次 720p 截帧调度 3 大类 11 项常驻辅助，并与「快捷辅助」GUI 页签实时双向同步：
1. 探索与互动：自动对话、自动拾取、自动跳跃、自动吃食物
2. 采集与小游戏：自动提竿（记入渔获日报）、自动赶海、自动捕虫、自动节奏挑战、辅助做菜
3. 界面自动领奖：足迹手册自动领取、万象收藏自动领取
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from ok import TriggerTask
from qfluentwidgets import FluentIcon

from src.config import assist_filter_option
from src.core.fishing_stats import FishingSessionTracker
from src.runtime.pp_runtime import PPRuntime
from src.runtime.task_clock import bind_task_clock, task_time
from src.tasks.BasePPTask import BasePPTask
from src.vision import claim_assist as claim_helpers
from src.vision.coastal_vision import CoastalVision, detect_runtime_reticle
from src.vision.cooking_vision import SAFE_CONTINUE_CLICK, CookingSkipController, CookingVision
from src.vision.dialogue_pickup_vision import (
    DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
    DIALOGUE_CLOSING_CHOICE_KEYWORDS,
    PICKUP_LABELS_HARVEST,
    PICKUP_LABELS_PICK,
    PICKUP_LABELS_SNOWBALL,
    DialogueDetector,
    DialogueHit,
    PickupDetector,
    choice_menu_roi,
    match_dialogue_choice_blacklist,
    parse_dialogue_choice_keywords,
    parse_pickup_keywords,
)
from src.vision.fishing_vision import (
    FishingVision,
    detect_incoming_call_popup,
    inspect_catch_toast_rarity,
    is_cast_line_active,
    is_map_overlay_frame,
    recognize_catch_info,
    run_reel_loop,
)
from src.vision.food_vision import FoodVision, dismiss_overeat_confirm
from src.vision.jump_vision import has_jump_prompt
from src.vision.rhythm_vision import RhythmVision, run_rhythm_session
from src.vision.tongs_vision import BugNetVision, TongsVision, extract_yellow_catch_candidates


@dataclass(frozen=True)
class AssistItemSpec:
    """单项常驻辅助的元数据定义（供任务配置与「快捷辅助」界面共享）。"""

    key: str
    group: str
    title: str
    desc: str
    default: bool = False
    bg_capable: bool = False


ASSIST_GROUPS: tuple[str, ...] = ("Exploration & Interaction", "Gathering & Mini-games", "UI Auto-Claim")

ASSIST_ITEMS: tuple[AssistItemSpec, ...] = (
    # 探索与互动（4 项）
    AssistItemSpec(
        "Auto-Dialogue",
        "Exploration & Interaction",
        "Auto-Dialogue",
        "Detects story bubbles and advances automatically, skipping typing and protecting Neighbor menus",
        default=True,
        bg_capable=True,
    ),
    AssistItemSpec(
        "Auto-Pickup",
        "Exploration & Interaction",
        "Auto-Pickup",
        "Presses Interact on [F] Pick up / Harvest / Snowball prompts according to the allow/block lists",
        default=False,
        bg_capable=False,
    ),
    AssistItemSpec(
        "Auto-Jump",
        "Exploration & Interaction",
        "Auto-Jump",
        "Presses Space to vault obstacles when the bright yellow jump prompt appears on the right",
        default=False,
        bg_capable=False,
    ),
    AssistItemSpec(
        "Auto-Eat Food",
        "Exploration & Interaction",
        "Auto-Eat Food",
        "Presses Z to eat quick-slot food at 0 hunger or low stamina (with overeat popup protection)",
        default=False,
        bg_capable=False,
    ),
    # 采集与小游戏（5 项）
    AssistItemSpec(
        "Auto-Reel Fishing",
        "Gathering & Mini-games",
        "Auto-Reel Fishing",
        "After a manual cast, detects a bite, reels automatically, protects against line snaps, and records to the Fishing Report",
        default=False,
        bg_capable=True,
    ),
    AssistItemSpec(
        "Auto-Clamming",
        "Gathering & Mini-games",
        "Auto-Clamming",
        "Left-clicks automatically when holding clamming tongs and the yellow droplet catch prompt appears",
        default=False,
        bg_capable=False,
    ),
    AssistItemSpec(
        "Auto-Bug Catching",
        "Gathering & Mini-games",
        "Auto-Bug Catching",
        "Left-clicks automatically when holding a bug net and the yellow butterfly catch prompt appears",
        default=False,
        bg_capable=False,
    ),
    AssistItemSpec(
        "Auto-Rhythm Challenge",
        "Gathering & Mini-games",
        "Auto-Rhythm Challenge",
        "Reads host poses visually and replays keys on the beat during the Alai Stage Rhythm Challenge",
        default=False,
        bg_capable=True,
    ),
    AssistItemSpec(
        "Cooking Assist",
        "Gathering & Mini-games",
        "Cooking Assist",
        "After manually starting cooking, presses Esc to skip cutscenes and clicks a safe blank area to speed up results",
        default=False,
        bg_capable=True,
    ),
    # 界面自动领奖（2 项）
    AssistItemSpec(
        "Footprints Auto-Claim",
        "UI Auto-Claim",
        "Footprints Auto-Claim",
        "Automatically claims Permanent milestones and Daily planet-lap rewards when the Footprints book is open",
        default=False,
        bg_capable=True,
    ),
    AssistItemSpec(
        "Encyclopedia Auto-Claim",
        "UI Auto-Claim",
        "Encyclopedia Auto-Claim",
        "Automatically claims orange gift-badge rewards when the Encyclopedia or its category sub-pages are open",
        default=False,
        bg_capable=True,
    ),
)

_SKIP_KEY_MAP: dict[str, str | None] = {
    "Follow Interact Key (Default F)": None,
    "Left Mouse Button": "left",
    "Space": "space",
    "F": "f",
}

_CHOICE_MODE_MAP: dict[str, str] = {
    "Auto-select first option (Recommended)": "first",
    "Auto-select only when a single option appears": "single",
    "Pause when choices appear": "pause",
}


class ResidentAssistTask(BasePPTask, TriggerTask):
    """11 项统一常驻辅助触发任务（默认关闭，支持在任务页或「快捷辅助」页签一键启停）。"""

    PICKUP_COOLDOWN = 0.24
    FISHING_COOLDOWN = 0.80
    AUTO_EAT_INTERVAL = 0.60
    AUTO_EAT_COOLDOWN = 4.20
    AUTO_EAT_GUARD = 2.40
    AUTO_JUMP_COOLDOWN = 0.55
    AUTO_CATCH_COOLDOWN = 0.75
    AUTO_BUG_COOLDOWN = 0.75
    RHYTHM_COOLDOWN = 2.00
    FOOTPRINTS_INTERVAL = 0.60
    FOOTPRINTS_COOLDOWN = 1.60
    ENCYCLOPEDIA_INTERVAL = 0.60
    ENCYCLOPEDIA_COOLDOWN = 1.60
    # 同一静态收藏页 0 领取后先暂停，但到期必须重试；否则一次漏领会让该画面永久不再检查
    ENCYCLOPEDIA_STALL_RETRY_S = 60.0
    TYPING_COOLDOWN = 0.12
    TEARDROP_COOLDOWN = 0.14
    CHOICE_COOLDOWN = 0.16
    SAME_TEARDROP_RETRY_GUARD = 0.45
    SAME_CHOICE_RETRY_GUARD = 0.48
    CLOSING_LINE_GUARD = 1.00
    TYPING_RETRY_GUARD = 1.20

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.name = "Resident Assist"
        self.description = "11 unified Resident Assist helpers for exploration, gathering, mini-games, and UI claims (toggle in the Quick Assist tab)"
        self.icon = FluentIcon.ROBOT
        self.trigger_interval = 0.10
        defaults: dict[str, Any] = {"_enabled": False}
        for spec in ASSIST_ITEMS:
            defaults[spec.key] = spec.default
        self.default_config.update(defaults)
        self.config_description.update({spec.key: spec.desc for spec in ASSIST_ITEMS})

        # 懒加载视觉检测器，避免未开启项浪费初始化耗时
        self._detector: DialogueDetector | None = None
        self._pickup: PickupDetector | None = None
        self._fishing_vision: FishingVision | None = None
        self._coastal_vision: CoastalVision | None = None
        self._food_vision: FoodVision | None = None
        self._tongs_vision: TongsVision | None = None
        self._bug_vision: BugNetVision | None = None
        self._rhythm_vision: RhythmVision | None = None
        self._cooking_vision: CookingVision | None = None
        self._cook_ctrl: CookingSkipController | None = None
        self._collection_vision: claim_helpers.CollectionAssistVision | None = None
        self._assist_fishing_tracker: FishingSessionTracker | None = None

        self._pickup_filter_sig: tuple[Any, ...] | None = None
        self._last_pickup_label: str | None = None
        self._next_allowed: dict[str, float] = {}
        self._counts: dict[str, int] = {
            "dialogue": 0,
            "pickup": 0,
            "jump": 0,
            "eat": 0,
            "reel": 0,
            "catch": 0,
            "bug": 0,
            "rhythm": 0,
            "cook": 0,
            "claim": 0,
        }
        self._assist_bg_reels = 0
        self._assist_fishing_timeouts = 0

        # 对话/进食/领奖防重锁
        self._last_dialogue_seen_at = 0.0
        self._last_teardrop_sig: np.ndarray | None = None
        self._last_teardrop_at = 0.0
        self._typing_acted_sig: np.ndarray | None = None
        self._typing_acted_at = 0.0
        self._last_choice_sig: np.ndarray | None = None
        self._last_choice_at = 0.0
        self._bg_key_stall_count = 0
        self._bg_key_last_sig: np.ndarray | None = None
        self._bg_use_click_fallback = False
        self._choice_cache: dict[str, Any] = {"sig": None, "matched": None, "empty_streak": 0, "logged_kw": None}

        self._last_eat_at = 0.0
        self._eat_cooldown_until = 0.0
        self._eat_stall_streak = 0

        self._fp_reject_sig: np.ndarray | None = None
        self._fp_stalled_sig: np.ndarray | None = None
        self._enc_reject_sig: np.ndarray | None = None
        self._enc_stalled_sig: np.ndarray | None = None
        self._enc_stalled_at = 0.0
        self._last_info_snapshot: tuple[int, int, int, int, int] | None = None
        self._choice_click_retries: int = 0

    def enabled_item_keys(self) -> list[str]:
        """返回当前已勾选的常驻辅助子项键名列表。"""
        return [spec.key for spec in ASSIST_ITEMS if bool(self.config.get(spec.key, spec.default))]

    def _filter_cfg(self) -> dict[str, Any]:
        return self.get_global_config(assist_filter_option) or assist_filter_option.default_config

    def _sync_pickup_filter(self, detector: PickupDetector) -> bool:
        cfg = self._filter_cfg()
        allow_pick = bool(cfg.get("Standard Pickup ([F] Pick up)", True))
        allow_harvest = bool(cfg.get("Harvest Mature Crops ([F] Harvest)", False))
        allow_snowball = bool(cfg.get("Pick Up Snowballs ([F] Pick Up Snowball)", False))
        whitelist_raw = str(cfg.get("Auto-Pickup Extra Trigger Keywords (Whitelist)") or "")
        blacklist_raw = str(cfg.get("Auto-Pickup Exclusion Keywords (Blacklist)") or "")
        sig = (allow_pick, allow_harvest, allow_snowball, whitelist_raw, blacklist_raw)
        if sig != self._pickup_filter_sig:
            exact: list[str] = []
            if allow_pick:
                exact.extend(PICKUP_LABELS_PICK)
            if allow_harvest:
                exact.extend(PICKUP_LABELS_HARVEST)
            if allow_snowball:
                exact.extend(PICKUP_LABELS_SNOWBALL)
            detector.configure_filter(
                exact_labels=exact,
                blacklist=parse_pickup_keywords(blacklist_raw),
                extra_whitelist=parse_pickup_keywords(whitelist_raw),
            )
            self._pickup_filter_sig = sig
        return bool(detector.exact_labels or detector.extra_whitelist)

    def _dialogue_options(self) -> tuple[str | None, str, tuple[str, ...]]:
        cfg = self._filter_cfg()
        skip_override = _SKIP_KEY_MAP.get(str(cfg.get("Auto-Dialogue Advance Key") or ""))
        choice_mode = _CHOICE_MODE_MAP.get(str(cfg.get("Auto-Dialogue Choice Strategy") or ""), "first")
        skip_npc = bool(cfg.get("Avoid Neighbor & Function Menus", True))
        custom_bl = parse_dialogue_choice_keywords(str(cfg.get("Dialogue Choice Exclusion Keywords") or ""))
        combined_bl = parse_dialogue_choice_keywords(
            (*(DEFAULT_DIALOGUE_CHOICE_BLACKLIST if skip_npc else ()), *custom_bl)
        )
        return (skip_override, choice_mode, combined_bl)

    @staticmethod
    def _bubble_text_sig(frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        gray = cv2.cvtColor(frame[540:668, 370:900], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def _choice_menu_sig(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def _sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 3.5

    @staticmethod
    def _bubble_text_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        diff = np.abs(prev - curr)
        return float(diff.mean()) >= 3.5 or int(np.count_nonzero(diff >= 12)) >= 6

    def _reset_choice_cache(self) -> None:
        self._choice_cache = {"sig": None, "matched": None, "empty_streak": 0, "logged_kw": None}

    def _should_skip_choice_menu(
        self,
        runtime: PPRuntime,
        frame: np.ndarray,
        hit: DialogueHit,
        blacklist: tuple[str, ...],
    ) -> tuple[bool, str | None]:
        if not blacklist:
            return (False, None)
        boxes = hit.choice_boxes if hit.choice_boxes else ((hit.box,) if hit.box is not None else ())
        menu_roi = choice_menu_roi(boxes)
        sig = self._choice_menu_sig(frame, menu_roi)
        cached_sig = self._choice_cache.get("sig")
        empty_streak = int(self._choice_cache.get("empty_streak", 0))
        if (
            sig is not None
            and cached_sig is not None
            and empty_streak == 0
            and not self._sig_changed(cached_sig, sig)
        ):
            matched_cached = self._choice_cache.get("matched")
            return (matched_cached is not None, matched_cached if isinstance(matched_cached, str) else None)

        ocr_hits = runtime.ocr(roi=menu_roi, frame=frame)
        texts = [h.text for h in ocr_hits if isinstance(h.text, str) and h.text.strip()]
        if not texts:
            self._choice_cache["empty_streak"] = empty_streak + 1
            return (True, None)

        closing_set = set(parse_dialogue_choice_keywords(DIALOGUE_CLOSING_CHOICE_KEYWORDS))
        # 当首选项为金色任务推进选项（或菜单顶部非退出项、仅底部存在“没什么事/下次再说”等收尾项）时，
        # 仅核查待点击目标选项与高危功能菜单关键词，防止底部收尾项误拦正常剧情选项。
        target_box = hit.box
        target_texts: list[str] = []
        if target_box is not None:
            ty, th = target_box[1], target_box[3]
            for h in ocr_hits:
                hb = getattr(h, "box", None)
                if hb and len(hb) == 4:
                    hcy = hb[1] + hb[3] / 2.0
                    if (ty - 10) <= hcy <= (ty + th + 10):
                        target_texts.append(h.text)
        if not target_texts:
            # 漏识别目标行时继续扫描，不能把另一行的退出词缓存为当前目标的判定。
            self._choice_cache["empty_streak"] = empty_streak + 1
            return (True, None)

        if getattr(hit, "has_gold_choice", False):
            # 金色任务推进选项仅拦截明确高危操作（且仅检查目标选项自身文本）
            matched = match_dialogue_choice_blacklist(target_texts, blacklist)
        else:
            strict_bl = tuple(kw for kw in blacklist if kw not in closing_set)
            matched = match_dialogue_choice_blacklist(texts, strict_bl)
            if matched is None:
                closing_bl = tuple(kw for kw in blacklist if kw in closing_set)
                matched = match_dialogue_choice_blacklist(target_texts, closing_bl)

        self._choice_cache.update({"sig": sig, "matched": matched, "empty_streak": 0})
        return (matched is not None, matched)

    def _is_auto_eat_hud_clear(self, frame: np.ndarray, *, tab_visible: bool | None) -> bool:
        if tab_visible is False:
            return False
        fv = self._fishing_vision
        if fv is not None:
            if is_cast_line_active(fv, frame):
                return False
            if fv.rod_action_ready and fv.is_fishing_rod_active(frame):
                return False
        return not (is_map_overlay_frame(frame) or detect_incoming_call_popup(frame) is not None)

    def _ready_by_cooldown(self, key: str, now: float) -> bool:
        return now >= self._next_allowed.get(key, 0.0)

    def _mark_cooldown(self, key: str, now: float, duration: float) -> None:
        self._next_allowed[key] = now + max(0.0, float(duration))

    def _advance_dialogue(self, runtime: PPRuntime, foreground: bool, sig: np.ndarray | None) -> bool:
        """以画面变化确认后台按键效果，持续无响应时改用气泡内点击。"""
        if not foreground and not self._bg_use_click_fallback:
            if self._bg_key_last_sig is not None and not self._bubble_text_changed(self._bg_key_last_sig, sig):
                self._bg_key_stall_count += 1
            else:
                self._bg_key_stall_count = 0
            self._bg_key_last_sig = sig
            if self._bg_key_stall_count >= 2:
                self._bg_use_click_fallback = True
        if not foreground and self._bg_use_click_fallback:
            return runtime.click(640, 620, post_delay=0.04)
        return runtime.press_key("skip", post_delay=0.04)

    def _update_info_panel(self, enabled_keys: list[str]) -> None:
        snapshot = (
            len(enabled_keys),
            self._counts["dialogue"],
            self._counts["pickup"],
            self._counts["reel"],
            self._counts["claim"],
        )
        if snapshot == self._last_info_snapshot:
            return
        self._last_info_snapshot = snapshot
        self.info_set("Enabled", f"{snapshot[0]}/{len(ASSIST_ITEMS)}")
        self.info_set(
            "Trigger Counts",
            f"Dialogue {snapshot[1]} · Pickup {snapshot[2]} · Reel {snapshot[3]} · Claim {snapshot[4]}",
        )

    def run(self) -> bool:
        enabled_keys = self.enabled_item_keys()
        if not enabled_keys:
            return False
        enabled_set = set(enabled_keys)
        skip_override, choice_mode, choice_blacklist = self._dialogue_options()

        with bind_task_clock(self):
            runtime = PPRuntime(self, allow_background=True, skip_key_override=skip_override)
            adapter = runtime._foreground_input()
            frame = runtime.capture(stop_on_bad_frame=False)
            if int(frame.max()) == 0:
                return False

            now = task_time.monotonic()
            foreground = adapter.foreground()
            acted_any = False
            dialogue_active_now = False

            tab_resolved = False
            tab_visible: bool | None = None

            def _get_tab_visible() -> bool | None:
                nonlocal tab_resolved, tab_visible
                if not tab_resolved:
                    if self._fishing_vision is None:
                        self._fishing_vision = FishingVision()
                    tab_visible = (
                        self._fishing_vision.is_tool_visible(frame)
                        if self._fishing_vision.tool_tab_ready
                        else None
                    )
                    tab_resolved = True
                return tab_visible

            # 1. 自动节奏挑战（检测到阿莱舞台横幅即接管完整对局）
            if "Auto-Rhythm Challenge" in enabled_set and self._ready_by_cooldown("rhythm", now):
                if self._rhythm_vision is None:
                    self._rhythm_vision = RhythmVision()
                if self._rhythm_vision.ready:
                    b_hit = self._rhythm_vision.detect_banner(frame, runtime=runtime)
                    if b_hit is not None:
                        self._counts["rhythm"] += 1
                        result = run_rhythm_session(
                            adapter,
                            self._rhythm_vision,
                            capture_frame=lambda: runtime.capture(stop_on_bad_frame=False),
                            sleep_fn=lambda s: (runtime.sleep(s), not runtime.stopped)[1],
                            is_stopped=lambda: runtime.stopped,
                            now_fn=task_time.monotonic,
                            initial_phase=b_hit.phase,
                            initial_frame=frame,
                            initial_ts=now,
                            log_fn=lambda msg: runtime.log(msg, detail=True),
                        )
                        runtime.log(
                            f"Resident Auto-Rhythm Challenge complete: outcome={result.outcome}, rounds: {result.rounds}, key presses: {result.notes_played}."
                        )
                        self._mark_cooldown("rhythm", task_time.monotonic(), self.RHYTHM_COOLDOWN)
                        self._update_info_panel(enabled_keys)
                        return True

            # 2. 自动对话（支持后台零切焦推进与友邻/功能菜单避让）
            if "Auto-Dialogue" in enabled_set:
                if self._detector is None:
                    self._detector = DialogueDetector()
                if self._detector.ready:
                    hit = self._detector.detect(frame, include_waiting=True)
                    if hit is None:
                        self._last_teardrop_sig = None
                        self._last_teardrop_at = 0.0
                        self._typing_acted_sig = None
                        self._typing_acted_at = 0.0
                        self._last_choice_sig = None
                        self._last_choice_at = 0.0
                        self._choice_click_retries = 0
                        self._bg_key_stall_count = 0
                        self._bg_key_last_sig = None
                        self._bg_use_click_fallback = False
                        self._reset_choice_cache()
                    else:
                        dialogue_active_now = True
                        self._last_dialogue_seen_at = now
                        if self._ready_by_cooldown("dialogue", now):
                            d_acted = False
                            if hit.kind == "waiting":
                                self._last_teardrop_sig = None
                                self._typing_acted_sig = None
                                self._last_choice_sig = None
                                self._reset_choice_cache()
                            elif hit.kind == "choice":
                                self._typing_acted_sig = None
                                should_pick = choice_mode == "first" or (
                                    choice_mode == "single" and hit.choice_count == 1
                                )
                                boxes = hit.choice_boxes if hit.choice_boxes else ((hit.box,) if hit.box else ())
                                curr_sig = self._choice_menu_sig(frame, choice_menu_roi(boxes)) if boxes else None
                                same_choice = (
                                    self._last_choice_sig is not None
                                    and curr_sig is not None
                                    and (now - self._last_choice_at) < self.SAME_CHOICE_RETRY_GUARD
                                    and not self._bubble_text_changed(self._last_choice_sig, curr_sig)
                                )
                                if should_pick and hit.box is not None and not same_choice:
                                    blocked, matched_kw = self._should_skip_choice_menu(
                                        runtime, frame, hit, choice_blacklist
                                    )
                                    if blocked:
                                        if matched_kw and self._choice_cache.get("logged_kw") != matched_kw:
                                            self._choice_cache["logged_kw"] = matched_kw
                                            runtime.log(
                                                f"Resident Auto-Dialogue detected a protected menu (matched: {matched_kw}); paused for manual selection (disable protection in Resident Assist Policy)."
                                            )
                                    else:
                                        same_menu_retry = (
                                            self._last_choice_sig is not None
                                            and curr_sig is not None
                                            and not self._bubble_text_changed(self._last_choice_sig, curr_sig)
                                        )
                                        self._choice_click_retries = (self._choice_click_retries + 1) if same_menu_retry else 0
                                        # 首次常规后台/借光标点击；若同一菜单未响应则二次尝试略长按压点击
                                        bx, by, bw, bh = hit.box
                                        cx, cy = bx + bw // 2, by + bh // 2
                                        if self._choice_click_retries >= 1:
                                            d_acted = bool(
                                                self.click_720p(cx, cy, down_time=0.07, after_sleep=0.08)
                                            )
                                        else:
                                            d_acted = runtime.click_box(hit.box, post_delay=0.06)
                                        if d_acted:
                                            ts = task_time.monotonic()
                                            self._last_choice_sig = curr_sig
                                            self._last_choice_at = ts
                                            self._last_teardrop_sig = self._bubble_text_sig(frame)
                                            self._last_teardrop_at = ts
                                            self._mark_cooldown("dialogue", ts, self.CHOICE_COOLDOWN)
                            elif hit.kind == "teardrop":
                                self._reset_choice_cache()
                                self._last_choice_sig = None
                                sig = self._bubble_text_sig(frame)
                                same_td = (
                                    self._last_teardrop_sig is not None
                                    and (now - self._last_teardrop_at) < self.SAME_TEARDROP_RETRY_GUARD
                                    and not self._bubble_text_changed(self._last_teardrop_sig, sig)
                                )
                                if not same_td:
                                    d_acted = self._advance_dialogue(runtime, foreground, sig)
                                    if d_acted:
                                        ts = task_time.monotonic()
                                        self._last_teardrop_sig = sig
                                        self._last_teardrop_at = ts
                                        self._typing_acted_sig = None
                                        self._mark_cooldown("dialogue", ts, self.TEARDROP_COOLDOWN)
                            elif hit.kind == "typing":
                                self._reset_choice_cache()
                                self._last_choice_sig = None
                                sig = self._bubble_text_sig(frame)
                                closing_same = (
                                    self._last_teardrop_sig is not None
                                    and (now - self._last_teardrop_at) < self.CLOSING_LINE_GUARD
                                    and not self._bubble_text_changed(self._last_teardrop_sig, sig)
                                )
                                already_sped = (
                                    self._typing_acted_sig is not None
                                    and (now - self._typing_acted_at) < self.TYPING_RETRY_GUARD
                                    and not self._bubble_text_changed(self._typing_acted_sig, sig)
                                )
                                if not closing_same and not already_sped:
                                    d_acted = self._advance_dialogue(runtime, foreground, sig)
                                    if d_acted:
                                        ts = task_time.monotonic()
                                        self._typing_acted_sig = sig
                                        self._typing_acted_at = ts
                                        self._last_teardrop_sig = None
                                        self._mark_cooldown("dialogue", ts, self.TYPING_COOLDOWN)
                            if d_acted:
                                self._counts["dialogue"] += 1
                                acted_any = True

            # 3. 自动吃食物（零饥饿 / 低体力，兼顾防过饱弹窗拦截）
            eat_blocks_tools = (
                "Auto-Eat Food" in enabled_set
                and self._last_eat_at > 0.0
                and (now - self._last_eat_at) < self.AUTO_EAT_GUARD
            )
            if "Auto-Eat Food" in enabled_set and foreground and self._ready_by_cooldown("eat_scan", now):
                if self._food_vision is None:
                    self._food_vision = FoodVision()
                if self._food_vision.ready:
                    in_dialogue_guard = dialogue_active_now or (now - self._last_dialogue_seen_at) < 0.60
                    if (
                        self._last_eat_at > 0.0
                        and (now - self._last_eat_at) < 6.0
                        and not self._food_vision.is_hud_visible(frame)
                        and dismiss_overeat_confirm(runtime, frame)
                    ):
                        self._eat_stall_streak = 0
                        self._eat_cooldown_until = task_time.monotonic() + self.AUTO_EAT_COOLDOWN
                        eat_blocks_tools = True
                        acted_any = True
                    elif not in_dialogue_guard:
                        food_st = self._food_vision.inspect(frame, runtime=runtime)
                        if food_st.should_eat:
                            if self._is_auto_eat_hud_clear(frame, tab_visible=_get_tab_visible()):
                                if now >= self._eat_cooldown_until:
                                    if runtime.press_key("food", post_delay=0.04):
                                        self._counts["eat"] += 1
                                        self._eat_stall_streak += 1
                                        self._last_eat_at = task_time.monotonic()
                                        cd = 8.0 if self._eat_stall_streak >= 2 else self.AUTO_EAT_COOLDOWN
                                        self._eat_cooldown_until = self._last_eat_at + cd
                                        eat_blocks_tools = True
                                        acted_any = True
                                elif self._eat_stall_streak < 2:
                                    eat_blocks_tools = True
                        elif not eat_blocks_tools:
                            self._eat_stall_streak = 0
                self._mark_cooldown("eat_scan", task_time.monotonic(), self.AUTO_EAT_INTERVAL)

            # 4. 自动提竿（支持后台收线 + 渔获日报记账）
            if (
                "Auto-Reel Fishing" in enabled_set
                and not dialogue_active_now
                and not eat_blocks_tools
                and self._ready_by_cooldown("fishing", now)
            ):
                if self._fishing_vision is None:
                    self._fishing_vision = FishingVision()
                if self._fishing_vision.bite_ready:
                    bite = self._fishing_vision.detect_assist_bite(frame, tab_visible=_get_tab_visible())
                    if bite is not None:
                        if self._coastal_vision is None:
                            self._coastal_vision = CoastalVision()
                        detect_reticle = (
                            (lambda img: detect_runtime_reticle(self._coastal_vision, runtime, img))
                            if self._coastal_vision.reticle_ready
                            else None
                        )
                        if self._detector is None:
                            self._detector = DialogueDetector()
                        self._counts["reel"] += 1
                        result = run_reel_loop(
                            adapter,
                            self._fishing_vision,
                            capture_frame=lambda: runtime.capture(stop_on_bad_frame=False),
                            sleep_fn=runtime.sleep,
                            is_stopped=lambda: runtime.stopped,
                            now_fn=task_time.monotonic,
                            detect_dialogue=self._detector.detect if self._detector.ready else None,
                            detect_reticle=detect_reticle,
                            reel_timeout=45.0,
                            allow_background=True,
                        )
                        if result.used_background:
                            self._assist_bg_reels += 1
                        if result.outcome in ("caught", "new_catch"):
                            catch_rarity, _ = inspect_catch_toast_rarity(result.catch_toast_frames)
                            catch_info = recognize_catch_info(
                                runtime,
                                dialogue_frame=result.dialogue_frame,
                                toast_frames=result.catch_toast_frames,
                                live_fallback=False,
                            )
                            if self._assist_fishing_tracker is None:
                                self._assist_fishing_tracker = FishingSessionTracker("assist", record_harvest=True)
                            self._assist_fishing_tracker.record_catch(
                                catch_info.name,
                                rarity=catch_rarity,
                                is_radiant=catch_info.is_radiant,
                                is_new=(result.outcome == "new_catch"),
                                red_pauses=result.red_events,
                                casts=self._counts["reel"],
                                timeouts=self._assist_fishing_timeouts,
                                meta={"background_reels": self._assist_bg_reels},
                            )
                        elif result.outcome in ("timeout", "focus_lost"):
                            self._assist_fishing_timeouts += 1
                        self._mark_cooldown("fishing", task_time.monotonic(), self.FISHING_COOLDOWN)
                        acted_any = True

            # 5. 自动拾取（3D 交互，前台防误触）
            in_dialogue_short = dialogue_active_now or (now - self._last_dialogue_seen_at) < 0.55
            if "Auto-Pickup" in enabled_set and foreground and not in_dialogue_short:
                if self._pickup is None:
                    self._pickup = PickupDetector()
                if self._pickup.ready and self._sync_pickup_filter(self._pickup):
                    if "Auto-Dialogue" not in enabled_set:
                        if self._detector is None:
                            self._detector = DialogueDetector()
                        if self._detector.ready and self._detector.detect(frame, include_waiting=True) is not None:
                            self._last_dialogue_seen_at = now
                            in_dialogue_short = True
                    if not in_dialogue_short:
                        p_hit = self._pickup.detect(frame, runtime=runtime)
                        if p_hit is None:
                            self._last_pickup_label = None
                        elif (
                            self._ready_by_cooldown("pickup", now)
                            and (p_hit.label != self._last_pickup_label or self._ready_by_cooldown("pickup_same", now))
                            and runtime.press_key("interact", post_delay=0.04)
                        ):
                            # 提示消失后可连续拾取同名物品，持续同一提示则多等一个冷却周期再试。
                            self._last_pickup_label = p_hit.label
                            self._counts["pickup"] += 1
                            sent_at = task_time.monotonic()
                            self._mark_cooldown("pickup", sent_at, self.PICKUP_COOLDOWN)
                            self._mark_cooldown("pickup_same", sent_at, 2 * self.PICKUP_COOLDOWN)
                            acted_any = True
            else:
                self._last_pickup_label = None

            # 6. 自动跳跃
            if (
                "Auto-Jump" in enabled_set
                and foreground
                and not in_dialogue_short
                and self._ready_by_cooldown("jump", now)
            ) and (has_jump_prompt(frame) and runtime.press_key("jump", post_delay=0.04)):
                self._counts["jump"] += 1
                self._mark_cooldown("jump", task_time.monotonic(), self.AUTO_JUMP_COOLDOWN)
                acted_any = True

            # 7 & 8. 自动赶海与自动捕虫（共享单次半分辨率黄色候选扫描）
            need_yellow = (
                foreground
                and not in_dialogue_short
                and not eat_blocks_tools
                and (
                    ("Auto-Clamming" in enabled_set and self._ready_by_cooldown("catch", now))
                    or ("Auto-Bug Catching" in enabled_set and self._ready_by_cooldown("bug", now))
                )
            )
            yellow_cands = extract_yellow_catch_candidates(frame) if need_yellow else []
            catch_acted = False
            if yellow_cands and "Auto-Clamming" in enabled_set and self._ready_by_cooldown("catch", now):
                if self._tongs_vision is None:
                    self._tongs_vision = TongsVision()
                if (
                    self._tongs_vision.ready and self._tongs_vision.detect(frame, candidates=yellow_cands) is not None
                ) and (adapter.click_mouse("left", seconds=0.05)):
                    self._counts["catch"] += 1
                    self._mark_cooldown("catch", task_time.monotonic(), self.AUTO_CATCH_COOLDOWN)
                    catch_acted = True
                    acted_any = True

            if yellow_cands and not catch_acted and "Auto-Bug Catching" in enabled_set and self._ready_by_cooldown("bug", now):
                if self._bug_vision is None:
                    self._bug_vision = BugNetVision()
                if (
                    self._bug_vision.ready and self._bug_vision.detect(frame, candidates=yellow_cands) is not None
                ) and (adapter.click_mouse("left", seconds=0.05)):
                    self._counts["bug"] += 1
                    self._mark_cooldown("bug", task_time.monotonic(), self.AUTO_BUG_COOLDOWN)
                    acted_any = True

            # 9. 辅助做菜（严格受烹饪主界面门控）
            if "Cooking Assist" in enabled_set and self._ready_by_cooldown("cook", now):
                if self._cooking_vision is None:
                    self._cooking_vision = CookingVision()
                if self._cooking_vision.ready:
                    if self._cook_ctrl is None:
                        self._cook_ctrl = CookingSkipController(self._cooking_vision, require_menu_gate=True, runtime=runtime)
                    decision = self._cook_ctrl.step(
                        frame,
                        now,
                        tab_visible=(_get_tab_visible() is True),
                        foreground=foreground,
                        dialogue_active=dialogue_active_now,
                    )
                    if decision.action == "esc":
                        if decision.kind == "skip":
                            c_ok = runtime.press_key("esc", post_delay=0.04)
                        else:
                            c_ok = runtime.click(SAFE_CONTINUE_CLICK[0], SAFE_CONTINUE_CLICK[1], post_delay=0.04)
                        if c_ok:
                            ts = task_time.monotonic()
                            self._counts["cook"] += 1
                            self._cook_ctrl.on_acted(decision, ts)
                            self._mark_cooldown("cook", ts, decision.cooldown)
                            acted_any = True

            # 10 & 11. 足迹手册 / 万象收藏界面自动领奖（共享单次礼盒角标扫描，仅 Tab 隐藏时触发）
            want_fp = "Footprints Auto-Claim" in enabled_set and self._ready_by_cooldown("footprints", now)
            want_enc = "Encyclopedia Auto-Claim" in enabled_set and self._ready_by_cooldown("encyclopedia", now)
            if (want_fp or want_enc) and not dialogue_active_now:
                if _get_tab_visible() is True:
                    self._fp_reject_sig = None
                    self._fp_stalled_sig = None
                    self._enc_reject_sig = None
                    self._enc_stalled_sig = None
                else:
                    if self._collection_vision is None:
                        self._collection_vision = claim_helpers.CollectionAssistVision()
                    if self._collection_vision.ready:
                        badges = self._collection_vision.scan_gift_badges(frame)
                        if want_fp and self._collection_vision.has_footprints_cue(frame, badges=badges):
                            hdr_sig = self._collection_vision.header_signature(frame, claim_helpers.FOOTPRINTS_HEADER_ROI)
                            body_sig = self._collection_vision.header_signature(frame, (40, 68, 1200, 632))
                            is_rej = self._fp_reject_sig is not None and not self._collection_vision.sig_changed(
                                self._fp_reject_sig, hdr_sig
                            )
                            is_stalled = self._fp_stalled_sig is not None and not self._collection_vision.sig_changed(
                                self._fp_stalled_sig, body_sig
                            )
                            if not is_rej and not is_stalled:
                                if (
                                    runtime.find_text(
                                        claim_helpers.FOOTPRINTS_HEADER_KEYWORDS,
                                        roi=claim_helpers.FOOTPRINTS_HEADER_ROI,
                                        frame=frame,
                                    )
                                    is None
                                ):
                                    self._fp_reject_sig = hdr_sig
                                else:
                                    self._fp_reject_sig = None
                                    perm_got, daily_got = claim_helpers.claim_footprints_current_page(
                                        runtime,
                                        self._collection_vision.badge_template,
                                        resident_mode=True,
                                    )
                                    got_fp = perm_got + daily_got
                                    if got_fp > 0:
                                        self._counts["claim"] += got_fp
                                        self._fp_stalled_sig = None
                                        acted_any = True
                                    else:
                                        self._fp_stalled_sig = body_sig
                            self._mark_cooldown("footprints", task_time.monotonic(), self.FOOTPRINTS_COOLDOWN)
                        elif want_fp:
                            self._mark_cooldown("footprints", now, self.FOOTPRINTS_INTERVAL)

                        if want_enc and not acted_any and self._collection_vision.has_encyclopedia_cue(frame, badges=badges):
                            hdr_sig = self._collection_vision.header_signature(frame, (20, 15, 270, 75))
                            body_sig = self._collection_vision.header_signature(frame, claim_helpers.BADGE_SCAN_ROI)
                            is_rej = self._enc_reject_sig is not None and not self._collection_vision.sig_changed(
                                self._enc_reject_sig, hdr_sig
                            )
                            is_stalled = (
                                self._enc_stalled_sig is not None
                                and not self._collection_vision.sig_changed(self._enc_stalled_sig, body_sig)
                                and (now - self._enc_stalled_at) < self.ENCYCLOPEDIA_STALL_RETRY_S
                            )
                            if not is_rej and not is_stalled:
                                in_main = claim_helpers.is_encyclopedia_main_header(runtime, frame)
                                in_val = not in_main and claim_helpers.is_encyclopedia_value_header(runtime, frame)
                                in_cat = (
                                    not in_main
                                    and not in_val
                                    and runtime.find_text(
                                        claim_helpers.ENCYCLOPEDIA_CATEGORY_KEYWORDS,
                                        roi=claim_helpers.ENCYCLOPEDIA_CATEGORY_HEADER_ROI,
                                        frame=frame,
                                    )
                                    is not None
                                    and (
                                        claim_helpers.is_encyclopedia_bar_expanded(frame)
                                        or runtime.find_text(claim_helpers.ENCYCLOPEDIA_PROGRESS_KEYWORDS, roi=claim_helpers.ENCYCLOPEDIA_CAPSULE_ROI, frame=frame)
                                        is not None
                                    )
                                )
                                if not in_main and not in_val and not in_cat:
                                    self._enc_reject_sig = hdr_sig
                                else:
                                    self._enc_reject_sig = None
                                    if in_main:
                                        got_enc = claim_helpers.claim_encyclopedia_main_page(
                                            runtime, self._collection_vision.badge_template, resident_mode=True
                                        )
                                    elif in_val:
                                        got_enc = claim_helpers.claim_encyclopedia_collection_value_page(
                                            runtime, self._collection_vision.badge_template, return_to_main=False
                                        )
                                    else:
                                        got_enc = claim_helpers.claim_encyclopedia_category_page(
                                            runtime, self._collection_vision.badge_template, return_to_main=False
                                        )
                                    if got_enc > 0:
                                        self._counts["claim"] += got_enc
                                        self._enc_stalled_sig = None
                                        acted_any = True
                                    else:
                                        self._enc_stalled_sig = body_sig
                                        self._enc_stalled_at = task_time.monotonic()
                            self._mark_cooldown("encyclopedia", task_time.monotonic(), self.ENCYCLOPEDIA_COOLDOWN)
                        elif want_enc:
                            self._mark_cooldown("encyclopedia", now, self.ENCYCLOPEDIA_INTERVAL)

            self._update_info_panel(enabled_keys)
            return acted_any
