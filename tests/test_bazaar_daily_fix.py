"""Galactic Bazaar 日常领奖英文折行 OCR 与传送流程回归测试（全 mock，零真实副作用）。"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from src.navigation.beacon_nav import BAZAAR_HUD_ROI, is_in_bazaar, travel_to_bazaar
from src.runtime.pp_runtime import OCRHit, find_text_multiline
from src.tasks.ClaimTasks import run_claim_bazaar_daily


class _FakeBazaarRuntime:
    """模拟英文界面下 OCR 逐行返回的 HUD/面板文本，并记录输入动作。"""

    def __init__(self, state: str = "bazaar_hud") -> None:
        self.stopped = False
        self.state = state
        self.logs: list[str] = []
        self.clicks: list[tuple[int, int]] = []
        self.keys: list[str] = []
        self.claims = 0
        rng = np.random.default_rng(7)
        self.frame = rng.integers(40, 220, size=(720, 1280, 3), dtype=np.uint8)
        self._screens: dict[str, list[OCRHit]] = {
            "home": [
                OCRHit("Leave", (900, 50, 60, 20)),
                OCRHit("Backpack", (1215, 60, 72, 20)),
            ],
            "at_elsasani": [
                OCRHit("Leave", (900, 50, 60, 20)),
                OCRHit("Backpack", (1215, 60, 72, 20)),
            ],
            "dialogue_menu": [
                OCRHit("Go to the Bazaar", (900, 360, 200, 40)),
                OCRHit("Maybe later", (900, 430, 160, 40)),
            ],
            "bazaar_hud": [
                OCRHit("Bazaar", (1115, 58, 50, 16)),
                OCRHit("Guide", (1120, 76, 42, 16)),
                OCRHit("Backpack", (1215, 60, 72, 20)),
            ],
            "guide": [
                OCRHit("Bazaar", (30, 24, 70, 20)),
                OCRHit("Guide", (30, 44, 60, 20)),
                OCRHit("Daily", (185, 160, 60, 24)),
                OCRHit("Social", (250, 160, 70, 24)),
                OCRHit("Claim", (800, 400, 80, 30)),
                OCRHit("Backpack", (1215, 60, 72, 20)),
            ],
            "guide_claimed": [
                OCRHit("Bazaar", (30, 24, 70, 20)),
                OCRHit("Guide", (30, 44, 60, 20)),
                OCRHit("Daily", (185, 160, 60, 24)),
                OCRHit("Social", (250, 160, 70, 24)),
                OCRHit("Backpack", (1215, 60, 72, 20)),
            ],
        }

    def capture(self, *, stop_on_bad_frame: bool = True) -> np.ndarray:
        return self.frame

    def ocr(self, *, roi: Any = None, frame: Any = None, expected: Any = None) -> list[OCRHit]:
        hits = self._screens.get(self.state, [])
        if roi is None:
            return list(hits)
        rx, ry, rw, rh = (int(v) for v in roi)
        result: list[OCRHit] = []
        for hit in hits:
            cx = hit.box[0] + hit.box[2] // 2
            cy = hit.box[1] + hit.box[3] // 2
            if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                result.append(hit)
        return result

    def find_text(
        self,
        patterns: Any,
        *,
        roi: Any = None,
        frame: Any = None,
        exact: bool = False,
        regex: bool = False,
    ) -> OCRHit | None:
        pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
        hits = self.ocr(roi=roi, frame=frame)
        for pattern in pattern_list:
            folded = str(pattern).casefold()
            for hit in hits:
                text = hit.text.casefold()
                if exact:
                    if text == folded:
                        return hit
                elif folded in text:
                    return hit
        return None

    def press_key(self, key: str, *, post_delay: float = 0.0, **kwargs: Any) -> bool:
        self.keys.append(key)
        if key == "f5" and self.state == "bazaar_hud":
            self.state = "guide"
        elif key == "phone" and self.state in ("guide", "guide_claimed"):
            self.state = "bazaar_hud"
        elif key == "interact" and self.state == "at_elsasani":
            self.state = "dialogue_menu"
        return True

    def click_box(self, box: Any, *, post_delay: float = 0.0) -> bool:
        x, y, w, h = (int(v) for v in box)
        self.clicks.append((x + w // 2, y + h // 2))
        if self.state == "dialogue_menu" and tuple(box) == (900, 360, 200, 40):
            self.state = "bazaar_hud"
        elif self.state == "guide" and tuple(box) == (800, 400, 80, 30):
            self.claims += 1
            self.state = "guide_claimed"
        return True

    def click(self, x: int, y: int, *, post_delay: float = 0.0, **kwargs: Any) -> bool:
        self.clicks.append((int(x), int(y)))
        return True

    def _use_background_input(self) -> bool:
        return False

    def sleep(self, seconds: float) -> None:
        return None

    def log(self, msg: str, *, detail: bool = False) -> None:
        self.logs.append(msg)

    def release(self) -> None:
        return None


def test_find_text_multiline_matches_split_hud_lines():
    rt = _FakeBazaarRuntime("bazaar_hud")
    assert rt.find_text(("Bazaar Guide",), roi=BAZAAR_HUD_ROI, frame=rt.frame) is None
    hit = find_text_multiline(rt, ("街市导览", "Bazaar Guide"), roi=BAZAAR_HUD_ROI, frame=rt.frame)
    assert hit is not None
    assert hit.text == "Bazaar"

    guide_rt = _FakeBazaarRuntime("guide")
    tab_hit = find_text_multiline(
        guide_rt,
        ("每日交游", "Daily Mingle", "Daily Social"),
        roi=(170, 130, 260, 100),
        frame=guide_rt.frame,
    )
    assert tab_hit is not None
    assert tab_hit.text in ("Daily", "Social")

    home_rt = _FakeBazaarRuntime("home")
    assert find_text_multiline(home_rt, ("Bazaar Guide",), roi=BAZAAR_HUD_ROI, frame=home_rt.frame) is None


def test_is_in_bazaar_detects_two_line_bazaar_guide_label():
    in_bazaar_rt = _FakeBazaarRuntime("bazaar_hud")
    assert is_in_bazaar(in_bazaar_rt, in_bazaar_rt.frame) is True
    home_rt = _FakeBazaarRuntime("home")
    assert is_in_bazaar(home_rt, home_rt.frame) is False


def test_travel_to_bazaar_clicks_english_option_and_detects_split_hud():
    rt = _FakeBazaarRuntime("at_elsasani")
    nav = MagicMock()
    nav.navigate_to.return_value = True
    with (
        patch("src.navigation.beacon_nav.start_map_tracking", return_value=True) as track,
        patch("src.navigation.beacon_nav.BeaconNavigator", return_value=nav),
    ):
        assert travel_to_bazaar(rt) is True
    track.assert_called_once_with(rt, "Elsasani", category="Neighbors")
    nav.navigate_to.assert_called_once_with("Elsasani", timeout_s=70.0)
    assert rt.state == "bazaar_hud"
    assert (1000, 380) in rt.clicks
    assert any("Arrived at the Galactic Bazaar" in msg for msg in rt.logs)


def test_claim_bazaar_daily_english_split_text_claims_and_returns():
    rt = _FakeBazaarRuntime("bazaar_hud")
    with patch("src.tasks.ClaimTasks._load_bgr", return_value=None):
        assert run_claim_bazaar_daily(rt) is True
    assert rt.claims == 1
    assert rt.clicks == [(840, 415)]
    assert any("claimed 1 rewards" in msg for msg in rt.logs)
    assert "f5" in rt.keys
    assert rt.state == "bazaar_hud"


def test_daily_bazaar_social_travels_from_home_planet():
    rt = _FakeBazaarRuntime("at_elsasani")
    nav = MagicMock()
    nav.navigate_to.return_value = True
    with (
        patch("src.navigation.beacon_nav.start_map_tracking", return_value=True),
        patch("src.navigation.beacon_nav.BeaconNavigator", return_value=nav),
        patch("src.tasks.ClaimTasks._load_bgr", return_value=None),
    ):
        assert run_claim_bazaar_daily(rt) is True
    assert rt.claims == 1
    assert rt.state == "bazaar_hud"
    assert any("Arrived at the Galactic Bazaar" in msg for msg in rt.logs)
    assert any("claimed 1 rewards" in msg for msg in rt.logs)
