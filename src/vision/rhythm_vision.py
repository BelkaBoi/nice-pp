"""《星布谷地》阿莱舞台「节奏挑战」纯视觉 BPM 自适应识别与拍点回放模块。

通过纯屏幕图像采集（零音频依赖）交替跟踪：
1. ``LISTEN`` 小节（白横幅「记住当前动作」）：高速采样主持人阿莱姿态（``A/W/D/IDLE``）及帧间运动脉冲，
   精准识别不同键切换与同键连击（如 ``W-W-W``、``A-A-D``）；
2. ``PLAY`` 小节（黄横幅「一起跳！」）：锁出临近拍点前的截帧阻塞，通过三模式后台兼容的短脉冲按键
   按原小节偏移复现动作。
"""

from __future__ import annotations

import time as wall_time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from src.vision.paths import vision_path

LISTEN_BANNER_ROI = (504, 176, 272, 58)
PLAY_BANNER_ROI = (552, 176, 164, 58)
BANNER_COLOR_ROI = (500, 180, 280, 56)
HOST_POSE_ROI = (570, 330, 140, 180)

BANNER_MATCH_THRESHOLD = 0.72
HOST_MIN_CONFIDENCE = 0.45

PLAY_BANNER_YELLOW_MIN = 280
LISTEN_BANNER_WHITE_MIN = 350

MOTION_REF_TARGET_DT = 0.0333
MOTION_REF_MIN_DT = 0.022
MOTION_REF_MAX_DT = 0.095
MOTION_NORM_START_DT = 0.055
RETRIG_ARM_MOTION = 7.8
RETRIG_SPIKE_MOTION = 10.5
RETRIG_MIN_PROMINENCE = 3.2
RETRIG_SOFT_MOTION = 8.5
RETRIG_SOFT_PROMINENCE = 2.8

POSE_RUN_MIN_PEAK_SCORE = 0.68
POSE_RUN_MIN_PEAK_MARGIN = 0.08

DEFAULT_REPLAY_BIAS = -0.055
RHYTHM_KEY_HOLD_SEC = 0.022
PLAY_CAPTURE_LOCKOUT_SEC = 0.095

KEY_NAME_MAP: dict[str, str] = {
    "A": "a",
    "W": "w",
    "D": "d",
}


@dataclass(frozen=True)
class BannerHit:
    phase: str  # "LISTEN" | "PLAY"
    score: float


@dataclass(frozen=True)
class HostSample:
    t: float
    pose: str  # "IDLE" | "A" | "W" | "D"
    score: float
    motion: float
    margin: float = 0.0


@dataclass(frozen=True)
class RhythmNote:
    offset: float
    key: str  # "A" | "W" | "D"
    kind: str  # "POSE" | "RETRIG"


@dataclass(frozen=True)
class RhythmSessionResult:
    rounds: int
    notes_played: int
    avg_bar_sec: float
    outcome: str  # "completed" | "stopped" | "window_lost"


def _load_rgba_template(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3:
        return None
    bgr = np.ascontiguousarray(raw[:, :, :3])
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        mask3 = np.ascontiguousarray(cv2.merge([alpha, alpha, alpha]))
    else:
        mask3 = np.full(bgr.shape, 255, dtype=np.uint8)
    return (bgr, mask3)


def _load_bgr_template(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.ndim != 3:
        return None
    return np.ascontiguousarray(raw)


class RhythmVision:
    """阿莱舞台「节奏挑战」横幅与主持人姿态检测器。"""

    _HOST_FILES: ClassVar[dict[str, tuple[str, ...]]] = {
        "IDLE": ("host_idle_1.png", "host_idle_2.png"),
        "A": ("host_a.png", "host_a_on.png"),
        "D": ("host_d.png", "host_d_on.png"),
        "W": ("host_w.png", "host_w_in.png", "host_w_on.png"),
    }

    def __init__(self, image_root: Path | None = None) -> None:
        root = vision_path("rhythm") if image_root is None else Path(image_root)
        self._image_root = root
        self._listen_tpl = _load_rgba_template(root / "banner_listen.png")
        self._play_tpl = _load_rgba_template(root / "banner_play.png")
        self._host_tpls: dict[str, list[np.ndarray]] = {}
        for pose, names in self._HOST_FILES.items():
            loaded: list[np.ndarray] = []
            for name in names:
                tpl = _load_bgr_template(root / name)
                if tpl is not None:
                    loaded.append(tpl)
            if loaded:
                self._host_tpls[pose] = loaded

    @property
    def ready(self) -> bool:
        return (
            self._listen_tpl is not None
            and self._play_tpl is not None
            and all(pose in self._host_tpls for pose in ("IDLE", "A", "W", "D"))
        )

    @staticmethod
    def _match_masked_roi(
        frame: np.ndarray,
        roi: tuple[int, int, int, int],
        tpl_pair: tuple[np.ndarray, np.ndarray] | None,
    ) -> float:
        if tpl_pair is None:
            return 0.0
        rx, ry, rw, rh = roi
        if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return 0.0
        tpl_bgr, tpl_mask = tpl_pair
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.shape[0] < tpl_bgr.shape[0] or crop.shape[1] < tpl_bgr.shape[1]:
            return 0.0
        res = cv2.matchTemplate(crop, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return float(max_val) if np.isfinite(max_val) else 0.0

    @staticmethod
    def detect_banner_fast(frame: np.ndarray | None) -> str | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        bx, by, bw, bh = BANNER_COLOR_ROI
        crop = frame[by : by + bh, bx : bx + bw]
        b = crop[:, :, 0]
        g = crop[:, :, 1]
        r = crop[:, :, 2]
        yellow = int(((r > 210) & (g > 180) & (b < 125)).sum())
        if yellow >= PLAY_BANNER_YELLOW_MIN:
            return "PLAY"
        white = int(((r > 220) & (g > 220) & (b > 220)).sum())
        if white >= LISTEN_BANNER_WHITE_MIN:
            return "LISTEN"
        return None

    @staticmethod
    def _ocr_banner_confirms(runtime: object | None, frame: np.ndarray, phase: str) -> bool:
        ocr_fn = getattr(runtime, "ocr", None) if runtime is not None else None
        if not callable(ocr_fn):
            return False
        keywords = (
            ("Remember", "Memorize", "Watch", "Listen", "Observe", "Learn", "记住")
            if phase == "LISTEN"
            else ("Jump", "Dance", "Let's", "Your Turn", "Copy", "Follow", "Go", "Ready", "一起跳")
        )
        hits = ocr_fn(roi=BANNER_COLOR_ROI, frame=frame) or ()
        joined = " ".join(str(getattr(hit, "text", "") or "") for hit in hits).casefold()
        return any(kw.casefold() in joined for kw in keywords)

    def detect_banner(self, frame: np.ndarray | None, runtime: object | None = None) -> BannerHit | None:
        fast = self.detect_banner_fast(frame)
        if fast is None or frame is None:
            return None
        if fast == "PLAY":
            play_score = self._match_masked_roi(frame, PLAY_BANNER_ROI, self._play_tpl)
            if play_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("PLAY", play_score)
            listen_score = self._match_masked_roi(frame, LISTEN_BANNER_ROI, self._listen_tpl)
            if listen_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("LISTEN", listen_score)
        else:
            listen_score = self._match_masked_roi(frame, LISTEN_BANNER_ROI, self._listen_tpl)
            if listen_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("LISTEN", listen_score)
            play_score = self._match_masked_roi(frame, PLAY_BANNER_ROI, self._play_tpl)
            if play_score >= BANNER_MATCH_THRESHOLD:
                return BannerHit("PLAY", play_score)
        if self._ocr_banner_confirms(runtime, frame, fast):
            return BannerHit(fast, 0.75)
        return None

    def extract_host_crop(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return None
        hx, hy, hw, hh = HOST_POSE_ROI
        return np.ascontiguousarray(frame[hy : hy + hh, hx : hx + hw])

    def classify_host_crop_detail(self, crop: np.ndarray) -> tuple[str, float, float]:
        best_pose = "IDLE"
        best_score = -1.0
        second_score = -1.0
        for pose, tpls in self._host_tpls.items():
            pose_best = -1.0
            for tpl in tpls:
                val = float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if np.isfinite(val) and val > pose_best:
                    pose_best = val
            if pose_best > best_score:
                second_score = best_score
                best_score = pose_best
                best_pose = pose
            elif pose_best > second_score:
                second_score = pose_best
        margin = max(0.0, best_score - second_score) if second_score > -1.0 else max(0.0, best_score)
        if best_score < HOST_MIN_CONFIDENCE:
            return ("IDLE", best_score, 0.0)
        return (best_pose, best_score, margin)

    def classify_host_crop(self, crop: np.ndarray) -> tuple[str, float]:
        pose, score, _ = self.classify_host_crop_detail(crop)
        return (pose, score)


def parse_listen_notes(
    samples: list[HostSample],
    t_listen: float,
    t_play: float,
) -> list[RhythmNote]:
    """从一整个 LISTEN 小节的姿态采样序列中解析出有序音符表。"""
    bar_dur = max(0.8, float(t_play - t_listen))
    start_skip = min(0.11, bar_dur * 0.050)
    end_margin = min(0.05, bar_dur * 0.025)
    min_pose_gap = max(0.085, min(0.140, bar_dur * 0.065))
    min_retrig_gap = max(0.100, min(0.155, bar_dur * 0.070))
    confirm_win = max(0.068, min(0.115, bar_dur * 0.052))
    rebound_win = max(confirm_win, min(0.28, bar_dur * 0.13))
    idle_guard_win = min(confirm_win, 0.078)

    window = [s for s in samples if (t_listen + start_skip) <= s.t <= (t_play - end_margin)]
    if len(window) < 2:
        return []

    dts = sorted(
        window[k].t - window[k - 1].t
        for k in range(1, len(window))
        if 0.004 <= (window[k].t - window[k - 1].t) <= 0.20
    )
    med_dt = dts[len(dts) // 2] if dts else 0.033

    notes: list[RhythmNote] = []
    first_s = window[0]
    if first_s.pose != "IDLE" and (first_s.t - t_listen) <= min(0.24, bar_dur * 0.11):
        cur_active = first_s.pose
        last_note_t = t_listen
        onset_peak_motion = max(12.0, first_s.motion)
        active_peak_score = first_s.score
    else:
        cur_active = "IDLE"
        last_note_t = -1e9
        onset_peak_motion = 0.0
        active_peak_score = 0.0

    motion_armed = False
    valley_motion = 999.0
    recent_trough_score = 1.0
    recent_trough_t = -1e9
    retrig_settle_t = -1e9

    for j in range(1, len(window)):
        s = window[j]
        pose = s.pose
        if pose == "IDLE":
            cur_active = "IDLE"
            motion_armed = False
            valley_motion = 999.0
            onset_peak_motion = 0.0
            active_peak_score = 0.0
            recent_trough_score = 1.0
            recent_trough_t = -1e9
            retrig_settle_t = -1e9
            continue

        if pose != cur_active:
            run_end = j + 1
            run_peak_score = s.score
            run_peak_margin = s.margin
            while run_end < len(window) and window[run_end].pose == pose:
                rs = window[run_end]
                run_peak_score = max(run_peak_score, rs.score)
                run_peak_margin = max(run_peak_margin, rs.margin)
                run_end += 1
                if (rs.t - s.t) >= 0.25:
                    break
            next_agrees = (run_end - j) >= 2
            strong_single = (
                med_dt >= 0.034
                and s.score >= 0.72
                and (s.margin >= 0.09 or s.score >= 0.80)
                and (j + 1 >= len(window) or window[j + 1].pose != "IDLE")
            )
            run_confirmed = (
                run_peak_score >= POSE_RUN_MIN_PEAK_SCORE
                and run_peak_margin >= POSE_RUN_MIN_PEAK_MARGIN
            )
            if (
                ((next_agrees or strong_single) and run_confirmed)
                and (not notes or (s.t - last_note_t) >= min_pose_gap)
            ):
                notes.append(RhythmNote(offset=s.t - t_listen, key=pose, kind="POSE"))
                cur_active = pose
                last_note_t = s.t
                motion_armed = False
                valley_motion = 999.0
                onset_peak_motion = s.motion
                active_peak_score = s.score
                recent_trough_score = 1.0
                recent_trough_t = -1e9
                retrig_settle_t = -1e9
        else:
            dt_since_note = s.t - last_note_t
            if s.score > active_peak_score:
                active_peak_score = s.score
                recent_trough_score = s.score
                recent_trough_t = s.t
            elif (
                (dt_since_note >= 0.045)
                and ((s.t - recent_trough_t) > 0.16 or s.score < recent_trough_score)
            ):
                recent_trough_score = s.score
                recent_trough_t = s.t

            if dt_since_note < 0.045 or s.t < retrig_settle_t:
                onset_peak_motion = max(onset_peak_motion, s.motion)
                continue

            valley_motion = min(valley_motion, s.motion)

            adaptive_arm = max(RETRIG_ARM_MOTION, onset_peak_motion * 0.60)
            if not motion_armed and (
                s.motion < RETRIG_ARM_MOTION
                or (onset_peak_motion >= 11.0 and s.motion <= adaptive_arm and s.motion <= 10.2)
            ):
                motion_armed = True

            has_recent_trough = (s.t - recent_trough_t) <= 0.14
            cur_trough_score = min(s.score, recent_trough_score) if has_recent_trough else s.score
            cur_dip = max(0.0, active_peak_score - cur_trough_score)
            hard_motion_hit = (
                s.motion >= RETRIG_SPIKE_MOTION
                and (s.motion - valley_motion) >= RETRIG_MIN_PROMINENCE
            )
            soft_dip_hit = (
                not hard_motion_hit
                and s.motion >= RETRIG_SOFT_MOTION
                and (s.motion - valley_motion) >= RETRIG_SOFT_PROMINENCE
                and active_peak_score >= 0.84
                and cur_dip >= 0.10
            )

            if motion_armed and (hard_motion_hit or soft_dip_hit) and dt_since_note >= min_retrig_gap:
                near_samples = [
                    window[m]
                    for m in range(j + 1, len(window))
                    if window[m].t <= s.t + idle_guard_win
                ]
                same_future: list[HostSample] = []
                for m in range(j + 1, len(window)):
                    wm = window[m]
                    if wm.t > s.t + rebound_win:
                        break
                    if wm.pose != pose:
                        break
                    same_future.append(wm)

                drops_to_idle = any(fs.pose == "IDLE" for fs in near_samples)
                if near_samples and not drops_to_idle and same_future:
                    trough_score = cur_trough_score
                    trough_t = recent_trough_t if (has_recent_trough and recent_trough_score < s.score) else s.t
                    best_recovery_gain = max(0.0, s.score - trough_score)
                    rebound_peak_t = s.t
                    best_motion = s.motion
                    for fs in same_future:
                        if fs.score < trough_score:
                            if fs.t <= s.t + idle_guard_win:
                                trough_score = fs.score
                                trough_t = fs.t
                                best_recovery_gain = 0.0
                                rebound_peak_t = fs.t
                            else:
                                break
                        else:
                            gain = fs.score - trough_score
                            if gain > best_recovery_gain:
                                best_recovery_gain = gain
                                rebound_peak_t = fs.t
                            if fs.motion > best_motion and fs.score >= s.score:
                                best_motion = fs.motion

                    max_same_score = max(s.score, trough_score + best_recovery_gain)
                    dip_from_peak = max(0.0, active_peak_score - trough_score)
                    if hard_motion_hit:
                        rebounded = dip_from_peak >= 0.08 and best_recovery_gain >= 0.055
                        strong_snap = (
                            max(s.motion, best_motion) >= 13.0
                            and (max(s.motion, best_motion) - valley_motion) >= 5.2
                            and max_same_score >= 0.78
                            and (best_recovery_gain >= 0.035 or max_same_score >= (s.score + 0.02))
                            and same_future[0].score >= s.score
                        )
                    else:
                        rebounded = (
                            dip_from_peak >= 0.10
                            and best_recovery_gain >= 0.095
                            and max_same_score >= 0.86
                        )
                        strong_snap = False

                    enough_evidence = len(same_future) >= 2 or (med_dt >= 0.034 and (rebounded or strong_snap))
                    if enough_evidence and (rebounded or strong_snap):
                        event_t = max(s.t, trough_t) if rebounded else s.t
                        if not notes or (event_t - last_note_t) >= min_retrig_gap:
                            notes.append(RhythmNote(offset=event_t - t_listen, key=pose, kind="RETRIG"))
                            last_note_t = event_t
                            motion_armed = False
                            valley_motion = 999.0
                            onset_peak_motion = max(s.motion, best_motion)
                            active_peak_score = s.score
                            recent_trough_score = s.score
                            recent_trough_t = s.t
                            retrig_settle_t = max(s.t, rebound_peak_t - 0.04)

    return notes


def _compute_fps_invariant_motion(
    history: deque[tuple[float, np.ndarray]],
    now_t: float,
    crop: np.ndarray,
) -> float:
    best_ref: tuple[float, np.ndarray] | None = None
    best_err = 999.0
    for prev_t, prev_crop in reversed(history):
        dt = now_t - prev_t
        if dt < MOTION_REF_MIN_DT:
            continue
        if dt > MOTION_REF_MAX_DT:
            break
        err = abs(dt - MOTION_REF_TARGET_DT)
        if err < best_err:
            best_err = err
            best_ref = (dt, prev_crop)
    if best_ref is None:
        return 0.0
    dt, ref_crop = best_ref
    raw = float(np.mean(cv2.absdiff(crop, ref_crop)))
    if dt > MOTION_NORM_START_DT:
        raw *= MOTION_NORM_START_DT / dt
    return raw


def _precision_wait(
    target_t: float,
    *,
    now_fn: Callable[[], float],
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    real_clock: bool,
) -> bool:
    while True:
        if is_stopped():
            return False
        rem = target_t - now_fn()
        if rem <= 0.0015:
            return True
        if not real_clock:
            if not sleep_fn(rem):
                return False
            continue
        if rem > 0.022:
            if not sleep_fn(min(0.015, rem - 0.020)):
                return False
        elif rem > 0.004:
            wall_time.sleep(0.001)


def run_rhythm_session(
    adapter: Any,
    vision: RhythmVision,
    *,
    capture_frame: Callable[[], np.ndarray | None],
    sleep_fn: Callable[[float], bool],
    is_stopped: Callable[[], bool],
    now_fn: Callable[[], float] = wall_time.monotonic,
    initial_phase: str = "LISTEN",
    initial_frame: np.ndarray | None = None,
    initial_ts: float | None = None,
    replay_bias: float = DEFAULT_REPLAY_BIAS,
    log_fn: Callable[[str], None] | None = None,
) -> RhythmSessionResult:
    """执行一局完整的阿莱舞台节奏挑战（三模式后台兼容）。"""
    real_clock = now_fn is wall_time.monotonic
    phase = initial_phase
    now = float(initial_ts) if initial_ts is not None else now_fn()
    t_listen = now if phase == "LISTEN" else 0.0
    t_play = now if phase == "PLAY" else 0.0
    phase_entered_at = now
    last_verified_banner_at = now

    listen_samples: list[HostSample] = []
    crop_history: deque[tuple[float, np.ndarray]] = deque(maxlen=24)
    pending_notes: list[RhythmNote] = []
    next_note_idx = 0

    rounds = 0
    notes_played = 0
    bar_durations: list[float] = []

    def _record_host(frame: np.ndarray, ts: float) -> None:
        crop = vision.extract_host_crop(frame)
        if crop is None:
            return
        pose, score, margin = vision.classify_host_crop_detail(crop)
        motion = _compute_fps_invariant_motion(crop_history, ts, crop)
        crop_history.append((ts, crop))
        listen_samples.append(HostSample(t=ts, pose=pose, score=score, motion=motion, margin=margin))

    def _tap_key(key: str) -> bool:
        key_name = KEY_NAME_MAP.get(key)
        if key_name is None or is_stopped():
            return False
        if not adapter.key_down(key_name, foreground=False):
            return False
        try:
            _precision_wait(
                now_fn() + RHYTHM_KEY_HOLD_SEC,
                now_fn=now_fn,
                sleep_fn=sleep_fn,
                is_stopped=is_stopped,
                real_clock=real_clock,
            )
        finally:
            adapter.key_up(key_name, foreground=False)
        return True

    if phase == "LISTEN" and initial_frame is not None:
        _record_host(initial_frame, now)

    no_banner_exit_sec = 4.2
    min_bar_switch_sec = 0.85
    listen_min_step_sec = 0.015
    play_idle_step_sec = 0.025

    while not is_stopped():
        if not adapter.window_alive():
            return RhythmSessionResult(
                rounds=rounds,
                notes_played=notes_played,
                avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
                outcome="window_lost",
            )

        if phase == "PLAY" and next_note_idx < len(pending_notes):
            note = pending_notes[next_note_idx]
            target_t = t_play + note.offset + replay_bias
            rem = target_t - now_fn()
            if rem <= 0.002:
                if _tap_key(note.key):
                    notes_played += 1
                next_note_idx += 1
                continue
            if rem <= PLAY_CAPTURE_LOCKOUT_SEC:
                if not _precision_wait(
                    target_t,
                    now_fn=now_fn,
                    sleep_fn=sleep_fn,
                    is_stopped=is_stopped,
                    real_clock=real_clock,
                ):
                    break
                if _tap_key(note.key):
                    notes_played += 1
                next_note_idx += 1
                continue
            est_bar = bar_durations[-1] if bar_durations else 2.0
            if (now_fn() - t_play) < max(min_bar_switch_sec, est_bar - 0.35):
                wake_t = min(target_t, t_play + max(min_bar_switch_sec, est_bar - 0.35))
                if not _precision_wait(
                    wake_t,
                    now_fn=now_fn,
                    sleep_fn=sleep_fn,
                    is_stopped=is_stopped,
                    real_clock=real_clock,
                ):
                    break
                continue

        loop_start = now_fn()
        frame = capture_frame()
        cap_done = now_fn()
        ts = (loop_start + cap_done) * 0.5 if real_clock else cap_done
        if frame is None:
            if not sleep_fn(0.02):
                break
            continue

        fast_phase = vision.detect_banner_fast(frame)
        if fast_phase is not None:
            last_verified_banner_at = ts
            if fast_phase != phase and (ts - phase_entered_at) >= min_bar_switch_sec:
                if fast_phase == "LISTEN":
                    phase = "LISTEN"
                    t_listen = ts
                    phase_entered_at = ts
                    listen_samples.clear()
                    crop_history.clear()
                    pending_notes = []
                    next_note_idx = 0
                elif fast_phase == "PLAY":
                    prev_phase = phase
                    phase = "PLAY"
                    t_play = ts
                    phase_entered_at = ts
                    if prev_phase == "LISTEN" and t_listen > 0.0:
                        bar_dur = ts - t_listen
                        if 0.8 <= bar_dur <= 6.0:
                            bar_durations.append(bar_dur)
                        sample_count = len(listen_samples)
                        eff_fps = (sample_count / bar_dur) if bar_dur > 0.1 else 0.0
                        pending_notes = parse_listen_notes(listen_samples, t_listen, t_play)
                        next_note_idx = 0
                        rounds += 1
                        if log_fn is not None:
                            seq = "".join(n.key for n in pending_notes) or "(none)"
                            offs = ",".join(
                                f"{n.key}@{n.offset:.2f}{'r' if n.kind == 'RETRIG' else ''}"
                                for n in pending_notes
                            )
                            detail_suffix = f" [{offs}]" if offs else ""
                            log_fn(
                                f"Rhythm Challenge round {rounds} : detected {seq}"
                                f" (measure {bar_dur:.2f}s, {eff_fps:.0f}fps{detail_suffix})."
                            )
                    else:
                        pending_notes = []
                        next_note_idx = 0
                    listen_samples.clear()
                    crop_history.clear()
        else:
            if (ts - last_verified_banner_at) >= no_banner_exit_sec:
                return RhythmSessionResult(
                    rounds=rounds,
                    notes_played=notes_played,
                    avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
                    outcome="completed",
                )

        if phase == "LISTEN":
            _record_host(frame, ts)
            elapsed = now_fn() - loop_start
            if not real_clock:
                wait = max(0.0, listen_min_step_sec - elapsed)
                if wait > 0.002 and not sleep_fn(wait):
                    break
            elif elapsed < listen_min_step_sec and not _precision_wait(
                loop_start + listen_min_step_sec,
                now_fn=now_fn,
                sleep_fn=sleep_fn,
                is_stopped=is_stopped,
                real_clock=True,
            ):
                break
            continue

        elapsed = now_fn() - loop_start
        est_bar = bar_durations[-1] if bar_durations else 2.0
        near_bar_end = (ts - t_play) >= max(min_bar_switch_sec, est_bar - 0.35)
        step = listen_min_step_sec if near_bar_end else play_idle_step_sec
        wait = max(0.0, step - elapsed)
        if next_note_idx < len(pending_notes):
            note = pending_notes[next_note_idx]
            rem = (t_play + note.offset + replay_bias) - now_fn()
            wait = min(wait, max(0.0, rem))
        if wait > 0.002:
            if real_clock and wait <= 0.022:
                if not _precision_wait(
                    now_fn() + wait,
                    now_fn=now_fn,
                    sleep_fn=sleep_fn,
                    is_stopped=is_stopped,
                    real_clock=True,
                ):
                    break
            elif not sleep_fn(wait):
                break

    return RhythmSessionResult(
        rounds=rounds,
        notes_played=notes_played,
        avg_bar_sec=(sum(bar_durations) / len(bar_durations)) if bar_durations else 0.0,
        outcome="stopped",
    )
