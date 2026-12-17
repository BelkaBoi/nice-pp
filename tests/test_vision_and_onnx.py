"""视觉引擎、OpenVINO ONNX 模型推理、食材品质 Fail-closed 防护与掉头状态机单元测试。"""

from __future__ import annotations

from unittest.mock import Mock

import cv2
import numpy as np

from src.navigation.smooth_turn import SmoothTurnConfig, SmoothTurnServo
from src.vision.coastal_ai import CoastalSegmenterAI, FishDetectorAI, ReticleClassifierAI
from src.vision.cooking_vision import (
    SLOT_SWATCH_BLUE_BGR,
    SLOT_SWATCH_GOLD_BGR,
    SLOT_SWATCH_NORMAL_BGR,
    SLOT_SWATCH_PURPLE_BGR,
    CookingVision,
)
from src.vision.dialogue_pickup_vision import (
    DEFAULT_DIALOGUE_CHOICE_BLACKLIST,
    DialogueDetector,
    PickupDetector,
    match_dialogue_choice_blacklist,
    parse_pickup_keywords,
)
from src.vision.food_vision import FoodStatus, FoodVision, is_overeat_confirm_texts, perform_safe_eat


def _draw_synthetic_slot(frame: np.ndarray, cy: int, bg_bgr: np.ndarray) -> None:
    """在右侧槽位扫描线上绘制带白色外环的 720p 合成圆形食材槽。"""
    cx = 1206
    # 深色外背景形成明显外环对比度
    cv2.circle(frame, (cx, cy), 42, (40, 40, 40), -1)
    # 白色细边框（半径 32~35）
    cv2.circle(frame, (cx, cy), 34, (245, 245, 245), 3)
    # 内底色环（半径 <= 31）
    color = tuple(round(v) for v in bg_bgr.tolist())
    cv2.circle(frame, (cx, cy), 30, color, -1)


def test_cooking_vision_slot_fail_closed_protection():
    """验证自动做菜食材槽品质检测遵循 Fail-closed：仅放行普通/蓝色，拦截紫/金/未知/无槽。"""
    vision = CookingVision()
    assert vision.auto_cook_ready is True

    # 1. 纯黑无槽位 -> 拦截
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    rep_empty = vision.inspect_slots(blank)
    assert rep_empty.safe_normal_only is False
    assert rep_empty.blocked_reason == "no_slots"

    # 2. 两个普通灰底槽 + 一个蓝色底色槽 -> 安全放行
    safe_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _draw_synthetic_slot(safe_frame, 240, SLOT_SWATCH_NORMAL_BGR)
    _draw_synthetic_slot(safe_frame, 350, SLOT_SWATCH_BLUE_BGR)
    rep_safe = vision.inspect_slots(safe_frame)
    assert len(rep_safe.slots) == 2
    assert rep_safe.safe_normal_only is True
    assert rep_safe.blocked_reason == ""

    # 3. 混入紫色特优槽 -> 拦截并报告 purple_slot
    purple_frame = safe_frame.copy()
    _draw_synthetic_slot(purple_frame, 460, SLOT_SWATCH_PURPLE_BGR)
    rep_purple = vision.inspect_slots(purple_frame)
    assert rep_purple.safe_normal_only is False
    assert rep_purple.blocked_reason == "purple_slot"

    # 4. 混入金色顶级槽 -> 拦截并报告 gold_slot
    gold_frame = safe_frame.copy()
    _draw_synthetic_slot(gold_frame, 460, SLOT_SWATCH_GOLD_BGR)
    rep_gold = vision.inspect_slots(gold_frame)
    assert rep_gold.safe_normal_only is False
    assert rep_gold.blocked_reason == "gold_slot"

    # 5. 未知鲜绿底色槽 -> Fail-closed 拦截并报告 unknown_slot
    unknown_frame = np.full((720, 1280, 3), 35, dtype=np.uint8)
    _draw_synthetic_slot(unknown_frame, 280, np.array((40.0, 210.0, 50.0), dtype=np.float32))
    rep_unknown = vision.inspect_slots(unknown_frame)
    assert rep_unknown.safe_normal_only is False
    assert rep_unknown.blocked_reason == "unknown_slot"


def test_openvino_onnx_models_load_and_infer_safely():
    """验证 3 个 ONNX 模型均可经 OpenVINO 原生加载并对合成 720p 帧安全推理。"""
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    fish_det = FishDetectorAI()
    assert fish_det.ready is True
    dets = fish_det.detect(blank)
    assert isinstance(dets, list)

    seg_ai = CoastalSegmenterAI()
    assert seg_ai.ready is True
    seg = seg_ai.segment(blank)
    assert seg is not None
    assert seg.ocean_mask.shape == (720, 1280)
    assert seg.pier_mask.shape == (720, 1280)

    ret_ai = ReticleClassifierAI()
    assert ret_ai.ready is True
    cls_res = ret_ai.classify(blank, 640, 360)
    assert cls_res is not None
    assert cls_res.label in ("none", "miss", "solid", "red")
    assert 0.0 <= cls_res.confidence <= 1.0


def test_eat_requires_delivery_and_visible_food_bar():
    runtime = Mock(stopped=False)
    vision = Mock()
    zero = FoodStatus(True, True, True)
    hidden = FoodStatus(False, False, False)
    vision.inspect.return_value = zero
    runtime.press_key.return_value = False
    assert perform_safe_eat(runtime, vision, "empty") == (False, 0, "empty")
    runtime.capture.assert_not_called()

    runtime.press_key.return_value = True
    runtime.capture.side_effect = ["hidden", "restored"]
    vision.inspect.side_effect = [zero, hidden, hidden]
    vision.is_hud_visible.side_effect = lambda frame: frame != "hidden"
    result = perform_safe_eat(runtime, vision, "empty", idle_hud_ready_fn=lambda frame: True)
    assert result == (True, 1, "restored")


def test_food_dialogue_and_pickup_filters():
    """验证过饱提示词、对话友邻黑名单与拾取关键词解析规则。"""
    assert is_overeat_confirm_texts(["现在似乎还不是很饿", "继续食用"]) is True
    assert is_overeat_confirm_texts(["美味烤鱼", "制作完成"]) is False

    assert FoodVision().ready is True
    assert DialogueDetector().ready is True
    assert PickupDetector().ready is True

    assert match_dialogue_choice_blacklist(["送礼物给露卡"], DEFAULT_DIALOGUE_CHOICE_BLACKLIST) is not None
    assert match_dialogue_choice_blacklist(["继续食用"], DEFAULT_DIALOGUE_CHOICE_BLACKLIST) is not None
    assert match_dialogue_choice_blacklist(["我想听听今天的星海故事"], DEFAULT_DIALOGUE_CHOICE_BLACKLIST) is None

    assert parse_pickup_keywords("蓝莓, 贝壳、 树枝；蓝莓 蘑菇") == ("蓝莓", "贝壳", "树枝", "蘑菇")


def test_smooth_turn_servo_lifecycle():
    """验证海岸掉头状态机：贴岩后退 -> 向旧海侧平滑转镜 -> 海岸锁定。"""
    cfg = SmoothTurnConfig(min_turn_dx=300, max_total_dx=1500, tight_err_px=80.0)
    servo = SmoothTurnServo("left", config=cfg, close_to_rock=True)
    assert servo.new_side == "right"
    assert servo.turn_sign == -1

    # 首步应触发贴岩轻退
    s0 = servo.step(now=1.0, obs_side="left", oc_px=40000, ahead_w=0.1, has_ahead_coast=False, steer_err_x=None)
    assert s0.action == "backoff"
    assert s0.backoff_s == cfg.backoff_s

    # 持续向左转镜直到进度越过 min_turn_dx，随后出现右侧开阔海域与贴合误差 -> 锁定成功
    now = 1.5
    locked_step = None
    for _ in range(12):
        now += 0.1
        if servo.progress_yaw_dx < cfg.min_turn_dx:
            st = servo.step(
                now=now,
                obs_side="left",
                oc_px=80000,
                ahead_w=0.5,
                has_ahead_coast=False,
                steer_err_x=None,
            )
            assert st.action == "yaw"
            assert st.yaw_dx < 0  # old_ocean_side == "left" 时向负方向转镜
        else:
            st = servo.step(
                now=now,
                obs_side="right",
                oc_px=90000,
                ahead_w=0.12,
                has_ahead_coast=True,
                steer_err_x=25.0,
            )
            if st.action == "locked":
                locked_step = st
                break

    assert locked_step is not None
    assert locked_step.target_side == "right"
    assert servo.locked_side == "right"
