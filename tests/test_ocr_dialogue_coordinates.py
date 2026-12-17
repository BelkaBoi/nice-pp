"""OCR 坐标与对话切窗的故障回归，不连接真实窗口或配置。"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from ok.task.task import OCR

from src.runtime.pp_runtime import PPRuntime
from src.tasks import ResidentAssistTask as resident_module
from src.tasks.ResidentAssistTask import ResidentAssistTask
from src.vision.dialogue_pickup_vision import DialogueHit


@pytest.fixture
def ocr_task(monkeypatch):
    draw = MagicMock()
    monkeypatch.setattr("ok.task.task.communicate.emit_draw_box", draw)

    class Task:
        executor = SimpleNamespace(blocked_by_pause=lambda: False)
        ocr_default_threshold = 0.2
        log_debug = False
        ocr = OCR.ocr
        get_box = OCR.get_box
        size = (1920, 1080)

        def frame_size(self):
            return self.size

        def fix_match_regex(self, match):
            return match

        def ocr_fun(self, _lib):
            def recognize(box, _image, _match, scale, threshold, _backend):
                result = self.get_box(box, 0.95, 20 * scale,
                                      ((10 * scale, 5 * scale), None, (90 * scale, 25 * scale)),
                                      scale, "测试选项", threshold, 80 * scale)
                return [result], [result]

            return recognize

    return Task(), draw


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (2560, 1440)])
def test_ocr_returns_reference_boxes_but_draws_in_capture_pixels(ocr_task, size):
    task, draw = ocr_task
    task.size = size
    frame = np.full((720, 1280, 3), 100, np.uint8)
    hits = PPRuntime(task).ocr(roi=(900, 300, 200, 80), frame=frame)
    zone = draw.call_args_list[-1].args[1][0]
    assert (zone.x, zone.y, zone.width, zone.height) == (
        round(900 * size[0] / 1280), round(300 * size[1] / 720),
        round(200 * size[0] / 1280), round(80 * size[1] / 720),
    )
    assert hits[0].box == pytest.approx((900 + 10 * 1280 / size[0], 300 + 5 * 720 / size[1],
                                       80 * 1280 / size[0], 20 * 720 / size[1]), abs=1)


@pytest.mark.parametrize("roi", [(1280, 20, 5, 10), (-40, 10, 20, 10), (10, 10, 0, 5), (5, 5, -2, 8)])
def test_empty_ocr_intersection_never_calls_backend(ocr_task, roi):
    task, draw = ocr_task
    assert PPRuntime(task).ocr(roi=roi, frame=np.ones((720, 1280, 3), np.uint8)) == []
    draw.assert_not_called()


def test_negative_roi_is_intersected_before_scaling(ocr_task):
    task, draw = ocr_task
    task.size = (1280, 720)
    PPRuntime(task).ocr(roi=(-20, -5, 50, 30), frame=np.ones((720, 1280, 3), np.uint8))
    box = draw.call_args_list[-1].args[1][0]
    assert (box.x, box.y, box.width, box.height) == (0, 0, 30, 25)


def _dialogue_task(monkeypatch):
    task = ResidentAssistTask.__new__(ResidentAssistTask)
    task.enabled_item_keys = lambda: ["Auto-Dialogue"]
    task._last_dialogue_seen_at = 0.0
    task._dialogue_options = lambda: (None, "first", ())
    task._detector = SimpleNamespace(ready=True, detect=lambda *_a, **_k: DialogueHit("typing", "typing", 1, 1))
    for attr in ("_last_teardrop_sig", "_typing_acted_sig", "_last_choice_sig", "_bg_key_last_sig"):
        setattr(task, attr, None)
    for attr in ("_last_teardrop_at", "_typing_acted_at", "_last_choice_at", "_last_eat_at",
                 "_bg_key_stall_count"):
        setattr(task, attr, 0)
    task._bg_use_click_fallback = False
    task._counts = {"dialogue": 0}
    task._next_allowed = {}
    task._update_info_panel = MagicMock()
    runtime = MagicMock()
    runtime.capture.return_value = np.full((720, 1280, 3), 100, np.uint8)
    runtime._foreground_input.return_value.foreground.return_value = False
    runtime.press_key.return_value = True
    runtime.click.return_value = True
    monkeypatch.setattr(resident_module, "PPRuntime", lambda *_a, **_k: runtime)
    monkeypatch.setattr(resident_module, "bind_task_clock", lambda _task: nullcontext())
    return task, runtime


def test_pickup_continuous_prompt_and_reappearing_same_item(monkeypatch):
    task, runtime = _dialogue_task(monkeypatch)
    task.enabled_item_keys = lambda: ["Auto-Pickup"]
    task._last_dialogue_seen_at = 0
    task._last_pickup_label = None
    task._counts["pickup"] = 0
    task._detector = SimpleNamespace(ready=False)
    task._sync_pickup_filter = lambda _: True
    hit = SimpleNamespace(label="拾取", y=445)
    task._pickup = SimpleNamespace(ready=True, detect=MagicMock(return_value=hit))
    runtime._foreground_input.return_value.foreground.return_value = True
    now = [10.0]
    monkeypatch.setattr(resident_module.task_time, "monotonic", lambda: now[0])
    assert task.run()
    now[0] += 0.26
    assert not task.run()
    task._pickup.detect.return_value = None
    now[0] += 0.1
    assert not task.run()
    task._pickup.detect.return_value = hit
    now[0] += 0.1
    assert task.run()
    now[0] += 1.0
    assert task.run()
    assert runtime.press_key.call_count == task._counts["pickup"] == 3


def test_background_typing_escalates_after_unchanged_attempts(monkeypatch):
    task, runtime = _dialogue_task(monkeypatch)
    now = [10.0]
    monkeypatch.setattr(resident_module.task_time, "monotonic", lambda: now[0])
    for _ in range(3):
        task.run()
        now[0] += 1.3
    runtime.click.assert_called_once_with(640, 620, post_delay=0.04)
    assert runtime.press_key.call_count == 2


def test_foreground_typing_does_not_trigger_background_fallback(monkeypatch):
    task, runtime = _dialogue_task(monkeypatch)
    runtime._foreground_input.return_value.foreground.return_value = True
    now = [10.0]
    monkeypatch.setattr(resident_module.task_time, "monotonic", lambda: now[0])
    for _ in range(3):
        task.run()
        now[0] += 1.3
    runtime.click.assert_not_called()


def test_background_text_progress_resets_failed_input_evidence(monkeypatch):
    task, runtime = _dialogue_task(monkeypatch)
    for value in (20, 80, 140, 200):
        sig = np.full((16, 64), value, np.int16)
        assert task._advance_dialogue(runtime, False, sig)
    runtime.click.assert_not_called()
    assert runtime.press_key.call_count == 4


def test_switching_from_foreground_to_background_keeps_retrying(monkeypatch):
    task, runtime = _dialogue_task(monkeypatch)
    now = [10.0]
    monkeypatch.setattr(resident_module.task_time, "monotonic", lambda: now[0])
    foreground = runtime._foreground_input.return_value.foreground
    foreground.return_value = True
    assert task.run()
    foreground.return_value = False
    now[0] += 0.3
    assert task.run() is False  # 保留短暂防重点击保护，窗口切换不会永久锁住该气泡。
    for _ in range(3):
        now[0] += 1.3
        assert task.run()
    runtime.click.assert_called_once_with(640, 620, post_delay=0.04)


def test_ocr_uses_original_client_pixels_without_down_up_sampling(ocr_task):
    task, _ = ocr_task
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[450:570:2, 1350:1650:2] = 255
    original = task.ocr_fun
    regions = []

    def recognize(lib):
        backend = original(lib)

        def save_region(box, image, *args):
            regions.append(image.copy())
            return backend(box, image, *args)

        return save_region

    task.ocr_fun = recognize
    # 本例禁用框架内部缩小，专门观察输入 OCR 前的原始像素是否被保留。
    task.ocr = lambda **kwargs: OCR.ocr(task, **{**kwargs, "target_height": 0})
    PPRuntime(task).ocr(roi=(900, 300, 200, 80), frame=frame)
    np.testing.assert_array_equal(regions[0], frame[450:570, 1350:1650])
