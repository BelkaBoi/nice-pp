"""定点、海岸和街市钓鱼共用的抛竿观察阶段。"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.runtime.pp_runtime import PPRuntime
from src.vision.fishing_vision import CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS, REJECT_CAST_KEYWORDS, FishingVision

CastState = Literal["entered", "stamina", "rejected", "unconfirmed", "unknown", "stopped"]


def observe_cast(runtime: PPRuntime, vision: FishingVision) -> tuple[CastState, np.ndarray | None]:
    """工具栏消失时仍需排除体力和距离提示，模板缺失时交给后续咬钩识别。"""
    if runtime.stopped:
        return "stopped", None
    if not vision.tool_tab_ready:
        return "unknown", None

    frame = None
    entered = False
    for _ in runtime.task.loop(time_out=2.2, yield_frame=False, raise_if_time_out=False):
        runtime.sleep(0.12)
        if runtime.stopped:
            return "stopped", None
        frame = runtime.capture()
        if not vision.is_tool_visible(frame):
            entered = True
            break

    if runtime.stopped:
        return "stopped", None
    if frame is None:
        return "unconfirmed", None
    # 同一帧只读一次中心提示，避免两次 OCR 跨过短暂的咬钩窗口。
    text = "".join(hit.text for hit in runtime.ocr(roi=CENTER_TOAST_ROI, frame=frame))
    if any(word in text for word in NO_STAMINA_KEYWORDS):
        return "stamina", frame
    if any(word in text for word in REJECT_CAST_KEYWORDS):
        return "rejected", frame
    return ("entered" if entered else "unconfirmed"), frame
