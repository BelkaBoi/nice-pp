"""基于 OpenVINO（优先）与 OpenCV DNN（回退）的线程安全 ONNX 推理封装。

设计要点：
- 复用项目 `.venv` 已安装的 `openvino`，无需额外引入 `onnxruntime.dll`；
- 导入 OpenVINO 前兜底规避受限环境中 `openvino_telemetry` 访问 `AppData` 导致的权限异常；
- 支持从内存字节流加载模型（避免 Windows 非 ASCII 路径问题），并在 OpenVINO 不可用时无缝回退至 `cv2.dnn`。
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ok.util.logger import Logger

logger = Logger.get_logger(__name__)

_OV_CORE_LOCK = threading.Lock()
_OV_CORE: Any = None
_OV_INIT_ATTEMPTED = False


def _get_openvino_core() -> Any:
    """懒加载全局 OpenVINO Core 单例，容错处理受限目录下的遥测写入权限。"""
    global _OV_CORE, _OV_INIT_ATTEMPTED
    if _OV_INIT_ATTEMPTED:
        return _OV_CORE
    with _OV_CORE_LOCK:
        if _OV_INIT_ATTEMPTED:
            return _OV_CORE
        _OV_INIT_ATTEMPTED = True
        try:
            from openvino import Core

            _OV_CORE = Core()
            return _OV_CORE
        except PermissionError:
            # 受限沙箱或只读 AppData 下 OpenVINO 遥测读取 CID 会抛 PermissionError，
            # 临时改用可写临时目录后重试加载，完成后恢复原环境变量。
            prev_local = os.environ.get("LOCALAPPDATA")
            os.environ["LOCALAPPDATA"] = tempfile.gettempdir()
            try:
                from openvino import Core

                _OV_CORE = Core()
                return _OV_CORE
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning(f"OpenVINO initialization failed; falling back to OpenCV DNN: {exc}")
                _OV_CORE = None
                return None
            finally:
                if prev_local is None:
                    os.environ.pop("LOCALAPPDATA", None)
                else:
                    os.environ["LOCALAPPDATA"] = prev_local
        except (ImportError, OSError, RuntimeError) as exc:
            logger.warning(f"OpenVINO unavailable; falling back to OpenCV DNN: {exc}")
            _OV_CORE = None
            return None


class OnnxRunner:
    """单输入单输出 ONNX 推理会话（线程安全）。"""

    def __init__(self, model_path: Path, *, prefer_openvino: bool = True) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._backend = "none"
        self._ov_compiled: Any = None
        self._ov_input: Any = None
        self._ov_output: Any = None
        self._cv_net: Any = None
        self._load(prefer_openvino=prefer_openvino)

    def _load(self, *, prefer_openvino: bool) -> None:
        if not self.model_path.is_file():
            return
        raw = self.model_path.read_bytes()
        if not raw:
            return

        if prefer_openvino:
            core = _get_openvino_core()
            if core is not None:
                try:
                    # 直接通过内存字节读取 ONNX，彻底规避非 ASCII 路径问题
                    ov_model = core.read_model(model=raw)
                    compiled = core.compile_model(
                        model=ov_model,
                        device_name="CPU",
                        config={"PERFORMANCE_HINT": "LATENCY"},
                    )
                    self._ov_compiled = compiled
                    self._ov_input = compiled.input(0)
                    self._ov_output = compiled.output(0)
                    self._backend = "openvino"
                    return
                except RuntimeError as exc:
                    logger.warning(f"OpenVINO loading {self.model_path.name} failed; trying OpenCV DNN fallback: {exc}")

        if hasattr(cv2, "dnn") and hasattr(cv2.dnn, "readNetFromONNX"):
            try:
                net = cv2.dnn.readNetFromONNX(raw)
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self._cv_net = net
                self._backend = "opencv_dnn"
            except cv2.error as exc:
                logger.warning(f"OpenCV DNN loading {self.model_path.name} failed: {exc}")

    @property
    def ready(self) -> bool:
        return self._backend != "none"

    @property
    def backend(self) -> str:
        return self._backend

    def run(self, blob: np.ndarray) -> np.ndarray:
        """执行前向推理并返回第一个输出张量。"""
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        with self._lock:
            if self._ov_compiled is not None:
                result = self._ov_compiled({self._ov_input: arr})
                return np.asarray(result[self._ov_output], dtype=np.float32)
            if self._cv_net is not None:
                self._cv_net.setInput(arr)
                return np.asarray(self._cv_net.forward(), dtype=np.float32)
        raise RuntimeError(f"ONNX model not ready: {self.model_path}")

    def close(self) -> None:
        with self._lock:
            self._ov_compiled = None
            self._ov_input = None
            self._ov_output = None
            self._cv_net = None
            self._backend = "none"
