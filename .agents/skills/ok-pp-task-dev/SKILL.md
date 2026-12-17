---
name: ok-pp-task-dev
description: 开发、修改、注册或实机验证 ok-pp（《星布谷地》Petit Planet）自动化任务与交互能力时使用。涵盖 BasePPTask、三模式后台兼容、游戏键位、模板 Split 流水线与 MCP/ok-use 验收闭环。
---

# ok-pp 任务与后台能力开发指南

使用本 Skill 前，若涉及 `ok-script` 通用 API、MCP 协议或模板导出细节，请同时通过 `ok-script-develop` 定位并读取官方对应 Skill。

## 1. 任务编码规范

1. **继承基类**：
   - 一次性任务继承 `src.tasks.BasePPTask.BasePPTask`；
   - 常驻触发任务继承 `(BasePPTask, TriggerTask)`，务必设置 `self.trigger_interval` 且默认 `self.default_config["_enabled"] = False`（未经实机充分校准前默认关闭）。
2. **先调用 `super().__init__(*args, **kwargs)`**，再设置 `self.name`、`self.description`、`self.icon`、`self.default_config`、`self.config_description`、`self.config_type`。
3. **注册登记**：在 `src/config.py` 的 `onetime_tasks` 或 `trigger_tasks` 中登记 `[module_path, class_name]`，并在 `tests/test_config.py` 保持全量可导入校验。
4. **暂停感知循环**：所有带超时轮询统一使用 `self.loop(time_out=..., yield_frame=..., raise_if_time_out=...)` 或 `self.wait_until(...)`，禁止裸写 `while time.monotonic()`。
5. **游戏键位读取**：通过 `self.game_key("<中文动作名>")` 或 `self.press("<中文动作名>")` 读取全局 `游戏按键` 配置，不在任务里散落硬编码键位字符串。

## 2. 三模式后台兼容检查清单

编写任何交互步骤时，逐项核对：

- **UI 点击 / 滚轮 / 拖拽**：直接调用 `self.click_box(...)`、`self.click_relative(...)`、`self.scroll(...)`、`self.swipe(...)`；多步连续 UI 点击使用 `self.operate(lambda: ...)` 减少借光标次数（在 ChildSession / Pynput 模式下自动退化为直接执行，无额外开销）。
- **键盘与快捷键**：通过 `self.press("手机", restore_focus=True)` 等方法调用。
  - ChildSession 宿主模式 / ChildSession 内部模式：自动发往子会话独立输入队列，零宿主干扰。
  - 非 ChildSession 模式：默认由 `PPInteraction` 按动作能力分流，UI 按键走后台消息，Unity 原始快捷键自动置前并还焦；确认支持 `WM_KEYDOWN` 的场景可显式传 `foreground=False`。
- **3D 视角转向**：使用 `self.move_mouse_relative(dx, dy)`，由 `BasePPTask` 自动路由到 `PPInteraction.move_mouse_relative`、`ChildSessionInteraction.move_relative` 或前台相对位移。
- **禁止直接读写 `hwnd` 做 Win32 动作**：ChildSession 宿主模式下 `self.hwnd.hwnd == 0` 且 `self.hwnd.is_child_session == True`，任何需要检查窗口存活性或置前的操作必须通过 `self.hwnd` 抽象或 `self.ensure_foreground()` 完成。

## 3. 模板与识别规范

1. 优先采用几何位置 + 颜色/模板匹配，仅在动态文本或必须读字时引入 OCR。
2. 制作新模板时：
   - 将 1920×1080（或标准 16:9）完整游戏截图存入 `ok_templates/`；
   - 使用 `ok.core.template_store.CocoTemplateStore` 维护 `ok_templates/coco_annotations.json`；
   - 调用 `ok.feature.FeatureSet.generate_templates` 导出至 `assets/templates/`；
   - 在 `tests/` 中直接复用 `ok_templates/` 全图配合 `TaskTestCase.set_image()` 做离线回归测试（含正例与负例）。

## 4. AI 实机调试与验收闭环

1. **启动与发现游戏**：调用 `src.core.game_locator.calculate_pc_exe_path(None)` 自动定位 `PetitPlanet.exe`（支持环境变量 `OK_PP_GAME_EXE` 覆盖）；严禁在代码或日志里泄露个人真实路径。
2. **启动 Headless MCP**：后台启动 `.\.venv\Scripts\python.exe start_mcp.py`，从 `logs/mcp/connections/`（经 `ok.core.mcp_server.discover_mcp_servers()`）获取 loopback URL 与 Bearer Token（Token 严禁输出到对话或文件）。
3. **改码与热重载**：
   - 仅修改已注册任务文件时，调用 `reload_tasks(task_ids=[...])` 并等待 `get_run_status` 为 `succeeded`；
   - 修改 `src/config.py`、`src/interaction/`、`src/core/` 等共享模块后，调用 `exit_process(reason=...)` 等进程完全退出再重启 `start_mcp.py`。
4. **实机验证证据**：
   - 用 `ok-use` 确认游戏窗口处于非前台/被遮挡状态；
   - 用 `ok-script` MCP `screenshot()` 确认后台 WGC 截帧清晰非黑屏；
   - 用 `run_code` / `run_task` 执行动作，再分别检查游戏画面变化与 `ok-use` 返回的前台窗口/光标状态；
   - 验收结束后优雅调用 `exit_process`，清理 scratch 临时脚本，保留干净 Git 工作区。
