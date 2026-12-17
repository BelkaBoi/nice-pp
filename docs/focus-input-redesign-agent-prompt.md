# 实现提示词｜升级 ok-script 并落实 PPInteraction 后台优先

在 `ok-pp` 仓库实施本任务。先阅读 [方案文档](focus-input-redesign.md)、根目录 `AGENTS.md`、[后台与 ChildSession 架构](background-and-child-session.md)及 [AI 自动化指南](ai-automation.md)。加载 `ok-pp-framework-sync`、`ok-pp-task-dev` 和 `ok-script-develop`，按仓库协作规范对齐改动范围。先看 `git status --short --branch`，保护已有工作区改动。

## 交付目标

- 将 `requirements.in`、`requirements.txt` 和项目 `.venv` 对齐到最新稳定版。2026-12-11 已核实为 `ok-script 3.0.26`，实施前复核 PyPI。优先只升级 `ok-script` 和它确实要求更新的依赖。核对安装版本、模块路径、依赖一致性及 Consumer Skills 入口。[PyPI 发布记录](https://pypi.org/project/ok-script/#history)
- 普通 Windows 桌面任务以 `PPInteraction` 为交互后端。任务默认后台执行。只对需要真实焦点的动作自动置前，动作或组合完成后按约定还焦。标记为前台的任务直接置前运行。移除用户忙闲探测、等待用户让出输入和优先级调度。
- 宿主控 ChildSession 继续走远程代理，ChildSession 内继续使用项目显式声明的 WGC + Pynput，保留会话内相对移动适配、代理错误传播和存量设备配置。GUI、框架 CLI、MCP 走同一项目配置和策略。

## 实施顺序

1. **升级并建立基线。** 从项目 `.venv` 读取 `setup-env`，用 `uv pip compile` 在现有锁基础上定向升级 `ok-script`，审查候选锁差异后安装到项目 `.venv`。当前工作环境与锁文件已对齐 `3.0.26`。以安装版的 `DeviceManager`、`TaskExecutor._prepare_task_for_run()` 和 `mcp_runner.py` 核对真实入口。先跑相关测试，并用 mock 建立至少一个能解释现状的失败断言，例如用户活动判定返回忙时，相对视角动作被礼让逻辑拦截。升级基线曾跑通 45 项相关测试。
2. **集中动作路由。** 在 `PPInteraction` 统一实现后台、明确前台、自动三种语义，保留现有公开接口。已有后台 UI 点击、滚轮、拖拽、文本与可后台收线的鼠标动作保持后台通道。已确认需要真实前台的 Unity 快捷键、3D 长按移动、相对视角、Alt HUD 必要步骤直接置前。自定义游戏键位通过现有动作映射处理。对未确定能力的动作，后台传输失败时可以切前台，后台消息已入队时需由业务验证实际结果再决定是否重试。当操作可能重复触发时，使用已有的可观察业务条件，禁止仅凭 `PostMessage` 返回值重发。明确的 `foreground=False` 保持只走后台。
3. **实现任务入口和还焦。** 使用 `BasePPTask.requires_foreground_input` 区分前台任务和普通任务，把置前接到正常任务启动路径。普通任务的启动、截图、诊断、等待和任务状态查询不可自动置前。前台任务启动时确认游戏前台，运行期间连续输入共用同一前台范围。优先复用框架已有入口与项目兼容层，只标记任务全程确实需要前台的场景。含有几个原始输入动作的任务仍可使用普通任务路径。
4. **让失败与退出可预测。** 原前台窗口只在需要还焦时记录。动作显式要求保持前台时保留游戏窗口。键鼠长按、Alt 组合与相对视角必须在安全边界清理。确认目标不存在、置前失败、HWND 改变时停止新输入，禁止向错误窗口发按下、移动或点击。抬键按原通道配对，保持幂等，取消排队任务不释放正在运行任务的输入。按需还焦前检查旧窗有效且游戏仍前台。无需为用户活动、物理鼠标或窗口优先级让出执行时机。底层激活、坐标、光标复位和输入释放继续按实际 Win32 与 Unity 契约实现。
5. **对齐任务调用。** 核查 `foreground=False`、`allow_brief_focus`、`restore_focus`、`bg_left_*` 和 `ensure_foreground()`。保留业务中确实依赖先后台再看结果的流程，尤其是手机菜单、兑换界面和钓鱼收线。避免业务任务直接调用 Win32。保留已有启动器 CEF 点击、窗口绑定、配置键与 CLI 调度契约。同步更新现行架构和后台模式说明。

## 参考代码

| 位置 | 核对内容 |
| --- | --- |
| `src/interaction/pp_interaction.py`、`src/interaction/window.py` | `ensure_foreground()`、`input_ready()`、`click()`、`send_key()`、`send_key_down()`、`send_key_up()`、`move_mouse_relative()`、`release_all()` 和 `activate_window()`。优先复用已验的 Win32 发送与坐标代码。 |
| `src/tasks/BasePPTask.py`、`src/runtime/pp_runtime.py` | `requires_foreground_input`、`press()`、`send_raw_key()`、`release_all_inputs()` 和 `PPRuntime.press_key()`。区分任务意图、动作能力、按下与释放。 |
| `src/config.py`、`src/core/ok_compat.py`、`src/core/child_session_agent.py` | 三模式路由、F9、执行器停止、代理与相对移动。 |
| `src/tasks/ClaimTasks.py`、`AutoCookTask.py`、`LauncherTask.py`、`src/navigation/`、`src/vision/fishing_vision.py` | 查现有区分后台、短暂置前和画面反馈的调用点。连续 3D 寻路可用于验证明确前台任务，能后台收线的路径继续覆盖。 |
| 安装版 `ok/device/DeviceManager.py`、`ok/task/TaskExecutor.py`、`ok/core/mcp_runner.py` | 后端选择及 GUI、CLI 和 MCP 启动顺序。参考实现的调研基线为 `v3.0.24`，实际行为以当前安装版为准。 |
| MaaPetit、ok-nte 参考实现中的导航控制与交互模块 | 同游戏的后台消息、焦点快捷键、前台相对移动和其他 ok 项目的分流参考。 |

仅使用屏幕采集和 Windows 标准窗口／输入接口，遵守项目关于进程注入、游戏文件、内存访问、反作弊和 UAC 的边界。业务任务继续通过 `BasePPTask` 适配层访问输入，任务轮询沿用 `loop()` 或 `wait_until()`。测试 mock Win32 和用户配置，禁止写入真实用户配置、提交运行产物或推送代码。

## 验收

| 场景 | 通过条件 |
| --- | --- |
| 普通任务后台执行 | 游戏后台并被遮挡时，至少验证一个 UI 点击或鼠标蓄力和释放产生真实效果，整个动作未把游戏置前。截图、识别和等待保持可用。 |
| 按需自动置前 | 后台开始，验证开背包或 Esc 以及相对视角中的代表动作。确认先实际置前再输入，能按要求归还或保留。W 等原始长按在松开之后才还焦。Alt 必须先抬起再还焦。 |
| 无礼让 | 通过 mock 模拟用户近期活动，动作仍直接申请置前。无空闲等待、输入优先级分支或后台专用调度。 |
| 明确前台任务 | 通过注册任务实际入口验证任务在第一步交互前置前，步骤间无焦点往返。覆盖 GUI 或 CLI，以及 MCP 注册任务入口。普通任务入口无需置前。 |
| 失败和清理 | 置前失败、窗口关闭、F9、MCP 取消、异常和失焦时只配对释放已持有输入，无未配对发送、重复切焦或卡键。确认失焦后无错发至另一窗口的新键鼠动作。 |
| 三模式兼容 | 单测断言普通桌面为 `PPInteraction`、宿主控为 `ChildSessionInteraction`、会话内为 WGC + Pynput。两个 ChildSession 入口分别验收代理或本地实际输入、相对位移、取消释放和宿主焦点。 |
| 升级与业务回归 | 验证 GUI、CLI、MCP 的版本和实例类型。用截图、前台窗口时间线和游戏行为证明结果。纯后台、按需前台、整任务前台分别报告，缺少现场条件的项列为未验证。 |

运行受影响测试和全量检查，并附真实输出。实机输入按 [AI 自动化指南](ai-automation.md)走项目 MCP，必要时额外观察宿主前台窗口。共享交互层改动后重启用于验收的 MCP。证据写入忽略目录，避免暴露 Token、账号和安装路径。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_interaction.py tests/test_alt_click_focus.py tests/test_base_task.py tests/test_config.py tests/test_child_session_agent.py tests/test_runtime_stop_regressions.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests start_mcp.py main.py main_debug.py
.\.venv\Scripts\python.exe -m compileall -q src tests start_mcp.py main.py main_debug.py
uv pip check --python .\.venv\Scripts\python.exe
git diff --check
```

提交给用户的总结写明实际版本、变更位置、测试结果和实机覆盖，并附 3–5 句「关键拆解」。
