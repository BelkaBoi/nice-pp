# 《星布谷地》PPInteraction 前后台切换方案

2026-12-11。实现目标为 **ok-script 3.0.26 + 普通桌面 PPInteraction 后台优先**。需要真实输入的动作直接置前，可按需归还焦点。明确属于前台的任务在任务开始时置前。去掉用户活动检测、空闲等待和优先级让渡。宿主控 ChildSession 与 ChildSession 内运行保留各自的隔离输入链路。[ok-script 发布记录](https://pypi.org/project/ok-script/#history)

## 路由规则

| 场景 | 处理方式 | 焦点结束状态 |
| --- | --- | --- |
| 普通任务，动作支持后台 | 复用 PPInteraction 的目标窗口消息。截图、识别和等待独立进行。 | 保持原前台。 |
| 普通任务，动作需要真实焦点 | 寻址到已绑定的游戏 HWND，直接尝试置前。确认 Windows 实际前台为游戏后，执行扫描码按键、相对鼠标位移或 Alt HUD 点击。 | 单次动作按调用约定还焦。长按或组合操作在最后一次配对释放后处理。任务可保留游戏前台供后续操作。 |
| 普通任务，后台能力取决于当前场景 | 可先发送一次后台动作，并用已知的 UI 或场景信号确认结果。在业务明确允许安全重试且确认后台未生效时，再切到前台执行一次。 | 按动作约定处理。 |
| 明确标记的前台任务 | 复用 `BasePPTask.requires_foreground_input`。在实际任务入口和第一帧等待前置前一次，运行期间保持游戏前台，退出点统一处理可选还焦。 | 按任务范围处理，动作之间不来回切窗。 |
| ChildSession | 宿主控走 `ChildSessionInteraction` 代理，本地 HWND 可以是 0。会话内走 WGC + Pynput，保留项目的相对位移适配和原有会话内前台管理。 | 不触碰宿主桌面焦点。 |

`foreground=False` 保持明确的后台语义，供支持该动作的场景及业务层验证后重试使用。`foreground=True` 明确请求真实前台输入。未指定时由 PPInteraction 根据动作能力和任务标记选择。前台任务使用其任务范围的前台策略。串联动作可以用已有的按需还焦接口表达范围。没有必要按用户最近的输入、键鼠忙闲或应用优先级排队。

## 选择依据

- 历史实测在普通桌面后台验证了鱼竿蓄力与松键。Esc、E、W 长按和相对视角的后台探针无对应动作，使用实际前台输入后才观察到背包、返回、行走和转向。因此后台默认覆盖有证据的 UI 和鼠标操作，已知依赖真实输入的动作直接置前。[普通桌面历史验收](records/desktop-background-validation-2026-12-09.md)
- `PostMessage` 成功只代表消息入队。对菜单切换等可能重复产生效果的操作，需要以游戏画面判断是否重试。Win32 可能拒绝置前，`SendInput` 也没有目标 HWND 参数，因此发送前必须核对实际前台。Unity 的后台运行设置控制游戏循环和设备焦点行为，无法替代系统实际投递输入。[Microsoft PostMessageW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-postmessagew) · [Microsoft SetForegroundWindow](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setforegroundwindow) · [Microsoft SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) · [Unity Input System 设置](https://docs.unity3d.com/Packages/com.unity.inputsystem@1.7/manual/Settings.html)
- 纯后台可避免切窗，但覆盖不了上述已知原始输入。全前台能处理原始输入，但会使可后台执行的普通任务也占用桌面。PPInteraction 按动作和任务两级选择，可复用现有双通道。几类实现参考见下表。

| 参考 | 可借鉴的位置 |
| --- | --- |
| 本项目 PPInteraction | `src/interaction/pp_interaction.py` 的 `ensure_foreground()`、`send_key_down/up()`、`_restore_key_focus()`、`move_mouse_relative()`、Alt 点击与 `release_all()`。保留已验证的输入通道，集中切焦和还焦。 |
| ok-nte、ok-ef 参考实现 | `src/interaction/NTEInteraction.py`、`src/interaction/EfInteraction.py`。参考后台窗口消息和前台动作分流。 |
| MaaPetit 参考实现 | `src/maapetit/agent/navigation/controller.py` 的 `pulse_key_brief_focus()`、后台窗口操作和 `relative_camera()`。同游戏已有按动作切换路径。 |
| ok-script 参考实现与安装版 | 调研时本地参考基线为 `v3.0.24`。以安装后的 `3.0.26` 中 `DeviceManager.py`、`TaskExecutor.py`、`mcp_runner.py` 和交互后端为准。 |

## 实现边界

1. **任务生命周期。** 使用真实的前台任务标记及正常执行入口。核对 GUI 队列、框架 CLI 和 MCP 注册任务的启动顺序。框架也会调用交互后端的 `on_run()`，该钩子必须结合当前任务判断，普通任务执行时无需置前。启动器捕获、启动器点击和窗口绑定保持原有契约。
2. **动作生命周期。** PPInteraction 负责实际置前、核对目标、前台执行和可选还焦。确认已处于游戏前台时直接执行。窗口失效、置前拒绝或切窗后发现目标不符时，拒绝向错误窗口发送新的输入。对已有长按使用原始通道配对释放。F9、取消、异常和窗口断开时验证清理，防止提前还焦造成卡键或重复还焦。
3. **后台 UI 与鼠标。** 保留已经验证的窗口消息、客户区坐标转换和 Unity 所需的即时光标定位。后台路径可做固定时序的动作本身，例如等待悬停响应。删去按用户忙闲决定何时执行的分支。是否保留随动作保存、还原光标，取决于现有 UI 行为和回归证据。
4. **运行模式。** `src.config` 继续让普通桌面使用 `PPInteraction`。在应用自身运行于 ChildSession 时显式声明 Pynput，宿主选择 ChildSession 捕获时由框架配对代理。旧设备配置、框架调度和宿主 HWND 为 0 的情况都需要覆盖。
5. **版本升级。** 实施时用项目 `.venv` 安装 `3.0.26` 并重新生成依赖锁。调研期间已在该版本运行 45 项相关测试，候选锁包含 `ok-script` 及其要求的 `pyappify` 更新；调研基线为 `3.0.24`，当前实施与锁文件均以 `3.0.26` 为准。45 项结果仅属于升级基线，当前交互行为仍需按验收项完成实机验证。

[实现提示词](focus-input-redesign-agent-prompt.md)包含实现顺序、可执行命令和通过条件。
