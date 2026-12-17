# 1. 普通桌面焦点与 ChildSession 隔离指南

普通桌面适合后台观察和间歇操作。如果需要在自动寻路或长时间移动时继续使用其他应用，优先选择子会话。普通桌面的游戏窗口可以被遮挡，请勿最小化。

「快捷辅助」顶部显示运行模式与连接状态。连接表示已找到设备和窗口。诊断时先看画面是否持续刷新，再看输入后目标 UI 是否变化。切换捕获方式前先停止正在运行的任务。

## 1.1 三种后台运行模式对比

| 维度 | 模式 A：宿主控 ChildSession | 模式 B：ChildSession 内部运行 | 模式 C：非 ChildSession 普通桌面后台 |
| --- | --- | --- | --- |
| **适用环境** | Windows 10/11 Pro / Enterprise / Education | 由 `ok-manager` 等调度器在 ChildSession 内拉起 `ok-pp` | 所有 Windows 10/11（含家庭版）或未启用 ChildSession 时 |
| **启用方式** | 在 `ok-pp` GUI 启用 Child Session 并选择 `ChildSession` 捕获方式 | 自动识别，无需手工配置 | 默认自动生效（`WGC` + `PPInteraction`） |
| **抓图后端** | `ChildSessionCaptureMethod`（子会话内 WGC → localhost TCP） | 本会话 `WGC`（回退 `BitBlt_RenderFull`） | 本会话 `WGC`（回退 `BitBlt_RenderFull`） |
| **交互后端** | `ChildSessionInteraction`（转发至子会话提权 Agent 的 `pynput`） | `PynputInteraction(keep_on_top=True)` | `PPInteraction`（定制后台交互层） |
| **后台能力** | 代理在子会话内完成点击、键盘和视角操作 | 当前会话内输入，按需维持游戏前台 | UI 与鼠标长按优先使用窗口消息，快捷键、相对视角和必要 Alt 步骤按需置前 |
| **宿主输入** | 代理掉线时停止远程输入 | 不创建第二层会话 | 动作可能切换前台或短暂借用光标，自动寻路使用任务级前台范围 |

模式由 `src/runtime/mode.py` 统一判定。先识别脚本是否已在子会话中，再检查远程窗口、代理交互和已选捕获方式。宿主选中远程设备后，即使连接尚未建立或本地旧窗口仍有效，也不得向宿主发送新的游戏操作。

## 1.2 模式 A：宿主控 ChildSession（ok-script 原生能力）

1. **配置接入**：`src/config.py` 已声明 `child_session` 配置块（分辨率 `1920x1080`），复用 `windows` 中的 `exe`、`hwnd_class`、`calculate_pc_exe_path` 与 `capture_method`。
2. **首次启用前提**：
   - 仅支持 Windows 10/11 专业版 / 企业版 / 教育版（家庭版系统不含 RDP 子会话服务）。
   - 以管理员身份运行一次 `ok-pp`，在侧边栏 **Child Session** 页点击 **Enable** 开启系统子会话开关（`WTSEnableChildSessions`），并完成连接（如使用 Windows Hello PIN 的微软账号，按提示保存一次凭据至 Windows 凭据管理器）。
   - 游戏内建议设置为 `1920×1080` 无边框或窗口模式，确保客户区尺寸与配置一致。
3. **运行特性**：
   - `ok-script` 通过一次性 `SYSTEM` 计划任务以链接提权令牌在子会话内直接启动 `ok.child_session.agent`，避免子会话内出现 UAC 弹窗。
   - 关闭或最小化 Child Session 预览页签时，子会话与游戏继续在后台运行，且 WGC 捕获帧率更高。
   - **重要开发契约**：在此模式下，宿主侧 `self.hwnd.hwnd == 0` 且 `self.hwnd.is_child_session == True`。任务代码绝不可拿 `hwnd` 调用宿主机 `win32gui`。

## 1.3 模式 B：ChildSession 内部运行（如 `ok-manager` 调度）

当用户通过 `ok-manager` 或自定义子会话环境直接把 `ok-pp` 启动在 ChildSession 内部时：

1. `ok-script` 的 `DeviceManager` 在初始化阶段调用 `ok.child_session.win_api.in_child_session()`。
2. 检测到已处于子会话内时，框架禁用嵌套 `child_session` 选项，并临时选用 `WGC` 与项目在该会话内声明的 `PynputInteraction(keep_on_top=True)`。`ok-script 3.0.26` 需要应用显式声明 Pynput 才会选择它。
3. 临时覆盖**不会修改**用户主桌面保存的 `configs/devices.json`。
4. `BasePPTask` 自动感知 `runtime_mode == "child_session_internal"`。项目兼容层给当前 `PynputInteraction` 补齐 `move_relative`，在进程所在子会话发送标准 `SendInput` 相对位移；宿主转发的 `AgentError` 直接传给任务，禁止把未执行的输入报告为成功。直接运行 CLI 时，由应用初始化回调安装适配。宿主侧代理发现指向项目的 `src/core/child_session_agent.py`，通过原有提权辅助链进入子会话，再给代理输入安装同一相对位移实现；代理重启继续使用项目入口。`pynput.move()` 最终调用 `SetCursorPos`，不能作为 Unity 相对输入的替代。

## 1.4 模式 C：普通桌面后台识别与按需置前（`PPInteraction`）

普通桌面的目标是默认不打扰用户。`ok-script 3.0.26` 在首帧前调用交互层 `on_run()`；`BasePPTask.requires_foreground_input` 只对全程依赖真实输入的任务开启前台范围。任务启动、截图、识别、等待和状态查询不主动置前，也不再按用户忙闲、键鼠空闲或应用优先级排队。

1. **后台抓图**：默认 `WGC`（回退 `BitBlt_RenderFull`），遮挡时可继续捕获。最小化可能停止提交新帧。
2. **动作分流**：UI 点击、滚轮、拖拽、文本与可后台收线的鼠标动作保持窗口消息通道；已确认依赖 Unity Raw Input 的快捷键、3D 长按移动、相对视角与 Alt HUD 必要步骤直接申请真实前台。`foreground=False` 保持纯后台语义；`foreground=True` 明确请求前台；未指定时由 `PPInteraction` 按动作能力和当前任务标记选择。后台消息已入队但未产生业务效果时，只能由业务依据画面或 UI 信号决定是否重试，禁止仅凭 `PostMessage` 返回值重发。
3. **前台核对与清理**：置前前记录原窗口与光标，置前后核对目标 HWND 未变化且确为系统前台；失败或窗口失效时停止新输入。长按键鼠按原通道配对释放，最后一个原始键释放后归还焦点；Alt 组合先抬起修饰键再归还；相对视角正常与异常路径均归还。用户已自行切走时保留新选择。明确前台任务在整个任务范围内不来回切窗，退出点统一释放输入并按需还焦。
4. **带租约保护与物理位移累积回放的鼠标守卫（`MouseInputBlocker`）**：
   - 安装 `WH_MOUSE_LL` 低级钩子拦截借光标期间的物理鼠标抖动，放行脚本自身注入事件与拦截前已按下的按键抬起（防卡键）。
   - **租约安全阀（Lease Timeout）**：单次借光标租约超时后钩子自动解除拦截，杜绝异常情况下锁死物理鼠标。
   - **物理位移累积回放（Movement-Replay Restore）**：钩子在拦截物理 `WM_MOUSEMOVE` 时累计用户的手部相对位移 `(accum_dx, accum_dy)`，借光标结束时把光标原子还原到 `clamp_virtual_screen(saved + delta)`，消除鼠标回弹卡顿感。
5. **工作区安全边界检查**：
   - 通过 `MonitorFromWindow` + `GetMonitorInfoW`（Per-Monitor DPI V2 物理像素坐标系）计算排除任务栏与屏外区域的可点击工作区边界，避免后台借光标意外触碰系统任务栏或副屏边缘。
6. **键盘双通道**：
   - **原始输入通道**：确认游戏实际前台后发送扫描码，供 Unity New Input System 接收。抬键按实际按下通道配对；失败、F9、MCP 取消、异常与窗口断开时只释放已持有输入。
   - **纯后台通道（`foreground=False`）**：连续投递 `WM_ACTIVATE + WM_SETFOCUS + WM_KEYDOWN/UP`，以及 `WM_CHAR` 文本输入。激活通知不等于 `SetForegroundWindow`，不会改变系统前台。任务需用目标 UI 变化确认按键被游戏接收，不能仅看返回值。
7. **批量保护上下文（`operate`）**：连续多次 UI 点击包裹在 `self.operate(...)` 内，全程只保存和位移回放还原一次光标。

显式前台任务以 `AutoNavigateTask` 为代表；普通任务中的少数原始输入动作仍按动作粒度置前并还焦。历史实机证据与当时的实现边界见 [宿主桌面后台回归记录](records/desktop-background-validation-2026-12-09.md)，不替代本版验证。

## 1.5 启动器阶段（Google Play / 官方启动器）的三模式适配

`LauncherTask.enable_after_start` 根据当前捕获连接和目标窗口存活状态决定是否加入前置队列。游戏已绑定时直接运行用户请求的任务；停止后重启不会重新插入启动任务，断线后恢复启动依赖。显式启动任务遇到已存在游戏时绑定后立即结束，不等待或改动当前菜单；新拉起的游戏仍尊重「启动后自动进入游戏」设置：绑定任务立即完成，并将独立的 `EnterGameTask` 放到后续业务任务之前。进游失败或取消时取消其原有依赖任务，避免错误界面继续点击。三种模式分别适配如下：

1. **普通桌面后台模式（模式 C）**：
   - 自动识别到 Google Play 渠道时通过 `googleplaygames://` 协议唤起星布谷地启动器（窗口进程为 `HYP.exe`），否则优先启动官方启动器；
   - 启动器阶段直接通过独立 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` 后台抓帧并传给 `self.ocr(frame=...)` 识别右下角「开始游戏 / 更新 / 运行中」，全程不劫持 `DeviceManager` / `HwndWindow`，杜绝启动器退出触发 `Game Exited` 误报通知；因 `HYP.exe` 界面由内嵌 CEF 子窗口（`Chrome_RenderWidgetHostHWND`）承载，点击消息自动路由至渲染子窗口执行后台点击；
   - 待 `PetitPlanet.exe` 主窗口尺寸稳定后通过标准 `do_refresh` 绑定捕获，并回写设备连接状态通知 GUI 顶栏刷新为已连接。
2. **ChildSession 内部模式（模式 B）**：
   - 在子会话独立桌面内同样由 `LauncherTask` 执行协议/启动器拉起、独立后台抓帧 OCR 与 CEF 子窗口点击，键鼠输入留在当前子会话。
3. **宿主控 ChildSession 模式（模式 A）**：
   - `LauncherTask` 直接经子会话 Agent（`launch` / `configure` / `frame` / `front` / `click`）在子会话内部自动唤起 Google Play / 官方启动器、OCR 识别并点击「开始游戏 / 更新」，完成后立刻切回追踪 `PetitPlanet.exe` 并绑定宿主捕获与刷新顶栏状态，代理置前失败时停止当前流程。

Google Play 协议唤起前会清理同用户、其他会话中已无《星布谷地》进程的用户后端及其产品目录内子进程，并等待它们全部退出。Google Play 首页本身也会启动 `crosvm.exe`，因此虚拟机存在不能单独作为游戏仍运行的依据；真实游戏进程仍会阻止迁移。目标会话、其他用户、其他产品目录与系统服务保持原有排除约束。宿主 GUI 启动与进程清理的实机结果见 [启动复验记录](records/fishing-turnaround-validation-2026-12-09.md#宿主直接启动修复复验)。

## 1.6 文本输入与退出确认

- 兑换码通过当前交互后端输入。普通桌面投递字符消息，子会话内使用 Pynput，宿主通过代理发送。流程不读写用户剪贴板。字符投递失败、按钮冷却或结果不明时停止继续提交，避免把未确认的码记录为已处理。
- 「关闭游戏」新配置默认仅正常关闭。普通桌面和子会话内部先校验窗口类、标题及所属进程，超时强退仅针对原进程。宿主通过代理请求关闭，必须收到窗口已消失的响应。旧版强退选项保留，需留意未保存进度。
- 框架的 `-e` 和任务设置中的执行后退出使用框架自己的退出流程。需要项目的目标校验和等待策略时，单独安排「关闭游戏」。

## 1.7 常见问题排查

- **点击无响应 / `PostMessage` 报访问被拒绝（Error 5）**：游戏或启动器（`HYP.exe`）以管理员权限运行而 `ok-pp` 未提权。请以管理员身份启动 `ok-pp`（`pyappify.yml` 已默认声明 `uac: true`）。
- **WGC 抓图画面静止或全黑**：检查游戏窗口是否被最小化；最小化会停止 DWM/WGC 帧提交，请恢复窗口（可被其他应用遮挡）。
- **背景被游戏强行锁鼠（`ClipCursor`）**：`PPInteraction` 在每次后台唤醒与归还光标后会自动调用 `unclip_cursor_if_background` 释放锁定并归位光标。
