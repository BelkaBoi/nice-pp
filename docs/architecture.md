# 1. ok-pp 系统架构设计

本文档记录 `ok-pp` 的正式模块分层、运行入口职责、三模式后台契约与外部生态对接规范。内容随架构变更同步维护，不记录开发流水账。

## 1.1 分层与目录职责

```text
ok-pp/
├── AGENTS.md                        # AI Coding 强制约束与路由总纲
├── main.py                          # 终端用户 Qt GUI 入口（关闭 MCP）
├── main_debug.py                    # 开发者调试 GUI 入口（开启 debug 模式）
├── start_mcp.py                     # 开发者 / AI Agent 专用 Headless MCP 入口
├── pyappify.yml                     # PyAppify 打包与自动更新配置
├── .agents/skills/                  # 项目级与 ok-script 动态发现 Skills
│   ├── ok-script-develop/           # 动态定位 .venv 内 ok-script 官方 Consumer Skills
│   ├── ok-pp-task-dev/              # 任务、后台兼容、模板与实机验收 SOP
│   └── ok-pp-framework-sync/        # 持续跟进上游 ok-script 版本升级 SOP
├── .github/workflows/test.yml       # CI：Windows 上执行 Ruff 与全量 pytest
├── src/
│   ├── bootstrap.py                 # 定位项目根目录、挂载兼容层、构建本次 GUI 配置
│   ├── config.py                    # ok-script 全局声明式配置（窗口、ChildSession、OCR、模板、页签、任务注册）
│   ├── globals.py                   # my_app 初始化，覆盖外部调度器与 CLI 直接加载配置的路径
│   ├── core/                        # 与任务无关的基础设施
│   │   ├── game_locator.py          # 游戏客户端、启动器与发行渠道（含 Google Play）动态发现
│   │   ├── google_play_sessions.py  # 切换会话前清理同用户闲置的 Google Play 后端
│   │   ├── ok_compat.py             # ok-script 3.0.26 运行期兼容补丁（非阻塞状态探针、几何/弹窗/RDP 稳定性修复）
│   │   ├── child_session_agent.py   # 子会话代理入口，保留框架鉴权并在输入会话内适配原始相对位移
│   │   ├── startup_guard.py         # ChildSession 登录期自启防护（Run 策略 / Startup 目录 / 登录计划任务 + 崩溃自愈）
│   │   ├── account_state.py         # 本地账户状态（已兑换码、当日模块完成度）
│   │   ├── clock.py                 # 服务器日切与街市刷价时钟
│   │   ├── fishing_stats.py         # 按游戏日切统计的本地渔获台账
│   │   └── fish_rarity.py           # 鱼类品质字典与名称归一化
│   ├── interaction/                 # 本地窗口与输入适配
│   │   ├── launcher_window.py       # 绑定前探测游戏和启动器，恢复最小化启动器
│   │   ├── game_window.py           # 关闭前校验窗口与进程，保留原进程身份
│   │   ├── window.py                # Per-Monitor DPI 坐标、窗口激活、工作区安全边界、底层 Win32 封装
│   │   ├── mouse_blocker.py         # WH_MOUSE_LL 低级鼠标守卫（租约安全阀 + 物理位移累积回放）
│   │   └── pp_interaction.py        # 普通桌面输入通道、键鼠释放和焦点恢复
│   ├── runtime/                     # 统一任务运行时：720p 画面归一化、三模式输入桥接、暂停感知时钟
│   │   ├── mode.py                  # 启动、任务、界面共用的会话判定
│   │   └── pp_runtime.py            # 归一化画面、OCR 和输入桥接
│   ├── navigation/                  # 青色信标 3D 寻路、S-curve 平滑掉头、M 地图返海定位
│   ├── vision/                      # 零注册 OpenCV / ONNX 视觉模块（钓鱼、海岸、做菜、对话拾取、节奏等）
│   ├── gui/                         # 自定义 Qt 页签：「快捷辅助」「渔获日报」与主题色板
│   │   └── layout.py                # 两个页签复用的自适应网格
│   └── tasks/
│       ├── BasePPTask.py            # 所有业务任务统一基类（暂停感知 loop、三模式透明输入路由、游戏键位）
│       ├── LauncherTask.py          # 启动游戏 / 进入游戏（Google Play 协议 / 官方启动器 OCR 后台启动、绑定与进游）
│       ├── DailyTask.py             # 一键日常编排任务
│       ├── ClaimTasks.py            # 飞件箱、活动签到、足迹手册、万象收藏、街市交游、兑换码独立任务
│       ├── fishing_cast.py          # 观察工具栏和中心提示，区分抛竿、拒绝、体力不足和中止
│       ├── FishingTask.py           # 定点自动钓鱼
│       ├── CoastalFishingTask.py    # 海岸巡逻自动钓鱼（引擎位于 _coastal_fishing_engine.py）
│       ├── BazaarBridgeFishingTask.py # 星空街市绕桥自动钓鱼（引擎位于 _bazaar_bridge_engine.py）
│       ├── AutoCookTask.py          # 安全自动做菜
│       ├── AutoNavigateTask.py       # 自动寻路
│       ├── NeighbourChatTask.py      # 循环与友邻聊天（Spam Chat with Neighbours）
│       ├── CloseGameTask.py          # 安全关闭游戏
│       ├── ResidentAssistTask.py    # 11 项常驻辅助触发任务
│       └── AutoDialogTask.py        # 剧情「跳过」按钮触发任务（向后兼容）
├── ok_templates/                    # 源 16:9 完整截图与源 COCO 标注（兼作回归测试夹具）
├── assets/
│   ├── templates/                   # Split 拆分导出的运行期模板 PNG（由 generate_templates 生成）
│   ├── vision/                      # 视觉模块使用的小图素材
│   ├── models/                      # 钓鱼与海岸巡逻 ONNX 模型
│   ├── data/                        # 静态数据（兑换码、街市拱桥图集等）
│   └── coco_annotations.json        # 向后兼容的 COCO 元数据
├── scripts/check.py                 # 本地统一质量检查入口
├── docs/                            # 正本技术文档；records/ 下为按日期归档的阶段验收记录
└── tests/                           # 零真实副作用的 pytest 单元测试套件
```

## 1.2 依赖方向规则

1. **自上而下单向依赖**：`入口脚本` → `src.config` → `src.tasks` / `src.gui` → `src.runtime` / `src.navigation` / `src.vision` → `src.core` / `src.interaction` → `ok-script`。
2. **`src.core` 与 `src.interaction` 禁止反向导入 `src.tasks`**，确保基础组件可独立测试与复用。
3. **业务任务不直接调用宿主 Win32 API**：所有窗口检查、点击、滚轮、拖拽、按键与 3D 相对视角操作必须经 `BasePPTask` 与当前 `executor.interaction` / `self.hwnd` 路由，保证在 ChildSession 宿主模式、ChildSession 内部模式与非 ChildSession 桌面模式下行为一致。

## 1.3 启动入口分离原则

三个项目入口通过 `src/bootstrap.py` 在导入框架前定位项目根目录。GUI 复制本次配置并设置调试开关。直接使用框架 CLI 时，从项目根目录运行，`src/globals.py` 通过 `my_app` 幂等安装非 GUI 兼容逻辑。

| 入口 | 受众 | GUI | MCP Server | 说明 |
| --- | --- | --- | --- | --- |
| `main.py` | 终端用户 / PyAppify 打包 | 开启（Qt） | 默认关闭 | 供日常使用；可通过设置页显式开启 MCP，启动时自动替换同项目残留控制台实例 |
| `main_debug.py` | 本地人工调试 | 开启（Qt） | 默认关闭 | 开启 `debug=True`，输出详细日志与调试信息 |
| `start_mcp.py` | AI Coding Agent / 自动化开发 | 关闭（Headless） | 开启（loopback + Bearer Token） | 等价于 `python -m ok mcp --config src.config:config`，端口冲突时自动递增并写入 `logs/mcp/connections/` |
| `python -m ok run_task <Task> --config src.config:config` | CLI 计划任务 / `ok-manager` 队列 | 关闭（Headless） | 关闭 | 无头运行指定一次性任务。追加 `-e` 会请求框架在正常完成后关闭游戏和应用 |

## 1.4 模板资产双阶段流水线

- **编辑阶段（Authoring）**：完整 16:9 原始游戏截图和 `coco_annotations.json` 保存在 `ok_templates/`，由 `ok.core.template_store.CocoTemplateStore` 管理。
- **运行阶段（Runtime）**：通过 `ok.feature.FeatureSet.generate_templates` 拆分导出至 `assets/templates/<name>_<W>x<H>_<x>_<y>.png`，在 `src/config.py` 中配置 `template_matching.template_folder`。
- **测试复用**：离线测试直接把 `ok_templates/` 中的完整截图传给 `TaskTestCase.set_image()` 或 `FeatureSet`，避免在 `tests/` 中复制多份大图。
- **视觉素材与模型**：`assets/vision/`、`assets/models/`、`assets/data/` 由 `src/vision/paths.py` 统一解析，与 Split 导出的 `assets/templates/` 分开存放，互不混用。

## 1.5 启动器接管与多渠道启动契约

由于 Google Play Games on PC 分发渠道会对直起 `PetitPlanet.exe` 进行启动链校验并强制退出重拉启动器，`ok-pp` 采用前置任务接管机制：

1. `src/config.py` 中 `windows["start_exe"] = False`，关闭 `StartController` 直起客户端，并将 `LauncherTask` 注册在 `onetime_tasks` 首位；其 `enable_after_start` 根据捕获连接和窗口存活状态动态判断，仅未绑定时作为前置任务执行。
2. 全局配置 `launch_option`（「启动方式」）支持 **自动识别**、**Google Play 启动器**、**官方启动器**、**直接启动客户端** 四种模式。
3. 自动识别先匹配 Windows 卸载记录的产品、安装路径和渠道，避免多个客户端共用父目录时选错渠道。Google Play 渠道且协议已注册时使用 `googleplaygames://`，否则依次查找官方启动器和客户端。只读取启动器元数据，禁止解析游戏文件内容。
4. 已运行的游戏直接绑定，保留用户当前界面。启动器单独抓图，在一帧中优先判断「运行中」，再判断「更新」和「开始游戏」。本机通过 CEF 渲染子窗口投递，宿主控制子会话时由代理在目标会话内操作。绑定后校验首帧，再同步设备状态。新拉起的游戏按配置排入可取消的 `EnterGameTask`，由它等待大世界 HUD。
5. `can_start_unbound` 仅用于启动和关闭。单独关闭时不拉起游戏，进入游戏和普通业务任务仍需要绑定。正常关闭必须核验原进程退出，宿主控子会话则要求代理明确返回窗口消失。断连不代表退出。

## 1.6 与 `ok-manager` 等外部调度器兼容契约

`ok-pp` 原生兼容 `ok-manager` 的 `isOkScript: true` 调度规范：

- 任务类名、模块路径、注册顺序和配置键都可能被外部队列引用。直接运行 `python -m ok run_task DailyTask --config src.config:config` 时使用已安装的项目虚拟环境。
- 框架的单次队列忽略 `run()` 的布尔结果。`BasePPTask` 对当前已注册的单次任务把显式 `False` 转换为 `TaskDisabledException`，避免触发完成通知和可选的关闭游戏。触发任务、嵌套调用和独立 MCP 实例保留原语义。调度器仍需检查任务状态和目标画面。
- 支持 `calculate_pc_exe_path` 与 `resolve_launch_target` 自动发现客户端、启动器与发行渠道，无需用户手工填写本机硬编码路径。
- 当被 `ok-manager` 放入 Windows ChildSession 内部启动时，项目配置显式声明 Pynput。`ok-script 3.0.26` 的 `DeviceManager` 禁用嵌套 ChildSession，并临时选用 `WGC` + `PynputInteraction(keep_on_top=True)`。临时选择不覆盖用户在主桌面保存的 `configs/devices.json`。
