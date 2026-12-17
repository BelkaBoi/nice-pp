# AGENTS.md

本项目级规范对所有 AI Coding Agent 与人类贡献者生效。开始修改代码前须阅读本文件，并按任务场景加载对应 Skill 或文档。

## 1. 项目定位与安全红线

- **项目目标**：`ok-pp` 是基于 `ok-script` 的《星布谷地》（Petit Planet）Windows 桌面自动化脚本，支持 **ChildSession 隔离运行** 与 **普通桌面后台识别、必要动作置前**。
- **技术边界**：仅通过屏幕图像采集与 Windows 标准窗口/输入接口交互；**严禁**进程注入、Hook 游戏内存、读取或修改游戏文件、绕过反作弊或 UAC 安全控制。
- **安全与脱敏红线**：
  - 严禁将个人本机绝对路径（含用户名、个人盘符游戏安装目录）、游戏账号/UID、密码、MCP Bearer Token、Webhook 密钥提交到仓库或写入公开文档/日志示例。
  - 运行期生成的 `configs/`、`logs/`、`screenshots/`、`user_data/`、`cache/` 均已列入 `.gitignore`，严禁强制追踪。
  - 游戏路径必须通过 `src/core/game_locator.py`（环境变量、运行进程、UserAssist、注册表、启动器配置）动态发现，禁止硬编码本机路径。渠道识别只使用同一安装的 Windows 注册信息和协议注册状态，不解析客户端目录里的配置或清单。

## 2. 运行环境与标准命令

存在仓库虚拟环境时，一律直接使用 `.\.venv\Scripts\python.exe`，禁止退回全局 Python。Windows PowerShell 5.1 下勿使用 `&&`。

```powershell
# 完整检查，依次执行 Ruff、pytest、compileall 与 git diff --check
.\.venv\Scripts\python.exe scripts\check.py

# 单元测试（零真实副作用）
.\.venv\Scripts\python.exe -m pytest -q

# 语法与字节码校验（零外部依赖）
.\.venv\Scripts\python.exe -m compileall -q src tests start_mcp.py main.py main_debug.py

# 代码静态检查（若环境已安装 ruff，可按 pyproject.toml 校验）
.\.venv\Scripts\python.exe -m ruff check src tests start_mcp.py main.py main_debug.py

# 用户桌面 GUI（MCP 默认关闭，面向终端用户）
.\.venv\Scripts\python.exe main.py

# 调试 GUI（开启 debug 日志）
.\.venv\Scripts\python.exe main_debug.py

# 开发者 / AI Agent 专用 Headless MCP 服务（localhost + Bearer Token）
.\.venv\Scripts\python.exe start_mcp.py

# 实机操作，独立运行单个已注册任务。仅需任务成功后关闭游戏时才追加 -e
.\.venv\Scripts\python.exe -m ok run_task DailyTask --config src.config:config
```

## 3. ok-script 安装与持续跟进

当需要安装、配置、修复 `ok-script` 及其 Python 环境时，先读取 `https://raw.githubusercontent.com/ok-oldking/ok-script/master/docs/agent-setup.md` 或当前 `.venv` 内置的 `setup-env` Skill，再执行环境操作。使用本项目 `.venv` 并保持 `requirements.in` / `requirements.txt` 约束一致。

- 同步升级 `ok-script` 版本前，必须先读取 `.agents/skills/ok-pp-framework-sync/SKILL.md`。
- 不直接拷贝 `ok-script` 官方 Skill 原文到仓库；通过 `.agents/skills/ok-script-develop/SKILL.md` 动态定位已安装 `ok-script` 包自带的 Consumer Skills，确保规范随框架版本自动演进。

## 4. 按场景路由（Skill 与配套文档）

仅读取与当前任务相关的文档，避免无关上下文膨胀：

| 任务场景 | 必读入口 |
| --- | --- |
| 定位 `ok-script` 官方开发/模板/测试/重载 Skill | [.agents/skills/ok-script-develop/SKILL.md](.agents/skills/ok-script-develop/SKILL.md) |
| 开发、修改、调试或验证 `ok-pp` 业务任务 | [.agents/skills/ok-pp-task-dev/SKILL.md](.agents/skills/ok-pp-task-dev/SKILL.md) |
| 升级或同步上游 `ok-script` 框架版本 | [.agents/skills/ok-pp-framework-sync/SKILL.md](.agents/skills/ok-pp-framework-sync/SKILL.md) |
| 理解目录分层、模块边界与 `ok-manager` 兼容契约 | [docs/architecture.md](docs/architecture.md) |
| 排查或改造 ChildSession 与非 ChildSession 后台交互 | [docs/background-and-child-session.md](docs/background-and-child-session.md) |
| 使用 `ok-script` MCP、Skills、`ok-use` 实现 AI 自动化与实机验收 | [docs/ai-automation.md](docs/ai-automation.md) |

## 5. 三模式后台与交互铁律

`ok-pp` 必须同时兼容三种运行模式，模式判断统一调用 `src/runtime/mode.py` 的 `runtime_mode(executor)`。先判断当前进程是否在子会话内，再检查远程捕获和设备选择。切换期间即使旧的本地窗口还存在，选择远程设备后也禁止回落到宿主输入：

1. **宿主控 ChildSession 模式**：用户选择 `ChildSession` 捕获方式；`hwnd_window.is_child_session == True` 且宿主侧 `hwnd == 0`，所有抓图与输入经 `ChildSessionInteraction` 转发至子会话提权 Agent。
2. **ChildSession 内部运行模式**：`ok-pp` 本身运行于 ChildSession 中（如被 `ok-manager` 调度）；`ok-script` 自动禁用嵌套子会话并临时启用 `WGC` + `PynputInteraction(keep_on_top=True)`。
3. **非 ChildSession 普通桌面后台模式**：`WGC`（回退 `BitBlt_RenderFull`）后台截帧 + `PPInteraction`（后台窗口消息、`WH_MOUSE_LL` 租约保护、借光标位移累积回放、工作区安全裁剪、按动作能力自动置前的原始输入）。任务默认后台执行，不做用户忙闲检测、空闲等待或优先级让渡。

**强制约束**：
- 所有业务任务继承 `src.tasks.BasePPTask.BasePPTask`，禁止直接继承 `ok.BaseTask`。
- 任务内严禁直接调用 `win32gui` / `SetCursorPos` / `SendInput` / `pynput` 操控宿主机窗口；所有点击、按键、相对视角移动、置前、批量操作必须经 `BasePPTask` 提供的统一方法转发到当前 `interaction` / `hwnd`。
- 启停窗口和任务输入分层。启动前窗口枚举放在 `src/interaction/launcher_window.py`，关闭前的目标校验放在 `src/interaction/game_window.py`。宿主控制子会话时，启停只走该会话代理。单独关闭游戏不得隐式启动游戏。
- 只有全程依赖真实前台的任务才设置 `requires_foreground_input = True`，由统一入口在首帧前置前并在退出点还焦；普通任务不得在启动、截图、识别或等待阶段主动抢焦。仅由持有前台范围的任务负责归还焦点。
- 任何带超时的轮询或重试必须使用 `BasePPTask.loop()`（暂停感知，基于 `self.active_time()`）或 `self.wait_until()`，**严禁**裸写 `while time.monotonic() < deadline:` 或盲目 `time.sleep()` 死等。

## 6. 模板资产与配置契约

- **模板流水线（Split 推荐）**：
  - 完整 16:9 原始截图与源 `coco_annotations.json` 保留在 `ok_templates/`；
  - 使用 `ok.feature.FeatureSet.generate_templates` 导出独立裁剪 PNG 至 `assets/templates/`；
  - `src/config.py` 同时支持 `template_folder`（`assets/templates`）并向下兼容 `coco_feature_json`；
  - **严禁**手裁运行期 PNG、篡改导出文件名，或绕过 `FeatureSet` 自建 `cv2.matchTemplate` 注册表。
- **配置向后兼容**：
  - 持久化在 `configs/*.json` 的配置键属于用户数据。新增字段须给安全默认值；修改或废弃已有键名必须提供平滑迁移逻辑，避免静默丢失用户配置。
  - 任务类名、注册顺序、导入路径是外部调度契约。修改启动或队列时，用框架控制器覆盖已连接、未连接、关闭、取消和重复启动场景。
  - 实验性或不稳定的触发任务默认 `_enabled: False`。

## 7. 反屎山与工程质量约束

- **单一职责与最小边界**：按“独立变更原因”划分模块（核心发现、底层交互、任务编排、配置声明各司其职）。不为假想需求提前堆砌抽象层，也不把诊断脚本、临时 hack 塞进核心交互或任务逻辑。
- **控制流简洁**：优先使用守卫早返回（Guard Clauses）降低嵌套层级；`try/except` 收敛在系统/外部边界，不以异常作为常规控制流。
- **类型与编码**：Python 3.12 类型标注（`list[str]`、`X | Y`、`from __future__ import annotations`）；路径操作优先 `pathlib.Path`；遵循 `pyproject.toml` 的 `ruff` 规则（行宽 120）。
- **中文注释纪律**：
  - 公共模块、类、函数 docstring 与核心行内注释使用规范简体中文。
  - 注释只写 **为什么（设计意图、硬件/引擎边界、外部契约）**，不复述代码字面逻辑。
  - **严禁**把临时调试叙事、变更流水账（“某次测试改成某值”）或会话局部编号写入注释；此类信息归 Git commit 与验收报告。
- **测试纪律**：
  - 单元测试聚焦核心契约与真实故障回归，保证 **零真实副作用**（不触碰真实系统鼠标/键盘/游戏窗口/用户配置目录，所有 Win32 或文件系统交互用 mock 或 `tmp_path` 隔离）。
  - **严禁**编写无意义的源码文本扫描测试或只镜像字面量的脆弱测试。
  - 改完代码必须运行受影响测试及全量 `pytest` 与 `ruff check`；若无法实机验证，明确标注未验证范围，禁止假定通过。

## 8. AI 自动化协作与 Git 边界

- **工具分工**：游戏内观察/开发/热重载/任务回归优先使用 `ok-script` MCP（`start_mcp.py` / `python -m ok mcp`）；外部桌面流程（启动器操作、验证宿主机前台焦点未被抢占、验收 GUI 控件）按需调用 `ok-use`。
- **结果判定** 记录投递失败、目标窗口变化和业务结果。单次队列任务返回 `False` 时由基类阻止框架执行成功回调。触发任务可用 `False` 表示本次没有动作。对删除、提交和强退补反例测试，识别不清时停止，不允许凭固定坐标确认删除。
- **证据驱动**：API 返回 `True` 或任务退出码为 0 不等于游戏业务成功；实机验证必须核查截图、焦点状态与目标 UI 的实际变化。
- **Git 纪律**：`dev` 为日常开发分支，`main` 保持稳定发布基线；`git add` 须逐文件点名，禁止 `git add -A` 误卷入运行期产物；未经用户明确要求，不执行 `git push` 或破坏性 `git reset --hard`。
