# 1. AI 自动化与开发闭环指南（Skills + MCP + ok-use）

本文档说明 AI Coding Agent 如何在 `ok-pp` 中协同调用 **Skills**、**`ok-script` MCP Server** 与 **`ok-use` MCP**，实现游戏客户端自动发现启动、后台抓图、任务迭代、热重载与端到端实机验证。

## 1.1 工具分工边界

为避免职责重叠和脆弱的桌面宏脚本，三类能力严格分工：

| 能力层 | 适用职责 | 禁止用法 |
| --- | --- | --- |
| **Skills（`.agents/skills/` + `ok-script` 内置）** | 约定架构规范、任务写法、模板 Split 管线、框架升级 SOP | 不重复复制 `ok-script` 源码说明，直接用 `ok-script-develop` 动态读取 |
| **`ok-script` MCP（`start_mcp.py`）** | 游戏内 WGC 后台截帧（`screenshot`）、发现任务（`list_tasks`）、热重载（`reload_tasks`）、交互/识别探针（`run_code`）、带复位/验收的任务试跑（`run_task`）、优雅退出（`exit_process`） | 不用作外部桌面 UI（如官方启动器、Qt GUI 控件树）的通用点击工具 |
| **`ok-use`（MCP / Python Client）** | 外部 Windows 桌面观测与验收：检查系统权限/窗口 Z 序、操作启动器、核验 `ok-pp` 后台运行期间未抢占宿主机前台焦点与光标、验收 Qt GUI 控件 | 不替代 `ok-script` 内置识别与任务输入作为长期游戏脚本 |

## 1.2 启动与发现 `ok-pp` Headless MCP Server

1. **启动服务**（在仓库根目录使用项目 `.venv`）：

```powershell
.\.venv\Scripts\python.exe start_mcp.py
```

可选参数：`--port 8765`（默认，端口被占用时自动递增）、`--port 0`（自动分配空闲端口）。

2. **安全发现连接信息**（切勿假设固定端口，且**严禁将 Token 打印到公开日志或提交到仓库**）：

```python
from ok.core.mcp_server import discover_mcp_servers

servers = discover_mcp_servers()
server = servers[0]
url = server["url"]
headers = {"Authorization": f"Bearer {server['token']}"}
```

3. **与用户 GUI 互斥**：启动 `main.py` GUI 时，`ok-script` 会自动替换同项目已登记的控制台 MCP 实例；完成自动化调试后，通过 `exit_process(reason="...")` 优雅关闭 MCP 进程，确认 PID 退出后再启动 GUI。

## 1.3 游戏客户端自动发现与启动

`src/core/game_locator.py` 提供无硬编码路径的动态发现逻辑，供 `src/config.py` 的 `windows.calculate_pc_exe_path` 与 AI 自动化脚本共用，按以下优先级定位 `PetitPlanet.exe`：

1. 环境变量 `OK_PP_GAME_EXE`（指向存在的 `PetitPlanet.exe` 或所在目录）
2. 当前运行中的游戏进程路径（`running_path`）
3. Windows 注册表 `UserAssist` 最近运行记录
4. Windows 卸载注册表与 HoYoPlay / `PetitPlanet Launcher` 注册表项
5. `%LOCALAPPDATA%\PetitPlanet Launcher\config.ini` 中的 `Download.gameDir`

这里的配置属于启动器。渠道通过 Windows 中该产品对应安装的卸载记录与协议注册状态判断，不打开游戏目录中的客户端配置或清单。实机验收时先核对模式和已选渠道，禁止在公共日志中输出完整路径或账号信息。

在脚本或测试验收中可调用以下接口。

```python
from src.core.game_locator import calculate_pc_exe_path

exe_path = calculate_pc_exe_path(None)
```

项目已关闭 `StartController` 直起客户端。游戏未启动时，由 `LauncherTask` 根据渠道经协议或启动器拉起，并等待游戏窗口稳定后绑定；新启动游戏的进游等待由 `EnterGameTask` 承接。Google Play 渠道应保留启动器链路，不能将定位到的 `PetitPlanet.exe` 当成通用直起入口，详见[启动契约](architecture.md#15-启动器接管与多渠道启动契约)。

## 1.4 推荐 AI 迭代与实机验收闭环

1. **离线快验先行**：
   - 改动代码后先跑 `.\.venv\Scripts\python.exe -m pytest -q` 与 `.\.venv\Scripts\python.exe -m ruff check src tests`，确保零语法/契约回归。
2. **原地编辑 + MCP 热重载**：
   - 修改已注册任务文件（`src/tasks/*.py`）后，调用 MCP `reload_tasks(task_ids=[...])` 并轮询 `get_run_status` 直至 `succeeded`。
   - 修改 `src/config.py`、`src/interaction/`、`src/core/` 等共享模块后，调用 `exit_process` 重启 `start_mcp.py`。
3. **双视角实机后台验收**：
   - 利用 `ok-use` 的 `list_windows` / `get_status` 记录动作前、动作期间和动作后的前台窗口与光标。普通桌面后台抓图可在游戏被遮挡时验证；原始按键、视角和 Alt 点击包含临时借焦，应核验动作完成后的归还，不能声称全程无切焦。
   - 调用 `ok-script` MCP 的 `screenshot()` 保存观察图，读取图片确认 WGC 截帧清晰完整（非黑屏/非旧帧）。
   - 调用 `run_code` 或薄包装 `run_task` harness 验证点击、滚轮、拖拽、按键与 `BasePPTask` 能力；动作前后核对：① 游戏画面确实发生预期变化；② `ok-use` 观测到的宿主机前台窗口未被永久抢占、物理光标恢复正常。
4. **安全收尾**：
   - 临时探索脚本与临时截图写入会话 scratch 目录，不留存在 `ok-pp` 工作区；
   - 验收结束后优雅退出 MCP Server（`exit_process`）与测试拉起的临时窗口；
   - 提交前执行脱敏复核，确认无个人路径、UID、Token 或运行时产物混入 diff。
