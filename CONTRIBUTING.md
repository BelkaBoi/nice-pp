# 贡献指南

感谢帮助改进 nice-pp（ok-pp 的英文优先国际服分支）。问题与建议请通过 [GitHub Issues](https://github.com/BelkaBoi/nice-pp/issues) 提交；开始开发前请阅读 [AGENTS.md](AGENTS.md)，其中的安全边界、三模式交互与测试规范同样适用于贡献者。

## 开发环境

使用 Windows 与 Python 3.12。基础安装命令见 [README](README.md#quick-start)，已有虚拟环境时始终使用 `.\.venv\Scripts\python.exe`。

安装、配置或修复 ok-script 环境前，先按 [官方 Skill 动态发现入口](.agents/skills/ok-script-develop/SKILL.md) 定位当前安装版本的 `setup-env`。没有可用安装时，先读[上游环境指南](https://raw.githubusercontent.com/ok-oldking/ok-script/master/docs/agent-setup.md)。统一检查还需要 pytest 与 Ruff；当前 CI 使用 pytest 9.2.0、Ruff 0.17.6，不要为通过检查而擅自升级运行时依赖或重写锁文件。

## 修改范围

- 日常开发以 `dev` 为基线，`main` 保持稳定发布基线。提交前先查看已有差异，避免覆盖他人未提交修改。
- 业务任务继承 `BasePPTask`，输入与有超时的等待通过统一接口执行；模板使用 FeatureSet Split 流水线。具体流程见[任务开发 Skill](.agents/skills/ok-pp-task-dev/SKILL.md)。
- 升级 ok-script 前先读[框架同步 Skill](.agents/skills/ok-pp-framework-sync/SKILL.md)。依赖、锁文件和持久化配置键的变化需要单独说明并遵循项目确认约束。
- 文档描述应区分“已有实现”和“实机验证”。历史验收归入 [docs/records/](docs/records/README.md)，不把一次成功扩大为所有任务或地形均通过。
- 不提交账号、UID、本机绝对路径、令牌及运行期目录；不修改游戏文件、不读游戏内存、不注入进程。

## 验证与提交

在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe scripts\check.py
```

此命令依次执行 Ruff 版本检查、全仓 Ruff、全量 pytest、compileall 和 `git diff --check`，任一步失败即停止，不安装包或自动修复代码。单元测试必须隔离真实键鼠、窗口和用户配置；业务变更还需按 [AI 自动化指南](docs/ai-automation.md) 记录适用模式、实际画面变化与未验证范围。

修改文档时检查相对链接、标题锚点与文档状态是否一致。提交前复核 `git diff`，逐文件 `git add <文件>`。Pull Request 请写清问题、改后行为、真实执行的验证命令和限制；不将日志中的令牌或个人路径直接粘贴到描述中。

## 首版发布说明准备

发布说明可基于 [.github/RELEASE_TEMPLATE.md](.github/RELEASE_TEMPLATE.md) 填写，版本号、下载地址、测试结果与已知问题均以实际产物为准。模板本身不会创建发布或上传文件；发版前还需验证对应安装产物、升级路径与所承诺的实机场景。
