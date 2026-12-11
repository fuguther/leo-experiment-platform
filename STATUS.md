# 平台执行状态

- 主线以仓库实际 `main` 为准，现役 V2.6 源码使用 [C++20 内核](cpp_core/) 与 [Python 接口](leo_fast/)。V2.7 为隔离开发和探索批次。核对 GitHub ref 或 VM `CURRENT.json` 时以实时查询及 `verify-current` 为准。
- 当前 T1 release runner 支持 `diagnostic` 和 `development`。Canonical `formal` 路径尚未迁移到 T1 release，保持阻断。历史复现需核验旧 release 并显式选择 `--allow-historical-release`。
- 旧 Python 仿真在截止边界、测量窗与时间归因方面的审计随[历史状态](https://github.com/fuguther/leo-experiment-platform/blob/3826ab388ef772eed97fb366639f77f2d917d8ea/STATUS.md)保留。适用性以运行的绑定版本核验。

[执行规则](AGENTS.md) · [贡献流程](CONTRIBUTING.md)
