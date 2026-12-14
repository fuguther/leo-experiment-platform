# 平台执行状态

- 主线以仓库实际 `main` 为准，现役仿真器使用 [C++20 内核](cpp_core/) 与 [Python 接口](leo_fast/)，统一基准与两阶段 CPU-only 调度池见 `configs/benchmark.json`、`leo_fast/design.py`、`leo_fast/pool.py`。
- 所有新训练、验证、评估与测试强制 CPU-only（`device=cpu`）；实时三端状态与 VM 活动发布以工作区 `_ops/tools/live_state.py` 及 `verify-current` 实查为准，不再在此文档手抄临时批号或版本号。
- 历史 Python 仿真审计记录随[历史状态](https://github.com/fuguther/leo-experiment-platform/blob/3826ab388ef772eed97fb366639f77f2d917d8ea/STATUS.md)保留；历史复现需核验对应不可变 release。

[执行规则](AGENTS.md) · [贡献流程](CONTRIBUTING.md)
