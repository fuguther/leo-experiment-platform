# LEO 拥塞路由实验平台

读 [STATUS.md](STATUS.md) 查运行边界，[CONTRIBUTING.md](CONTRIBUTING.md) 查贡献流程，[AGENTS.md](AGENTS.md) 查维护与复核要求。

平台按世界/需求 → 合法可观测信息 → 路由动作 → 共享服务与响应 → 完整 cohort 结果 → 不可变证据运行。配对实验固定输入和场景，干预声明的因素，并记录通信、计算和等待代价。

| 入口 | 用途 |
|---|---|
| [cpp_core/](cpp_core/) 与 [leo_fast/](leo_fast/) | 现役 C++20 仿真、Python 接口、策略与编排。[C++20 体检与实验合同](cpp_core/EXPERIMENTS_V21.md) |
| [CODE/scripts/remote/](CODE/scripts/remote/) | 共享发布链。使用 `publish-release-remote.sh`、`run-release-remote.sh`、`pull-release-results-remote.sh` |
| [CODE/experiment_platform/](CODE/experiment_platform/) 与 [ANALYSIS/](ANALYSIS/) | 实验契约、共享证据工具、独立分析和历史核验 |
| [CODE/leo_sim/](CODE/leo_sim/) | Python 仿真路径及相关兼容行为。适用范围以相应实验合同和源码为准 |
| [EXPERIMENTS/](EXPERIMENTS/) | 请求、契约与测试夹具。运行产物由对应 release 和 run 管理 |

```bash
python3 -B CODE/scripts/maintenance_check.py --repo .
python3 -m pytest -q
```

本机作轻量验证。VM 仿真与训练使用经授权的不可变 release，按各自回执复核。 `SOURCE-COMMIT.txt` 保存上游模拟器的固定 pin；平台 release 身份见其源码 commit 与 manifest。
