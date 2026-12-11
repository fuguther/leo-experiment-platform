# leo-experiment-platform 执行状态入口

- 源码版本查询实际工作树和目标 GitHub ref。VM 部署版本读取 `CURRENT.json` 并用发布协议的 `verify-current` 核验。
- T1 不可变 release 的远程 runner 当前支持 `diagnostic` 和 `development`。canonical `formal` 入口尚未迁移到 T1 release，处于阻断状态。具体运行的科学证据范围依据该次配置、运行回执和复算结果确定。
- C++20 仿真、Python 接口及学习策略的目录入口见 [README.md](README.md)，发布、执行、回传及独立审阅规则见 [AGENTS.md](AGENTS.md)。
