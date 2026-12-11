# 实验编译与执行边界

> 适用范围：Python 侧 V2 请求编译与历史 formal 工件核验。C++20 的当前验证见[平台实验合同](../../cpp_core/EXPERIMENTS_V21.md)。

`python3 -m CODE.leo_sim experiment compile` 编译紧凑 V2 请求。字段和约束以 `CODE/leo_sim/governance.py` 为准。编译输出包括每个 run 的配置和哈希、计划 manifest、分析请求和生成的 RUNBOOK。实例和输出放在实验任务目录。

单因子对照共用场景、配置和信息预算，只改变声明的因素。探索性组合报告全部差异；训练、评估和部署使用的信息分别记录。全局信息 oracle 作为上界。

编译产物与生成的 RUNBOOK 只用于设计审阅。当前 canonical formal 执行入口见 [平台状态](../../STATUS.md)。诊断、开发运行与回传见 [平台操作规则](../../AGENTS.md)。

历史 formal 工件按其绑定版本的 [运行产物合同](../../EXPERIMENTS/contracts/run-artifact-contract.md) 核验。准入依据包括授权身份、自然结束、守恒、产物与回执校验。
