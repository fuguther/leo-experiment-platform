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

## 成对实验的参数入口

[历史防环示例](leo_fast/tests/recent_node_exclusion.json) 是轻量诊断设计。研究变量用真实字段路径表示，路径以外的参数固定。每个数组首项必须等于基线，后续项为备选值。种子在每组重复。示例不提供性能结论或正式基准。

在包含该实现的干净平台仓库中，用 CPU 包装器执行以下命令。输出路径必须尚不存在，验证时使用同一份原始设计和源码提交。

```bash
python3 -B "$CPU_ONLY" -- python3 -B -m leo_fast.design leo_fast/tests/recent_node_exclusion.json "$OUTPUT" --commit "$(git rev-parse HEAD)"
python3 -B "$CPU_ONLY" -- python3 -B -m leo_fast.design leo_fast/tests/recent_node_exclusion.json "$OUTPUT" --commit "$(git rev-parse HEAD)" --verify
```

`CPU_ONLY` 指向工作区的 CPU 包装脚本。编译器生成设计原件、含场景默认参数和因素映射的清单、每项任务的独立计划。实际合并拓扑和场景后的配置记录在回执的 `effective_config`，并按轮次和评估格保留。提交参数是来源声明，执行器另行核对源码和运行环境。清单校验只证明文件与给定设计一致。

| 研究动作 | 配置方法 |
|---|---|
| 逐一增加或移除模块 | `one_at_a_time`，将基线设为关闭或开启 |
| 两个因素的交互 | `factorial`，取备选值笛卡尔积 |
| 控制周期敏感性 | 先在固定参数中给出 `config_overrides.control.interval_s`，再把该路径列为因素。外部场景保留自己的控制周期 |
| 动态特征、邻边聚合、故障奖励 | 分别改变 `learning.model.edge_use_slack_and_slope`、`learning.model.edge_sibling_context`、`learning.edge_outage_aware_reward`，均以 `config_overrides.` 为前缀 |

新实验使用 `edge_tree`、`ddqn_mlp` 等算法名。旧阶梯编号仅供兼容。逐包训练与流片评估的执行粒度分别记录，流片机制只能在支持它的评估场景中解释。比较之前还要核查实际输入、模块触发、训练种子配对、预算和选模边界。场景去重不能证明分布外泛化。包量估计仅是诊断上限检查。

运行前将整个输出目录送交工作区的批次准备工具，保留设计与清单并核对问题字段。单工作进程的成对训练完成后写入带校验和的训练状态及独立评估格。恢复会验证输入、源码、模型文件和格记录，校验失败时停止。训练中途没有轮次级恢复。批次启动仍受发布、资源准入和 CPU 规则约束。

### EdgeRoute++ 消融

以下参数相对于作业的 `config_overrides`。默认均沿用原策略。

- `learning.model.edge_sibling_mode` 支持 `none`（默认）、`mean` 和 `best`。旧的 `edge_sibling_context=true` 对应 `mean`。`best` 自动启用 slack 和斜率，每边 40 维，第 16、17 列（从零计数）是相对最优时延和队列差。
- `learning.model.edge_prior_gating=true` 让门控头缩放 `edge_kl_alpha`。门控头用回放动作的 TD 优势加权更新，门控损失不回传到编码器。检查 `mean_prior_gate` 和 KL 诊断。
- `dead_end_crankback_ttl_s` 从 0 调到 0.4 可启用回弹。每星 `dead_end_crankback_capacity` 默认 128。仅当存在严格接近目标的几何邻边，且它们全部断连或已被下游标记时通知上一跳。查看 `module_activity.dead_end_crankback_triggers`。对数先验直接扣除线性衰减的代价（`dead_end_prior_penalty` 默认 3），不重新归一化，因此 KL 诊断包含这部分代价。门控和回弹要影响选路，原有 `edge_kl_alpha` 须为正。
- `learning.edge_switch_detour_weight` 从 0 调到 0.06 可增加切路成本。时延差达到 `learning.edge_switch_detour_norm_s`（默认 0.02 秒）时收满额。
- 计划顶层可用 `validation_cases: [N1_288_normal, F1_S6_regional_damage, D1_S9_hotspot_shift]`。以 `steady_delivery_rate` 最大化时可在 `validation_limits` 同时指定 `p99_delay_s` 和 `reordering_rate` 上限。各场景都满足限制后按三场景等权均值选点。选模用过的场景不能再作为独立测试。

### 训练侧特权全局 Critic（不对称 CTDE）

`learning.privileged_critic=true` 开启可选的不对称 CTDE 训练，默认关闭。它只作用于 `edge_tree`、`shared` scope、正 `edge_kl_alpha` 且未启用 `edge_prior_gating` 的配置，并要求 `learning.mode` 为 `train` 或与其对应的 `frozen` 部署配置。

- 回放池额外记录每个决策时刻的全局特权快照：每颗星 4 条 ISL 的归一化队列占用与可用标志、到目的地的下游路径时延图（沿用 `learning.edge_outage_aware_reward` 选择的延迟来源）、当前转发星 one-hot、跳数进度与队列驻留。仅训练时由 C++ 内核算入。
- 训练侧 Critic 是独立的两隐藏层 MLP（`learning.privileged_critic_hidden`，默认 128；学习率 `learning.privileged_critic_lr`，默认 `1e-3`），输入全局特权快照，输出五个动作的 Q 值。它按与局部网络相同的 KL-soft TD 目标训练，并维护自己的目标网络。
- Actor 仍是只读局部 `edge_tree` 观测的 `EdgeTreeQNetwork`。其训练目标改为最小化对 Critic 特权软策略的交叉熵；Critic 的 softmax 温度沿用 `edge_kl_alpha` 与局部 log prior。部署与推理不调用 Critic，只导出 Actor。
- 检查点额外保存 Critic 在线权重、目标权重和优化器状态；加载训练检查点续训时三者必须齐全，冻结评估配置可加载同一检查点并只使用 Actor。

性能须在固定预算、种子与场景下与默认 `PyTorchDDQNTrainer` 对照后才能声明，不要仅凭开关或单个种子判断。

## 统一 CPU 实验

[对照设计](configs/routing_comparison.json) 是单种子、两轮训练的诊断样例。它声明解析路由、DDQN-MLP 和边打分网络的单因素对照。调整预算、种子或模块参数时改设计文件。由 `python -m leo_fast.design DESIGN TARGET --commit SHA` 编译，追加 `--verify` 可核验整目录。编译、登记、运行与测试均使用工作区的 CPU 包装器。

[基准清单](configs/benchmark.json) 定义 22 个独立输入。14 个主场景计入主均值，2 个外推场景和 3 组边界对照单列，昼夜组复用全球高压 UTC14。全套不参与训练或选模。控制周期对照只改变更新间隔，不能据此声称已测量信息年龄。使用真实轨道时，运行端用 `LEO_TLE_PATH` 指向摘要匹配的星历。时间窗、负载和统计分组以清单为准。

`execution.priority` 数字越小越优先。固定的训练和验证闭环生成权重，池按输入、权重摘要、阶段和种子恢复独立评估格，最后核验完整性。阶段与最终回执中的历史检查点字段保留兼容性。跨实验比较应查展开的参数、输入摘要和实际激活计数，不能只看配置开关或目录名。开发通道结果只供诊断。
