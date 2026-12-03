# C++20 / PyTorch 平台 v2 实证记录

本文只记录绑定 exact source commit、可复核回执与原始输出的实测结果。设计、预期或尚未运行的项目不写成实验结果。

## M4 · 场景库、原生探针与实验调度闭环

### 代码与证据身份

- M4 最终验证代码基线：`32bf9bf894b7786a4fac7ac87bf5b1b8247c6b9a`。
- 前置实现提交：`67041c2b7c264f038073d858b80d33bfad797cfe`、`68dcfc1ca25a35f6c27d91647b41cf0a1a0d45b3`。
- VM 隔离目录：`/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m4-final.32bf9bf`。
- 候选源码清单 SHA-256：`9806197814dbcc568c5d0b4dbc3fa9429ae838673c37fb2579d041dc2f663ddd`。
- VM 生成的 source manifest SHA-256：`d27e7bdf9ec4a9c66438619fcdfc89f9129caeae375c1124599093e27bc2fb6c`。
- Release `_leo_core` SHA-256：`a51350a43215affe436aa4108cc3eb604a2be20bd811de1490dc285564925979`。
- 正式指针 `/data/论文/leo-t1-wt/CURRENT.json` 在全部运行前后 SHA-256 均为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`，未修改。

### Linux 门禁

| 模式 | CTest | Python pytest | 内存/未定义行为检查 | 退出 |
| --- | ---: | ---: | --- | ---: |
| Release | 5/5 | 198/198 | 当前 Release 扩展显式加载并校验路径 | 0 |
| Debug ASan/UBSan | 5/5 | 198/198 | 原生 CTest 与独立 `_leo_core` 生命周期使用无抑制 `detect_leaks=1`；完整 Python 使用 `detect_leaks=0` | 0 |

原始日志为同目录的 `release.log`、`sanitize.log`、`release.exit` 和 `sanitize.exit`。Release pytest 用时 33.66 秒，Debug pytest 用时 106.56 秒。Python 两个第三方 SGP4 用例仅有 NumPy 弃用警告，没有被计为失败或屏蔽。

### S8 原生轨迹与 Linux TCP 抽检边界

`S8_tcp_corridor_replay` 在 66 星、4 秒、2 个探测流上生成 53,360 行原生探针记录：

| 指标 | 实测 |
| --- | ---: |
| 发出包 | 53,360 |
| `delivered` | 33,083 |
| `access_queue_full` | 19,861 |
| 收口 `in_system_at_stop` | 416 |
| 重排序行 | 102 |
| 包 / 比特守恒差 | 0 / 0 |

CSV SHA-256 为 `970bd81cf92a7d0967ab084f83ec8bae30cab33589ac87372192bf14e4af8bff`，原生 JSON SHA-256 为 `051a4c856123e84a1d738c704ad77fe1bb81256d3df86eacd0fe127474795d50`。CSV 与 JSON 均被回载并与原始 evidence rows 逐行相等；drop 行保持 `one_way_delay_s = null`。

VM 当前用户不是 root，且没有 `CAP_NET_ADMIN`。因此真实 `netns + veth + tc netem + CUBIC/BBR` 回放**没有执行**：`tcp-replay.json` 状态为 `skipped`，原因为 `permission_denied_root_required`，`tcp_measurement_claimed=false`。该限制不是 TCP 性能结果，也没有用模拟输出替代真实测量。

### 1,584 星代表矩阵调度冒烟

16 进程运行 40 个 1,584 星 analytic 作业，覆盖 S1、S2（drop-tail / head-drop+ECN）、S4（periodic / threshold-VoI）、S5（grid / brick）和 S6 regional damage，每个场景覆盖 5 个在线路由臂。全部作业 `success`，每个回执都通过 runner 的双守恒门禁。

| 指标 | 实测 |
| --- | ---: |
| 作业数 | 40 |
| 失败 | 0 |
| 并行墙钟 | 105.918348789 s |
| 各 worker 墙钟之和 | 1,108.047142867 s |
| 有效并行度 | 10.461× |
| 调度吞吐 | 22.659 jobs/min |
| 回执守恒失败 | 0 |

该批作业统一使用 3 秒仿真和 0.5 秒 warmup，目的是验证 1,584 星场景编译、多进程调度、provenance、重入和汇总链路。S1、S4、S5、S6 的 3 秒窗口不足以交付大部分包，因此**不能把这些投递结果解释为路由优劣或因果消融**。真实科研比较必须使用 M5 的 60 秒窗口和 held-out seeds。

### 场景能力边界

| 场景 | 已实现 | 明确限制 |
| --- | --- | --- |
| S1 | Top-50 城市、引力权重、昼夜潮汐、跨洋走廊、100/200 Mbps 与 BDP 缓存 | 人口值是场景近似权重，不是权威人口统计 |
| S2 | 严格 20% 大象流 / 80% 小鼠流、Pareto on-off、0.5×/1× BDP、drop-tail/head-drop+ECN 成对输入 | 行为结论必须来自 M5 的过载长窗口 |
| S3 | `bottleneck=isl_only` / `gsl_coupled` 严格 API、GSL 目标 Cell 与 3–5× 区域涌入 | C++ 当前没有共享网关聚合队列；`gsl_coupled` 明确标记 `not_a_real_aggregate_bottleneck=true`，不能作为真实 GSL 聚合瓶颈结论 |
| S4 | 5 个控制周期 × periodic/threshold-VoI 的 10 臂 | 需要长窗口统计 AoI 与重排，配置矩阵本身不构成机制结论 |
| S5 | 87° 可达极区 shell、15 秒同步 tick、80 ms 黑障、grid/brick | 当前公开 summary 不暴露实际 access peer 与逐包黑障暴露；metadata 明确 `exact_access_peer_verified=false`、`per_packet_blackout_impact_verified=false` |
| S6 | 随机故障与区域连片毁伤、外部 topology 边严格校验、15% 区域目标 | tier3 grid/brick 若共享同一外部 topology，明确拒绝伪对照 |
| S7 | `proc_delay_s` × packet/flowlet × jitter 的 20 臂 | 结果需在 M5 长窗口估计处理等待与重排 |
| S8 | 原生 packet probe、CSV/JSON、严格回载、drop/reorder 语义、Linux harness | VM 无网络管理权限，真实 TCP 只能记录 skipped |

### 实验调度器证据边界

- receipt 的 `integrity_hash` 是无密钥校验和，只用于发现非故意损坏，**不是认证、签名或抗恶意改写机制**。
- source manifest 和 native build receipt 都是 `caller_attested_local_checksum_only_not_authentication`。它们校验调用者声明的本地字节和 binding，不证明二进制在可信环境中由该 commit 构建。
- `resume` 只支持完整 job 级恢复；训练中途断点不恢复，`resume_scope=job_level_only`、`intra_job_resume_supported=false`。
- 输出目录锁是 advisory `flock`，约束使用同一 runner 的并发进程，不是安全隔离边界。

## M5 · E1/E2/E3 系统化实证（tier1 完成；tier2 预算中止）

### 身份与执行边界

- E1 和修复前的 E2 尝试目录：VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/exp-v2-overnight/m5-split-32bf9bf`。长航程修复后的最终 tier1 E2 目录：VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m5-vis6.4523507`；该目录的 source manifest 绑定 `45235073c5a569a1a9a588158c8344df9ea9e389`。
- E3 兼容修复后的 exact source：`3fee6b73ca06787074cd6182ef3fc529b08b9fb5`，运行目录 `exp-v2-overnight/m5-e3-3fee6b7`；C++ binding 仍为 M4 的 `32bf9bf` 构建，SHA-256 `a51350a43215affe436aa4108cc3eb604a2be20bd811de1490dc285564925979`。
- E1/E2 使用 `seed=101..105`、`duration_s=60`、`warmup_s=10`、16 个 worker。S2 与 S7 的 packet size 显式设为 12,000 bits，以保留 60 秒全扫的可执行性；这使它们不是 S2 默认 1,200-bit、S7 默认 512-bit 的原始小包配置，报告中不混用。
- 分批计划把 E1 拆为 16 个机制格子，把 E2 拆为 9 个 scenario/tier 格子。每组独立 receipt/exit/wall-clock，避免一个超慢格子遮住其他组。
- 下表除特别标注外均为 5 个 held-out seed 的算术均值；每组的 per-seed 样本、标准差、Student-t 95% CI、missing 数和 worst 值均保留在同目录 `cohort_summary.json`/`.csv`，不是只保留均值。
- E1.3 沿用 S5 场景默认控制周期 `0.05 s`；E2 的九个最终格子显式使用 `control.interval_s=0.5`，LLB 则显式关闭控制面。两者不能混写为同一控制口径。
- 证据包的 `SOURCE-COMMIT.txt` 按仓库 README 是固定上游模拟器 pin，不是平台 release/source 身份；它不参与 `source-manifest.json`，也不被任何 receipt 当作平台 source commit。E1/旧 E2 回执仍绑定 `32bf9bf894b7786a4fac7ac87bf5b1b8247c6b9a`；长航程 E2 复跑将绑定 `45235073c5a569a1a9a588158c8344df9ea9e389` 并在 receipt 中核验。

### E1.1 · S2 丢弃策略对照（已完成）

全部 80 作业成功（4 policies × 4 online routing × 5 seeds），双守恒门禁全绿。四个 routing 臂在该配置下产生完全相同的聚合摘要，因此下表按 policy 汇总；不把四个 routing 当作“有差异但被平均掉”。

| Policy | Delivery | Filtered delay s | p99 delay s | CVaR s | Head-drop evictions | ECN marked rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| drop_tail, 1× BDP | 0.761786 | 0.0080715 | 0.0108057 | 0.0103684 | 0 | 0 |
| drop_tail, 0.5× BDP | 0.761786 | 0.0080715 | 0.0108057 | 0.0103684 | 0 | 0 |
| head_drop+ECN, 1× BDP | 0.761786 | 0.0080715 | 0.0108057 | 0.0103684 | 72,761.6 | 0.1253943 |
| head_drop+ECN, 0.5× BDP | 0.761786 | 0.0080715 | 0.0108057 | 0.0103684 | 72,844.6 | 0.1253943 |

head-drop 臂触发了驱逐和约 12.5% 的 ECN 标记，该输入下的稳态送达与时延相同。V2.1 复核发现，历史 drop-tail 的路由掩码会在 ISL 满队时屏蔽该端口，导致包留在星上等待。该表描述历史平台上两套行为的总体差异，无法隔离 ISL 队列丢弃策略的效应。新版本的成对实测见 [EXPERIMENTS_V21.md](EXPERIMENTS_V21.md)。

### E1.2 · AoI/控制触发扫描（已完成）

全部 200 作业成功（10 control arms × 4 routing × 5 seeds）。四个 routing 臂聚合摘要相同；AoI 与送达指标也相同，控制面开销只随触发器/间隔变化。

| Trigger / configured interval | Control overhead Mbps | Max AoI s | Steady delivery | Filtered delay |
| --- | ---: | ---: | ---: | --- |
| periodic / 2 ms | 210.5491 | 0.036084 | 0.084338 | +inf sentinel |
| periodic / 10 ms | 42.10963 | 0.036083 | 0.084338 | +inf sentinel |
| periodic / 50 ms | 8.421888 | 0.036083 | 0.084338 | +inf sentinel |
| periodic / 100 ms | 4.210944 | 0.036083 | 0.084338 | +inf sentinel |
| periodic / 250 ms | 1.684224 | 0.036082 | 0.084338 | +inf sentinel |
| threshold-VoI / any scanned interval | ≈0.84370–0.84378 | 0.036087 | 0.084338 | +inf sentinel |

`+inf` 是平台对“无可用 filtered delay 样本”的显式 sentinel，不是零延迟。该场景在高控制频率下出现大规模积压；threshold-VoI 显著降低控制开销（约 250 倍 relative to 2 ms periodic），但没有改善该输入下的稳态送达或 AoI。不能把控制开销下降单独写成性能提升。

### E1.3 · S5 拓扑与 15 秒同步切换（已完成）

最终 `grid_4isl` 批 40/40 成功，`brick_3isl` 修正批 35/35 成功；每格均为 seeds `101..105`（n=5）、60 秒、warmup 10 秒。最初 40-job brick 批因 LLB 需要 `grid_4isl` 而让 5 个 LLB 作业失败并退出 1；失败目录 `final-e1-3-brick_3isl` 保留不改，最终结果只引用 `final2-e1-3-brick_3isl`，其中 35 jobs 已排除 LLB。因此这里不能构造 LLB 的 grid/brick 配对结论。

| Topology | Arms included | Delivery | p99 delay s | CVaR delay s | Max utilization | Reordering |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| grid_4isl | shortest_hop / shortest_delay / flowlet_ecmp / composite_spf / elb / dbpr / brace | 0.127430 | 0.038690 | 0.037963 | 0.604714 | 0 |
| grid_4isl | llb | 0.165533 | 0.050413 | 0.048616 | 0.604714 | 0 |
| brick_3isl | 7 arms above, LLB excluded | 0.081576 | 0.023636 | 0.023483 | 0.604714 | 0 |

除 LLB 外的七个 grid 臂在全部关键聚合字段上完全相同，七个 brick 臂也完全相同；所有 `filtered_delay_s` 均为显式 `+inf` sentinel。共同七臂的 brick 批送达较低但 p99/CVaR 也较低，这是拓扑结构、路径集合和队列动态共同变化的描述性差异，不能解释为 brick 或某一 routing 的因果改进。原始回执与逐 seed 统计位于 `final-e1-3-grid_4isl/cohort_summary.json` 与 `final2-e1-3-brick_3isl/cohort_summary.json`。

### E1.4 · S7 星载算力与 flowlet（已完成）

为了在 60 秒、5-seed、全部 20 个 `proc_delay × granularity × jitter` 组合上完成扫描，S7 显式使用 2 Mbps 与 12,000-bit 包；这不同于 S7 默认 20 Mbps / 512-bit 配置。packet 分支 50 个作业全部成功。处理等待随配置显著上升：

| proc_delay | jitter | mean_proc_wait_s | goodput_bps | delivery | reordering |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 / 2.5 | 0 | 149,328 | 0.074748 | 0 |
| 50 µs | 1 / 2.5 | 0.0987 / 0.1733 | 149,328 | 0.074748 | 0 |
| 250 µs | 1 / 2.5 | 0.5128 / 0.9028 | 149,328 | 0.074748 | 0 |
| 1 ms | 1 / 2.5 | 1.7060 / 2.2932 | 149,328 | 0.074748 | 0 |
| 3 ms | 1 / 2.5 | 2.9435 / 3.6166 | 149,328 | 0.074748 | 0 |

flowlet 分支 50 个作业也全部成功，且在同一 2 Mbps 输入下平均处理等待降至：0 s→0，50 µs→0.000063 / 0.000111 s，250 µs→0.000322 / 0.000578 s，1 ms→0.001380 / 0.002357 s，3 ms→0.003937 / 0.006750 s（jitter 1 / 2.5）。相较 packet 分支，3 ms+jitter2.5 的 3.6166 s 处理等待降至 0.00675 s，约 536 倍；reordering 仍为 0。但两分支的 delivery 0.074748 与 goodput 149,328 bps 完全相同，说明当前瓶颈在上游接入容量，flowlet 的收益是抑制串行处理等待而不是提高该配置的吞吐。`filtered_delay_s` 仍为 `+inf` sentinel。

### E1.5 · 公平性与 DBPR 围栏（已完成）

每一格均为 5 seeds。tie-break `fixed/flow_hash/sida` 在 S1 shortest-delay 上的 delivery、p99、CVaR 和 max utilization 聚合值完全相同，分别为 `0.273574`、`0.063085 s`、`0.062773 s` 和 `0.999997`。DBPR `dbpr_rect_box=False/True` 在 S1 与 S6 上也分别完全同值；S1 delivery `0.273574`，S6 delivery `0.073922`。

结论：当前输入下未观察到 tie-break 或 DBPR 矩形框的因果差异；不能声称公平性或围栏有收益。保留失败/零效应结果，后续应改变负载或拓扑以触发可辨识差异。

### MCF · HiGHS 静态快照上限（已完成）

在 66 星、6 平面、550 km、53° 的显式 synthetic Walker 快照上，按 4 邻接互易拓扑生成 131 条无向边、262 条有向边，每条容量 100 Mbps；10 个 S1-like 走廊商品各 14 Mbps，合计 140 Mbps。

| 目标 | 状态 | 接受 demand | 未满足 demand | 最大链路利用率 |
| --- | --- | ---: | ---: | ---: |
| Max-Throughput | optimal | 140 Mbps | 0 Mbps | 0.70 |
| Min-MLU | optimal | 140 Mbps | 0 Mbps | 0.56 |

这是静态 aggregate ISL 快照的离线候选路径上限，不包含 GSL、队列、传播时延、动态切换或学习策略；不能当成 C++ 在线仿真的实测吞吐。

### E2 · 同信息在线基线矩阵（tier1 六组完成；tier2 预算中止）

最终 E2 使用 `45235073c5a569a1a9a588158c8344df9ea9e389` 的源码，运行目录为 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m5-vis6.4523507`。tier1 的 S1/S2/S3-isl/S3-gsl/S5/S6 六组共 `270/270` 个作业成功；每组 `9` 个在线臂 × seeds `101..105`（n=5）、60 秒、warmup 10 秒、16 workers。每个成功回执均通过 seal、`job_id`、source commit、`integrity.all_runs_conserved` 检查，所有 `packet_diff`/`bit_diff`/ingress diff 均为 `0`。S1/S3/S5/S6 显式使用 `control.vis_k=6`，S2 使用 `2`；LLB 均关闭控制面，`flowlet_ecmp` 均使用 flowlet granularity。

这里的 9 个 analytic arms 是 8 个非 Oracle 在线策略（shortest_hop/delay、flowlet_ecmp、composite_spf、elb、dbpr、brace、llb）加 Oracle，并非把四个学习型策略塞进 E2；学习型模型在 E3，MCF-LP 是离线静态上限。所有非 LLB 臂使用共同的 `control.interval_s=0.5`，因此该矩阵中的 `elb` 不是规格要求的 2–5 ms 调优 ELB，`brace` 的 20 ms 快层也没有单独扫参；这些结论只适用于本表的共同控制周期，不能冒充 tuned ELB/BRACE 上限。

| Tier / scenario | Arm group | Delivery | Filtered delay s | p99 s | CVaR s | Goodput Mbps | Max util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tier1 S1 | shortest_delay, composite_spf | 0.907285 | 0.056308 | 0.079043 | 0.078475 | 54.399 | 0.364014 |
| tier1 S1 | dbpr | 0.847624 | 0.037315 | 0.043245 | 0.042750 | 50.822 | 0.364014 |
| tier1 S1 | elb | 0.892927 | 0.057693 | 0.137075 | 0.201005 | 53.538 | 0.364014 |
| tier1 S1 | shortest_hop | 0.892927 | 0.057693 | 0.137075 | 0.201005 | 53.538 | 0.364014 |
| tier1 S1 | brace | 0.604758 | +inf | 0.079834 | 0.079328 | 36.260 | 0.364014 |
| tier1 S1 | flowlet_ecmp | 0.620792 | +inf | 0.153515 | 0.338828 | 37.232 | 0.364014 |
| tier1 S1 | llb | 0.628685 | +inf | 0.102359 | 0.082824 | 37.695 | 0.364014 |
| tier1 S1 | oracle | 0.931618 | 0.037202 | 0.077538 | 0.051458 | 55.858 | 0.364014 |
| tier1 S2 | shortest_hop, shortest_delay, flowlet_ecmp, composite_spf, elb, dbpr, brace | 0.760302 | 0.008065 | 0.010802 | 0.010354 | 17.647 | 0.029881 |
| tier1 S2 | llb | 0.772669 | 0.008065 | 0.038275 | 0.012164 | 17.934 | 0.029881 |
| tier1 S2 | oracle | 0.874412 | 0.008065 | 0.038162 | 0.024552 | 20.295 | 0.029881 |
| tier1 S3 isl_only | shortest_delay, composite_spf | 0.715536 | 0.066319 | 0.079551 | 0.079006 | 42.889 | 0.467723 |
| tier1 S3 isl_only | dbpr | 0.715460 | 0.066320 | 0.079553 | 0.079124 | 42.884 | 0.467995 |
| tier1 S3 isl_only | elb, shortest_hop | 0.715529 | 0.066992 | 0.082284 | 0.081205 | 42.888 | 0.467723 |
| tier1 S3 isl_only | flowlet_ecmp | 0.656460 | +inf | 0.107409 | 0.106859 | 39.356 | 0.324555 |
| tier1 S3 isl_only | brace | 0.344341 | +inf | 0.082363 | 0.081926 | 20.640 | 0.468445 |
| tier1 S3 isl_only | llb | 0.344350 | +inf | 0.080591 | 0.080317 | 20.640 | 0.468509 |
| tier1 S3 isl_only | oracle | 0.715536 | 0.066319 | 0.079551 | 0.079006 | 42.889 | 0.467909 |
| tier1 S3 gsl_coupled | all nine arms | 0.665805 | +inf | 0.010508 | 0.010725 | 39.929 | 0.485606 |
| tier1 S5 | shortest_delay, composite_spf | 0.902361 | 0.046894 | 0.053530 | 0.052900 | 90.197 | 0.738385 |
| tier1 S5 | dbpr | 0.901385 | 0.046905 | 0.053691 | 0.054528 | 90.099 | 0.737571 |
| tier1 S5 | elb, shortest_hop | 0.901423 | 0.090070 | 0.129494 | 0.120909 | 90.103 | 0.737599 |
| tier1 S5 | flowlet_ecmp | 0.901754 | 0.072940 | 0.114299 | 0.102839 | 90.136 | 0.737873 |
| tier1 S5 | brace | 0.163794 | +inf | 0.050413 | 0.048723 | 16.372 | 0.604714 |
| tier1 S5 | llb | 0.165533 | +inf | 0.050413 | 0.048616 | 16.546 | 0.604714 |
| tier1 S5 | oracle | 0.904100 | 0.046852 | 0.053529 | 0.052899 | 90.371 | 0.738385 |
| tier1 S6 | shortest_delay, composite_spf | 0.754840 | 0.067326 | 0.079110 | 0.078824 | 52.860 | 0.423571 |
| tier1 S6 | dbpr | 0.755324 | 0.037320 | 0.080885 | 0.056523 | 52.894 | 0.423571 |
| tier1 S6 | elb, shortest_hop | 0.754814 | 0.070363 | 0.082489 | 0.082306 | 52.859 | 0.423571 |
| tier1 S6 | flowlet_ecmp | 0.150962 | +inf | 0.049397 | 0.045284 | 10.572 | 0.423571 |
| tier1 S6 | brace | 0.754764 | 0.070657 | 0.082494 | 0.082308 | 52.855 | 0.423571 |
| tier1 S6 | llb | 0.791440 | 0.069663 | 0.102410 | 0.084889 | 55.423 | 0.423571 |
| tier1 S6 | oracle | 0.792013 | 0.037042 | 0.077777 | 0.061521 | 55.464 | 0.423587 |

表中的 `+inf` 表示 filtered-delay 缺少足够的低延迟样本。此表的 S3 `gsl_coupled` 来自 `4523507` 的单目的小区近似，各臂在主要聚合字段上相同。共享网关队列的实测见下文复核。S1/S5/S6 的结果显示，`elb`/`shortest_hop` 的高送达和高 p99/CVaR 可以同时出现；`dbpr` 在 S1/S6 的 filtered delay 和 CVaR 较低，数据口径为描述性均值。S2 的七个 control-dependent 臂在主要指标上相同。

tier1 六组的实际 group wall-clock 分别为 S1 `344.855 s`、S2 `51.742 s`、S3-isl `505.102 s`、S3-gsl `356.938 s`、S5 `620.315 s`、S6 `646.954 s`；worker wall-clock 之和与有效并行度保存在各目录 `*.wall-clock.txt` 和 receipt 中。它们证明 16-worker 链路可完成，不是性能上限声明。

tier2 的 60 秒 × 9 arms × 5 seeds 计划先启动 S1，在 **30 分 19 秒**后因预算中止，S5/S6 当时尚未启动。后续 1-seed、5 秒 S1 诊断在 **11 分 07 秒**后中止。两次退出时均未落盘逐作业回执。旧 runner 在整批返回后统一写入，空目录无法判断用户终止前已完成的作业数。中止目录保留，以后续逐作业回执为验收证据。

### E3 · A100 有界多 episode 训练 → 冻结评估 → OOD（已完成，非收敛主张）

12 个训练 job（4 模型 × 3 train seeds）全部生成 `success` 持续回执；每 job 固定 2 episodes、2 held-out validation seeds、5 held-out evaluation seeds，并在 S6 区域毁伤上做 5-seed OOD。初次批量汇总因把同一 eval seed 在不同 train seed 下误判为重复而失败；`637a337` 改为 `(train_seed, evaluation_seed)` 样本键后，从全部原始终端回执重建报告，未重跑或挑选训练结果。

| 模型 | 2 episodes 平均 job 墙钟 s | held-out best delivery | held-out best filtered delay s | held-out best CVaR s | OOD best delivery | OOD best CVaR s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDQN-MLP | 93.330 | 0.988884 | 0.021852 | 0.022929 | 0.540142 | 0.077854 |
| DDQN-GAT | 331.617 | 0.988950 | 0.021585 | 0.022970 | 0.176376 | 0.078172 |
| Residual-BP | 90.565 | 0.988699 | 0.022290 | 0.023347 | 0.540137 | 0.083650 |
| PRIMAL-CVaR | 205.072 | 0.984311 | 0.024866 | 0.046575 | 0.380399 | 0.099822 |

held-out 与 OOD 每组均为 `n=15`（3 train seeds × 5 eval seeds），`missing=0`。OOD 的 `filtered_delay_s` 在四模型均无可定义样本并保留 `+inf` sentinel。`best` 与 `last` 的 OOD delivery 差异值得保留：MLP `0.540142 → 0.176170`，Residual-BP `0.540137 → 0.358995`，GAT 约 `0.176 → 0.164`，PRIMAL `0.380399 → 0.375757`；因此不能只看 best checkpoint。

训练稳定性边界：

- DDQN-MLP 的 episode 平均 `q_loss` 从 2.236 升到 8.082，三 seed 全体触发 validation plateau；
- DDQN-GAT 的 `q_loss` 从 0.770 降到 0.639，validation delivery 从 0.987882 升到 0.989697；
- Residual-BP 的 `q_loss` 从 0.596 升到 1.366，validation 分数在 episodes 间不变；
- PRIMAL-CVaR 的 entropy 从 0.29994 塌缩到 0.0000926，`lambda` 始终为 0，末 episode 有一个 seed 的 `cvar_est=-0.02544`。

这些结果只覆盖 2 个 episode，所有模型都未达到“收敛”证据标准；不能据此宣称 PRIMAL-CVaR/Residual-BP 优于 DDQN，也不能宣称 OOD 护栏成立。实际观察甚至表明 OOD 上 Residual-BP 的 mean CVaR 高于 plain DDQN-MLP。

### M5 完成边界与恢复点

- E1.3 已完成：grid 40/40、修正后 brick 35/35 成功；旧 brick 初版的 5 个 LLB 拓扑错误已保留，但最终只使用 `final2-e1-3-brick_3isl`。brick 不包含 LLB，不能伪造 8 臂配对。
- E2 tier1 已完成 270/270。历史 tier2 的 S1 批次在 30 分 19 秒后预算中止，S5/S6 当时未启动。续跑以绑定新源码的逐作业回执为准。
- E3 已完成 12/12 成功训练回执；`637a337` 修复 cohort 聚合后从原始终端回执重建报告，但只有 2 episodes，不构成收敛或强机制优势证明。
- E4 Linux TCP 已由 S8 权限检查确认无法执行，仅保留轨迹验证和 skipped 回执。VM 用户不是 root 且没有 `CAP_NET_ADMIN`，没有伪造 Goodput、重传率或 FCT。
- M5 最终源码门禁在 `4523507` 上为 Release `5/5 + 205/205`、Debug ASan/UBSan `5/5 + 205/205`，原生无抑制 LSan 与独立 `_leo_core` 生命周期退出 0；完整 Python 使用 `detect_leaks=0`。Mac 为 Release/Debug CTest `5/5`、`193 passed, 12 skipped`。

## 2026-12-03 · 接手复核与修复后诊断

- 逐份复核了历史 E1 的 490 个成功回执和 E2 tier1 的 270 个成功回执。校验回执、作业身份、包数、比特数和 ingress 守恒。E2 六组逐一对照 9 个策略 × 5 个 seed 的计划，精确源码均为 `45235073c5a569a1a9a588158c8344df9ea9e389`。S8 的 53,360 行轨迹 CSV/JSON 哈希与原回执一致，真实 TCP 回放状态仍为 `skipped/permission_denied_root_required`。
- `fd73236f961c400e09f91bb874d98ffd18dcc177` 增加 S3 原生共享网关。Singapore、Bangkok 和 Manila 的物理下行接入同一条 100 Mbps 地面出口 FIFO，等待缓存 2,000,000 bit。节点决策继续依据既有本地信息，网关排队发生在下行传播结束后。原 S3 表保留 `4523507` 的口径。
- S3 新场景使用 seed 101、66 星、15 秒和 135,325 个包，输入 SHA-256 为 `5b059650b8ce9cfda99b7a9c067d1caafdacb7d441d2e9e3ad354aaf03346943`。仅切换共享队列，投递包数由 86,480 降至 73,149，`access_queue_full` 从 11,518 升到 24,849，p99 从 30.278 ms 升到 50.169 ms，两臂守恒差均为 0/0。原始记录见 VM `v2-coordinator-audit.fd73236.dGkG1Ouj/s3-shared-gateway.log`。
- 历史 E3 的 12 个终态回执均存在，两轮验证都曾使用同一个可覆盖路径。修复后每轮保存独立的验证 checkpoint，并在恢复时验证该轮文件与每条验证数据的哈希。
- A100 复跑 PRIMAL-CVaR 的训练 seed 11，沿用 2 episodes、2 个验证 seed、5 个 held-out seed 和 5 个 S6 OOD seed。第二轮平均熵由 0.00002586 升到 0.591953，平均温度由 0.032365 升到 2.227789。两套运行的对偶乘子均保持 0，修复版在两个独立验证文件上完成回载，最终冻结评估更新次数为 0。该结果验证温度更新与证据保存，收敛和跨种子策略收益待长训验证。原始回执见 VM `v2-coordinator-audit.fd73236.dGkG1Ouj/primal-e3-audit/receipts/`。
- 使用该 PRIMAL 最优 checkpoint，在同一个 held-out seed 301 上做三臂冻结探针。逐包零推理、逐包 1 ms、流片 1 ms 的稳态投递率依次为 0.452582、0、0.988395，平均处理等待依次为 0、94.227 ms、1.000 ms。三臂输入哈希相同，守恒差 0/0，优化 0 次。此探针使用 20 ms 流片间隔和 2.5 秒评估窗口，原始记录为 `v2-coordinator-audit.fd73236.dGkG1Ouj/primal-compute.log`。
- 在 `00a3606ed7f2b1947352374dae376fbf5f845a1d` 上补跑 S1 单走廊过载，66 星、240 Mbps、seed 101、2.5 秒。等信息对照使用 `vis_k=6`，对 `shortest_delay`、`elb` 与 20 ms 流片 `brace` 各跑 5 ms、500 ms 两种控制周期，共六个守恒回执。5 ms 下，三者 goodput 分别为 97.494、97.284、97.494 Mbps，与各自 500 ms 臂相同。三类 filtered delay 均为 `+inf`，5 ms 的全网控制开销为 581.760 Mbps，500 ms 为 5.818 Mbps。该输入尚未达到 Gate V3 对拥塞感知策略的吞吐与 filtered delay 增益要求。回执见 VM `v2-coordinator-oracle.00a3606.RAOu6BSa/tuned-s1/receipts/`。
- 同一 `00a3606` 上，1,584 星、5 秒、seed 101 的 27 作业验收保留 25 个成功回执。S1、S5、S6 各八个在线策略全部完成，S1 Oracle 额外完成，S5/S6 Oracle 在 345 秒批次时限内无回执。
- 同一 `00a3606` 上，采用原 E2 配置做 1,584 星、60 秒、10 秒预热、seed 101 的 `shortest_delay` 代表验收，S1 与 S5 守恒通过，稳态投递率分别为 27.30% 和 3.36%，收口仍在系统的包分别有 223,745 和 483,584 个。S6 在 430 秒外部预算内无终态回执。完整五种子长窗矩阵和长窗低送达的成因仍待验证。运行身份、计量细节与续跑入口见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。
