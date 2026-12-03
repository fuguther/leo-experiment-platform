# LEO 平台 V2.1 实验合同与实测

开发起点 `e0ee7fe2770aacc03b2563409fc89c68e6ac3005`。接口冻结 `9000336d45fe5d80354f43bfadda138d6a4b2ed5`。本轮按隔离开发评测执行，每批使用固定提交、构建哈希、输入、配置与封签回执。历史 V2 数据见 [EXPERIMENTS_V2.md](EXPERIMENTS_V2.md)。

## 体检判据

固定诊断种子 101。每格检查提交、输入、配置、正常退出和包/比特守恒。负载比较使用同一个物理快照下求出的容量，配对策略共享同一输入轨迹。跨洋主锚点为纽约至伦敦。S1 轻载检验使用以发出时刻入组的稳态送达比例。计时记录工作进程端到端墙钟、模拟器阶段与并发吞吐。

| 闸门 | 可判定条件 |
| --- | --- |
| G1 千星路由 | 72×22，30 s，warmup 5 s，vis_k=2，ρ=0.40。shortest_delay、composite_spf、ELB、DBPR、BRACE 逐臂稳态送达 >95%，单次墙钟 ≤45 s。单独报告 60 s 与 16 核吞吐合同。 |
| G2 S1 相变 | 66 星，ρ=0.40/0.85/1.15/1.50。轻载送达 >95%。ρ=0.85 或 1.15 的最大 ISL 利用率 ≥0.80，列出 shortest_delay、ELB 5 ms、DBPR、BRACE、SkyLink-MAB 的同输入指标及数值并列。 |
| G3 S2 队列管理 | 同输入 BDP 配对。ISL 上 Tail-Drop 发生拒绝，Head-Drop 发生驱逐且有 ECN 标记。报告大象和小鼠组送达、完整流 FCT、已送达包 P99，以及全体 filtered delay。 |
| G4 S3 瓶颈 | `isl_only` 有 ISL 排队丢包，`gsl_coupled` 共享网关可观测溢出并伴随 P99 上升。用资源归因与发生时间核验先后。 |
| G5 S5 拓扑 | 用同一轨迹配对 72×22 和 24×66 各自的 3/4 ISL。检查 3 ISL 相对 4 ISL 的平均跳数与时延增幅，以及接入切换数 >0。 |
| G6 稳态扰动 | 保留故障或流量相位及无扰动对照。按稳态窗口比较 S6 区域毁伤、S9 热点迁移及 S10 日凌雨衰、固定过载背景流。影响由轨迹/回执中的送达、时延和命运变化判断。 |
| G7 RL 与 Hybrid | 一种子、PRIMAL-CVaR 和两层 DDQN-GAT 各跑 8 个 12 s episode。核查 loss、验证、权重和更新轨迹。PRIMAL 后期熵 >0.1 且拥塞时 λ>0；复用检查点的 Hybrid 冻结比较为零优化更新、0<回退比例<0.5，且处理等待下降。 |

小样本结果只用于闸门。多种子表用种子为实验单位，配对时对种子内差值计算 95% Student-t 区间。RL 训练种子和验证、held-out 评估种子互斥。冻结评估按检查点来源分别报告。缺失、超时、不适用、零效应及未收敛记录保留原状态。S8 TCP 沿用权限检查产生的状态。

## V2.1 实跑记录（2026-12-03）

### 身份与门禁

- 代码提交：`f7e5de993bff555db408d8d79a736a935476d44b`，分支 `feat/cpp20-pytorch-core`。
- VM 隔离路径：`/data/论文/leo-t1-wt/v21-isolated/source`；只使用独立快照，不触碰 `/data/论文/leo-t1-wt/CURRENT.json`。
- VM 原生环境：Linux aarch64，GNU C++ 16.2.0，CMake 4.5.1，Python 3.12.14，Torch 2.11.0+cu128，SciPy 1.18.1，NVIDIA A100-PCIE-40GB。
- Mac Release CTest：5/5；Mac `python -B -m pytest ... cpp_core/tests leo_fast/tests`：204 passed，17 skipped。
- VM Release CTest：5/5；VM Debug ASan/UBSan/LSan CTest：5/5，`detect_leaks=1` 无抑制；独立 `_leo_core` 构造、仿真、销毁 LSan：通过。
- VM 全量 Python：216 passed，5 skipped，退出 0；统一由仓库根 `conftest.py` 固定 V2.1 扩展与探针，不再混合 `out/m4-release`/旧 `out/cpp20-release`。

### G1：1,584 星长程路由

配置：72×22（1,584 星），纽约—伦敦，30 s，warmup 5 s，vis_k=2，ρ=0.40（MCF 校准容量 100 Mbps，即 40 Mbps），控制面关闭以测纯缓存盲/星历回退路径。所有作业包/比特守恒差为 `0/0`。

| 基线 | 稳态送达率 | 墙钟 s | 峰值 RSS MiB |
| --- | ---: | ---: | ---: |
| shortest_hop | 0.998897 | 23.337 | 784.043 |
| shortest_delay | 0.998921 | 23.840 | 782.504 |
| composite_spf | 0.998921 | 23.509 | 776.020 |
| elb | 0.998921 | 23.536 | 775.992 |
| dbpr | 0.998921 | 23.510 | 775.996 |
| brace | 0.998921 | 23.740 | 776.973 |

五个并发作业的完成墙钟约 24 s，即该 VM 上约 12 runs/min；单臂均在 45 s 内。控制面开启的同一 30 s 冒烟为 66.936 s，超过本题 45 s 门槛，已保留为失败/优化项，不把控制关闭数据冒充控制开启结果。

### G2：66 星 S1 相变（部分结论）

在 MCF 校准容量 100 Mbps、控制面开启下，40 Mbps 轻载：shortest_delay、composite_spf、elb、dbpr、brace、skylink_mab 的稳态送达率均为 `0.999089`，max ISL utilization 为 `0.4008`。85 Mbps 时六个臂的 max ISL utilization 为 `0.8516`；1.15 倍负载时出现明显分化：

- shortest_delay / composite_spf：送达约 `0.9990`；
- dbpr：送达约 `0.9991`；
- elb / brace / skylink_mab：送达约 `0.8675`，max ISL utilization 约 `0.9999`。

这证明相变和基线分化存在，但 ELB-5ms 专项与四个 UTC 时段尚未在同一张正式表中完成，故 G2 仍标为部分完成。

### G3：S2 AQM（队列层有效，FCT 不完整）

S2 共享纽约—伦敦瓶颈，40 条流，20 s，warmup 5 s，ISL 100 Mbps、接入 300 Mbps、12,000 bit MTU，慢速/突发负载取 115 Mbps。相同迹下：

| 策略 | ISL 队列满/驱逐 | ECN 标记率 | filtered delay s | mice p99 s |
| --- | ---: | ---: | ---: | ---: |
| drop_tail_1x | 0 | 0.0000 | 0.025853 | 0.026314 |
| head_drop_ecn_1x | 30,262 | 0.8965 | 0.025337 | 0.026188 |

Head-Drop/ECN 确实发生了驱逐和标记，且分群 p99/filtered 指标有差异；但完整流 FCT 为 NaN，因为本轮流未全部完成，故不把 FCT 当作已验收。S2 的 0.5/1/2× BDP 全矩阵未全部封存。

### G4：S3 瓶颈（失败，保留原始现象）

更新 S3 后，`isl_only` 使用 50 Mbps ISL / 250 Mbps 接入，`gsl_coupled` 使用 250 Mbps ISL / 50 Mbps 接入 / 50 Mbps 共享网关。实测 `isl_only` 未产生 `isl_queue_full`（接入侧出现 `access_queue_full`），`gsl_coupled` 出现共享网关满队列但 ISL 仍无满队。因此 G4 **未通过**；不能伪造“ISL 满队”结论。根因优先级：源端接入/目标覆盖或星历回退路径仍有局部停顿，需继续定位。

### G5：S5 3-ISL 几何反转

1,584 星、20 s、10 Mbps、控制面关闭，同一迹配对：

| 星座 | 3-ISL vs 4-ISL 平均跳数 | 平均时延 s | access handover |
| --- | ---: | ---: | ---: |
| 72×22 | 16.033 vs 13.775 | 0.072889 vs 0.035723 | 28 |
| 24×66 | 11.293 vs 7.252 | 0.043659 vs 0.036289 | 15 |

72×22 的跳数与时延增幅大于 24×66，且两种布局均记录到接入切换；几何反转方向成立。低送达率被保留为长程覆盖限制，不作为路由优势声明。

### G6：稳态扰动

S6 66 星，30 s，warmup 5 s，区域毁伤窗口 `[10,20]` s：damage 送达 `0.8023`、filtered `0.06673`、44 个 outage；无扰动 control 送达 `0.8629`、filtered `0.06532`，双守恒均为 `0/0`。扰动发生在稳态窗口内且可观测。

S9 60 s：送达 `0.8794`，filtered `0.05157`，包/比特守恒 `0/0`；S10 sun/rain 与 LFA 变体分别送达 `0.8060`/`0.8436`，均有 S10 故障/背景流窗口和守恒 `0/0`。S9/S10 的完整多算法表尚未跑完，因此仅确认编译器与稳态扰动机制，不宣称全矩阵完成。

### G7：A100 训练与冻结评估（部分收敛）

A100 8 个 12 s episode、长程纽约—东京、两层 GAT、共享权重、packet/flowlet 采用 flowlet、控制面关闭：

- DDQN-GAT：总墙钟 `85.63 s`，CUDA 峰值分配 `24.88 MiB`；episode 1 产生 76 个 training batches，episode 2 为 15，其后部分 episode 为 0（无可用 replay trigger），不能宣称稳定收敛。
- PRIMAL-CVaR：总墙钟 `92.86 s`，CUDA 峰值分配 `38.60 MiB`；出现 entropy `0.41–0.68`，episode 4/5/7 的 lambda 分别约 `0.00104`、`0.00217`、`0.00765`，但仍有 episode delivery=0，不能宣称收敛或策略优越。
- 两层 GAT/PRIMAL 的 A100 CPU-to-CUDA 训练、checkpoint 保存与非零梯度均已实际发生；未做的部分保留为“未收敛/部分完成”。

### MCF 校准与 S9/S10 编译

`build_capacity_snapshot` + `calibrate_load_mbps` 在 66/1,584 星 S1 静态快照上均给出容量 `100.0 Mbps`；HiGHS 返回 optimal。VM 上 `test_primal_and_lp.py` 全部 34 项通过，覆盖 PRIMAL 配置、CVaR、IQN、Min-MLU、Max-Throughput 与新增校准测试。

### 边界

- `S8` 的真实 Linux `netns+tc` CUBIC/BBR 回放仍需 root/CAP_NET_ADMIN；本轮没有把无权限 skipped 冒充 TCP 结果。
- 尚未完成 A 档 717-job 全量矩阵和 B 档 60 s/5-seed 正式矩阵；以上均为实际封存的单种子诊断/健康门禁结果。
- VM `/data/论文/leo-t1-wt/CURRENT.json` 未被本轮修改；最终核验哈希仍为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。
