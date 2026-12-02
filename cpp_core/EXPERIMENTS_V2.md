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

## M5 · 系统化实证实验

尚未开始。开始时必须继续使用 exact commit、source manifest、双守恒硬门禁和 held-out seeds，并逐项记录失败/跳过原因。
