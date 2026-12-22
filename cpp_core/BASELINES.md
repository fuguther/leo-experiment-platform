# Wave-2C 真实控制面基线实现范围

本文件记录 `wave2-baseline-fidelity-fix` 新增的真实控制面路由基线与仅作诊断对照的
理想快照上界。所有新策略都必须通过显式 `routing` ID 选择；既有 `main` 策略
（`brace`、`elb`、`dbpr`、`dtdr`、`shortest_delay`、`ddv` 等）的 ID 与默认行为保持不变。
除 `llb` 的非空合法掩码防死等回退（§3.2）外，未改动既有策略语义。

## 1. 新增策略一览

| routing ID | 类型 | 控制面/信息来源 | 负载与跳距依据 | 拓扑边界 |
|---|---|---|---|---|
| `brace_control` | 真实控制面基线 | 平台 `Advertisement` 携带本星上一周期 4 个 ISL 端口时间平均占用率；走真实 ISL 队列、受 `control.vis_k`、TTL/过期与 `extra_aoi_lag_s` 约束 | 本地新鲜缓存 `LocalCache::lookup(peer, now)` 中的 `period_mean_occupancy` + 因果轨道几何跳距；每包 visited 防环，`brace_max_detour_hops` 限制绕行拉伸 | 任意拓扑；无轨道锚点/缓存时退化到合法出口最短跳/本地时延 |
| `elb_periodic_control` | 真实控制面基线 | 与 `brace_control` 共用周期端口均值 Advertisement 与真实队列/带宽载荷 | 同 BRACE 快慢层与防环，关闭 Eq. 23 `brace_epsilon` 下限；全零权重时回退到最短未访问合法出口 | 任意拓扑 |
| `elb_transition_control` | 真实控制面基线 | 复用平台已有邻居 `Advertisement`（不新增额外控制载荷比特），只从 `LocalCache::lookup(peer, now)` 读取邻居广告队列/缓冲 | 邻居最拥塞 ISL 端口占用按 `elb_warning`/`elb_busy` 判为 normal/warning/busy；主方向 busy 时按 `elb_reduction` 概率转往更低状态备选 | 任意拓扑；无新鲜缓存时不偷看实时队列，退化到轨道传播主路/合法出口 |
| `dbpr_ddd_control` | 真实控制面基线（1 跳） | 首跳 `Advertisement` 携带稀疏 `DddReport`（32 位条目数 + 每流 64 位），后续转发不携带；经真实控制队列/传播与 TTL/`extra_aoi_lag_s` | Deng TVT'23 逐流 DDD 差分：本星活跃流虚拟队列与一跳邻居冻结快照之差，限定入口星—目的锚星网格矩形 | 仅内建 `grid_4isl`（4-ISL 规则网格）；注入外部/非规则拓扑或 `brick_3isl` 在初始化/配置阶段显式报错拒绝 |
| `dtdr_local` | 真实控制面基线 | 控制缓存新鲜 `Advertisement.delay_s` 通告的故障信息；不读取全局故障真值 | 轨道传播时延主路径 + 逐候选前 `control.vis_k` 跳故障预绕 | 任意拓扑；无新鲜故障通告时不规避，全部受阻时仍返回合法主方向防死等 |
| `shortest_propagation` | 纯轨道几何基线 | 无队列/控制面实时状态；只用本地可用性/准入掩码与轨道传播时延快照 | 本地轨道传播时延 + 轨道快照剩余传播时延 SPF | 任意拓扑；缺少轨道表时退化为合法出口最小本地传播/时延 |
| `brace_oracle` | **仅诊断上界** | **理想全局快照**：直接读取内核周期积分得到的全网各星上一周期端口均值，不走控制面/缓存，不新增控制载荷 | BRACE 快慢层、visited、绕行上限 | 任意拓扑；显式 `oracle` 命名，**禁止计入真实控制面基线均值** |

`llb` 保持原有静态锚点与曼哈顿偏转语义；仅当其返回 `nullopt` 且合法掩码存在至少一个
合法 ISL 动作时，才回退到轨道回退/最小合法出口，消除僵尸滞留；曼哈顿正常选出候选的
路径保持不变。

## 2. 控制面载荷与开销公式

每条控制任务的基础比特（沿用平台）：

```
base_bits = control.packet_bits
          + (control.enable_ddv ? cells * 16 : 0)
```

- `brace_control` / `elb_periodic_control` 每跳额外计入周期端口均值载荷：
  `4 * 32 = 128 bit`，即 `wire_bits = base_bits + 128`。该 128 bit 计入
  `control_task_bits()`、控制队列接纳/排队/传输、`emitted_control_bits` 与
  `control_overhead_bps`。
- `dbpr_ddd_control` 首跳额外计入：
  `32 + 64 * active_flows` bit（32 位条目数 + 每条目 32 位流 ID + 32 位浮点秒数）；
  后续转发跳不携带 `ddd_report`，按 `base_bits` 计费。`DddReport` 过大时整条拒绝，
  不分片，遵循平台原有控制队列接纳规则。
- `elb_transition_control` / `dtdr_local` 复用已有 `Advertisement`，不增加额外
  控制载荷比特；`shortest_propagation` 不使用控制面。

所有控制报文按平台正常控制面路径排队：与数据共享 ISL 资源、受控制队列上限与真实
传播时延约束；到达后只有在 `event.time_s <= advertisement.expires_at` 且链路仍可用时
才写入 `LocalCache`。`extra_aoi_lag_s` 叠加在控制传播到达时刻上（延迟有效信息并可能
导致 TTL 过期），因此增加该滞后或关闭控制面/丢包都会自然改变路由决策。
`control.vis_k` 限制控制树可见深度；`dbpr_ddd_control` 只接受 `CacheEntry.hops == 1`
且 `ddd_report` 非空的直接邻居快照，过期/缺失/非一跳报告不参与竞争。

## 3. 防死等与内存释放规则

- `brace_control` / `elb_periodic_control` 使用每包 visited 集合排除已访问星；
  合法出口集合非空但全部被 visited 屏蔽时，回退到**未屏蔽合法掩码下剩余跳距最小**
  （无有限跳距时取本地时延最小/合法出口），绝不因 visited 耗尽返回 `std::nullopt`
  触发无限 `hold_packet()`。
- 绕行拉伸上限：仅允许剩余跳距 `<= best + brace_max_detour_hops`（默认 `2`）的
  合法备选方向参与权重；超过上限的方向被排除，遏制失控绕远。
- 包终结（交付或丢弃）时立即从 `visited` 映射释放对应 `PacketId`，避免内存随包数增长；
  BFS 复用预分配队列与时间戳数组，不在选路热路径分配每目标 `std::vector`。
- 所有新策略在存在合法 ISL 出口时都不会因内部权重/缓存缺失返回 `nullopt`：轨道表缺失、
  控制面关闭、缓存过期或路径代价全为无穷时退化到合法出口（最小轨道/本地时延），
  仅当掩码确实没有任何合法动作时才交给内核 `hold_packet()`。
- `dbpr_ddd_control` 在一跳报告全部缺失/过期时按平台语义等待（不伪造报告/不偷看实时
  队列），并在结果中通过 `control.valid_cache_reads` / `expired` 审计；若需持续转发应
  保证 TTL 覆盖实际传播与 `extra_aoi_lag_s`。
- `dbpr_ddd_control` 拓扑契约：配置层与管理/初始化层都拒绝外部注入非规则邻接、非
  `grid_4isl` 拓扑与 `brick_3isl`，禁止静默回退到旧 `dbpr`。

## 4. 默认参数

`brace_period_s=0.5`、`brace_a1=0.0005`、`brace_a2=0.01`、`brace_chi1=0.2`、
`brace_chi2=0.3`、`brace_epsilon=1e-8`、`brace_max_detour_hops=2`；
`brace_kappa` 保持历史默认 `4.0`。`elb_warning=0.55`、`elb_busy=0.80`、
`elb_reduction=0.30`。C++ `SimConfig` 与 Python `leo_fast/config.py` 保持同名绑定。
