# platform/main 基线端到端组成栈审计

- **审计对象**：`platform/main` 当前工作树（`RoutingKind` 对比基线）。
- **核验源码**：`cpp_core/src/routing.cpp`、`cpp_core/src/kernel.cpp`、`cpp_core/src/observations.cpp`、`cpp_core/src/control_cache.cpp`、`cpp_core/src/inference.cpp`、`leo_fast/config.py`、`leo_fast/trainer.py`。
- **口径声明（全局硬约束）**：本文件记录的是 `main` 上**平台启发式对照实现**。除 `llb` 的控制面禁用约束等显式配置门外，这些经典基线均**不宣称等同原论文完整协议**，也不声称复现了论文的完整控制面、全局优化或分布式证明。论文高保真适配版位于独立分支 PR `#66` `feat/baseline-fidelity`，**禁止将两份口径混用**。

## 1. 公共运行底座与内核契约

### 1.1 拓扑、合法性掩码与无合法出口

- 拓扑是固定无向互逆图：`Topology::Topology(const OrbitConfig&)` 生成 Walker 规则网格（`routing.cpp:706`），`Topology::Topology(std::vector<Neighbors>)` 接受注入邻接并在 `Topology::verify()`（`routing.cpp:778`）中校验互逆与无自环。网格 `grid_4isl` 为每星最多 4 个 N/S/E/W 槽位，`brick_3isl` 为每星 3 条 ISL。
- `legal_actions()`（`routing.cpp:810`）只依据本星直连 `LinkState.available`、`link_admits()`（缓冲/丢弃策略）、`previous` 禁回跳和可选 `recent_sats` Tabu 生成动作掩码；`deliver` 仅在目的地下行可见且可接纳时合法。内核在 `mask_for_route_view()`（`kernel.cpp:4551-4569`）对 `flat_edge_slots` 和 `edge_tree` 均会先剔除零速率链路，且当 `deliver` 合法时把掩码强制改写为仅保留 `{deliver}`（`if (mask[deliver]) { mask = {}; mask[deliver] = true; }`），屏蔽其余 ISL 方向。
- 所有内置基线在 `RouteScratch::select()` 入口（`routing.cpp:1243`）先返回 `deliver`（`routing.cpp:1290`）；学习类 `learned/residual_bp/primal_cvar` 在 `RouteScratch::select` 显式抛出（`routing.cpp:1250-1257`），直接向 `RouteScratch::select` 传入 `hybrid_table_dql` 也会在未知分支显式抛出（`routing.cpp:1259-1266`），但 `hybrid_table_dql` 的表查分支 `hybrid_table_action()` 会以 `ddv`/`composite_spf` 调用 `RouteScratch::select()`（`kernel.cpp:5363-5366`）。
- **无合法出口的统一回退**：`route_packet()`（`kernel.cpp:5116`）在进入转发逻辑前**首先**检查掩码是否存在合法动作（`!mask_has_action(decision.legal)`，`kernel.cpp:5258-5265`），无合法动作时直接 `hold_packet()`（`kernel.cpp:6024`）等待重试，不会伪造路由（即使已达 `max_hops` 也是先按无合法动作等待，而不是在无合法动作时直接丢弃）；等待队列/控制面状态变化后通过 `process_all_held()`（`kernel.cpp:6099`）重试。存在至少一个合法动作且 `packet.hops >= config_.max_hops`（`kernel.cpp:5285-5288`）时进入 `choose_and_forward()`：若有合法 `deliver` 则强制交付，否则 `terminate_packet(..., Fate::hop_limit, ...)`（`kernel.cpp:6106`，`kernel.cpp:4682-4687`）。`edge_tree` 还会在合法 `deliver` 时跳过推理直接交付（`kernel.cpp:4658-4664`、`kernel.cpp:5276-5280`）。队列满时默认被掩码挡为等待/重试；若开启 `routing_params.attempt_isl_admission`，物理可用但队列满的方向可进入入队路径，随后按 `drop_tail`/`head_drop` 产生 `isl_queue_full` 丢弃或队头驱逐。
- **转发粒度**：全局默认 `granularity=packet`（`leo_fast/config.py:389`）；配置为 `flowlet` 时启用 `flowlet_entries_` 表（`kernel.cpp:1151-1158`）与 `lookup_flowlet()`/`remember_flowlet()`（`kernel.cpp:4865`、`kernel.cpp:5005`），缓存按 (卫星, flow) 记录上次出口，受 `flowlet_gap_s`、`flowlet_max_age_s`、`flowlet_break_cooldown_s`、拥塞比例、非对称迟滞与 D-DV 反转破流等参数控制。`flowlet_ecmp` 强制流片或显式计算时延逐包；`ti_lfa_srdt`/`dtdr` 未显式指定粒度时默认改为 `flowlet`（`leo_fast/config.py:1238-1239`）。

### 1.2 控制面、D-DV 载荷、AoI 与真实带宽计入

- 控制面按卫星周期或阈值触发：默认 `control.enabled=true`，`periodic` 每 `interval_s` 生成，`threshold_voi` 由 `control_trigger_state_` 状态变化/心跳触发（`kernel.cpp:1435-1455`、`kernel.cpp:1864-1887`）。每次生成在 `generate_control()`（`kernel.cpp:1888`）按拓扑邻接做 BFS，沿树分发到深度 `control.vis_k`（`kernel.cpp:1905-1940`、`kernel.cpp:2014` 的 `enqueue_children()`）。
- 控制消息不是免费旁路：`control_task_bits()`（`kernel.cpp:2072`）计入 `control.packet_bits`，开启 `control.enable_ddv` 时再按 `cells_.size() * 16` 比特叠加势能载荷；控制任务进入与数据共享的 ISL 资源队列（`enqueue_control()`，`kernel.cpp:2412`），优先于数据服务（`start_current()`，`kernel.cpp:2624`），其传输计入 `resource.transmitted_bit_seconds` 与稳态控制比特统计（`advance_service()`，`kernel.cpp:2716`）。因此控制开销**真实占用带宽并计入利用率**；`summary.control.control_overhead_bps = emitted_control_bits / (horizon - warmup)`（`kernel.cpp:6565` 起的 `finalize()`）。
- 控制面到达/过期遵循物理传播与 TTL：`process_control_propagation_end()`（`kernel.cpp:3317`）仅在未过期且链路仍可用时写入 `LocalCache::receive()`（`control_cache.cpp:104`）并更新 `accepted_cache_updates`/`max_aoi_s`/`received`；过期在 `process_control_expiry()`（`kernel.cpp:3354`）。`extra_aoi_lag_s` 在控制传播结束时叠加额外 AoI 滞后（`kernel.cpp:2933`）。`LocalCache::lookup()`（`control_cache.cpp:179-195`）对过期/缺失返回空，仅在有效命中时累计 `valid_reads_`；`finalize()` 汇总为 `summary.control.valid_cache_reads`。
- **关闭控制面**（`control.enabled=false`）：`schedule_initial_events()` 不生成任何广告事件（`kernel.cpp:1443`）；缓存为空，`valid_cache_reads` 与全部 `control` 统计（`generated/transmissions/received/expired/dropped/accepted_cache_updates/emitted_control_bits/max_aoi_s/control_overhead_bps`）均为 0，不会出现“静默控制面”假统计。
- **D-DV 势能**：`control.enable_ddv=true` 时构造器在 `t=0` 调用 `initialize_ddv_potentials()`（`kernel.cpp:2144`），以轨道传播时延从可见下行卫星反向 Dijkstra 初始化本地势能场（不可达封顶 0.5 s）；每次生成控制广告时 `update_ddv_potential()`（`kernel.cpp:2210`）用本星队列/故障状态和邻居已到达广告中的 `cell_potential`（缺失时退回几何势能）更新并阻尼，随后写入 `control_ddv_arena_` 随广告发送（`kernel.cpp:1979-1987`）。`make_route_view()`（`kernel.cpp:4391`）只在开启时把本星势能放入 `RouteView::cell_potential`（`kernel.cpp:4475-4483`）。

### 1.3 学习类公共路径

- `uses_inference_policy()`（`kernel.cpp:85-90`）覆盖 `learned`、`residual_bp`、`primal_cvar`、`hybrid_table_dql`。这些路由在 `choose_and_forward()`（`kernel.cpp:4652`）构造观测（`build()` 见 `observations.cpp:664`），在 `choose_action()`（`kernel.cpp:5463`）调用原生 `InferenceEngine::choose()`（`inference.cpp:960`）；未同步权重/未初始化模型会显式抛错，不会静默退回启发式。
- 观测由 `make_observation_view()`（`cpp_core/src/kernel.cpp:5826-5981`）按模型 `observation` 组装：仅 `edge_tree` 与 `flat_edge_slots` 分支（`kernel.cpp:5829-5938`）计算本地含控制比特队列、轨道松弛或启用 `enable_ddv` 时的 D-DV 势能并递增 `module_activity_[3]`（`kernel.cpp:5875`，绑定名 `ddv_edge_potential_reads`，`cpp_core/bindings/bindings.cpp:596`）；其余 `neighbor_1hop`/`flat_mean`/`gat` 分支（`kernel.cpp:5940-5981`）**不包含**轨道松弛或 D-DV 势能，且 `own_features(view, include_control=false)`（`cpp_core/src/observations.cpp:78-98`）在 `neighbor_1hop`（185）与默认 `flat_mean`（208）中不计 `waiting_control_bits`（仅 GAT 的 `build_graph()` 在 268 行传 `include_control=true`）。
- 训练/冻结配置边界：学习类要求 `learning.mode=train|frozen`（`leo_fast/config.py:1091-1099`）；`edge_tree` 要求 `learned`（或冻结 `hybrid_table_dql`）与 `shared` scope、训练逐包、`edge_two_hop` 要求 `vis_k=2`（`leo_fast/config.py:1150-1193`）；`flowlet_ecmp` 要求 `granularity=flowlet` 或零间隔+正处理时延的逐包模式（`leo_fast/config.py:1240-1244`）；`llb` 要求 `control.enabled=false`（`leo_fast/config.py:1245-1246`）。

## 2. 目标算法总览

| 算法（RoutingKind） | 定位 | 底层底座/局部机制 | 拥塞/故障信号 | 默认粒度 | 非规则/外部拓扑 |
|---|---|---|---|---|---|
| `shortest_hop` | 完整端到端选路（经典跳数基准） | 新鲜服务广告目标上的反跳 BFS | 仅本地合法性掩码/广告服务性 | packet | 支持（仅用邻接） |
| `shortest_delay` | 完整端到端选路（广告时延基准） | 广告 `delay_s` 上的反跳 Dijkstra | 本地队列时延 + 广告时延；过期/Infinity | packet | 支持 |
| `flowlet_ecmp` | 完整端到端选路（ECMP 流片） | 最短跳 BFS + flowlet 哈希选路 | 仅掩码/广告服务性（可选破流） | flowlet（或显式逐包） | 支持 |
| `elb` | 跳数表 + 局部负载分类机制 | 最短跳 BFS/轨道行 + FS/FBS/BS 分类与权重 | 本地利用率 + 邻居广告平均利用率 | packet | 支持 |
| `brace` | 跳数表 + 双时间尺度加权机制 | 最短跳 BFS/轨道行 + 0.5 s 慢权与本地指数衰减 | 邻居广告平均利用率 + 本地利用率 | packet | 支持 |
| `dbpr` | 跳数/服务可达底座 + 队列/地理进度势能 | 服务目标 BFS/轨道行 + `dbpr_prior` 打分 | 本地队列 + 广告队列和 + 地理进度 | packet | 支持 |
| `llb` | 正则网格/锚点上的局部确定性偏转 | 静态目的锚点 + 环面曼哈顿方向 | 无队列/无控制面；仅本地可用槽位 | packet | **显式拒绝**（非正则/外部注入拓扑） |
| `ti_lfa_srdt` | 名义 `shortest_delay` 主路 + 纯轨道距离场局部 TI-LFA 保护 | 先调 `shortest_delay` 选主路，不可用时退回轨道传播时延 Dijkstra 后缀绕行 | 主路使用邻居广告 `delay_s` 与本地名义时延；回退保护仅用本地可用性/掩码与纯轨道场 | flowlet（默认） | 支持 |
| `dtdr` | 纯轨道距离场 + 局部避让状态 | 轨道 Dijkstra + 每星 128 项避让 LRU + 广告占位惩罚 | 本地可用性 + 少量广告占位 | flowlet（默认） | 支持 |
| `ddv` | 分布式势能场 + 局部贪心下一跳 | 本星/广告 `cell_potential` 势能 + 链路传播/队列项 | 本地队列/故障 + 控制面势能 | packet | 支持 |
| `orbital_discounted_ucb`（兼容 `skylink_mab`） | 纯轨道路径场 + 本地折扣 UCB 摇臂 | 轨道 `(delay,hops)` 严格进度 DAG + 每星 MAB | 本地轨道进度/链路可用性 + 本星观测代价 | packet | 支持（地理回退需规则网格） |
| `primal_cvar` | 端到端学习策略（平台观测/推理）+ 原生训练器 | 推理网络 Q/logits + 观测构建（`PrimalCVaRTrainer` 限 `neighbor_1hop`/`flat_mean`/`gat`）；无内置路由表 | `PrimalCVaRTrainer` 下为本地链路/队列（仅 `gat` 含控制比特）+ 缓存广告 + 几何，不含轨道松弛/D-DV 势能 | packet | 支持 |
| `residual_bp` | DBPR 先验 + 学习残差 | `dbpr_prior` 分数 + 归一化 Q 残差 | DBPR 本地/广告队列与进度 + 观测 | packet | 支持 |
| `learned`（`flat_edge_slots`） | 端到端学习策略（边槽位特征） | 4 方向边槽位观测 + Q/策略网络 | 本地边状态 + 邻接广告 + 轨道/可选 D-DV 松弛 | packet | 支持 |
| `learned`（`edge_tree`） | 端到端学习策略（边树共享打分） | 4 方向边树行/子边特征 + 共享打分网络 | 本地边状态 + 邻接（可选两跳）广告 + 轨道/可选 D-DV 松弛 | packet | 支持 |

## 3. 逐算法源码级说明

### 3.1 `shortest_hop`

- **定位与底座**：完整端到端选路的经典跳数对照，底座是反跳 BFS 距离表。`RouteScratch::select` 分支位于 `cpp_core/src/routing.cpp:1911`，调用 `reverse_hop_search()`（`cpp_core/src/routing.cpp:297`）；目标来自 `view.cache.known_origins()` 中当前仍服务于 `dst` 的广告（`cpp_core/src/routing.cpp:1871-1877`）。仅当**没有可路由的新鲜服务目标**（`!has_target`，即排除当前星与 `previous` 后的 `is_routable_target()` 检查失败，`cpp_core/src/routing.cpp:291-295, 1878-1884, 1906-1907`）且开启轨道目标回退时，才会进入 `orbital_fallback_action()`（`cpp_core/src/routing.cpp:1597`），其内部 `orbital_progress_action(..., consult_fresh_peer=true)`（`cpp_core/src/routing.cpp:1483-1528, 1548-1552`）仍会查询新鲜缓存广告并过滤不可达/非有限后缀，再按跳数进度选择；若存在可路由的新鲜服务目标（`has_target=true`）但反跳 BFS 未找到任何合法候选，则直接由 `choose_tied_action()` 返回 `nullopt`（`cpp_core/src/routing.cpp:1933-1934`），不会再触发轨道回退。
- **信号与控制面**：主路径不使用队列/拥塞或链路速率，只看 `legal_actions()` 的本地可用/接纳掩码和广告服务位图；远程故障通过服务广告过期/消失体现（无新鲜服务目标进入轨道回退时还会通过新鲜缓存广告过滤失效后缀）。控制面广告传播半径受 `control.vis_k` 限制（`cpp_core/src/kernel.cpp:1240-1254`、`cpp_core/src/kernel.cpp:1905-1940`）；TTL 过期时间由**广告生成时刻**决定（`expires_at = generated_at + ttl_s`，`cpp_core/src/kernel.cpp:1958-1959`），AoI 同样按广告生成时刻计算（`now - generated_at`，`cpp_core/src/control_cache.cpp:57-63`），控制比特真实计入带宽（见 1.2 节）。
- **粒度与回退**：默认 `packet`；若全局设为 `flowlet` 则复用内核 `lookup_flowlet()`/`remember_flowlet()`。无可路由的新鲜服务目标（`!has_target`）时尝试轨道回退，已有可路由新鲜服务目标但 BFS 无合法候选时直接返回 `nullopt` 进入 `hold_packet()`；存在合法动作且达 `max_hops` 且无 `deliver` 时 `Fate::hop_limit`。平局按 `view.tie_break`（`fixed/flow_hash/sida/random`，`cpp_core/src/routing.cpp:134`）。
- **拓扑**：完全基于注入拓扑的邻接 BFS/轨道行，支持非规则/外部 `Topology`（无 `orbit()` 也可），无显式拓扑拒绝。
- **口径**：平台干净跳数基线，不等同任何原论文完整协议。

### 3.2 `shortest_delay`

- **定位与底座**：完整端到端选路的广告时延 Dijkstra 对照。分支位于 `cpp_core/src/routing.cpp:1967`，调用 `reverse_delay_search()`（`cpp_core/src/routing.cpp:336`），边权由 `advertised_delay()` 从缓存广告的 `delay_s[direction]` 读取（`cpp_core/src/routing.cpp:403`）；本地出口使用当前 `view.links[direction].delay_s`（本地队列比特/速率+传播，构造见 `cpp_core/src/kernel.cpp:4485-4507`）。无服务目标或搜索无候选时走 `orbital_fallback_action()`。
- **信号与控制面**：拥塞信号是控制面广告中的 `delay_s` 快照（广告生成时 `delay_snapshot()` 的队列+传播时延，`cpp_core/src/kernel.cpp:1971`），故障链路以广告中的 `infinity` 表示并在 `advertised_delay()` 判定无效；本地链路是实时队列+传播。因此它依赖 `control.enabled`、`control.vis_k`、`ttl_s` 与 AoI；控制比特真实计入 ISL 带宽与 `control_overhead_bps`（第 1.2 节）。
- **粒度与回退**：默认 `packet`，可配置 `flowlet` 缓存；无候选时轨道回退再 `hold_packet()`；`max_hops` 走 `hop_limit` 或强制交付。平局容差 `1e-12`，按 `view.tie_break`。
- **拓扑**：图搜索只依赖拓扑邻接和缓存广告，支持外部非规则拓扑；测试覆盖外部不规则图运行与守恒。
- **口径**：平台广告时延对照，不是论文完整端到端协议。

### 3.3 `flowlet_ecmp`

- **定位与底座**：完整端到端 ECMP 流片对照，底层仍是 `reverse_hop_search()` 最短跳表（`cpp_core/src/routing.cpp:1937`）。多路径平局用 `flowlet_tie_key()`（`cpp_core/src/routing.cpp:566`）混合 `flowlet_id` 与 `flow_hash()`；`view.flowlet_id` 在流片模式下由内核按 `flowlet_seq` 生成（`cpp_core/src/kernel.cpp:4436-4450`），在 `flowlet_gap_s=0` 且 `proc_delay_s>0` 时也可退化为逐包单流片键。
- **信号与控制面**：本质是无拥塞最短跳 ECMP；服务性/故障仍来自控制广告与本地掩码，`vis_k` 限制广告可达范围，控制比特真实占用带宽和 AoI。可选流片破流（`flowlet_congestion_break_ratio` 本地队列占用，`cpp_core/src/kernel.cpp:4910-4924`）与非对称迟滞/D-DV 反转破流属于附加机制，默认关闭。
- **粒度与回退**：默认必须 `granularity=flowlet`，除非零 `flowlet_gap_s` 且正 `proc_delay_s` 显式逐包计算（`leo_fast/config.py:1240-1244`）；流片缓存查找/记忆见 `cpp_core/src/kernel.cpp:4865-5070`。无可路由的新鲜服务目标（`!has_target`，排除当前星与 `previous`，`cpp_core/src/routing.cpp:291-295, 1878-1884, 1906-1907`）时尝试轨道回退（内部 `orbital_progress_action(..., consult_fresh_peer=true)` 仍查询新鲜缓存并过滤不可达后缀，`cpp_core/src/routing.cpp:1483-1528, 1548-1552`）；若存在可路由新鲜服务目标但 BFS 未找到合法候选，则直接由 `choose_tied_action()` 返回 `nullopt`（`cpp_core/src/routing.cpp:1962-1964`）进入等待；存在合法动作且达 `max_hops` 无 `deliver` 时 `Fate::hop_limit`。
- **拓扑**：BFS 仅依赖邻接，支持非规则/外部拓扑；无显式拒绝。
- **口径**：平台流片 ECMP 对照，不等同原论文完整协议。

### 3.4 `elb`

- **定位与底座**：底层最短跳/轨道行距离表 + 局部负载分类机制，不是完整论文 ELB 协议。分支 `cpp_core/src/routing.cpp:2106`；目标为新鲜服务广告，若仅剩轨道锚点则使用 `orbital_target_row`（`cpp_core/src/routing.cpp:1888-1909`）；候选为合法且跳数不超过 `minimum_hop + 1` 的邻接方向，且必须有该邻居缓存广告。
- **信号与控制面**：`link_utilization()` 使用本地 `(waiting_bits + waiting_control_bits)/buffer_bits`（`cpp_core/src/routing.cpp:500`）；`advertised_mean_utilization()` 使用邻居广告四方向队列和/缓冲和（`cpp_core/src/routing.cpp:516`）；合并为 `max(local, neighbor)` 后按阈值分类为 `fs (<0.55)`、`fbs (<0.80)`、`bs (>=0.80)`（`cpp_core/src/routing.cpp:553`）。FS/BS 取最小跳，FBS 按 `remaining_link_capacity()`（`cpp_core/src/routing.cpp:537`）加权并用 `flowlet_tie_key()` 选择。故障通过本地可用/掩码和广告存在性体现；控制面受 `vis_k`/TTL 约束，控制开销真实计入带宽/AoI。
- **粒度与回退**：默认 `packet`；FBS 加权按流片哈希键；无候选或无进度时 `orbital_fallback_action()`，仍无动作则 `hold_packet()`；`max_hops` 走 `hop_limit`。
- **拓扑**：拓扑邻接 + 缓存广告 + 轨道行，支持外部非规则拓扑；无显式拒绝。
- **口径**：平台启发式负载均衡对照，不等同论文 ELB 完整协议。

### 3.5 `brace`

- **定位与底座**：底层最短跳/轨道行距离表 + 双时间尺度加权局部机制，不是论文完整 BRACE 协议。分支 `cpp_core/src/routing.cpp:2238`；慢层为每个 `(sat, dst)` 维护 `BraceState`，每 `0.5 s` 重算一次权重（`brace_slow_interval_s`，`cpp_core/src/routing.cpp:2239-2300`）：对跳数不超过 `minimum_hop+1` 且有缓存广告的邻接方向，权重为 `1/(1+h) * 1/(1+advertised_mean_utilization(peer))`；若没有正权重则不更新 `computed_at`，后续包会继续尝试重算。
- **信号与控制面**：慢层使用邻居广告平均队列占用；快层按当前包/决策把权重乘 `exp(-brace_kappa * local_link_utilization)`（`kappa` 默认 4，`cpp_core/src/routing.cpp:2310-2340`），再按 `flowlet_tie_key()` 加权选择。故障通过本地链路的合法掩码和广告存在性体现；控制面 `vis_k`/TTL/AoI 与真实带宽计入同第 1.2 节。
- **粒度与回退**：默认 `packet`，`flowlet` 模式下仍复用内核流片缓存；候选为空时 `orbital_fallback_action()`，否则等待；`max_hops` 走 `hop_limit`。慢层缓存不继承单包禁回跳，禁回跳由每包 `legal` 掩码施加（`cpp_core/src/routing.cpp:2245-2250` 注释与实现）。
- **拓扑**：依赖拓扑邻接与缓存广告，支持外部非规则拓扑；无显式拒绝。
- **口径**：平台启发式两时间尺度对照，不等同论文完整协议。

### 3.6 `dbpr`

- **定位与底座**：底层是服务可达跳数/轨道行 + 本地队列与地理进度势能打分，不是论文完整 DBPR 协议。打分函数在 `RouteScratch::dbpr_prior()`（`cpp_core/src/routing.cpp:1128`），分支选择在 `cpp_core/src/routing.cpp:1633`。目标来自缓存中服务 `dst` 的广告；没有新鲜目标时可回退到 `orbital_destination_sat`/轨道行或 BFS 跳数（`cpp_core/src/routing.cpp:1157-1180`）。每个合法且可达、且有邻居缓存广告的方向计算：
  `score = -(local_queue + advertised_queue_load(peer)) + dbpr_progress_bits_per_km * (great_circle(subpoint,dst) - great_circle(peer_subpoint,dst))`，
  其中 `local_queue` 含本地数据+控制等待比特，`advertised_queue_load()` 累加邻居广告四方向 `queue_bits`（`cpp_core/src/routing.cpp:476`），`dbpr_rect_box` 可启用源/目的经纬度矩形约束（`inside_dbpr_rect()`，`cpp_core/src/routing.cpp:461`）；候选分数归一化到 `[-1,1]`，`deliver` 若合法支持分数为 1。
- **信号与控制面**：拥塞来自本地队列和邻居广告队列快照；进度来自当前/邻居广告位置与地面目的点；故障通过掩码与广告存在性体现。`vis_k`/TTL 决定缓存广告可见范围与新鲜度，控制比特真实计入带宽/AoI。`dbpr_prior()` 也被 `residual_bp`/混合残差先验复用。
- **粒度与回退**：默认 `packet`，可配置 `flowlet` 缓存；无支持候选时先 `orbital_fallback_action()`，仍无结果等待；`max_hops` 走 `hop_limit`。平局按 `view.tie_break`。
- **拓扑**：基于拓扑邻接、缓存广告和几何/轨道，支持外部非规则拓扑；测试覆盖外部不规则图无崩溃与守恒。
- **口径**：平台启发式队列+地理进度打分，不等同论文 DBPR 完整协议。

### 3.7 `llb`

- **定位与底座**：正则网格锚点上的确定性局部偏转机制；底座是静态目的锚点加环面曼哈顿方向，不是论文完整 LLB 协议。内核构造时对 `routing=llb` 调用 `initialize_destination_anchors()`（`cpp_core/src/kernel.cpp:1369`），在 `t=0` 按几何 `ground_look` 最大 `cos_z` 为每个目的 cell 选静态锚点星；路由 `llb_action()` 位于 `cpp_core/src/routing.cpp:631`，按 `sat / (satellites/planes)` 得到 `(plane, within)` 坐标，用 `flowlet_tie_key()` 计算环面有符号差（`torus_signed_delta()`，`cpp_core/src/routing.cpp:610`），选择平面上/下与轨道内上/下方向；两方向都需移动时按距离大者优先，并以 `mix64(key ^ 常数) & 3 == 0` 的 25% 确定性份额交换两阶段顺序作为偏转。
- **信号与控制面**：不读取队列、缓存广告或远程状态；只用本地合法槽位与静态锚点。配置强制 `control.enabled=false`（`leo_fast/config.py:1245-1246`），因此控制统计为 0、无控制开销/AoI 影响。平局键由 `flowlet_tie_key()` 决定，不依赖可变 PRNG。
- **粒度与回退**：默认 `packet`（也受全局流片缓存影响）；首选方向不合法时尝试次方向，都不可用返回 `nullopt` 进入等待；`max_hops` 无 `deliver` 时 `hop_limit`。
- **拓扑**：严格要求规则轨道 `grid_4isl`。`llb_action()` 首先检查 `view.topology.orbit()` 是否存在且 `topology_kind == grid_4isl`，以及静态目的锚点存在（`cpp_core/src/routing.cpp:633-642`）；外部注入的 `Topology` 没有 `orbit_`，会在路由调用时抛出明确 `ValueError: llb requires a regular orbit topology`（构造器不会静默回退），`brick_3isl` 则抛出 `llb requires grid_4isl topology`。
- **口径**：平台确定性网格锚点对照，不等同论文完整协议。

### 3.8 `ti_lfa_srdt`

- **定位与底座**：底层是纯轨道传播时延最短路径场（`orbital_delays()`，`cpp_core/src/routing.cpp:1118`，内部 `ensure_orbital_row_impl()`，`cpp_core/src/routing.cpp:992`）+ 局部无环替代/绕行选择，不是论文完整 TI-LFA/SRDT 实现。分支 `cpp_core/src/routing.cpp:1293`：`ti_lfa_srdt`（非 detour）先在把不可用/非合法边以轨道时延补全的名义视图上调用 `shortest_delay`（`cpp_core/src/routing.cpp:1314-1325`），仅当重建首跳在当前合法且本地 `up(d)` 成立时采用；否则在轨道场中选严格下游方向（`dist[peer] < dist[here]`，rank 0）或洞边界不返回的逃逸方向（rank 1），代价为剩余轨道时延+本跳轨道/本地时延。
- **信号与控制面**：**主路径阶段依赖控制面邻居广告**——`ti_lfa_srdt` 在 `cpp_core/src/routing.cpp:1317-1319` 首先把本地名义轨道时延视图交给 `select(RoutingKind::shortest_delay, ...)`，后者在 `cpp_core/src/routing.cpp:1967-1987` 中对远程跳执行 `reverse_delay_search()` 并读取邻居缓存广告的 `delay_s`（含邻居快照队列与传播时延、故障为 `infinity`），因此**主路径会受到邻居拥塞广告、`control.vis_k` 与 TTL/AoI 影响**。只有当主路径无解、不可用或当前本地不合法/`!up(d)` 时，才回退到与队列和故障无关的纯轨道距离场 `orbital_delays()`（`cpp_core/src/routing.cpp:1322-1370`）做局部无环保护；此时故障信号是本地链路可用性/合法掩码与轨道几何，其中 `up(d)` 定义为本地 `LinkState.available` 且若本星缓存存在自身广告则要求其 `delay_s` 有限（`cpp_core/src/routing.cpp:1296-1300`）。控制面开启时真实产生并计入控制比特/AoI。
- **粒度与回退**：配置未显式给 `granularity` 时默认 `flowlet`（`leo_fast/config.py:1238-1239`），也支持显式 `packet` 与 `flowlet`；无轨道表或无候选时返回 `nullopt` 等待；`max_hops` 走 `hop_limit` 或强制交付；直接交付优先。
- **拓扑**：轨道场仅依赖拓扑邻接和物理传播时延，支持外部非规则拓扑；测试覆盖不规则图守恒运行；无显式拓扑拒绝。
- **口径**：平台启发式局部保护对照，不等同论文 TI-LFA/SRDT 完整协议。

### 3.9 `dtdr`

- **定位与底座**：同 `ti_lfa_srdt` 的纯轨道距离场 + 局部避让/绕行状态（`cpp_core/src/routing.cpp:1293`，`detour=true`），不是论文完整 DTDR 协议。与 `ti_lfa_srdt` 的关键差异：跳过名义 `shortest_delay` 主路径重建，直接按轨道下游/逃逸选择；维护每星 128 项 `AvoidEntry{dst, next, expires}` LRU 表（`avoid_`，`cpp_core/src/routing.cpp:1350-1365`）。命中未过期避让项的邻接方向降为 rank 2，并对有缓存广告的邻居叠加 `0.002 * clamp(max_j(queue_bits[j]/buffer_bits[j]) - 0.75, 0, 0.25)` 的小占位惩罚；当当前包有 `previous`、存在下游方向但所有下游方向 `up` 失败且 `dtdr_avoid_ttl_s>0` 时，在 `previous` 星记录避让 `{dst, 当前星, now+ttl}`（每星最多 128 项）。
- **信号与控制面**：主决策依赖纯轨道几何与本地可用性/掩码；补丁式故障反馈是一跳理想化 `has_forward && !forward_up`；邻居广告仅提供可选的微小队列占位惩罚，不是主拥塞信号。`vis_k`/TTL 影响广告可见性（从而影响占位项和本地 `up` 的自广告查找），控制比特开启时仍真实计入带宽/AoI。`dtdr_avoid_ttl_s` 默认 0.4（`leo_fast/config.py:370` 的控制默认项）。
- **粒度与回退**：默认 `flowlet`（未显式指定时，`leo_fast/config.py:1238-1239`），支持 `packet/flowlet`；无候选返回 `nullopt` 等待；`max_hops` 走 `hop_limit` 或强制交付；直接交付优先。
- **拓扑**：依赖拓扑邻接和轨道传播场，支持外部非规则拓扑；测试覆盖不规则图守恒运行；无显式拓扑拒绝。
- **口径**：平台启发式绕行/避让对照，不等同论文 DTDR 完整协议。

### 3.10 `ddv`

- **定位与底座**：局部 D-DV 势能场底座 + 贪心下一跳，不是论文完整 D-DV 协议。势能初始化/更新在 `cpp_core/src/kernel.cpp:2144`（`initialize_ddv_potentials`）与 `cpp_core/src/kernel.cpp:2210`（`update_ddv_potential`）：按目的 cell 反向 Dijkstra（初始）或用邻居广告势能/几何后备势能 + 传播时延 + `ddv_beta_q * min(ddv_tau_max_s, (waiting_data+waiting_control)/rate)` 更新；对服务该 cell 的本星置 0；超过 `ddv_outage_jump_s` 直接跳变，否则以 `ddv_eta` 阻尼；不可达封顶 0.5 s。路由分支在 `cpp_core/src/routing.cpp:1384`：对每个合法邻接方向取传播时延（本地 `propagation_s`，缺失时回退轨道 `orbital_link_delay_s`）、要求有限且 `effective_rate_bps>0`；`queue_s = min(beta_tau_max_s, (waiting_bits+waiting_control_bits)/effective_rate_bps)`；邻居势能从缓存广告 `cell_potential[dst]` 读取（缺失按 0.5 缺省），最小化 `propagation + beta_q*queue_s + suffix`。
- **信号与控制面**：拥塞/故障信号为本地链路队列、链路可用性/硬故障/下行可见性，以及控制面广告携带的邻居 `cell_potential`（依赖 `control.vis_k` 传播范围、TTL/AoI 和有效控制面）。开启 `control.enable_ddv` 时控制任务每跳额外计 `cells*16` 比特载荷（`cpp_core/src/kernel.cpp:2072`），控制开销真实计入 ISL 带宽、`emitted_control_bits`、`control_overhead_bps` 与 AoI；关闭 `control.enabled=false` 时初始 `t=0` 几何势能仍存在但不再更新，缓存缺少势能按 0.5 缺省。
- **粒度与回退**：默认 `packet`，可配置 `flowlet` 缓存；无合法方向或代价不可用返回 `nullopt` 等待；`max_hops` 无 `deliver` 时 `hop_limit`；直接交付优先；目的 cell 越界在 `select` 显式抛 `invalid_argument`。
- **拓扑**：势能初始化、更新与路由均遍历 `topology.neighbors()`，支持外部非规则拓扑（测试覆盖开启 D-DV 的外部不规则图）。
- **口径**：平台启发式分布式势能对照，不等同论文完整 D-DV 协议。
- **运行时差异提示**：`module_activity.ddv_edge_potential_reads`（`cpp_core/src/kernel.cpp:5875`）只在 `make_observation_view()` 为 `flat_edge_slots`/`edge_tree` 构建观测时递增；`routing=ddv` 的势能读取发生在 `RouteScratch::select()` 与 `update_ddv_potential()`，不经过该计数器，故该计数器对 `routing=ddv` 恒为 0，与 spec §3.3 的期望存在源码级待核实缺口（见第 4 节第 1 条）。单测不以该计数器等于 0 作为期望契约，而是在不对称拓扑上直接验证开启/关闭 `control.enable_ddv` 会改变 `routing=ddv` 的实际选路跳数与时延（证明 `routing.cpp:1395` 真正依据邻居广告 `cell_potential` 选路），同时核验控制载荷比特与 `control.enabled` 统计。

### 3.11 `orbital_discounted_ucb`（兼容名 `skylink_mab`）

- **身份与回执**。两个名称共用原生枚举 `RoutingKind::skylink_mab`。分析队列后缀须与配置中的请求名一致，只有构造原生对象时才映射。新回执的 `identity.actual_execution` 保留 `requested_routing`，统一记录 `canonical_algorithm=orbital_discounted_ucb`、`native_routing=skylink_mab` 和 `algorithm_family=discounted_ucb_next_hop`。仅旧名的 `legacy_alias` 为真。历史回执保留原记录。
- **选路**。默认逐包，支持流片缓存。优先直接交付，否则仅在合法方向中选择一个下一跳。有轨道表时，候选邻星须使剩余传播时延下降超过 `1e-12` 秒，或在该容差内减少跳数。最小化轨道剩余传播时延与本跳 UCB 代价之和，平局用 `skylink_tie_key()` 确定，不消耗随机数。轨道分支支持非规则拓扑，不读取邻星广告。无轨道表时保留原有服务广告、规则网格地理选路和反向最短跳回退。见 `cpp_core/src/routing.cpp:2943-3138`（原审计 `f1a648b` 的 `cpp_core/src/routing.cpp:1661`）。
- **统计量**。每星维护四个方向的计数和代价和。每次收到反馈先将四组统计量乘以 `0.98`，清零计数低于 `1e-12` 的组，再给选中方向加一次观测。设方向计数为 n、代价和为 S、总计数为 N。`skylink_ucb_rank()` 在 `n <= 1e-12` 时使用本地链路模型时延，否则返回 `S/n - min(0.01 * sqrt(2 * ln(max(N,n)+1) / n), 0.05)` 秒。见 `cpp_core/src/routing.cpp:97-120,1059-1085,1975-2030`。
- **本地派发反馈**（`feedback_scope=local_dispatch`）。等待、包传输和传播时延之和，加上拒绝或队头驱逐时的 1 秒惩罚。快照冷启动模型仅含等待和传播。默认用实际接纳和驱逐结果；开启 `routing_params.skylink_snapshot_feedback` 后，若缓冲区有界且快照剩余空间小于包长则预测惩罚。见 `cpp_core/src/kernel.cpp:6938-6982`。V4 严格遥测基准要求显式开启该选项。它只约束反馈，完整的 50 ms 因果性还需独立审计 PAT 等决策输入。
- **与上游的关系**。上游 `wanjads/SkyLinkSimulator@4ad8d69` 默认按卫星、目标与距离分块维护统计，按排名向多个出口分配流量，用源端端到端结果更新首选目标。本平台实现只共享代价探索思路，回执中 `contextual_tile_coding`、`ranked_multi_egress` 和 `upstream_skylink_equivalent` 均为 `false`。

### 3.12 `primal_cvar`

- **定位与底座**：端到端学习策略 + 原生推理路径，训练语义由 CVaR/IQN 代价对偶 actor-critic 承担；不是论文完整协议实现。内核 `uses_inference_policy()` 包含该 RoutingKind（`cpp_core/src/kernel.cpp:85-90`），路由在 `choose_action()`（`cpp_core/src/kernel.cpp:5463`）走 `InferenceEngine::choose()`（`cpp_core/src/inference.cpp:960`）：`policy_mode=stochastic_logits` 时对合法动作做掩码随机 logits 采样（`cpp_core/src/inference.cpp:1014-1020`），`q_greedy` 时合法 argmax。配置强制 `learning.mode=train|frozen`（`leo_fast/config.py:1091-1099`）；训练必须 `stochastic_logits`（`leo_fast/config.py:1100-1106`、`cpp_core/src/kernel.cpp:1047-1051`），冻结两者均可（`leo_fast/config.py:1107-1112`）。观测由 `make_observation_view()`/`ObservationBuilder::build()` 按模型 `observation` 选择（默认 `flat_mean`，见 `leo_fast/config.py:408` 起默认学习配置与 `cpp_core/src/observations.cpp:206`）；`RouteScratch::select` 显式拒绝 `primal_cvar`（`cpp_core/src/routing.cpp:1254`）。
- **信号与控制面**：`leo_fast/primal_trainer.py:319-324` 限制 `PrimalCVaRTrainer` 仅可使用 `neighbor_1hop`/`flat_mean`/`gat` 三种观测，走 `make_observation_view()` 的通用分支（`cpp_core/src/kernel.cpp:5940-5981`），因此在 `PrimalCVaRTrainer` 路径下**观测不到轨道松弛或 D-DV 势能**（`edge_orbital_slack` 仅在 `edge_tree`/`flat_edge_slots` 分支计算，`kernel.cpp:5829-5938`；注：通用配置校验器仍允许冻结态 `primal_cvar` 配置 `flat_edge_slots`）。其观测包含本地链路状态、`vis_k` 范围内缓存广告的队列/负载/AoI 与目的几何；其中 `own_features()`（`cpp_core/src/observations.cpp:78-98`）在默认 `flat_mean` 与 `neighbor_1hop` 下不计 `waiting_control_bits`，仅 `gat`（`observations.cpp:268`）计入控制比特队列。损耗/故障通过合法掩码、广告缺失/过期和本地链路状态体现。控制面开启时控制比特真实计入带宽与 `control_overhead_bps`/AoI；关闭控制面时缓存观测为零但本地状态仍可用。训练奖励配置位于 `leo_fast/config.py` 的 `learning.reward`；CVaR 双更新与 IQN 实现由 `PrimalCVaRTrainer` 适配器委托 `leo_fast/primal_trainer.py`（`leo_fast/trainer.py:1022-1153`）；内核 `summary.cvar_delay_s`（`cpp_core/src/kernel.cpp:6679`、实现 `cpp_core/src/kernel.cpp:6904`）只是已交付时延的尾部风险统计，不与训练器目标混同。
- **粒度与回退**：默认 `packet`；配置 `flowlet` 时使用内核流片表/缓存路径；无合法动作进入等待，`max_hops` 走 `hop_limit`；未同步/未初始化权重显式报错，不静默退化。
- **拓扑**：观测与推理只依赖拓扑邻接、缓存广告与几何/轨道字段，支持外部非规则拓扑；无显式拓扑拒绝。
- **口径**：平台学习策略与训练器对照，不等同论文 PRIMAL/CVaR 完整协议。

### 3.13 `residual_bp`

- **定位与底座**：DBPR 先验分数 + 学习残差修正，不是完整 backpressure 协议。`decision_context()`（`cpp_core/src/kernel.cpp:4527`）对 `routing=residual_bp` 调用 `RouteScratch::dbpr_prior()`（`cpp_core/src/routing.cpp:1128`）生成支持掩码与先验分数：当 `deliver` 合法时先置 `prior.scores[deliver]=1.0F` 与 `prior.support[deliver]=true`（`cpp_core/src/routing.cpp:1137-1141`）；当存在至少一个受支持的转发方向候选（`has_candidate`）时，受支持转发方向归一化到 `[-1,1]`，其余不受支持的转发方向置 `-2.0F`（`cpp_core/src/routing.cpp:1224-1239`；未支持的 `deliver` 与无转发候选时未支持的转发方向均保持零初始化）。内核按包含 `deliver` 在内的**全部受支持动作计数**判断是否启用残差先验（`cpp_core/src/kernel.cpp:4539-4548`）：仅当整个支持掩码为空（含 `deliver` 均不受支持）时，才不挂载残差先验而直接进入普通推理（`cpp_core/src/kernel.cpp:4545-4548, 5523-5527`）。当存在有效先验时，`choose_action()`（`cpp_core/src/kernel.cpp:5520-5527`）用 `learning.residual_beta` 构造 `ResidualPrior` 交给 `InferenceEngine::choose()`（注：训练模式下在调用推理前仍可按 epsilon 触发随机探索，`cpp_core/src/kernel.cpp:5484-5502`）。残差推理组合在 `cpp_core/src/inference.cpp:1034-1060`：对合法动作计算均值 `q_mean` 与 `max_abs_dev = max(1.0, max_i |q_i - q_mean|)`，将 `(q_i - q_mean) / max_abs_dev` 乘以 `prior->beta` 并截断到 `[-beta, beta]`，再加到 `prior->scores` 上经确定性 `legal_argmax()`（`cpp_core/src/inference.cpp:1067-1085`）选出动作。配置要求 `learning.mode=train|frozen`（`leo_fast/config.py:1091-1099`）、`policy_mode=q_greedy`（`cpp_core/src/kernel.cpp:1043-1046`、`leo_fast/config.py:1113-1116`）、`residual_beta>0`（`leo_fast/config.py:1230`）。
- **信号与控制面**：先验信号为 DBPR 的本地/邻居广告队列与地理进度；学习观测随所选 `observation` 而定——仅当配置为 `flat_edge_slots` 时才包含轨道松弛或可选 D-DV 势能（`kernel.cpp:5829-5938`；`edge_tree` 在 `kernel.cpp:1024-1035` 中不允许用于 `residual_bp`），使用 `neighbor_1hop`/`flat_mean`/`gat` 时不含轨道松弛/D-DV 势能（`kernel.cpp:5940-5981`）。控制面 `vis_k`/TTL/AoI 与真实控制比特计入同前；`RouteScratch::select` 显式拒绝该路由（`cpp_core/src/routing.cpp:1254`）。
- **粒度与回退**：默认 `packet`；若配置 `flowlet`，内核主流程保留流片表路径，但 `route_packet()` 的最优快速路径明确排除 `residual_bp`（`cpp_core/src/kernel.cpp:5130`）；无合法动作等待，`max_hops` 走 `hop_limit`；权重未初始化时报错而非回退。
- **拓扑**：DBPR 先验与观测均只依赖拓扑邻接、缓存广告/几何/轨道，支持外部非规则拓扑；无显式拒绝。
- **口径**：平台 DBPR 先验+学习残差对照，不等同论文完整 backpressure 协议。

### 3.14 `learned`（`flat_edge_slots`）

- **定位与底座**：端到端学习策略，观测为逐方向 14 维边槽位（总宽 60 = 4 全局前缀 + 4×14，常量见 `cpp_core/include/leo_core/observations.hpp:12-13`），由 `build_flat_edge_slots()`（`cpp_core/src/observations.cpp:601`）构建；模型评分/选择在 `choose_action()`（`cpp_core/src/kernel.cpp:5463`）调用原生 `InferenceEngine::choose()`。路由 `learned` 不走 `RouteScratch::select`（`cpp_core/src/routing.cpp:1250`）。配置要求 `learning.mode=train|frozen`（`leo_fast/config.py:1091-1099`），默认 `hidden1=64/hidden2=64` 等网络参数见 `leo_fast/config.py:408` 起。
- **信号与控制面**：观测包含本地链路占用含控制比特、有效速率比、传播时延、几何进度/航向、邻居广告的四方向队列占用/服务位/AoI、距上次广告发送比特数，以及方向槽位 `slot[13]`：开启 `control.enable_ddv` 时由 `make_observation_view()`（`cpp_core/src/kernel.cpp:5851-5900`）用本星与邻接广告 `cell_potential` 计算归一化 D-DV 松弛并递增 `module_activity_[3]`（`cpp_core/src/kernel.cpp:5875`），否则使用纯轨道松弛。故障通过合法掩码、有效速率/广告缺失体现；控制面开启时控制比特真实计入带宽与 AoI，关闭控制面时槽位中依赖广告的项为零/缺省但本地观测仍生成（开启 `enable_ddv` 时仍读取本地势能并计数）。
- **粒度与回退**：默认 `packet`；`mask_for_route_view()`（`cpp_core/src/kernel.cpp:4551-4569`）在 `deliver` 合法时会把掩码强制缩为仅 `{deliver}`（屏蔽所有 ISL 方向，与 `edge_tree` 一致），因此在逐包粒度下 `flat_edge_slots` **并不能**自由改选 ISL，但它与 `edge_tree` 的区别是在未触发 `max_hops` 强制交付或训练期 epsilon 探索时仍会构造观测并走推理分支（训练模式下还记录 transition，`kernel.cpp:4682-4689, 5492-5505, 5676-5703`），而 `edge_tree` 直接跳过观测与推理交付（`kernel.cpp:4658-4667, 5276-5280`）；此外受 `max_hops` 强制交付/`hop_limit` 约束；冻结 `flowlet` 模式下 `route_packet()` 流片快速路径会在模型推理前直接转发合法 `deliver`（`cpp_core/src/kernel.cpp:5137-5145, 5306-5309`）；无合法动作等待；未同步权重显式报错。
- **拓扑**：观测只按 `topology.neighbors()` 的 N/S/E/W 槽位和缓存/几何/轨道构造，支持外部非规则拓扑；无显式拒绝。
- **口径**：平台学习策略特征/网络对照，不等同论文完整协议。

### 3.15 `learned`（`edge_tree`）

- **定位与底座**：端到端学习策略，观测为 4 个方向边行（默认宽 `4*36=144`，\(14\) 父特征 + \(3\times7\) 子边特征 + 尾部轨道松弛；仅当开启 `edge_use_slack_and_slope` 或 `edge_sibling_mode=phys|best` 时 `config.extended()`/`phys_rel()` 才改变观测宽度为 `152`/`160`，见 `cpp_core/include/leo_core/observations.hpp:19-29`、`cpp_core/include/leo_core/inference.hpp:42-50` 与 `cpp_core/src/inference.cpp:743-748`；`edge_two_hop`、`edge_sibling_context`/`edge_sibling_mode=mean` 与 `edge_prior_gating` 均不改变观测宽度，但会影响网络结构、权重布局或观测内容（`cpp_core/src/inference.cpp:327-332, 753-776`、`cpp_core/src/observations.cpp:512, 559-573`）），由 `build_edge_tree()`（`cpp_core/src/observations.cpp:488`）构建；共享打分网络在 `InferenceEngine::choose()` 的 `edge_tree` 分支（`cpp_core/src/inference.cpp:964-1013`）执行，可选 KL 先验/门控/死端惩罚。配置要求 `routing=learned`（或冻结 `hybrid_table_dql`）、`scope=shared`、训练逐包、`edge_two_hop` 要求 `control.vis_k=2`（`leo_fast/config.py:1150-1193`、`cpp_core/src/kernel.cpp:1024-1040`）。
- **信号与控制面**：父行包含本地链路可用/队列（含控制比特）/有效速率/传播/几何进度与航向，邻居广告服务位/AoI/队列与子边两跳队列/位置（`valid_lookup(..., max_hops=1)`；`edge_two_hop` 用到 max_hops 2），以及 D-DV/轨道松弛（`make_observation_view()`，`cpp_core/src/kernel.cpp:5851-5900`，启用 DDV 时计数 `module_activity_[3]`）。`edge_tree` 在合法 `deliver` 时由内核直接交付、跳过推理（`cpp_core/src/kernel.cpp:4658-4664`、`cpp_core/src/kernel.cpp:5276-5280`），达到 `max_hops` 且无 `deliver` 时终止 `hop_limit`（`cpp_core/src/kernel.cpp:4669-4672`）；否则模型只在 ISL 方向间打分。训练/冻结 replay 与奖励/辅助损失由 `leo_fast/trainer.py` 与原生 replay/inference 接口完成。控制比特真实计入带宽/AoI，故障通过合法掩码/广告/物理链路体现；关闭控制面时本地观测仍可用但广告特征缺省，开启 `enable_ddv` 时仍读取本地 D-DV 势能。
- **粒度与回退**：默认 `packet`，训练强制逐包；冻结模式允许 `flowlet` 并走流片快速路径；无合法动作等待；未同步权重显式报错。
- **拓扑**：按拓扑 N/S/E/W 邻接槽位构建边行，支持外部非规则拓扑；无显式拒绝。
- **口径**：平台学习策略/边树特征对照，不等同论文完整协议。

## 4. 待核实差异与风险（只记录，不在本任务修改算法）

1. **`routing=ddv` 缺少专用 D-DV 读取计数（spec §3.3 契约缺口，待核实）**：`module_activity.ddv_edge_potential_reads` 只在 `make_observation_view()` 的 `flat_edge_slots`/`edge_tree` 路径递增（`cpp_core/src/kernel.cpp:5875`）。`routing=ddv` 的真实势能读取发生在 `RouteScratch::select()`（`cpp_core/src/routing.cpp:1384`）与 `update_ddv_potential()`（`cpp_core/src/kernel.cpp:2210`），不经过该计数器，故该计数器对 `routing=ddv` 恒为 0，无法满足 spec §3.3 对 `routing=ddv` 非零读取数的要求；本任务禁止修改 `cpp_core/src/**` 及任何生产源码，只将其列为待核实差异。单测不以“等于 0”作为期望契约，而是在不对称拓扑上直接验证 `routing=ddv` 在开启/关闭 `control.enable_ddv` 时发生选路切换（跳数与时延变化），同时核验控制载荷比特与 `control.enabled` 统计，并保留该缺口说明，未修改 C++ 逻辑。
2. **`routing=ddv` 未显式校验 `control.enable_ddv`**：即使 `enable_ddv=false` 或控制面关闭，路由分支仍可运行，只是缓存/本地势能缺失时按 0.5 缺省或使用初始几何势能；这是当前行为而非静默假统计，单测同时断言 `module_activity` 为 0、控制统计在关闭控制面时为 0。
3. **`llb` 的拓扑拒绝发生在路由期**：构造器 `initialize_destination_anchors()`（`cpp_core/src/kernel.cpp:1369`）对外部拓扑仍可先用几何计算锚点，真正拒绝在 `llb_action()`（`cpp_core/src/routing.cpp:633-642`）首次需要非直接交付路由时抛出 `invalid_argument`；配置还会在 `leo_fast/config.py:1245-1246` 提前拒绝开启控制面的 `llb`。
4. **`ti_lfa_srdt`/`dtdr` 的自广告查找**：`local = view.cache.lookup(view.sat, ...)`（`cpp_core/src/routing.cpp:1296`）通常查不到本星投放的控制广告（BFS 从本星出发不向自身投递），因此 `up(d)` 实际退化为本地 `LinkState.available` 检查；若未来控制投递语义改变，此处行为会变化。
5. **`brace` 慢层缓存跨包共享**：`BraceState` 按 `(sat, dst)` 共享，`0.5 s` 重算，不继承单包 `previous` 禁回跳（注释见 `cpp_core/src/routing.cpp:2245-2250`）；若 `computed_at` 未因正权重更新，会在后续包反复尝试重算。
6. **学习类与论文口径差异**：`primal_cvar` 的 CVaR/IQN 训练和对偶更新在 Python `leo_fast/trainer.py`/`leo_fast/primal_trainer.py`，内核仅负责推理、掩码、观测、重放与 `cvar_delay_s` 统计；`residual_bp` 是 DBPR 先验加归一化 Q 残差而非完整分布式 backpressure Bellman 更新；`orbital_discounted_ucb` 是平台的本地折扣 UCB 下一跳算法；`flat_edge_slots`/`edge_tree` 是平台自定义特征。上述实现均属平台启发式对照，不得与 PR `#66` `feat/baseline-fidelity` 论文高保真版本混用口径。
7. **控制面统计与 AoI 口径**：`max_aoi_s` 只在成功 `LocalCache::receive()` 更新时按 `event.time_s - generated_at` 取最大值（`cpp_core/src/kernel.cpp:3342-3345`）；`valid_cache_reads` 是所有路由/观测/DDV 更新对缓存的有效 `lookup` 累计，不是单一算法专属读数；`control_overhead_bps` 以 `horizon - warmup_s` 为分母（`cpp_core/src/kernel.cpp:6596-6600`），控制载荷和普通数据共用 ISL 资源与物理服务统计。
8. **`flat_edge_slots` 与 `edge_tree` 在逐包粒度下的交付执行路径不同**：当 `deliver` 合法时，`mask_for_route_view()`（`cpp_core/src/kernel.cpp:4551-4569`）对**两者**都会把掩码强制缩成仅 `{deliver}`（均无法改选 ISL）；但默认 `granularity=packet` 下，`flat_edge_slots` 在未触发 `max_hops` 强制交付或训练期 epsilon 探索时仍对该单动作掩码执行观测构建与推理分支（仅训练模式记录 transition，`cpp_core/src/kernel.cpp:4682-4689, 5492-5505, 5676-5703`），而 `edge_tree` 在内核入口直接交付并跳过观测与推理（`cpp_core/src/kernel.cpp:4658-4667, 5276-5280`）；在 `flowlet` 模式下 `route_packet()` 会在模型评估前优先转发合法 `deliver`（`cpp_core/src/kernel.cpp:5137-5145, 5306-5309`）。因此二者不能仅用同一策略头直接替换比较。

## 5. Wave 2 / Wave 2.5 真实控制面基线与诊断同步

本节同步 2026-12-25 `platform/main`（`d74ead0`）上新增的 Wave 2/Wave 2.5 真实控制面基线与诊断。除显式注明的 `brace_oracle`（理想信息诊断上界，不属于真实控制面基线）外，以下实现均只通过 `LocalCache`、轨道几何与本地实时状态获得信息；控制广告及其载荷真实占用 ISL 带宽、计入 `control_overhead_bps` 与 AoI，缺失/过期即按因果缓存缺失处理。

- **`brace_control` / `elb_periodic_control`**：内核按 `brace_period_s` 周期在 ISL 端口上累积队列占用（`period_queues_`/`period_last_mean_`），广告携带 4 个 32-bit 周期平均占用（每控制跳真实加 128 bit，见 `control_task_bits()`）；路由侧使用周期平均占用与轨道/缓存跳数构造 BRACE 慢权重，快层仍用本地利用率指数衰减与流片 tie 键。`brace_control` 输出带 `brace_epsilon` 下限；`elb_periodic_control` 复用同一快慢层但使用无 epsilon 下限的 `brace_split` 变体。两分支对每包维护 visited 集合（由内核 `periodic_visited_` 跟踪），在外部非规则拓扑上按未访问有限跳数/合法回退，不会因无轨道行而永久 held。
- **`elb_transition_control` 与 `elb_hysteresis`**：读取邻居标准控制广告中四端口 `queue_bits/buffer_bits` 最坏占用，按 `elb_warning`/`elb_busy` 阈值形成 FREE/WARNING/BUSY 状态；主路按本地/轨道代价与 tie 策略选择，BUSY 时按 `elb_reduction` 概率向更轻状态邻居转移。新增 `elb_hysteresis`（默认 `false`，保持旧行为）与 `elb_recovery_reduction`（默认 `0.15`）：开关打开后用预分配 `elb_peer_state_` 在 WARNING 回落时区分 RECOVERY（3）与 FREE，BUSY/RECOVERY 分别使用 `elb_reduction`/`elb_recovery_reduction` 触发分流，状态转移严格来自缓存广告。控制面关闭或缓存过期时按本地代价/最小合法动作回退，不读取不存在的全局实时状态。
- **`dbpr_ddd_control`**：要求 `control.enabled=true` 且 `control.vis_k>=1`，并要求内置矩形 `grid_4isl` 拓扑（显式拒绝 `brick_3isl` 与外部注入拓扑）。内核为每个包/流维护到达距离折算的光速时延积压（`DddQueues`），控制广告携带本星稀疏一跳 DDD 快照；该载荷仅在控制树第一跳随任务发送，真实按 `32 + 64*记录数` bit 计费（更深跳剥离报告）。路由在源-目的矩形网格内比较“本星该流积压 - 邻居一跳广告该流积压”的压力，选最大压力的合法邻居；报告过期即缓存缺失、无有效压力时返回 `nullopt` 等待，不回退到陈旧数据或伪造转发。
- **`dtdr_local`**：要求 `control.enabled=true`；以纯轨道链路传播时延最短路场为后缀，对候选邻接方向用广告 `delay_s` 对下游 `detour_radius`（取 `control.vis_k`）跳内的最佳出边做局部避让探测，优先选择未阻塞候选，全部阻塞时回退到未阻塞检查前的代价排序；代价并列按 `view.tie_break`。无轨道后缀/候选时回退最小合法动作。其探测仅依赖本地可用性与新鲜缓存广告，不读取实时远程队列。
- **`shortest_propagation`**：纯几何传播时延基线，使用轨道快照链路传播时延 + 轨道后缀时延最小化（`orbital_link_delay_s` 缺失时回退本地 `LinkState.propagation_s`），并列按 `view.tie_break`；不读取队列/控制广告内容，轨道场不可用时回退最小合法动作。用于分离传播代价与拥塞控制的影响。
- **`primal_cvar` 的 `flat_edge_slots` + `mixture`**：`PrimalCVaRTrainer` 与配置侧允许 `learning.model.observation=flat_edge_slots`（60 维 = 4 全局 + 4×14 边槽位：本地含控制比特队列、有效速率比、传播、几何、邻居广告队列/服务/AoI、自上次广告后发送比特与轨道/D-DV 松弛；开启 `control.enable_ddv` 时槽位读取 D-DV 势能并计入 `module_activity.ddv_edge_potential_reads`），与 C++ 推理侧观测对齐。`learning.primal.cvar_estimator` 新增 `mixture`（默认 `policy_weighted`；缺失该字段的旧 checkpoint 按 `policy_weighted` 兼容）：`mixture` 对策略各动作原子（64 分位 × 动作概率）构成的离散混合分布计算精确上尾 CVaR，训练仍要求 `policy_mode=stochastic_logits`，冻结态允许 `q_greedy`/`stochastic_logits`。
- **`ddv_diag` 与 Wave 2.5C 诊断**：`RunSummary.ddv_diag`（绑定同时暴露于 `summary_to_dict()["ddv_diag"]` 与 `DdvDiagnostics`）统计 `decisions`、`peer_cache_hits`、`peer_cache_misses`：每次 `ddv` 决策计数，邻居缓存广告含匹配 `cells` 的 `cell_potential` 记命中，缺失/过期记未命中（`routing=ddv` 的 preflight 要求 `control.enabled=true` 且 `control.enable_ddv=true`）。`RunSummary.brace_diag` 除原有 `mass_zero_count` 外新增 `idle_best_no_split_count`（最佳跳端口全 `< a1` 的健康无分裂）与 `no_port_below_a1_count`（无端口 `< a1` 的重饱和），两者在有限最佳跳数下相加等于 `mass_zero_count`；同路径 FIFO 诊断新增 `steady_same_path_fifo_pairs`、`steady_same_path_fifo_violations` 与 `same_path_fifo_violation_rate`，其中 `steady_same_path_fifo_violations` 统计稳态交付时源序号低于同一 `(flow_id, path_hash)` 已交付最大序号的包数。等待重试的包尚未进入发射队列，后到包可能先完成处理并入队，造成同路径交付逆序。
- **物理 FIFO** 的独立指标 `physical_fifo_service_violations` 统计全程各发射资源开始服务数据包时，入队序号未严格递增的次数。头丢弃可跳号，恢复中断服务不重复计数。
- 开关 `control.rl_use_causal_queue_pred` 要求启用周期快照，训练和冻结评估均保留作业指定的开关与快照模式，并沿用场景控制周期。开启后，学习策略的本地队列特征使用 DDV 的派发与排空预测。邻居广告和快照差分仍保留原语义。`routing_params.skylink_snapshot_feedback` 仅适用于快照模式的 `orbital_discounted_ucb`（含兼容名 `skylink_mab`），用快照剩余空间预测拒绝或驱逐。`skylink_feedback_penalties` 记录实际施加的反馈惩罚次数。两个开关均默认关闭。
