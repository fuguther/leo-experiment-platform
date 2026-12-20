# 经典路由的实现范围

新策略都需要显式选择。沿用原配置可以复查历史结果。下表中的文献方法均为平台适配，尚未复核原论文性能。不得将新旧策略按相同名字混合汇总。

| routing | 建议图例 | 已实现机制及限制 |
|---|---|---|
| `brace_routing` | BRACE routing (ideal exchange) | [BRACE §V](https://arxiv.org/html/2611.34329v1) 的路由部分。同步链路快照、上周期端口队列时间平均、邻居最短方向最小均值、分级摘流、绕行指数分配、加性下限和瞬时重加权。排除包已访问的卫星。未实现 RCP。 |
| `elb_periodic` | BRACE ELB adaptation | 同一快慢层与防环，关闭式 23 的下限。若合法端口没有正权重则不选路。 |
| `dbpr_ddd` | DBPR-DDD (ideal exchange) | [Deng 等式 13–14](https://www.ece.uvic.ca/~cai/tvt23-leo.pdf) 的逐流 DDD 差分。按流 ID 分组，到达时记录与目的锚星的欧氏距离除以光速，发完或丢包时扣除。限内建 4-ISL 网格，以入口星和目的锚星限定矩形，支持跨缝。沿用链路 FIFO 和事件驱动服务，没有时隙内全网联合调度。 |
| `elb_transition` | ELB transition adaptation | [Taleb 等](https://doi.org/10.1109/TNET.2008.918084) 的邻居状态通知和比例分流。以节点最拥塞的 ISL 端口判级，主方向忙时按概率转至负载级别较低的备选。阈值和比例固定可配，没有动态参数估计、业务分类或完整级联规避。 |
| `dtdr_local` | DTDR local detour | [Jin 等 §3](https://www.mdpi.com/2076-3417/12/8/3802) 的提前绕行适配。用轨道传播时延计算主方向，依据控制缓存逐条检查候选后续路径的前 `control.vis_k` 跳，故障通告失效或恢复后解除规避。复用平台通告，未复现专用泛洪协议和原文三张预计算表。 |
| `shortest_propagation` | Orbital propagation SPF | 本地传播时延加轨道快照剩余传播时延。候选仍受本地可用性和准入规则限制，远端不读瞬时排队或全局故障真值。 |

## 实验约束

- BRACE 的周期从仿真零点开始。图按周期边界冻结，按目的锚星惰性求跳距。端口占用为等待中的数据和控制比特除以缓存大小，按连续时间积分，首周期为零。目的地沿用平台随时间更新的地面小区锚星，未找到锚星时可能无路可选。DBPR 此时按零距离记账，直至该包离开本节点。
- BRACE 的链路快照和均值交换、DBPR 的一跳队列交换、ELB 的状态通知均理想化。平台普通控制面可独立运行，未单独计入上述消息的带宽、时延和丢失。不能据此比较协议控制开销。
- Python 新周期路由默认 `brace_period_s=0.5`、`brace_a1=0.0005`、`brace_a2=0.01`、`brace_chi1=0.2`、`brace_chi2=0.3`、`brace_epsilon=1e-8` 和 `brace_kappa=128`。无下限对照忽略 epsilon。原生 C++ 的共享 SimConfig 和历史配置仍默认 κ=4，直接构造时显式指定。ELB 状态通知适配默认 `elb_warning=0.55`、`elb_busy=0.8`、`elb_reduction=0.3`，属于工程初值。
- 比较原生粒度时建议 DDD 选 packet，周期路由选 flowlet。统一粒度的对照另列。为同一比较固定业务和故障输入，并在共同适用场景重算均值。注入自定义邻接表或使用 3-ISL 时排除 DDD，禁止自动换成旧 dbpr。
- 调参和测试分别创建 analytic 计划，显式填写相同的两组互斥种子，例如 `validation_seeds=[201,202,203]`、`eval_seeds=[101,102,103]`。设置 `metadata.baseline_phase` 为 `validation` 或 `test`，解析器核对计划中所有任务的种子集合。未声明阶段的历史计划保留旧行为。跨计划的一致性、逐配置覆盖和选参冻结需另行核验。以下配置仅作运行示例，尚未在本平台验证集调优。

```python
from leo_fast.config import bind_config

cfg = bind_config(dict(routing="brace_routing", granularity="flowlet",
                       brace_period_s=0.5, brace_kappa=128, brace_epsilon=1e-8))
```

## 历史结果的图例

| 历史 ID | 图例 |
|---|---|
| brace | 跳数与通告负载加权的双层启发式 |
| dbpr | 地表距离进度与队列惩罚 |
| elb | 三级负载优先选路 |
| dtdr | 死端单跳反馈避让 |
| ti_lfa_srdt | 局部下游优先修复，不声称 [RFC 9855](https://www.rfc-editor.org/rfc/rfc9855.html) 的段列表和无环保证 |
| llb | 网格曼哈顿顺序偏转，固定 25% 反序，文献出处待确认 |
| shortest_delay | 含排队的通告时延和轨道回退 |
| flowlet_ecmp | 等跳候选流片哈希 |
| ddv | 平台分布式距离向量对照 |
