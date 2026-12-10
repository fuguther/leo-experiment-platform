# LEO 平台 C++20 实验合同

开发验收以固定源码、原生构件、配置、输入哈希和封签回执为依据。

## 体检判据

固定诊断种子 101。每格检查提交、输入、配置、正常退出和包/比特守恒。负载比较使用同一个物理快照下求出的容量，配对策略共享同一输入轨迹。跨洋主锚点为纽约至伦敦。S1 轻载检验使用以发出时刻入组的稳态送达比例。计时记录工作进程端到端墙钟、模拟器阶段与并发吞吐。

| 闸门 | 可判定条件 |
| --- | --- |
| G1 千星路由 | 72×22，30 s，warmup 5 s，vis_k=2，ρ=0.40。shortest_delay、composite_spf、ELB、DBPR、BRACE 逐臂稳态送达 >95%，单次墙钟 ≤45 s。单独报告 60 s 与 16 核吞吐合同。 |
| G2 S1 相变 | 66 星，ρ=0.40/0.85/1.15/1.50。轻载送达 >95%。ρ=0.85 或 1.15 的最大 ISL 利用率 ≥0.80，列出 shortest_delay、ELB 5 ms、DBPR、BRACE、SkyLink-MAB 的同输入指标及数值并列。 |
| G3 S2 队列管理 | 同输入 BDP 配对。ISL 上 Tail-Drop 发生拒绝，Head-Drop 发生驱逐且有 ECN 标记。报告大象和小鼠组送达、完整流 FCT、已送达包 P99，以及全体 filtered delay。 |
| G4 S3 瓶颈 | `isl_only` 有 ISL 排队丢包，`gsl_coupled` 共享网关可观测溢出并伴随 P99 上升。瓶颈判据按稳态发包队列计数，并用该队列的首次网关与 ISL 丢包时刻核验先后。缺少稳态证据的旧回执不通过此判据。 |
| G5 S5 拓扑 | 用同一轨迹配对 72×22 和 24×66 各自的 3/4 ISL。检查 3 ISL 相对 4 ISL 的平均跳数与时延增幅，以及接入切换数 >0。 |
| G6 稳态扰动 | 保留故障或流量相位及无扰动对照。按稳态窗口比较 S6 区域毁伤、S9 热点迁移及 S10 日凌雨衰、固定过载背景流。影响由轨迹/回执中的送达、时延和命运变化判断。 |
| G7 RL 与 Hybrid | 一种子、PRIMAL-CVaR 和两层 DDQN-GAT 各跑 8 个 12 s episode。核查 loss、验证、权重和更新轨迹。PRIMAL 后期熵 >0.1 且拥塞时 λ>0；复用检查点的 Hybrid 冻结比较为零优化更新、0<回退比例<0.5，且处理等待下降。 |

小样本结果只用于闸门。解析实验以流量种子为实验单位，配对时对种子内差值计算 95% Student-t 区间。跨检查点评估汇总区分训练种子、评估种子和有效配对数。配对可共享模型或评估种子，汇总只报告描述统计。RL 训练种子和验证、held-out 评估种子互斥。冻结评估按检查点来源分别报告。缺失、超时、不适用、零效应及未收敛记录保留原状态。S8 TCP 沿用权限检查产生的状态。

声明 `measurement_premise: "routing_isl_bottleneck"` 的解析格必须显式启用 `routing_params.attempt_isl_admission`。判据使用稳态发包队列的 ISL 和接入丢包以及 warmup 后的 ISL 利用率。稳态到窗末仍在途的发包超过 10% 时，该格不能通过这个比较判据。旧回执缺少稳态字段时保留为证据不足。配对解析与学习策略时，显式统一该开关，并记录检查点训练时所用的队列语义。

批次先做小样本预验，再用实测的单格耗时排列计划。为长格设置作业级墙钟上限时，可用 `--job-order plan --progress --job-timeout-s <seconds>`。超时模式每格独立进程，日志显示进入各阶段和运行中的墙钟，超时或异常退出产生失败回执。按测得的每格峰值内存控制 `--workers` 与内存准入预算。已有合格回执可复用，仅在明确重试失败时启用 `--retry-failed`。

## 构建和测试

```sh
python -m pip install 'pybind11>=3.0'
cmake -S cpp_core -B out/build-release -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build out/build-release --parallel 4
ctest --test-dir out/build-release --output-on-failure
python -m pytest -q cpp_core/tests leo_fast/tests
```

CUDA 回归和具备网络管理权限的 TCP 回放需要相应的 Linux 运行环境。工程测试通过后仍需独立的科研门禁和完整的配对回执。

## VM 不可变安装

`CODE/scripts/remote/publish-release-remote.sh` 从精确 Git 提交打包 `leo_fast/`、`cpp_core/` 和 `pyproject.toml`。通过 `T1_REMOTE_RUN_PYTHON` 选择装有 pybind11 和运行依赖的 VM 解释器。需要指定编译器或 CMake 路径时，可用 `T1_REMOTE_CXX` 和 `T1_REMOTE_CMAKE`。发布包在 VM 编译和验证原生扩展后才进入 release 库。已安装 release 绑定源清单、原生构件哈希、Python ABI、工具版本和依赖清单哈希。重建依赖环境仍需保存解释器和依赖包。

诊断和开发入口支持 `python3 -m leo_fast.experiment_runner`。通过外层 `--config` 传入 VM 上的计划文件。运行器保存计划快照、注入固定源码清单，并把 batch 输出留在该 run 的 `batch/` 下。运行时使用安装原生扩展时的 `T1_REMOTE_RUN_PYTHON` 环境。外层回执绑定已安装构件的身份。`--development-release` 安装保留现有 VM 正式指针。
