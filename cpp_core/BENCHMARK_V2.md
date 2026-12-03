# C++20 / PyTorch 平台 v2 实测

## M1 · 66 星 G4 无 profiler 基线

### 代码与输入身份

- 旧 Python / TensorFlow 使用 Phase 0 development release，源码提交 `110225bf214a87fe00843891245de7af0b1c1562`，artifact SHA-256 为 `8b58779cf4f42572f2a67dcefc53a6125df25a580e60ad9a477af4a235416472`。输入配置来自 MLP 和 GAT 归档 run。
- C++20 / PyTorch v1 使用 `81e88351cfda6755fea73a3ab037ff7885b1dace`，Git tree 为 `fc9e19dfae64277ccbe939638a90d27ee28c4406`。Mac 和 VM 的 `git archive --format=tar` 内容 SHA-256 一致，为 `620a2eeb4a38a0988b4b2d8fbc900274740bae0fd9f34182198fa56c6e155e3f`。VM 样本位于隔离环境的 `m1-81e8835.2BFd7bF9`，属于开发诊断。
- 两臂消费相同 CSV，SHA-256 为 `76c464480e9fb1ea87d3327a8f0fce22559eca62a60830c97282b7bb139e0223`，包含 20,018 包、240,216,000 bits。两端使用相同网格中心（26.5°N、22.5°E 与 1.5°N、1.5°E）。C++ 适配器按有序源宿对分配稳定 `flow_id`，保留到达时刻和包长。两端采用 seed 7、60 秒终点、shared DDQN、批大小 32、更新间隔 4 条已结算样本。保留 B0 的 1 Mbps ISL 和 100 Mbps GSL 以对照同一输入。
- 旧臂的静态 `markovian` 初始匹配、SimPy 事件、控制面台账和 TensorFlow 学习，与新臂的 Walker 网格、原生物理事件、缓存广播及 PyTorch 学习保有实现差异。尤其旧 GAT 的编码器为 64 维、2 头，新 GAT 为 32 维、4 头，且外层结构不同。旧探索退火为指数，新探索退火为线性。事件、转发决策和优化计数用于解释各自的工作量，计时结果用于诊断整套实现。

### 计时与输出

每种实现及模型各启动两个单进程。CPU 绑定和线程数在驱动中固定。核心段从构建完毕后开始，到仿真推进、最后一次更新及收口结束。端到端段从驱动入口开始，包含导入、配置与 trace 解析、构建、训练、收口和写出一份公共聚合 JSON。两个计时段均无 profiler。各进程独立以 Linux `ru_maxrss / 1024` 记录 MiB，核心测量的证据文件在计时结束后写出。

公共输出包括终点、事件、决策、transition、更新数，发出、送达、终端丢弃、收口在途的包数及比特数，双守恒差和 trace SHA-256。旧内核在内存中仍维护逐包事件与控制台账。v1 接口只导出聚合摘要，因此可对齐的端到端计时范围是上述公共聚合输出。旧平台完整逐包导出仍由 [Phase 0 报告](BENCHMARK_BASELINE.md) 描述，该历史计时含 profiler。

### 结果

旧臂与 v1 均以单进程、CPU 0、学习框架 1 线程运行。

| 模型 / 口径 | 旧臂秒 | 旧臂 RSS MiB | 旧臂秒 / 万事件 | 旧臂输出 bytes | v1 秒 | v1 RSS MiB | v1 秒 / 万事件 | v1 输出 bytes | 旧臂 / v1 墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP / 核心 | 195.296 | 2,759.37 | 0.4275 | 0 | 101.216 | 730.45 | 0.5781 | 0 | 1.929× |
| MLP / 聚合端到端 | 197.945 | 2,760.05 | 0.4333 | 317 | 105.495 | 729.10 | 0.6025 | 327 | 1.876× |
| GAT / 核心 | 254.041 | 3,042.76 | 0.5561 | 0 | 652.361 | 1,535.00 | 3.6839 | 0 | 0.389× |
| GAT / 聚合端到端 | 257.677 | 3,044.34 | 0.5640 | 317 | 660.793 | 1,529.16 | 3.7315 | 327 | 0.390× |

下表使用核心臂的仿真计数。同一平台同一模型的聚合臂也核对这些计数。包数顺序为发出 / 送达 / 终端丢弃 / 收口在途。

| 模型 / 实现 | 事件 | 转发决策 | 已结算 transition | 更新 | 包数 | 包 / 比特守恒差 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MLP / 旧 Python | 4,568,392 | 38,216 | 28,614 | 7,146 | 20,018 / 9,552 / 0 / 10,466 | 0 / 0 |
| MLP / v1 C++ / PyTorch | 1,750,864 | 150,452 | 149,533 | 37,376 | 20,018 / 16,321 / 481 / 3,216 | 0 / 0 |
| GAT / 旧 Python | 4,568,630 | 38,204 | 28,601 | 7,143 | 20,018 / 9,547 / 0 / 10,471 | 0 / 0 |
| GAT / v1 C++ / PyTorch | 1,770,844 | 161,124 | 159,664 | 39,909 | 20,018 / 15,278 / 666 / 4,074 | 0 / 0 |

### 复跑入口

使用隔离评测目录中的 `gates-linux.sh`、`benchmark.sh old` 和 `benchmark-native.sh native`。两个 benchmark 脚本均从评测目录启动，以每臂 1,800 秒为上限，在 CPU 0 串行执行。复跑单臂时，先用 `mkdir <output-dir>` 创建全新的输出目录，再用 `taskset -c 0 <python> -B <g4_v1.py> <old|native> <core|aggregate> <config> <trace.csv> <output-dir>` 启动一次。旧臂使用 B0 Python 和旧 release 的 `PYTHONPATH`。新臂使用隔离 Python，`PYTHONPATH` 包含 v1 Release 构建的 `python` 子目录及 v1 源码根。诊断驱动见 [g4_v1.py](benchmarks/g4_v1.py)。

`environment-identity.txt`、`requirements-old.freeze`、`requirements-native.freeze` 和 `toolchain-explicit.txt` 记录 VM 上实际安装和运行的身份。计时以各臂目录中的 `exit.txt`、`timing.json`、`process.log` 以及聚合臂的 `summary.json` 为依据。旧臂的驱动 SHA-256 为 `552777c17f0f0b491d37a97a9bc17f1ef847ef289bc030f04b06c2daaebddf19`，新臂为 `d5dd7eccca4b4305f374cc93c2a5294dfbf42f00edd2529aabaa74bec55aa5fe`。两驱动唯一差异是 v1 配置组装时将旧 `GAT` 标签映射为 `gat`，旧臂路径不执行该映射。

## M2 · 无训练单进程候选诊断

在同一 Linux aarch64 VM 的隔离环境中，用 Python 标准库驱动 Release `_leo_core`，两种规模均使用 `shortest_hop`、固定平局规则，并模拟 60 秒。核心墙钟包括 `run_until` 和收口。构建加仿真从核心对象构造前开始计时。RSS 用 `ru_maxrss / 1024`。为定位 M2 集成问题，66 星和 1,584 星使用各自的输入与控制配置。数据绑定到候选清单 `8412a353d292207db3ca799ee894bce3c04304dd42c91d95c1d011bdc33f7ffe`，对应未合入候选。

| 用例 | 仿真核心墙钟 s | 构建加仿真墙钟 s | 峰值 RSS MiB | 发出 / 送达 / 终端丢弃 / 收口在途 | 事件 | 包 / 比特守恒差 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| v1 · 66 星 | 3.909570 | 3.925104 | 30.91016 | 6,000 / 3,000 / 0 / 3,000 | 1,264,682 | 0 / 0 |
| M2 候选 · 66 星 | 2.300956 | 2.316707 | 32.72656 | 6,000 / 3,000 / 0 / 3,000 | 1,264,771 | 0 / 0 |
| M2 候选 · 1,584 星 | 71.695675 | 71.923320 | 603.28125 | 20,000 / 4,999 / 4,900 / 10,101 | 49,484,596 | 0 / 0 |

66 星的 v1 精确对拍退出 1。FateLedger 和 7,500 次决策一致，最大时延由 3.004941 秒变为 4.286491 秒，p99 由 2.405786 秒变为 2.439205 秒，另有排队时延和利用率差异。事件计数和实际缓存命中计数单独列在对拍日志中。66 星候选计时仅作故障定位。1,584 星 Shell-1 冒烟退出 0，配置 72 轨道、每轨 22 星，实际发送 22,815,936 次控制传输。A100 训练和 24 核多进程吞吐待后续里程碑。

复跑在 VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-gate.31OmZ7GU` 内执行。设 `PYTHONPATH="$PWD/release/python:$PWD/source"`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 和 `CUDA_VISIBLE_DEVICES=-1` 后，分别运行 `timeout 180 ../py/bin/python -B vm_case.py parity66` 及 `timeout 180 ../py/bin/python -B vm_case.py smoke1584`。已测产物为 `parity66.retry.json`、`smoke1584.retry.json`、`parity-check.retry.log` 和 `parity-diagnostics/`。

## M2 · 最终无训练单进程实测

Linux aarch64 VM 隔离目录 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-accept.lXyBXhso`。候选清单 SHA-256 `0d65a585c359882daadffdc6eb129d71e32417bc68b4ba5bf23bb75c478b1f5a`。Release `_leo_core` 由标准库 Python 驱动，`shortest_hop` 使用固定平局规则，两个进程分别模拟 60 秒，训练更新均为 0。计时和 RSS 口径沿用前一节。66 星纳入节点、ISL、GSL 故障，采用动态 DVB-S2X、极区关断和异步切换。

| 用例 | 仿真核心墙钟 s | 构建加仿真墙钟 s | 峰值 RSS MiB | 发出 / 送达 / 终端丢弃 / 收口在途 | 事件 | 包 / 比特守恒差 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| v2 M2 · 66 星 | 2.948156 | 2.961661 | 34.574219 | 6,000 / 3,000 / 0 / 3,000 | 1,264,676 | 0 / 0 |
| v2 M2 · 1,584 星 | 78.482059 | 78.660917 | 606.839844 | 20,000 / 4,999 / 4,900 / 10,101 | 49,484,594 | 0 / 0 |

66 星与 v1 的可比摘要和 FateLedger 均精确一致，`check_parity.py` 退出 0。事件数与缓存有效读取次数按各版本定义原样记录。最终 Shell-1 实跑 72 轨道、每轨 22 星，22,815,936 次控制传输。计时和摘要以 `gate-parity66.json`、`gate-smoke1584.json`、`gate-parity-check.log` 和对应退出码为准。两臂每案一笔性能采样。A100 训练和 24 核多进程吞吐在后续里程碑实测。

## M2.5 · 审计修复后的单进程复测

在同一 Linux aarch64 VM 上沿用 M2 最终的两个 `shortest_hop` 用例及计时口径。M2.5 基线提交为 `44197e9ed1ad6ca3f48cbe131ca86c6ba276ccb5`，实跑候选清单 SHA-256 为 `0dcb917acad24b9e5bd2e0d22339a69ba07088935f74966a2d5921bdcc25686a`。两用例均为 60 秒、无训练，各一笔性能采样。

| 用例 | M2 核心 s | M2.5 核心 s | M2.5 构造加仿真 s | M2 RSS MiB | M2.5 RSS MiB | M2.5 事件 | 包 / 比特守恒差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 66 星 | 2.948156 | 2.998700 | 3.011633 | 34.574219 | 35.781250 | 1,264,676 | 0 / 0 |
| 1,584 星 | 78.482059 | 80.937357 | 81.114885 | 606.839844 | 608.359375 | 49,484,594 | 0 / 0 |

66 星在配置及到达轨迹摘要 `e84b0f2dbdbbef6dfa2edfb402b21df869734615ce7233490134ff995d422d5c` 下发出 6,000 包、72,000,000 bits，送达 3,000 包。原 v1 对拍工具对可比行为和 FateLedger 精确核验通过。Shell-1 72×22 星在摘要 `79a070f6911fe8397298382840d6a1ca1660d78eedc69bd8160da35119de43f3` 下发出 20,000 包、240,000,000 bits，送达 4,999 包、终端丢弃 4,900 包、收口在途 10,101 包。M2 与 M2.5 的 Shell-1 事件数均为 49,484,594，控制传输均为 22,815,936 次。

Shell-1 单次实测核心墙钟较 M2 高 3.13%，未达到原预估的 20–30 s。局部事件扫描、控制树和成员查询已按审计方案调整，本轮只有成对的单次采样，尚无可归因的性能结论。A100 对照与 16 进程吞吐在后续阶段以独立运行测量。

复跑与原始证据位于 VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m25-candidate.AObvFxXm`。使用 `bash validate-linux.sh` 执行构建、门禁、66 星对拍和 Shell-1 冒烟。计时、退出状态和输入摘要以 `parity66.json`、`parity-check.log`、`smoke1584.json`、`smoke1584.time` 与各 `*.exit` 为准。

## M3 · VM Gate V3 训练与冻结闭环

Linux aarch64 VM 中的同一 6 星、128 包小环使用 PyTorch `2.11.0+cu128`。每模型、每设备一笔，seed 为 7、batch size 为 16，CPU 各数值库为单线程。墙钟包含仿真循环及权重同步，A100 一列为 CUDA 已分配峰值。CPU 和 A100 的同模型更新次数一致。冻结评估在 CPU 运行，检查输出相等、参数未改动、更新为 0 和双守恒差为 0/0。

| 模型 | 更新 | CPU 仿真和训练 s | A100 仿真和训练 s | CUDA 峰值 bytes | 冻结送达 / 发出 | A100 回载前向最大误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDQN-MLP | 117 | 0.252992 | 1.028101 | 18,123,776 | 0 / 128 | 2.9802322e-08 |
| DDQN-GAT | 79 | 0.677099 | 0.781010 | 19,833,856 | 128 / 128 | 5.9604645e-08 |
| Residual-BP | 69 | 0.148751 | 0.207637 | 18,123,776 | 128 / 128 | 5.9604645e-08 |
| PRIMAL-CVaR | 91 | 0.871559 | 1.412188 | 19,943,936 | 67 / 128 | 2.9802322e-08 |

PRIMAL 的最大采样成本为 `0.0003333330387`，A100 末次 `cvar_est=0.08164515`、`lam=0`、`alpha=0.1946896`、`entropy=0.09896181`。成本分布目标用独立的 64 点分位采样，策略读取 IQN 上尾。当前 ReplayBatch 公开下一状态掩码，策略更新在带合法动作掩码的非终止下一状态上取样。[He 等，§III-D](https://arxiv.org/html/2510.27506v1#S3.SS4)

原始证据在 VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m3-candidate.x3GNTPq0`，包括 `release.log`、`sanitize-reference.log`、`cuda.log`、`cuda-artifacts/` 和各退出状态。源码基线 `a5b4788f72407aee26ce0ed9259069254db0f80b`，候选清单摘要 `873c8915780aa5cb6fb0e4276c5ff2018d8707f755ed17f2a214a9d86bf165ee`。逐模型配置/输入与 checkpoint 摘要均在 `GATE_V3_RECEIPT`。这组小样验证接线，DDQN-MLP 冻结臂实际未送达，未用作策略效果或设备加速比结论。

## M4 · 纯 C++ 单进程与 16 进程最终实测

### 身份与口径

- 代码基线：`32bf9bf894b7786a4fac7ac87bf5b1b8247c6b9a`。
- 1/16 进程证据目录：VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m4-parallel.32bf9bf`，`overall.exit=0`。
- 候选源码清单 SHA-256：`9806197814dbcc568c5d0b4dbc3fa9429ae838673c37fb2579d041dc2f663ddd`。
- Release `_leo_core` SHA-256：`a51350a43215affe436aa4108cc3eb604a2be20bd811de1490dc285564925979`。
- 每次运行均为 60 秒、`shortest_hop`/`tie_break=fixed`、训练 0、CPU 数值线程 1。16 进程同时启动，每进程独立 seed 和配置摘要。RSS 由 100 ms 周期采样进程树总 RSS；单进程 RSS 另由 `ru_maxrss` 记录。
- 32 次运行的双守恒差全部为 `0/0`。正式指针 SHA-256 在前后均为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。

### 结果

| 用例 | 单进程墙钟 s | 单进程峰值 RSS MiB | 16 进程墙钟 s | 16 进程吞吐 runs/min | 总采样 RSS MiB | 吞吐加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 66 星 | 3.204973 | 35.805 | 3.337729 | 287.621 | 574.988 | 15.363× |
| 1,584 星 | 80.150011 | 607.469 | 82.975025 | 11.570 | 9,728.043 | 15.455× |

66 星单进程核心墙钟为 3.010569 秒；1,584 星单进程核心墙钟为 79.526292 秒。16 进程组中最大单进程 1,584 星核心墙钟为 82.157237 秒，说明 16 进程并发仍在 24 CPU 资源预算内完成，没有靠缩减仿真时长换吞吐。

### G4 归档 trace 配对

此前同一 20,018 包归档 G4 trace 的 `m4-g4-archived.P7x92RLh` 目录仍保留旧 Python 与新 C++ 的配对证据。该组使用较早的 M3 候选 binding，而不是上表 exact M4 commit，因此仅作为仿真引擎量级对照，不冒充最终 M4 复测。

| 实现 | 核心 s | wall s | 峰值 RSS MiB | 包数：发出/送达/丢弃/在途 |
| --- | ---: | ---: | ---: | --- |
| 旧 Python | 173.986 | 200.958 | 2,717.223 | 20,018 / 9,566 / 0 / 10,452 |
| M3 候选 C++ | 2.747398 | 3.238039 | 89.793 | 20,018 / 9,795 / 0 / 10,223 |

两臂双守恒差均为 `0/0`。该对照支持“G4 主要瓶颈来自旧 Python/训练侧而非最终 native 仿真”的诊断，但训练侧与设备加速必须看下节 A100/CPU 配对结果，不能用仿真数据代替。

### 1,584 星 16 进程代表矩阵

最终 M4 source manifest 下的 40 个 1,584 星代表作业（S1、S2、S4、S5、S6 × 5 个在线路由臂）全部 `success`，并行墙钟 `105.918349 s`，worker 墙钟和 `1,108.047143 s`，有效并行度 `10.461×`，调度吞吐 `22.659 jobs/min`。这批作业统一 3 秒 horizon，仅用于快速门禁和调度吞吐，不用于路由优劣结论。原始回执在 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m4-final.32bf9bf/matrix/receipts/`。

### A100 40 GB 与单核 CPU 配对训练

见下文“M4 · A100/CPU 训练配对”小节。

## M4 · A100/CPU 训练配对

### 口径

- 代码基线：`32bf9bf894b7786a4fac7ac87bf5b1b8247c6b9a`。
- VM 目录：`/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m4-a100.32bf9bf`，8 个 `.exit` 与 `overall.exit` 均为 0。
- 同一 S1 大西洋走廊输入、66 星、2.5 秒仿真、0.5 秒 warmup、`flowlet`、`batch_size=128`、`train_every=16`、单训练 seed 7；每模型先 CPU 再 A100 运行。CPU 使用单数值线程。
- `train_and_sim_wall_s` 包含仿真推进、梯度更新和权重同步；`mean_train_step_s` 只统计算法实际执行的训练步。A100 为 `NVIDIA A100-PCIE-40GB`，CUDA 峰值来自该进程。
- 8 个回执的包/比特守恒差均为 `0/0`。CPU 与 A100 的运行轨迹并非完全相同，因此更新数不必相同；下表不把不同更新数伪装成确定性相等。

### 结果

| 模型 | 设备 | wall s | 平均训练步 s | 更新 | 进程峰值 RSS MiB | CUDA 已分配 / 保留峰值 bytes | CPU/A100 wall 比 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| DDQN-MLP | CPU | 22.729791 | 0.002434 | 6,808 | 854.43 | 0 / 0 | 0.928× |
| DDQN-MLP | A100 | 24.497719 | 0.002635 | 7,008 | 1,531.52 | 18,372,608 / 23,068,672 | 0.928× |
| DDQN-GAT | CPU | 180.972343 | 0.034058 | 5,031 | 4,226.58 | 0 / 0 | 4.925× |
| DDQN-GAT | A100 | 36.747322 | 0.007203 | 4,132 | 4,919.28 | 37,444,608 / 52,428,800 | 4.925× |
| Residual-BP | CPU | 14.625488 | 0.002405 | 4,290 | 850.66 | 0 / 0 | 0.874× |
| Residual-BP | A100 | 16.735759 | 0.002882 | 4,306 | 1,516.64 | 18,372,608 / 23,068,672 | 0.874× |
| PRIMAL-CVaR | CPU | 111.705807 | 0.021974 | 4,844 | 878.70 | 0 / 0 | 1.677× |
| PRIMAL-CVaR | A100 | 66.591484 | 0.012753 | 4,862 | 1,633.04 | 34,278,400 / 46,137,344 | 1.677× |

结论边界：

- A100 的可归因加速集中在 GAT（4.925× wall、4.729× 单步）和 PRIMAL-CVaR（1.677× wall、1.723× 单步）。
- MLP 和 Residual-BP 在小批量、短 episode 上受仿真主导且 kernel 较小，A100 比单核 CPU 慢，不能宣称所有模型都有 GPU 加速。
- 本实验验证 40 GB A100 可用、训练/同步/守恒闭环可用，不是多 episode 收敛实验；收敛、held-out 与 OOD 泛化结论属于 M5 E3。
- 原始 8 个 `receipt.json` 位于上述目录，每个 receipt 记录 binding SHA-256、bundle trace/digest、config digest 和双守恒差。

## M5 · 长航程控制可见性与最终实验门禁

### 身份与门禁

- M5 长航程修复后的最终代码基线为 `45235073c5a569a1a9a588158c8344df9ea9e389`。该提交在保留旧默认 `control_vis_k=2` 的前提下，为 S3/S5/S6 场景暴露严格校验的 `control_vis_k` 入口；E2 长航程计划显式写 `vis_k=6`，S2 保持 `vis_k=2`。
- VM 隔离目录为 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m5-vis6.4523507`。Git bundle 在 VM 上克隆为完整 `.git` 检出，避免 Git-mode provenance 测试因源码归档无 `.git` 误报。
- `source-manifest.json` SHA-256 为 `1b02c651fedde15e0ff11884119c98c2ce57cd7cdea3b33141804622baa37476`；Release binding SHA-256 为 `a51350a43215affe436aa4108cc3eb604a2be20bd811de1490dc285564925979`；候选清单 `candidates.SHA256SUMS` 覆盖 425 个 tracked files，SHA-256 为 `f289c2de59f661b5fc6cae79d3cdad0aa05f44dc29d5c06aa021a81c7cd46a27`。
- VM Release：CTest `5/5`，完整 Python `205 passed`，退出 `0`。VM Debug ASan/UBSan：CTest `5/5`，完整 Python `205 passed`、`2` 个 NumPy 弃用警告，退出 `0`。原生 CTest 和独立 `_leo_core` 生命周期在无抑制 `detect_leaks=1` 下退出 `0`；完整 Python 使用 `detect_leaks=0`。
- Mac 最终源码：Release 与 Debug CTest 各 `5/5`；完整可用 Python 集合 `193 passed, 12 skipped`，退出 `0`。Mac 缺 SciPy/SGP4 的可选用例跳过，没有冒充 VM 通过。
- VM `/data/论文/leo-t1-wt/CURRENT.json` 在修复和门禁前后 SHA-256 均为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。

### 15 秒诊断（不是最终 60 秒实验）

在 S1/S3/S5/S6 上使用 seed 101、`shortest_hop`、60 Mbps（S3 为 isl_only）、`warmup_s=0`、15 秒和 0.5 秒控制周期，比较 `control.vis_k=2` 与 `6`。这些是发现场景默认值不匹配的单作业诊断，不替代最终 5-seed 矩阵。

| Scenario | vis_k=2 delivery | vis_k=6 delivery | vis_k=2 decisions | vis_k=6 decisions |
| --- | ---: | ---: | ---: | ---: |
| S1 | 0.371540 | 0.872439 | 79,144 | 313,854 |
| S3 isl_only | 0.000000 | 0.706420 | 0 | 629,369 |
| S5 | 0.127824 | 0.884295 | 37,751 | 915,919 |
| S6 regional_damage | 0.083271 | 0.744064 | 14,465 | 351,380 |

结论：在长航程流量中，仅靠本地 2-hop 通告使依赖 `LocalCache` 的在线策略无法发现远端目标或无法完成多跳路由；该现象不等于“策略本身弱”，也不能解释为拥塞机制收益。修正后的 E2 矩阵必须显式记录 `control.vis_k=6`。原始诊断在 VM 的 `m5-split-32bf9bf/diagnostics/`，它们是 pre-fix 证据，不进入最终数据表。

### E2 最终执行边界

- E2 tier1 六组均绑定 `4523507`，每组 `9` 个 analytic arms × `5` 个 seeds = `45` 个作业，使用 16 workers；六组共 `270/270` 成功。S1/S3/S5/S6 使用 `control.vis_k=6`，S2 使用 `2`。所有 LLB 关闭控制面，所有 `flowlet_ecmp` 使用 `flowlet` granularity，所有组使用 `control.interval_s=0.5`。
- 该 E2 的 `elb` 是 500 ms 共同控制周期变体，不是规格中的 2–5 ms tuned ELB；`brace` 的 20 ms 快层也没有单独扫参。表中只能比较本配置的在线行为，不能宣称 tuned ELB/BRACE 上限。
- tier2 的 60 秒 × 5-seed S1 在运行 30 分 19 秒后仍无完成回执，按预算中止；tier2 S5/S6 未启动。随后执行的 1,584 星、1-seed、5 秒 S1 诊断在 11 分 07 秒后仍无回执，也中止。两者都保留为预算中止，不是 pass、fail 或基线排名。1,584 星的快速可执行性证据仍是 M4 的 40 作业代表矩阵。
- final tier1 原始回执、逐 seed 聚合与 wall-clock 位于 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m5-vis6.4523507/vis6-final-e2-tier1-*/`。这些 60 秒、5-seed 运行属于机制/基线实验，不作为 M4 的单进程性能或 A100 性能基准；M4 的计时数字不因 M5 重新解释。
- E1 机制实验仍在较旧 L2 可见配置 `32bf9bf` 上运行；E2 的可见性修正只通过显式计划覆盖，不改变 E1 已记录的默认实验。
