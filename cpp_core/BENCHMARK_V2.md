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
