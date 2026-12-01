# Phase 0 · 旧 Python 平台基线

## 源码与执行环境

开发分支为 `feat/cpp20-pytorch-core`，从本地和 GitHub 当时共同的 `main` 提交 `5424177c0dcd186d0149a2591c86cd0b1e64dab5` 拉出。Git tree 为 `a1c9bd8bbdca853190fa7af94566869efe9b609b`。VM `CURRENT.json` 的安装校验通过并指向同一源码提交。

| 检查 | Mac | VM |
| --- | --- | --- |
| 平台 | Darwin arm64 | Linux aarch64，glibc 2.39 |
| C++ 编译器 | Apple Clang 21.0.0，Homebrew GCC 15.2.0。两者均实跑 C++20 `std::span` 及 `-O3 -march=native` 探针。默认 `g++` 指向 Apple Clang。 | SSH PATH 和两个已知 Python 环境的 bin 中未发现 C++ 编译器。Python 的构建元数据为 GCC 14.3.0。 |
| CMake / pybind11 / scikit-build-core | CMake 不在 PATH，所查解释器未安装三个 Python 分发包。 | CMake 不在 PATH，两个已知 Python 环境未安装这三个分发包。 |
| Python / PyTorch | 默认 CPython 3.14.2。抽查 Homebrew 和 uv 的 CPython 3.9 至 3.14，均未发现 torch。 | 锁定基线环境为 CPython 3.11.15、TensorFlow 2.13.1、NumPy 1.24.3、SimPy 4.0.1。已有独立的 CPython 3.11.15 / PyTorch 2.15.0+cpu 环境，已实跑张量计算，`torch.cuda.is_available()` 返回 false。 |
| VM 容量快照 | — | cgroup v1 配额等效 24 CPU，内存上限 64 GiB，`/data` 约 442 GiB 可用。开跑前未见平台仿真进程。A100 PCIe 40 GB 空闲，基线固定为 CPU。 |

两个架构输入的 SHA-256 分别为 `c4db30d6b817d238fb198ab245037c1d0138128113c5507be1a09de9e2dc453d`（规格书）与 `8855a922654d7d5aba3815d23b0329bee6c57d443cfb2297e308ae8532f80aa0`（任务书）。

## 基准场景与测量口径

仓库原有 60 秒 `smoke.yaml` 使用 24 星、2 秒控制周期和无学习。按任务书 Phase 3 的参数组合，从旧版本配置字段定义新的 60 秒诊断场景。使用 66 星、6 轨、550 km、53° 倾角和 seed 7，采用两个地面站点、均匀 4 Mbps 注入、12,000-bit 包、1 Mbps ISL、100 Mbps 接入、50 ms 真实控制广播、800-bit 控制包、`vis_k=2` 与 shared DDQN。两个串行运行分别使用 `flat_mean` MLP 和 `GAT`，配置仅改 `routing.contract`。训练批大小为 32，满批后每 4 条 transition 更新一次。旧内核沿用主线所支持的静态 `markovian` 初始匹配，`recompute_interval_s=null`。

当前 release 运行器只执行 release 内的 `CODE` 入口。开发提交 `110225bf214a87fe00843891245de7af0b1c1562`（本地 `bench/cpp20-phase0`）增加两个 YAML 和 `CODE/scripts/profile_cpp20_baseline.py`。旧仿真、几何、学习源码和依赖锁经 diff 核对，这次与 `main` 一致。开发 release `110225bf214a87fe00843891245de7af0b1c1562-b7393a37f15967060537cdc5628b275c7290d69b1922ed05175435b230094d85` 的 artifact SHA-256 为 `8b58779cf4f42572f2a67dcefc53a6125df25a580e60ad9a477af4a235416472`。VM 内已验证发布，渠道为 development，GitHub 备份标识为 `remote_backup_pending`。通过已有 runner 的 `diagnostic`、独立 run-id、单个资源组串行执行，首轮 MLP（`cpp20-b0-20261202-mlp`）在写出模型并开始发布仿真证据后触发 540 秒上限（SIGTERM，退出码 -15），未产生 pstats。随后沿用同一 release、配置和种子，在新 run-id 下串行执行两臂，单臂上限设为 1,800 秒。

`time.perf_counter()` 包住 `cProfile.Profile.runcall`，包含首次导入、配置和流量编译、仿真推进、学习及回执写出。峰值 RSS 取 Linux `ru_maxrss`，单位 KiB，表中换算为 MiB。可选 monitor、decision log 和 timeline log 均关闭，保留默认回执和 ledger 写盘。CPU 路径将 TensorFlow intra/inter、OMP 和 OpenBLAS 线程配置为 1。计时含 profiler 开销，阶段三应使用同口径剖析，或为旧、新平台各量一组无剖析的墙钟时间。

## B0 实测结果

两臂均自然到达 60.0 仿真秒。VM 的固定 release 检查与两份 run receipt 文件集校验均通过。两臂共享 trace SHA-256 `76c464480e9fb1ea87d3327a8f0fce22559eca62a60830c97282b7bb139e0223`，旧仿真代码 SHA-256 `61eba015c3049649858ab516ecb507a03388507076c30cfb26f41d0f94a35ad1`。

| 指标 | MLP | GAT |
| --- | ---: | ---: |
| cProfile 墙钟（s） | 594.335 | 664.478 |
| 峰值 RSS（MiB） | 8,858.0 | 9,046.7 |
| 处理事件 | 4,568,392 | 4,568,630 |
| 墙钟秒 / 万事件 | 1.301 | 1.454 |
| 发出 / 送达 / 终端丢弃 / 在途数据包 | 20,018 / 9,552 / 0 / 10,466 | 20,018 / 9,547 / 0 / 10,471 |
| 包数 / 位数守恒差 | 0 / 0 | 0 / 0 |
| 控制面快照 / 队列溢出实例 | 79,266 / 161,609 | 79,266 / 161,583 |
| DDQN 决策 / 更新 | 38,216 / 7,146 | 38,204 / 7,143 |

下表按 `pstats` 独占时间 `tottime` 分类，每个函数计入一次。SimPy 含可识别的 heapq 原语。BFS 包含普通、多源和控制广播 BFS。几何以 `model.py`、`link_budget.py` 归类，观测以 `rl/observations.py` 归类，RL 含其余学习模块和 TensorFlow/Keras。序列化与 I/O 含标准 JSON、回执和可识别的文件操作。没有可靠模块归属的通用原语留在其他项。

| 独占耗时 | MLP | GAT |
| --- | ---: | ---: |
| SimPy / 堆操作 | 30.52 s (5.14%) | 32.56 s (4.90%) |
| BFS | 16.91 s (2.84%) | 16.98 s (2.56%) |
| 几何与链路预算 | 97.04 s (16.33%) | 101.90 s (15.34%) |
| 观测与奖励 | 3.78 s (0.64%) | 9.16 s (1.38%) |
| RL / TensorFlow / Keras | 16.81 s (2.83%) | 67.63 s (10.18%) |
| 日志、序列化与文件 I/O | 130.61 s (21.98%) | 132.36 s (19.92%) |
| 控制面与缓存 | 24.22 s (4.08%) | 19.83 s (2.98%) |
| 其余内核与路由 | 156.32 s (26.30%) | 160.44 s (24.15%) |
| 指标计算 | 27.25 s (4.59%) | 27.98 s (4.21%) |
| 其他 | 90.84 s (15.28%) | 95.58 s (14.39%) |

另按调用树读取包含子调用的累计时间。动作选择和更新计时已包含在 `Kernel.run` 内。

| 函数累计时间（s） | MLP | GAT |
| --- | ---: | ---: |
| Kernel.run | 435.284 | 502.365 |
| DDQN 动作选择 choose | 7.936 | 10.023 |
| DDQN 更新 _train_once | 11.294 | 60.591 |
| 回执与 ledger 写出 write_run | 153.122 | 155.061 |

`write_run` 约占两臂 wall-clock 的 25.8% 与 23.3%。GAT 相比 MLP 多用约 70.14 秒，其中 `_train_once` 的累计耗时差为 49.30 秒。两臂的每万事件耗时使用完整 CLI 墙钟作分子。

运行原始证据保存在 VM 的 `/data/论文/leo-t1-wt/runs/<run-id>/`。本 worktree 的 `out/cpp20-phase0/` 保留按回执校验过的 pstats、输入、计时和回执副本。完整 ledger 和模型保留在 VM。

- `cpp20-b0-20261202-mlp-r2` 的 runner 回执自校验 SHA-256 为 `a91abeb0fab32ab688e1b6aa241a59f8d4ba7280d410942a137e49e4b72bdc56`，
  manifest 文件 SHA-256 为 `1ecf96c1d9c46ff91f8f83ae2cff77210a7138a03fef79cd4503884d8fd25807`，
  配置快照 SHA-256 为 `779f52acec55f2760102ced57e39831c620807b950d8a784db3a5a7aa3694ee3`，
  pstats SHA-256 为 `4cc885be6d8fbb7182151363781329f97924e9ad6bbe494cdeec5839c9818c8f`。

- `cpp20-b0-20261202-gat-r2` 的 runner 回执自校验 SHA-256 为 `c5e69dad0ffc618791f3770fa58aa74f2e5034f888acb6949a1a32c3e0b7a855`，
  manifest 文件 SHA-256 为 `310f995f1a6f8b953d92463492e6bb52b80de0e9fe96414ec58b25e76b12a7f5`，
  配置快照 SHA-256 为 `94d889817557fcd18c266ee95c304c2804b0a26c937272e06aeebcd5cee7ee7c`，
  pstats SHA-256 为 `86ca827c64b9b631a707e901bddf9eb192d57916129d69a007cfc47513235b0e`。

## G1 黄金数据

`golden/g1_python_reference.npz` 固定种子 `62020`，覆盖四组 Walker-Delta 配置、4,096 组几何输入、三个 RF 参数集，共 12,564 个 MCS 样本（每组 4,096 个随机距离加 92 个阈值两侧探测点）。几何项含 ECEF、仰角、地面可见性、GSL 和 ISL 距离及 ISL 通断。该批观测到 568 组可见 GSL 和 386 组可用 ISL，各 RF 档均命中 47 种速率。夹具再次生成后字节一致，SHA-256 为 `41e73b5c796d9e8911d0e2e76808cb127bfa17dfdab056faa35010b5215e01a5`。

从开发 worktree 根目录重建 10 万样本批次时，运行：

```sh
python3 -B -m cpp_core.golden.generate_g1 /tmp/g1-python-100000.npz --samples 100000
```

生成器已用 CPython 3.14.2 与 NumPy 2.3.5 实跑该命令对应的 10 万样本规模，检查数组维度和有限值。现有 Python 几何与 MCS 特征测试在 Mac 通过 20 项。用固定 Mac 夹具输入，在当前 VM release 上用同版 Python 源码复算，结果如下。

| 数值 | Mac 与 VM 的最大绝对差 | 绝对差 ≥ 1e-12 的分量数 |
| --- | ---: | ---: |
| ECEF（km） | 9.09e-12 | 303 |
| 仰角（°） | 1.21e-6 | 19 |
| GSL 距离（km） | 5.46e-12 | 255 |
| ISL 距离（km） | 7.28e-12 | 398 |

可见性、ISL 通断和全部 MCS 速率逐项相同。仰角最大差发生在天顶样本 240，Mac 为 89.9999987926°，VM 为 90°。旧公式的 `asin` 在该边界会放大输入舍入。10,000 km 处一个 float64 ULP 约为 `1.82e-12 km`。规格的绝对阈值在同一 Python 源码跨主机比较时已被超出。Phase 1 应明确每种平台如何生成 Python oracle 并在该主机与 C++ 对拍，同时保留跨主机复算为单独检查。剖析与夹具生成均未改动 G1 的原定阈值。当前 Python 参考覆盖 Walker-Delta，以及旧版共用的 ISL 距离门限和地球遮挡。Walker-Star、极区、反向缝、分轨距阈和自适应切换时间需要各自的规格用例。
