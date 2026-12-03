# C++20 / PyTorch 重构交接

工作树 `/Users/lge/Desktop/topic/platform-cpp20-pytorch-core`，分支 `feat/cpp20-pytorch-core`。Phase 0 起点 `8af49e8367e6a8be999b6f2f89fc3d5ee14e1295`。记录由 Coordinator 写入。今晚本机只做开发、编译、单元测试及一次短时端到端冒烟。VM 与正式计时在 Phase 3 结束时待确认，后续执行见文末 v2 · M1。

## V2.2 正确性修复待验收（2026-12-04）

- 流片判定使用实际到达当前卫星的时刻。处于 held 或串行决策等待期间，保留该时刻。故障日历保留各自的精确端点，并在同一事件结算当前时刻的全部故障。同步接入只在 tick 主动换星，现役星不可用时立即重新评估。
- 持包按可用性变化重试。一个队列腾位时，只检查本星等该出口且现在能入队的包。成功写入缓存时，由接收星重试。保留物理边界触发的拓扑重评估。
- GAT 图节点用数据和控制合计的队列占用率，根和邻居对不可用链路、缓存容量及接入负载使用同一口径。DDQN 和 PRIMAL 都要求 GAT checkpoint 携带匹配的观测语义及层数。原 GAT checkpoint 须在旧源码下复现，或使用新观测重训。
- G7 冻结对照要求 `--training-plan` 指定原训练计划，`--commit` 指定当前评估源码，并提供对应的 `--build-receipt` 或 `--source-manifest`。归档模式的源码清单要包含 G7 脚本。三个部署臂使用同一输入和 checkpoint，按原训练作业单列。实际推理由 `rl_actual_inferences` 记录，回退触发次数由 `rl_fallback_attempts` 记录。冻结评估门禁的判定范围止于本次部署对照。作业身份同时绑定星历、拓扑、流分类及运行依赖版本。
- 588 星历史异常仍待 exact-input 复现。包池上限耗尽继续作为作业失败。Linux 门禁、VM 核验和科研矩阵等待独立验收。

## 阶段记录

- Phase 0 已确认。B0 与证据定位见 [BENCHMARK_BASELINE.md](BENCHMARK_BASELINE.md)。
- Phase 1 已提交 `637aad4bdf8db9eff678b37031affb20a4fd1a62`。由 Coordinator 冻结十份 C++ 公共契约与三组门禁。桩模块属性为 `contract_only`，只有真实绑定可安装。构建输出位于忽略目录 `out/`。
- G1 主验收由同主机 Python 重算 100,000 组几何样本及三个 RF 参数集的 MCS 速率。ECEF、ISL、斜距绝对阈值为 `1e-10 km`，仰角 `1e-5°`，原始 `cos_z` 为 `1e-9`，三个离散结果精确相等。
- G2 对 shared 和 per_satellite 分别用 10,000 个输入测试 MLP 与 GAT，容许绝对误差严格小于 `1e-5`。G3 先以小确定性场景覆盖自然终止、包和比特守恒、到达后缓存读取、TTL、冻结时零训练及全星 checkpoint 权重回载。

Phase 1 本机门禁已实跑。十份头文件逐一独立编译，`make -C cpp_core test` 与 `make -C cpp_core MODE=sanitize test` 均通过空桩（Clang 21.0.0，Release 与 Debug ASan/UBSan）。两个测试探针通过 Clang 语法检查。`python3 -B -m pytest -q --tb=line -p no:cacheprovider cpp_core/tests` 发现并运行七项，预期 Red 为 G1 探针未构建一项、PyTorch 未装四项、Python runner 未实现两项。

隔离 Python 3.12.12 环境 `out/venv-cpp20` 已建立。单次 pip 安装下载阶段已交付 CMake 4.5.1 和 pybind11 3.1.0 的完整 wheel。临时从同一批 wheel 解包到 `out/cpp20-bootstrap`，实跑 CMake 配置与编译，`ctest --test-dir out/cpp20-contract-cmake --output-on-failure` 通过 1/1。Python 成功导入该构建的 `_leo_core` 并验证 `contract_only`。单次 pip 安装已完成。隔离环境含 CMake 4.5.1、pybind11 3.1.0、PyTorch 2.15.0、NumPy 2.5.5、PyYAML 6.0.4 和 pytest 9.2.0。Torch CPU 张量计算通过，当前进程 MPS 不可用。

Phase 2 的五个 DeepSeek V4.1 Flash Worker 已发出。候选目录只有 `out/worker-1/` 到 `out/worker-5/`。候选先按冻结提交的白名单及头文件 Git 对象核对，再做原生优化构建与 sanitizer 实跑，最后执行各自 G1/G2/G3。Worker 的自检是线索，提交只使用 Coordinator 复验结果。

首轮退修项已回发。Worker 1 核对 MCS 极低 SNR、末轨缝和切换边界。Worker 2 修订 TTL 等号、BFS 去重排队与共用路由求解。Worker 3 核对归一化及回放采样复杂度。Worker 4 需要修复每星缓存归属、广播快照寿命及热路径分配。Worker 2 已完成定向复验，其余候选仍在各自门禁中。

Worker 2 原生路由与缓存已通过 Coordinator 验收，提交 `be655cdad40718a6e31e438dce0d105b759353ec`。CMake Release 和 Debug ASan/UBSan 的 `ctest --test-dir out/cpp20-{release,sanitize} --output-on-failure` 各通过 2/2。路由测试执行 11 组，另实跑 Coordinator 的 1,000 轮 mask、BFS、延迟和缓存复用探针，稳定阶段零堆分配。覆盖精确 TTL 等号、未来缓存抛错、位图拷贝所有权、重复源与回环、超限队列与溢出 cost fail-fast。物理 ControlPacket 集成仍由 Worker 4 门禁负责。

Worker 3 观测、float32 推理与环形 replay 已通过 Coordinator 验收，提交 `9e8a242d4cd1bc0bdc7b639d3f24e5d05bc096e6`。使用分支上的真实 Worker 2 源码链接，Release、ASan/UBSan 和独立 1,000 轮零分配与原子逐星同步探针通过。回放拒绝空合法掩码的非终止 transition。G2 实跑命令 `out/venv-cpp20/bin/python -B -m pytest -q -s cpp_core/tests/test_g2_inference_equiv.py`（`LEO_INFERENCE_PROBE=out/coordinator-review/inference_probe`），四项通过。shared MLP、shared GAT、per_satellite MLP 误差分别为 `1.192093e-7`，per_satellite GAT 为 `2.384186e-7`，每项 10,000 输入。集成 CTest Release 和 sanitizer 各 3/3。

Worker 1 Walker 几何、切换和 MCS 已通过 Coordinator 验收，提交 `3afdaed3334e84410b67fba26172ee50e7c5ee1b`。Release、ASan/UBSan、独立 Walker 形状和地面进出解析探针、299 个阈值起点回归均通过。G1 用同主机 Python / NumPy 重算 100,000 组，三个 RF 档共 300,276 个 MCS 探测点精确一致。ECEF、仰角、cos_z、斜距和 ISL 距离的最大差分别为 `1.796252e-11 km`、`1.707547e-6°`、`6.439294e-15`、`1.273293e-11 km` 和 `1.455192e-11 km`，两类可见性判定精确一致。集成 CTest Release 和 sanitizer 各 4/4。

## 交接事件契约修订

交接接口冻结提交为 `00887ca7b940a8b75916966119e4d956c726df77`。W4 冻结快照的 Coordinator 实测复现：短暂节点失效后重连成功。两颗星持续可见且高低顺序反转的场景中，数据上行仍到达旧星 1，期望星 0。复现于 `out/coordinator-review/check-access-recovery.cpp`。原 Geometry 只提供可见性和 MCS 档位事件，无法直接给出相对仰角越过滞回阈值的时刻。本次由 Coordinator 增加 `Geometry::next_gsl_preference_change`，独立于可见性与故障事件。同步模式仍按 tick 决策，异步模式必须在相对仰角越界和驻留结束时重新评估。若优胜星只是在仰角相等时与当前星打平，保留仍可用的当前星。首次接入和候选排序同分时按卫星 ID。

W5 的五条原生小场景复现出旧候选的另一个失配。训练分支在 `batch_size=1, train_every=1` 时结算两条 transition，却只请求一次优化。训练触发以每个 agent 的已结算样本为准，首批为 `batch_size`，后续每 `train_every` 条再请求一次。内核必须保留待采样批次，直到采样或调用方得到明确失败。用户确认的 B0 使用相同的结算触发口径。

W1 的相对仰角求解提交 `9b37b3e3be8ca0011209077d8c4a65194d57a8ba`，已通过 Release、ASan/UBSan 与新版 G1，阈值及随机样本误差上界与首次 G1 一致。额外用 Walker-Star 66/6、倾角 86.4°、北极站点复现了早期快照因舍入产生的虚假同分切换。修订采用极点精确几何，Coordinator 在五个时刻复跑，相对仰角严格为 0 且无虚假事件。

W3 奖励提交 `9e5092972cfeb8f1e59e328b8db68ce582a86833` 后续验收覆盖严格非负等待时间。负时间显式抛错，零等待与 5 ms 等待按原奖励公式对照，Release 与 ASan/UBSan 原生复跑通过。

## Worker 4 / Worker 5 集成

- Worker 4 事件堆、包池、真控制面、仿真核和 pybind 绑定已接收，提交 `6700b987f586a6b4a97c8b205310145420b41837`。按候选四文件 SHA-256 验证并绑定源码；只读复审后，独立 Release / ASan/UBSan 原生测试、故障再接入与双可见交接反例、传播中硬故障与时域终点两批训练复验全部通过。终点反例实际为 `losses=2 transitions=2 training_batches=2 samples=2 control=6`，无落下同刻事件。CMake Release CTest 5/5，真实绑定 G3 + W5 19/19。
- 先前在途硬故障反例由 `delivered=1, outage_loss_in_flight=0` 修正为 `delivered=0, outage_loss_in_flight=1`。无竞争单包与有竞争双包已独立分解队列等待、传播及序列化，验证端到端等式。队列奖励使用等待量增量。候选代码的 Python 构造器收窄为已解析的 typed 输入，权重绑定拒绝隐式 dtype 和内存布局转换。
- Worker 5 严格配置、PyTorch DDQN 和 runner 已由 Coordinator 验收，提交 `e056f0fc236dec43642fb0cfddd5e8ab3dff3ad6`。SP、BP、shared MLP、per_satellite MLP、per_satellite GAT 五组原生小场景各送达 2 包、1,600 bits。学习分支均完成两次实际更新。两个逐星模型训练后完整权重逐元素相同，回载 Q 值误差在 `1e-5` 内。

## Phase 3 本机终验

本机集成提交 `4a32335d1e65ffb5e762caea5c50f7a2f03799c9`。G4 在 VM 新建隔离环境后复验。

| 门禁 | 本机实跑 |
| --- | --- |
| Release | CTest 5/5，G1/G2/G3 与 PyTorch pytest 24/24 |
| Debug ASan/UBSan | 同一源码构建原生库、对拍探针及 pybind 扩展，CTest 5/5，pytest 24/24，无 sanitizer 报错 |
| G1 | 同主机 100,000 组几何，300,276 个 MCS 点精确一致，两类可见性与通断逐项一致。最大距离误差 1.796252e-11 km，仰角 1.707547e-6°，原始 cos_z 6.439294e-15 |
| G2 | shared / per_satellite MLP 和 GAT 各 10,000 个输入，Release 最大绝对差 2.384186e-7，Debug 最大绝对差 1.788139e-7 |
| G3 | 测试场景包和比特守恒误差均为 0，并覆盖 AoI 因果性、同种子重跑、在途硬故障及自然终止 |
| PyTorch 冻结 | 训练结束与冻结回载时，12 星权重逐行逐元素相同，随机抽 10 星对拍 MLP/GAT 的 Q 值，最大差严格小于 1e-5。冻结后再次检查全部权重，无 replay 或优化。shared MLP 3→6 星冻结移植通过，逐星 checkpoint 继续严格校验卫星数 |

终审在小数据包池复现了过期控制包的旧到达事件误索引数据池。Coordinator 先更新 `event_queue.hpp`，再把到达区分为数据与控制两种事件，Event 保持 32 字节。六星原生回归在容量 1 的数据池中发出 36 条广告，制造多个在途过期，缓存无误更新，数据账本无变化。数据包传播到达和物理边界共用命运判定。内部控制池耗尽显式抛错，交付统计和在途索引按已知输入上限预分配。

隔离环境中 `python -m pip install --no-index --no-deps --no-build-isolation -e .` 成功，`python -m pip check` 通过。唯一的独立端到端冒烟使用已安装的扩展，CPU、3 星、逐星 GAT，仿真时域 20 ms。处理 10 个事件、两次决策、两次优化，送达 2 包共 1,600 bits，守恒误差均为 0。记录在 `out/coordinator-review/smoke-local.json`。冒烟后修正了 PyTorch 不能安全借用只读 NumPy 视图的问题。C++ 到 NumPy 的采样视图仍为零拷贝，进入 PyTorch 时只对只读数组构造自有张量。修正后以该警告作为错误复跑训练测试。

Homebrew Python 启动时移除了 ASan 动态注入变量，直接导入 instrumented 扩展会中止。使用 [asan_python.cpp](tests/asan_python.cpp) 链接 ASan 并启动同一隔离环境，Debug pytest 全绿。该 macOS ASan 运行时明确不支持 `detect_leaks=1`，系统 `leaks --noContent --atExit -- out/cpp20-release/test_kernel` 无权获取进程端口。越界与未定义行为门禁已验证，泄漏门禁等待 Linux LSan。CPU 已验证，MPS/CUDA、1,584 星与正式压测均待验证。

## Phase 3 计量合同

旧、新仿真必须复用归档的同一 trace、场景、模型契约、收口时点和随机种子，并记录仍存在的旧、新拓扑与调度语义差异。核心计时段从仿真启动至最后训练更新及收口计算完成，单独测量，不启用 cProfile 或落盘。端到端段包含解析、构建、训练与约定的全量输出，同样禁用 profiler。记录两端实际输出字段、粒度及字节数，逐包证据与聚合摘要按实测范围注明。峰值 RSS 对每个单进程独立记录，单位 MiB。旧 B0 的 594.335 s / 664.478 s 是含剖析的墙钟，需要在 VM 重新实测两套口径才能计算与新实现的比值。当前等待用户确认 VM 新建隔离工具链环境及正式运行。当前公开接口只导出聚合 RunSummary 和命运计数，旧端到端默认写逐包账本等证据。正式比较前须实现并核对全量输出粒度，否则只能报告实际对齐的聚合输出口径。多进程以独立运行批次的总吞吐和总峰值 RSS 报告，单场景延迟仍以单进程口径报告。

## Python / C++ 契约

- Python `leo_fast.config` 先解析并严格检查 YAML 或 mapping，再构造绑定对象，`leo_fast.runner.create_simulation(config, cells, arrivals, outages=())` 返回原生 `_leo_core.Simulation`。四个序列或 mapping 输入在入口转换。状态维护和推进留在原生层。
- `_leo_core` 暴露 `types.hpp`、`inference.hpp`、`observations.hpp`、`routing.hpp` 与 `kernel.hpp` 中创建 Simulation 所需的枚举、配置与输入。Python 用枚举的小写 C++ 拼写。配置与输入字段名沿用 C++。ID 字段在 Python 中为无符号整数。输入 struct 提供默认构造，字段可写。组装调用为 `Simulation(sim_config, cells, trace, outages, routing_kind, learning_config)`。
- 绑定方法为 `run_until(t)`、`run_until_train_ready() -> list[int]`、`sample_replay(agent, count) -> dict`、`sync_weights(weights, sat_ids=())`、`now()`、`done()`、`finalize() -> dict`。释放 GIL 推进，返回前重获。回放数组以 Simulation 为所有者，以只读形式暴露，行列形状见 `ReplayBatch`，字段与 C++ 一致。数组内容到下一次对相同 shard 的 sample 调用前有效，训练器须在复用缓冲前消费。
- Trainer 为 `PyTorchDDQNTrainer(config, device="cpu")`，提供 `q_values(observations, sat_ids)`、`train_step(batch, agent=0)`、`export_flat_weights(sat_ids=None)`、`save_checkpoint(path)`、`load_checkpoint(path)`。权重形状为 `[agents, stride]` 的连续 float32，shared 的 agents 为 1。完整逐星 checkpoint 必须核查卫星数、模型结构、作用域以及所有权重行。共享 checkpoint 只含一行拓扑无关权重，可在匹配模型的新星座尺寸中回载。`run_until_train_ready` / replay / sync 的调度在 Python runner。
- Lean 配置默认 `flat_mean` MLP、学习关闭、短路径与每类链路的 `LinkConfig` 默认值。Python 若收到字段或类型错误应在创建 C++ 配置前报错。模型训练与冻结分支由显式 `learning.mode` 选择，后者贪心选择、无 replay 写入和梯度更新。

## 恢复命令

在工作树根目录操作。Release 和 Debug 使用独立构建目录。

```sh
. out/venv-cpp20/bin/activate
cmake -S cpp_core -B out/cpp20-release -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build out/cpp20-release -j 4
ctest --test-dir out/cpp20-release --timeout 30 --output-on-failure
PYTHONPATH=out/cpp20-release/python python -B -m pytest -q -s -p no:cacheprovider \
  --basetemp=out/phase3-close-release cpp_core/tests leo_fast/tests/test_pytorch_e2e.py
cmake -S cpp_core -B out/cpp20-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DLEO_BUILD_PYTHON=OFF -DLEO_SANITIZE=ON
cmake --build out/cpp20-sanitize -j 4
ctest --test-dir out/cpp20-sanitize --output-on-failure
```

依赖安装尚未完成时，运行 `make -C cpp_core test` 和 `make -C cpp_core MODE=sanitize test`。可用 `LEO_GEOMETRY_PROBE=out/cpp20-make-release/geometry_probe` 与 `LEO_INFERENCE_PROBE=out/cpp20-make-release/inference_probe` 指向原生门禁。

阶段整合前，pytest 的缺实现项是预期 Red。模块审查按任务书的白名单执行，候选实现留在工作树的忽略目录内，验证通过后由 Coordinator 提交。


以下命令复跑经 sanitizer 构建的 Python 扩展及原生探针。

```sh
py="$PWD/out/venv-cpp20/bin/python"
cmake -S cpp_core -B out/cpp20-python-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DLEO_SANITIZE=ON -DPython_EXECUTABLE="$py" \
  -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)"
cmake --build out/cpp20-python-sanitize -j 4
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir out/cpp20-python-sanitize --timeout 30 --output-on-failure
pyinc="$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
pylib="$("$py" -c 'import pathlib,sysconfig; print(pathlib.Path(sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")) / sysconfig.get_config_var("LDLIBRARY"))')"
clang++ -std=c++20 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I "$pyinc" cpp_core/tests/asan_python.cpp "$pylib" -o out/cpp20-python-sanitize/asan-python
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  PYTHONPATH=out/cpp20-python-sanitize/python \
  LEO_GEOMETRY_PROBE=out/cpp20-python-sanitize/geometry_probe \
  LEO_INFERENCE_PROBE=out/cpp20-python-sanitize/inference_probe \
  out/cpp20-python-sanitize/asan-python "$py" -B -m pytest -q -s -p no:cacheprovider \
  --basetemp=out/phase3-close-sanitize cpp_core/tests leo_fast/tests/test_pytorch_e2e.py
```

## VM 恢复顺序

1. 获授权后，将本分支的集成 SHA 与旧 B0 release 分开固定，建立独立 Linux aarch64 C++/Python 环境与运行目录。现有 VM 环境和原始回执保留。
2. 在 VM 完成 Release 构建和 G1/G2/G3，再运行 Debug ASan/UBSan 与 Linux LSan。检查完整逐星冻结权重与守恒。
3. 使用 `out/cpp20-phase0/cpp20-b0-20261202-mlp-r2/profile/simulation/trace.csv` 及同目录的 `run-receipt.json`，对应配置在 `inputs/config`。归档 CSV，两臂 SHA-256 相同，含 20,018 行、240,216,000 bits。源和目的网格组合有两个，转为稳定 `flow_id`。导入后核查双方实际消费的到达轨迹哈希、包数、位数和 60 秒终点。
4. 核对新旧输出字段、逐包粒度和字节数后，分别跑 MLP/GAT 的核心耗时及全输出端到端耗时，另起进程读峰值 RSS。记录 CPU 配额与 PyTorch 线程数、实际事件数、每万事件时间以及两边守恒差。最后在相同资源配额下测多进程吞吐。

## v2 · M1 断点（2026-12-02）

- v1 评测起点为 `81e88351cfda6755fea73a3ab037ff7885b1dace`。Phase 0 的 MLP、GAT 归档回执自哈希、manifest SHA-256 和本机已归档载荷逐文件校验通过。两个归档 trace 的 SHA-256 一致。Phase 0 提交 `110225bf214a87fe00843891245de7af0b1c1562` 已打本地标签 `archive/bench-cpp20-phase0-20261202`。旧 worktree 唯一忽略项为可再生 Python 字节码，已用 `git worktree remove` 回收，剩 2 个工作树。
- Mac 在该 SHA 复跑 Release 与 Debug ASan/UBSan，`ctest --test-dir out/cpp20-release --timeout 30 --output-on-failure` 及 `ctest --test-dir out/cpp20-python-sanitize --timeout 30 --output-on-failure` 均 5/5；使用各自绑定和探针运行 `python -B -m pytest -q -s -p no:cacheprovider cpp_core/tests leo_fast/tests/test_pytorch_e2e.py`（Debug 通过仓库既有 `asan-python` 启动器）均 24/24。
- VM 隔离目录为 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu`。aarch64 Ubuntu 24.04，cgroup 配额 24 CPU、64 GiB。隔离工具链 GCC 16.2.0、CMake 4.5.1、Ninja 1.13.2、pybind11 3.1.0，Python 3.12.14。SciPy 1.18.1 的 HiGHS 小型 LP 最优值为 -3。PyTorch 2.11.0+cu128 在驱动 570.133.20 的 A100-PCIE-40GB 上报告 CUDA 可用，CUDA 张量求和为 8.0。`uv pip check` 将 `nvidia-cusparselt-cu12` 的 NVIDIA `manylinux2014_sbsa` wheel 标为异平台，该共享库 ELF `e_machine=183`（AArch64），CUDA 探针实跑通过。
- VM v1 Release 在 `m1-81e8835.2BFd7bF9` 实跑 CTest 5/5、pytest 24/24。Debug 原生 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir sanitize --timeout 60 --output-on-failure` 通过 5/5。相同 Debug 绑定和探针执行 Python pytest，ASan/UBSan 单独运行时 24/24、退出 0。开启 LSan 时 24/24 断言通过，进程退出 1，未抑制报告 147,411 bytes / 13,493 allocations。原始日志为 `sanitize-linux.log`。
- Linux LSan 最小对照使用同一 launcher 的 `-B -c`。空解释器退出 0；仅导入 NumPy、PyTorch 或 `_leo_core` 均退出 1。独立于平台代码的 pybind11 探针仅导出一个普通类时退出 0，改为导出旧式 `py::enum_` 时退出 1，报告 5,326 bytes / 114 allocations。系统 CPython 3.12 对照也复现三个导入报告。将最小探针迁至 `py::native_enum` 后退出 0，证明该用法可作为平台绑定的修复候选。Python 3.11 旧环境的 NumPy 1.24.3 导入仍报告泄漏，另一 PyTorch 2.15.0+cpu 导入在同 sanitizer 下报告 `new-delete-type-mismatch`。全栈 LSan 零报告门禁保持失败。
- G4 使用相同的 B0 归档 trace 和 CPU 绑定。计时合同、已完成的诊断记录和续跑入口见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。
- G4 的 8 个 VM 进程全部自然结束，退出 0。每个进程消费 20,018 包、240,216,000 bits，包与比特守恒差均为 0。MLP 核心段旧臂 195.296 s、v1 101.216 s，GAT 核心段旧臂 254.041 s、v1 652.361 s。量测的端到端合同为公共聚合输出。两模型的双口径耗时、RSS、输出字节和事件、优化、命运计数见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。回传证据已逐文件验证 SHA-256。
- 三端卫生门深查 0 个阻断。非阻断项是两个仅本地分支、Phase 0 本地归档标签缺远端备份，以及既有的一个 T1 run 无 receipt。工作区状态与取回的远端 Issue 一致。`CURRENT.json` 前后 SHA-256 均为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。VM v1 源码 410 个文件逐个对照 Git 归档字节通过。
- M1 断点保留全栈 LSan 失败状态，源码快照、工具链、未抑制的日志和复跑脚本留在 VM 评测目录。续跑先解决 v1 绑定与依赖的退出泄漏，使用未抑制的 `detect_leaks=1` 复验。M2 的头文件冻结和 DeepSeek 工单等待 M1 门禁收口。

## v2 · M1 绑定修复与 LSan 复验（2026-12-02）

- 基于断点 `29fe59d0c10f1f13bde8ebdcfe70ad1e472da126`，经 DeepSeek 候选审查将 12 个 `py::enum_` 全部迁移为 `py::native_enum`。构建下限为 pybind11 3.0。枚举名和取值保持一致，Python 枚举现为 `enum.IntEnum`，整数转换保留，同值整数比较现为真。绑定文件实测 SHA-256 为 `2b7b708699431b1086fb0b68c283b72378ed19de1dd1706223d0d2f157b94723`。
- Mac Release、Debug ASan/UBSan 各通过 CTest 5/5 和 `pytest -q -p no:cacheprovider cpp_core/tests leo_fast/tests/test_pytorch_e2e.py` 24/24。VM 在 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m1-close.sny1ZkDh` 运行 `bash close-gate.sh release`，CTest 5/5、pytest 24/24。运行 `bash close-gate.sh sanitize` 时清除 `LSAN_OPTIONS`，以 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` 通过 CTest 5/5 和独立 `import _leo_core`，均退出 0，单导入还验证了 `int(Fate.in_system_at_stop) == 6`。
- 完整 Python pytest 的第三方抑制复验保持失败。首版 24/24 断言通过，退出 1，残余 19,868,483 bytes。只导入 NumPy、PyTorch 并完成一次 Adam 更新的独立对照也退出 1，报 19,645,976 bytes。显式 GC、系统 CPython、`PYTHONMALLOC=malloc` 均复验过。最后使用 `malloc` 和 CPython 编译、反序列化及初始化入口的窄规则仍有 25,658 bytes / 822 allocations，24/24 断言通过，进程退出 1。残余栈可见 CPython 初始化、Unicode 及 PyTorch 加载的 Triton/MLIR 注册路径，没有 `leo_core` 或 `_leo_core` 帧。候选规则未包含平台符号，完整门禁仍须使用原退出码验收。
- 原始日志、候选抑制文件、运行命令与 SHA-256 保存在 `out/m1-v2/close-evidence/` 和上述 VM 目录。候选规则在工作树忽略目录保留，仓库只提交复验通过的枚举迁移和断点。VM `CURRENT.json` 前后 SHA-256 仍一致。
- M2 的九个头文件草案和独立 `contract_smoke` 保存在 `out/v2-contract-prep/`。每份头文件的 C++20 自包含语法检查及草案 `contract_smoke` 通过。等 M1 完整 Python LSan 退出 0 后，将草案冻结到工作树、复验合同并并行派发 V2-A 到 V2-D。GAT 优化须保留既有 G2 非连续有效掩码，可将有效节点索引紧凑存放到 `valid_count` 前缀。

## v2 · M1 放行与 M2 契约冻结（2026-12-02）

- 用户正式放行 M1，绑定修复提交为 `846c541cde61fb7ec5d1731ac57f5b1543d4f20a`。后续 VM 门禁为原生 CTest 和含核心对象生命周期的独立 `_leo_core` 探针使用无抑制 `detect_leaks=1`，完整 Python pytest 使用 ASan/UBSan `detect_leaks=0`。历史第三方报告保留在证据中。
- M2 契约冻结提交收录九份头文件和 `contract_smoke`。Clang C++20 逐头文件 `-Wall -Wextra -Werror -fsyntax-only`、独立契约 Release 和 ASan/UBSan 冒烟已通过。此提交用于并行实现，整库链接、完整回归及 1,584 星 VM 冒烟属于 M2 集成门禁。

## v2 · M2 工单中断断点（2026-12-02）

- 冻结提交 `49ef1a7bc42830be95b86f0e1d5f7b93be6bbd8c`。两轮 V2-A/B/C/D 均通过内置 DeepSeek 子代理并行派发，八个会话均因 CC Switch 转发 `/v1/responses` 时上游关闭连接而报 `502 Bad Gateway`，各候选保留在 `out/worker-v2-{a,b,c,d}/`。已用本机 `dsh headless --json` 对无项目内容的小请求验证独立通路，其最终错误为 `QUOTA`、HTTP 402、`Insufficient Balance`。当前两条 DeepSeek 通路均阻塞。
- 候选按冻结头文件及四组文件白名单独立核对，13 个文件通过 SHA-256 复核。校验清单 `out/m2-review/worker-snapshot-SHA256SUMS` 的 SHA-256 为 `14ed72d70953e6b50ca7ab0785999807bd4b7b31def01f71a277742d62fe6cb2`。候选保留在忽略目录。
- A 的 `geometry.cpp`（`b866a39348044d17b1d1c5b3c68981fea9d17076670a0720e9bc3ac7b4cf67dd`）独立编译运行 `test_geometry`，Release 和 ASan/UBSan 均退出 0。由同一候选构建 `geometry_probe` 后实跑 `LEO_GEOMETRY_PROBE=<绝对路径> out/venv-cpp20/bin/python -B -m pytest -q cpp_core/tests/test_g1_geometry_mcs.py`，100,000 点用例 1/1，ECEF 最大绝对差 `1.796252036e-11 km`。
- C 的 `inference.cpp`（`21c2d5f2b7880b5d5f435feaac3cdf3992f74988ab0a6dc0852e2e4b62c95f43`）构建独立探针并跑 `LEO_INFERENCE_PROBE=<绝对路径> out/venv-cpp20/bin/python -B -m pytest -q cpp_core/tests/test_g2_inference_equiv.py`，G2 4/4，每组 10,000 输入，最大绝对误差 `2.38418579e-7`。GAT 微探针四种有效节点数量的输出校验值一致，重复计时波动大，未形成加速结论。C 的完整集成与 sanitizer 回归待 B、D 实现齐备。
- B 的 `routing.cpp:304,341` 对 `RouteScratch` 构造器和 `select` 仍使用旧定义，冻结头文件下 `clang++ -std=c++20 -I cpp_core/include -fsyntax-only` 退出 1。D 的 `kernel.cpp` 通过同一语法检查，`kernel.cpp:724` 缺少 `decision_done` 与 `control_trigger` 事件分支。内核仍需补 Head-Drop、Flowlet、串行决策、VoI 和稳态统计等机制及绑定门禁。原始诊断在 `out/m2-review/`，尤其 `routing-syntax.log`、`kernel-syntax.log`、`dsh-probe.jsonl`。
- VM 在独立目录 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-review.iTdgkD16` 保存已核验冻结源码 tar 和 `vm_case.py`、`vm_gates.sh`。v1 独立探针在无抑制 `detect_leaks=1` 下完成核心对象构造、仿真、销毁并退出 0。v1 的 66 星参考跑到 60 秒，6,000 包、72,000,000 bits，双守恒差为 0。其余 M2 集成门禁与 1,584 星 VM 冒烟待运行。
- 恢复任一已授权 DeepSeek 通路后，基于冻结 SHA 和候选清单续发原白名单工单，优先补齐 B 的路由以及 D 的内核和 pybind。用 `out/m2-review/check_parity.py` 对拍 66 星公共结果，执行 Release、ASan/UBSan、两条无抑制原生 LSan 门禁和 Shell-1 1,584 星冒烟。集成全绿后提交 M2，再启动 M3/M4。

## v2 · M2 DeepSeek 恢复与候选实测（2026-12-02）

- 内置 `ccs-cc/deepseek/deepseek-v4.1-flash` 已恢复交付。V2-B 补齐路由候选，V2-D 补齐内核、配置绑定和机制单测。集成以 `a9020b42adb0952b24ee250c4823ce88a1c8fb64` 为源码基线，冻结头文件仍为 `49ef1a7bc42830be95b86f0e1d5f7b93be6bbd8c`。13 个白名单候选以 SHA-256 清单 `8412a353d292207db3ca799ee894bce3c04304dd42c91d95c1d011bdc33f7ffe` 定位。本机快照为 `out/m2-review/integration.1lxOzBTn`，这批候选未合入。
- Mac 用 `cmake --build <build> -j 3` 和 `ctest --test-dir <build> --timeout 30 --output-on-failure`，Release 和 Debug ASan/UBSan 各 CTest 5/5，退出 0。首次 pytest 加载了 editable 安装的旧绑定。用 `bash out/m2-review/mac_exact_pytest.sh <快照绝对路径> <release|sanitize>` 禁用 `.pth`，断言候选扩展与 Python 包源路径后复跑，Release 和 Debug 各 pytest 24/24，均退出 0。Debug 使用既有 `asan-python` 启动器。Release G2 四组各 10,000 个输入，最大绝对误差为 `2.38418579e-7`。B 的 20 项原生路由测试均通过，独立 400 张随机有向图的二叉堆延迟距离与 Floyd–Warshall 一致。
- Linux aarch64 在隔离目录 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-gate.31OmZ7GU` 实跑 `bash vm_gates.sh release` 和 `bash vm_gates.sh sanitize`，均退出 0。Release CTest 5/5、pytest 24/24。Debug 原生 CTest 用无抑制 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1` 通过 5/5。相同选项下单独导入 `_leo_core` 并完成构造、仿真和销毁后退出 0。完整 pytest 用 `detect_leaks=0` 通过 24/24，退出 0。VM 日志与退出码已同步到快照的 `linux-evidence/`。
- VM `vm_case.py smoke1584` 退出 0。单进程、无训练、60 秒、20,000 包，构建加仿真墙钟 71.923320 秒，峰值 RSS 603.28125 MiB，包数和比特数守恒差均为 0。66 星 `vm_case.py parity66` 同样双守恒，但 `check_parity.py v1-parity66.json parity66.retry.json` 退出 1。两版均投递 3,000 包，最大时延由 3.004941013690271 秒变为 4.286490773899098 秒。细项和复跑入口见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。
- `parity_diagnose.py` 分别用 v1 和候选绑定运行 10 组配置。动态速率下仅保留节点故障即复现主要时延差，最大时延为 1.122128430988236 秒对 4.286490773899098 秒。关闭控制、关闭全部故障或改为定速，各自消除所比时延指标的差异，利用率仍有差异。定速、无故障、无极区关断、零滞回/驻留/黑障的组合另发现投递数 3,000 对 2,999。原始数据保存在 `linux-evidence/parity-diagnostics/`。
- V2-D 修订候选快照 `out/m2-review/integration.rFepil0z` 的 SHA-256 清单为 `96319f426203c3e40a5933c8dfa3a848c9019be339bf8996ce9df8a26adf644e`。该批候选恢复边界事件对实际存在 held 包的卫星重试，补齐 `max_hops` 前置检查与 `EphemerisTable` Python 构造。Mac Release 和 Debug ASan/UBSan 均 CTest 5/5、路径核验后的 pytest 24/24、退出 0。独立 Python 探针验证外部星历构造、包/比特守恒和错误尺寸引发 `ValueError`。
- 修订候选在 VM `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-retest.FHCuVsyy` 重跑 66 星，最大时延、p95、p99 和 FateLedger 恢复精确一致。定速、无故障、零驻留/黑障对照也恢复 3,000 包投递。严格对拍仍退出 1，平均时延为 0.10135877256238014 秒对 0.10135877256645524 秒，平均排队时延 0.07595183238222944 秒对 0.07595183238630451 秒，平均传播时延 0.02535540165356759 秒对 0.025355401653567606 秒，平均利用率为 `7.987039104226189e-05` 对 `7.984149428905538e-05`。最新退修请求 `01a235f7-864b-7252-914b-1e11fced57a5` 针对上述差异。下一快照先在 VM 重跑精确对拍，通过后再在同一份哈希上复跑双平台门禁及 Shell-1。M2 尚未验收，M3/M4 尚未启动。
- VM `CURRENT.json` 只读校验的 SHA-256 仍为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。

## v2 · M2 验收（2026-12-02）

- 生产源码基于 `5a67d891b165b3f274b8867cc6a067657cd45d11` 集成，冻结头文件为 `49ef1a7bc42830be95b86f0e1d5f7b93be6bbd8c`。13 个候选文件以 `out/m2-review/integration.0mblu26z/candidates.SHA256SUMS` 定位，清单 SHA-256 为 `0d65a585c359882daadffdc6eb129d71e32417bc68b4ba5bf23bb75c478b1f5a`，其中 `kernel.cpp` 为 `14686eccc5289aff3dbcd7f291238bd096255383b0ef333dbab795be7c0d750f`。
- 无向 ISL 与 Cell 保有独立事件预测。预分配索引堆只对误差区间可能重叠的最早候选以旧调度锚点复算，消除求根起点导致的 12.225 ns 偏移。容量记账用与 v1 一致的右端采样，边界及同期候选更新实际采样，其余空闲资源读缓存速率。逐跳缓存空扫已删，汇总累加实际缓存命中。同步 Access 刷新全部 Cell，保留 ISL 预测。星历派生速度、半径及非恒定谓词速度界溢出显式报错。
- Mac Release 和 Debug ASan/UBSan 均通过 `cmake --build <build> -j 3`、`ctest --test-dir <build> --timeout 30 --output-on-failure` 和 `bash out/m2-review/mac_exact_pytest.sh <快照绝对路径> <release|sanitize>`。两组各 CTest 5/5、pytest 24/24，均退出 0，测试先断言候选绑定与 Python 源路径。G1 100,000 点 ECEF 最大绝对差 `1.7962520360015333e-11 km`。六星等跳双路径探针中，同 seed 摘要完全一致。两臂均发出并投递 50 包，逐包和流片乱序率为 0.46 和 0。推理服务时间 3 ms 时，平均决策等待为 15.483 ms 和 3.000 ms。
- VM 隔离目录 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m2-accept.lXyBXhso` 实跑 `bash vm_gates.sh release` 和 `bash vm_gates.sh sanitize`，两组均 CTest 5/5、pytest 24/24、退出 0。Debug CTest 和独立 `_leo_core` 生命周期均在无抑制 `detect_leaks=1` 下退出 0，完整 pytest 使用 `detect_leaks=0`，ASan/UBSan 无报告。原始日志在本机快照的 `linux-evidence/`。
- VM 66 星 `vm_case.py parity66` 与 `check_parity.py v1-parity66.json gate-parity66.json` 均退出 0。可比较行为字段及 FateLedger 逐项精确一致，同 seed 重复的候选摘要逐项一致。`events` 和 `valid_cache_reads` 随调度与计数定义变化，记录为 1,264,682→1,264,676 和 1,290,620→1,263,999。
- VM 1,584 星 `vm_case.py smoke1584` 退出 0。单进程、无训练、60 秒、20,000 包，构建加仿真墙钟 78.660917 秒，峰值 RSS 606.839844 MiB，包数和比特数守恒差均为 0。正式指针 SHA-256 仍为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。后续按 M3/M4 G3/V3 和 A100/多进程门禁继续。

## v2 · M2.5 审计修复与验收（2026-12-03）

- 基线 `44197e9ed1ad6ca3f48cbe131ca86c6ba276ccb5`。合入源码经候选清单 SHA-256 `0dcb917acad24b9e5bd2e0d22339a69ba07088935f74966a2d5921bdcc25686a` 核对，门禁与回归清单为 `23fe73b329349ef372655786b1c15e5409dbea4d5c3d7c9bccb14247751e739a`。
- 原基线的 DBPR 西向回归在 ASan 复现栈缓冲区越界，单包池与高卫星编号复现决策事件越界。修复覆盖 DBPR 队列符号和西向索引、BRACE 慢层缓存、通告中的真实传播时延与缓存容量、Residual-BP 和 PRIMAL-CVaR 接线、LLB 无信令几何锚点、决策事件卫星范围、流片序号与哈希。控制树用 epoch 和按父节点连续存储，受影响链路用 O(1) 掩码，局部容量结算保留旧版浮点累加顺序。十个原生路由各送达 32/32，包与比特守恒差均为 0。
- Mac 对精确候选分别执行 Release 和 Debug ASan/UBSan 构建、`ctest --timeout 30 --output-on-failure` 与同构建扩展的 `pytest -q -ra -s -p no:cacheprovider cpp_core/tests leo_fast/tests`。两组各 CTest 5/5、pytest 32/32，均退出 0。
- VM 在 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m25-candidate.AObvFxXm` 执行 `bash vm_gate.sh release` 和 `bash vm_gate.sh sanitize`，两组各 CTest 5/5、pytest 32/32，均退出 0。Debug 原生 CTest 与独立 `vm_case.py lifetime` 使用无抑制 `detect_leaks=1`，完整 Python pytest 使用 `detect_leaks=0`。原始日志为 `release.log`、`sanitize.log`。
- 同一候选的 `vm_case.py parity66`、`check_parity.py v1-parity66.json parity66.json` 与 `vm_case.py smoke1584` 均退出 0。66 星与 v1 的可比摘要和 FateLedger 精确一致。1,584 星 60 秒仿真核心墙钟 80.937357 s，峰值 RSS 608.359375 MiB，双守恒差 0/0。目标预估的 20–30 s 未达到，详见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。VM 正式指针 SHA-256 仍为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。
- 下一恢复点为 M3 的 Python v2 边界、PRIMAL-CVaR 与 HiGHS/TLE 三个并行工单，随后执行 Gate V3 和四个 A100 训练冻结闭环。

## v2 · M3 Python 边界与 Gate V3（2026-12-03）

- M3 构建基线为 `a5b4788f72407aee26ce0ed9259069254db0f80b`。源码候选清单 SHA-256 `873c8915780aa5cb6fb0e4276c5ff2018d8707f755ed17f2a214a9d86bf165ee`。公开 `run_policy` 接受同一经验证的配置、外部星历和自定义拓扑。DDQN 和 Residual-BP 新 checkpoint 包含在线/目标权重、优化器和计数，旧权重可用于冻结评估或显式 warm start。
- Gate V3 检查了 `OracleView` 的调用边界，八个在线解析策略在轻载各送达 32/32，四个拥塞感知策略在同一突发输入下均持续投递。Head-Drop 驱逐按包和比特核验，逐包与流片对照均送达 50/50，流片乱序率为 0。HiGHS 的容量、超载及多路径目标和 SGP4、确定性合成多壳层星历、互易拓扑均通过实测。
- Mac Release 和 Debug ASan/UBSan 各 CTest 5/5、pytest 101/101，退出 0。VM 在 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m3-candidate.x3GNTPq0` 使用 `bash vm_gate.sh release` 与 `bash validate-linux-m3-reference.sh`，两种模式各 CTest 5/5、pytest 101/101，退出 0。Debug 原生 CTest 和独立生命周期使用无抑制 `detect_leaks=1`，完整 Python 使用 `detect_leaks=0`。Release 验证了 SGP4 2.27 C++ 加速版本。Debug 的完整测试使用同版本官方 Python SGP4 实现，因第三方 C++ 扩展 `sgp4init` 在 Mac 和 VM 均被 ASan 检出 `strcpy-param-overlap`。原始失败日志与参考实现成功日志均保留，未关闭任何 ASan/UBSan 检查。
- VM A100 40 GB 的四个 Gate V3 训练、权重同步、checkpoint 回载和冻结评估均成功。冻结优化次数均为 0，每次包与比特守恒差均为 0/0，原生前向与 PyTorch 的最大绝对误差为 `5.9604645e-08`。PRIMAL 读取到正的真实排队成本，末步 `alpha=0.1946896`、`lambda=0`。配对数据和能力边界见 [BENCHMARK_V2.md](BENCHMARK_V2.md)。
- VM 正式指针 SHA-256 仍为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。下一恢复点为 M4 的 S1–S8、实测探测流轨迹、并行调度器与正式性能矩阵。M3 短训输入用于接线验收，收敛和跨种子结果由后续实验提供。

## v2 · M4 场景库、原生探针与正式性能闭环（2026-12-03）

- M4 最终验证代码基线为 `32bf9bf894b7786a4fac7ac87bf5b1b8247c6b9a`；实现提交依次为 `67041c2b7c264f038073d858b80d33bfad797cfe`、`68dcfc1ca25a35f6c27d91647b41cf0a1a0d45b3`。最终 VM 候选清单 SHA-256 为 `9806197814dbcc568c5d0b4dbc3fa9429ae838673c37fb2579d041dc2f663ddd`，source manifest SHA-256 为 `d27e7bdf9ec4a9c66438619fcdfc89f9129caeae375c1124599093e27bc2fb6c`。
- 实现新增原生 `PacketProbeSample`/`set_probe_flows`/`probe_trace`，S1–S8 确定性场景编译，Linux netns+tc TCP 回放边界，和带 source manifest、job-level resume、双守恒、held-out seed 隔离、best/last checkpoint 校验的多进程实验 runner。冻结头文件未私改；探测路径审查确认不改变物理行为、不新增热路径堆分配。
- Mac Release 与 Debug ASan/UBSan 均 CTest 5/5；完整可用 Python 集合 186 通过、12 个因本机缺 SciPy/SGP4 跳过。Mac 的 `detect_leaks=1` 不属于受支持平台，正式 LSan 在 VM 执行。
- VM 隔离目录 `/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m4-final.32bf9bf`：Release `5/5 + 198/198`，Debug ASan/UBSan `5/5 + 198/198`。原生 CTest 与独立 `_leo_core` 生命周期在无抑制 `detect_leaks=1` 下退出 0；完整 Python 以 `detect_leaks=0` 通过。原始日志为 `release.log`、`sanitize.log` 和对应 `.exit`。
- S8 原生探针生成 53,360 行，33,083 delivered、19,861 access_queue_full、416 in-system，102 行 reordered；包/比特守恒差 0/0。CSV 与 JSON 回载逐行一致。VM 当前用户无 root/`CAP_NET_ADMIN`，真实 TCP 回放以 `permission_denied_root_required` 记为 skipped，未冒充 TCP 实测。
- 16 进程 1,584 星代表矩阵共 40 作业全部成功，并行墙钟 105.918349 秒，worker 墙钟和 1,108.047143 秒，调度吞吐 22.659 jobs/min。该矩阵为 3 秒 horizon，仅作为调度/场景接线冒烟。
- 纯 C++ 60 秒无训练最终复测：66 星单进程 3.204973 秒 / 35.805 MiB；1,584 星单进程 80.150011 秒 / 607.469 MiB。16 进程同时运行：66 星 3.337729 秒、287.621 runs/min、总采样 RSS 574.988 MiB；1,584 星 82.975025 秒、11.570 runs/min、总采样 RSS 9,728.043 MiB。全部守恒差 0/0。
- A100 40 GB 的四个模型 CPU/A100 配对均完成。DDQN-GAT 为 180.972343 → 36.747322 秒（4.925× wall），PRIMAL-CVaR 为 111.705807 → 66.591484 秒（1.677×）；DDQN-MLP 22.729791 → 24.497719 秒、Residual-BP 14.625488 → 16.735759 秒，A100 未加速。全部 8 个回执守恒差 0/0。
- 证据边界：S3 的 `gsl_coupled` 仍没有真实共享网关聚合队列，明确标记 `not_a_real_aggregate_bottleneck=true`；S5 公开 summary 不足以证明具体 access peer 与逐包 80 ms 黑障暴露；receipt 校验和不是认证。详见 [BENCHMARK_V2.md](BENCHMARK_V2.md) 和 [EXPERIMENTS_V2.md](EXPERIMENTS_V2.md)。
- VM 正式指针 SHA-256 在运行前后均为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。下一恢复点为 M5 E1 机制消融、E2 基线矩阵、E3 多 seed 收敛/OOD；E4 已确认 VM 网络权限不足，只保留 S8 轨迹校验。

## v2 · M5 机制/基线实证、长航程可见性修复与预算中止（2026-12-03）

- M5 代码提交链：`3fee6b73ca06787074cd6182ef3fc529b08b9fb5`（训练事件聚合修复）、`637a3371c4ee8efc2089c856d2314514afe99879`（train/eval 样本键修复）、`df23cd950a88b6390beecbed2f547899bb93d824`（S3 长航程控制可见性）、`45235073c5a569a1a9a588158c8344df9ea9e389`（S3/S5/S6 显式 `control_vis_k` 入口与回归）。最终平台门禁和 E2 tier1 以 `4523507` 为准；E3 原始训练回执的 source 为 `3fee`，聚合修复为 `637`。
- VM 隔离目录：`/data/论文/leo-t1-wt/envs/leo-cpp20-gpu/m5-vis6.4523507`。`source-manifest.json` SHA-256 为 `1b02c651fedde15e0ff11884119c98c2ce57cd7cdea3b33141804622baa37476`，Release `_leo_core` SHA-256 为 `a51350a43215affe436aa4108cc3eb604a2be20bd811de1490dc285564925979`，候选清单覆盖 425 个 tracked files，SHA-256 为 `f289c2de59f661b5fc6cae79d3cdad0aa05f44dc29d5c06aa021a81c7cd46a27`。
- VM Release 实跑 CTest 5/5、Python 205/205、退出 0；Debug ASan/UBSan 实跑 CTest 5/5、Python 205/205、退出 0；原生 CTest 与独立 `_leo_core` 生命周期在无抑制 `detect_leaks=1` 下退出 0；完整 Python 用 `detect_leaks=0`。Mac Release/Debug CTest 各 5/5，完整可用 Python 为 193 passed、12 skipped。原始日志和 exit 文件在 VM 目录。
- 诊断发现：S1/S3/S5/S6 的长航程流量在默认 `control.vis_k=2` 下使依赖 `LocalCache` 的在线策略只看到局部目标；15 秒单作业对照中，S1 delivery 0.371540 → 0.872439，S3 isl_only 0 → 0.706420，S5 0.127824 → 0.884295，S6 regional_damage 0.083271 → 0.744064（均 vis2 → vis6，单 seed，不是最终统计）。E2 tier1 因此显式使用 vis6。
- E1 最终作业：E1.1 80/80、E1.2 200/200、E1.3 grid 40/40 + 修正 brick 35/35、E1.4 packet 50/50 + flowlet 50/50、E1.5 35/35。head-drop+ECN 触发驱逐但未改善该 S2 输入；threshold-VoI 显著降低控制开销但未改善送达/AoI；flowlet 显著降低 S7 处理等待但不提高该输入吞吐；tie-break/DBPR 围栏在当前输入不可辨识；MCF-LP 两个静态快照目标均为 optimal。
- E2 tier1 六组（S1、S2、S3 isl/gsl、S5、S6）共 270/270 作业成功，每组 9 arms × 5 seeds、60 秒、warmup 10 秒、16 workers；全部 receipt 的 source commit、seal、job identity、守恒差通过审计。S1/S3/S5/S6 显式 vis6，S2 vis2；LLB 关闭控制，flowlet_ecmp 使用 flowlet。tier2 的 60 秒 5-seed S1 运行 30 分 19 秒仍无回执，按预算中止；tier2 S5/S6 未启动。随后 1-seed 5 秒 tier2 S1 诊断又在 11 分 07 秒无回执后中止；两者均不算成功或失败，不伪造 405/405。
- E3 的 12/12 训练回执成功；held-out 每组 n=15，OOD 每组 n=15，守恒差 0/0。只有 2 episodes，所有模型未收敛；OOD 上 Residual-BP/PRIMAL 没有显示稳定优于 plain DDQN，PRIMAL entropy 塌缩且 lambda 为 0。报告保留 best→last 退化与失败/限制，不作收敛或护栏优势声明。
- E4/S8：VM 当前用户不是 root，且无 `CAP_NET_ADMIN`，真实 netns+tc CUBIC/BBR 回放仍为 `skipped/permission_denied_root_required`；只保留 53,360 行原生轨迹与 CSV/JSON 回载校验，未声称 TCP Goodput、重传率或 FCT。
- VM 正式指针 `/data/论文/leo-t1-wt/CURRENT.json` 在 M5 前后 SHA-256 均保持 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。下一恢复点：在隔离 VM 上优化/分片 tier2 vis6 控制缓存事件，再恢复 S1/S5/S6 的 60 秒 5-seed；E3 增加训练 episodes 与 held-out/OOD；E4 仅在有 root/CAP_NET_ADMIN 时运行真实 TCP。详见 [EXPERIMENTS_V2.md](EXPERIMENTS_V2.md) 和 [BENCHMARK_V2.md](BENCHMARK_V2.md)。

## v2 · 接手复核与修复（2026-12-03）

- 审查基线为 `d1957fce7f64484314111650d67025f26fc11c0c`，以通宵任务书 M2.5–M5 为合同。逐份复核历史 E1 的 490 个成功回执、E2 tier1 的 270 个成功回执和 E3 的 12 个训练回执，另校验 S8 轨迹的文件哈希。旧实验结果和原始回执保留在原目录。
- `fd73236f961c400e09f91bb874d98ffd18dcc177` 修复满队列拒绝控制包后耗尽通告槽，以及外部互易拓扑半径内树超过环面上界时跨槽覆盖的缺陷。通告过期只访问本 generation 的任务，路由和观测只枚举已收到通告的 origin。该提交同时加入 S3 共享出口 FIFO，修正 PRIMAL 熵温度梯度与合法动作熵上限，为每次验证保存独立 checkpoint。调度器按作业完成顺序原子落盘并支持中断后复用已有成功回执。
- `fd73236` 在 Mac 以 Release 与 Debug ASan/UBSan 构建运行 `ctest --timeout 25 --output-on-failure`，各 5/5。分别显式加载对应扩展，使用 `python -S -B` 运行 `pytest -q -p no:cacheprovider cpp_core/tests leo_fast/tests`，各 196 passed、12 skipped。Linux aarch64 在 VM `v2-coordinator-audit.fd73236.dGkG1Ouj` 执行 `bash vm_gate.sh release` 和 `bash vm_gate.sh sanitize`，各 5/5 和 208 passed，退出码 0。原生 CTest 与独立生命周期无抑制 `detect_leaks=1`，完整 Python `detect_leaks=0`。原始日志、绑定和源码清单摘要见同目录 `audit-identities.sha256`、`release.log` 与 `sanitize.log`。
- `fd73236` 的 66 星 `parity66` 与 v1 可比字段和账本逐项一致。1,584 星 `smoke1584` 跑满 60 秒，核心 78.664149 s，峰值 RSS 616.059 MiB，双守恒 0/0。A100 四个训练/冻结回载门禁全通过，最大 native/PyTorch 单值误差 5.9604645e-08，冻结期更新 0。S3 同输入对照和 PRIMAL 修复前后同种子复跑见实证记录。
- `00a3606ed7f2b1947352374dae376fbf5f845a1d` 为 Oracle 复用同一时刻的 ECEF 快照，并按故障实体索引窗口。Mac Release 与 Debug ASan/UBSan 各 CTest 5/5、Python 196 passed、12 skipped。Linux 在 VM `v2-coordinator-oracle.00a3606.RAOu6BSa` 复用相同门禁命令，Release 和 Debug ASan/UBSan 各 CTest 5/5、pytest 208 passed、退出码 0。原生 CTest 和独立生命周期无抑制 `detect_leaks=1`，完整 Python `detect_leaks=0`。66 星 v1 对拍再次逐项一致。
- 两版 1,584 星 5 秒对照的 24 个在线策略作业按同配置、同输入逐项核对通过，S6 作业墙钟中位数 70.9516 → 13.0654 s。VM 也已完成 PRIMAL 1 ms 逐包/流片冻结探针，以及 S1 过载下 ELB 5 ms 与 BRACE 20 ms 流片诊断。实测与口径见两份报告，完整长窗、多种子验收仍以逐作业回执为准。
- 精确针对 Oracle 的 1,023 包配对摘要逐项一致，核心墙钟 82.187199 → 12.657468 s。新 VM 目录的 source manifest SHA-256 为 `11f635f6194639bd93a1ec0245a97ea4cd657f8fa40e82d1215537402d1be528`，候选文件清单 SHA-256 为 `01fa745527c5a247f261389d9588d1d9e43cb654a7f4ea6fca74e265fcab1f7e`，Release 绑定 SHA-256 为 `bc9f84b0422fda28141474b2dd4cf38751c6f919cf897575ae2695cd86fb2b16`。
- 在 VM `v2-coordinator-oracle.00a3606.RAOu6BSa`，5 秒矩阵已封存 25/27 个成功回执，待跑 S5、S6 Oracle。60 秒代表批次已封存 S1、S5 的两个成功回执，待跑 S6 `shortest_delay`。两批均触发预设外部时限（分别 345 s、430 s）。续跑入口为各自的 `tier2-5s-all.json`、`tier2-60s-representative.json` 与同名输出目录，按原 `source-manifest.json` 使用 runner 默认 resume。完整 5-seed 长窗矩阵、低投递成因与 E3 收敛仍待专项验证。TCP 回放在当前权限下维持轨迹校验。
- 最终核对两版 VM 沙盒门禁、代表作业的回执和包/比特/ingress 守恒。VM `CURRENT.json` 前后 SHA-256 为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。

## v2.1 · 实现、统一测试与实测记录（2026-12-03）

- 代码提交：`f7e5de993bff555db408d8d79a736a935476d44b`（`feat/cpp20-pytorch-core`）。该提交实现：移除全局 target 只依赖 cache 的 1,584 星回退、动态轨道锚点与单/双轨回退、SkyLink-MAB、Hybrid Table+DQL、1/2/3 层 GAT、6 项零算力统计、S9/S10、MCF 校准、Hybrid checkpoint 兼容和 GPU 并发入口；头文件冻结基线仍为 `9000336d45fe5d80354f43bfadda138d6a4b2ed5`。
- 文档收口提交：`3135a686c67014a648a6792f5088b60877fc4157`；最终工作树 SHA 以 `git rev-parse HEAD` 为准，代码、构建和实跑身份绑定 `f7e5de9...`。
- 测试隔离：新增仓库根 `conftest.py`，显式选择 `out/cpp20-v21-release` 或 VM 的 `out/v21-release`，统一 `_leo_core`、`inference_probe`、`geometry_probe`；修正 `test_experiment_runner` 在导入期永久替换 `sys.modules["_leo_core"]` 的跨测试污染。Mac 实际命令 `out/venv-cpp20/bin/python -B -m pytest -q -p no:cacheprovider cpp_core/tests leo_fast/tests`：`204 passed, 17 skipped`；Mac Release CTest：`5/5`。
- VM 环境：`/data/论文/leo-t1-wt/v21-isolated/source`，独立源码快照提交 `18bc7470b9b0624df39b18dee0b37850f9f2acb9`（本地 `SOURCE-COMMIT.txt` 记录 `f7e5de9...`）；Python 3.12.14、Torch 2.11.0+cu128、SciPy 1.18.1、A100-PCIE-40GB。VM Release CTest `5/5`；Debug ASan/UBSan/LSan `5/5`；独立 `_leo_core` 生命周期无抑制 LSan `leo_core_lifecycle=pass`；全量 pytest `216 passed, 5 skipped`。
- 1,584 星 S1（72×22、30 s、warmup 5 s、vis_k=2、ρ=0.40、控制关闭）：shortest_hop/delay、composite_spf、elb、dbpr、brace 稳态送达 `0.998897–0.998921`，单臂 `23.3–24.2 s`，峰值 RSS `~776–784 MiB`，包/比特守恒 `0/0`。控制开启同一长窗为 `66.936 s`，超过 45 s 门槛，作为未解决性能项保留。
- 66 星 S1（MCF 校准容量 100 Mbps、控制开启）：40 Mbps 六个在线臂送达 `0.999089`、max ISL `.4008`；85 Mbps max ISL `.8516`；115 Mbps shortest_delay/composite `≈0.999`、DBPR `≈0.9991`、ELB/BRACE/SkyLink `≈0.8675`。
- S2 AQM：drop-tail `isl_queue_full=0`；head-drop `isl_head_drop_evictions=30262`、ECN `0.8965`、mice p99 `0.026188 s`、filtered `0.025337 s`；完整流 FCT 因未全流完成而为 NaN，未冒充通过。
- S3：`isl_only` 未出现 ISL 满队，`gsl_coupled` 出现 gateway full；G4 记录为失败并保留诊断，不能宣称 ISL 瓶颈门禁通过。
- S5：72×22 brick/grid 平均跳数 `16.033/13.775`、时延 `.072889/.035723 s`；24×66 brick/grid `11.293/7.252`、时延 `.043659/.036289 s`；access handover 分别为 `28/15`。72×22 的相对时延增幅更高，跳数增幅更低，联合判据未通过。
- S6：区域毁伤窗口 `[10,20] s`，damage/control 送达 `.8023/.8629`，守恒 `0/0`。S9/S10 单种子稳态冒烟均守恒 `0/0`，但 A/B 全矩阵尚未完成。A100 上 DDQN-GAT 8×12 s 墙钟 `85.63 s`，PRIMAL-CVaR `92.86 s`；PRIMAL entropy `0.41–0.68`、episode 4/5/7 lambda 非零，但仍有 zero-delivery episode，不能作收敛结论。
- MCF：`build_capacity_snapshot` + `calibrate_load_mbps` 在 66/1,584 星 S1 静态快照上均返回容量 `100.0 Mbps` 和 HiGHS optimal；VM `test_primal_and_lp.py` `34 passed`。
- 该快照尚未完成控制开启下的千星计时、S3 G4、S2 完整分群 FCT、S9/S10 全矩阵与 A/B 档。S8 因 VM 用户无 root/CAP_NET_ADMIN 跳过真实回放。VM `CURRENT.json` SHA-256 为 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。
- 下一恢复点：先修 S3 的局部覆盖/接入停顿并复跑 G4；再在 A100 上执行 4 进程 `gpu_workers=4` 的正式训练计划；最后按 `cpp_core/benchmarks/v21_matrix.py fast analytic/training` 的封签计划续跑 A 档，不伪造全矩阵完成。

## V2.1 · 深度接续验收（2026-12-03）

- `a37b558b324c58aa5d962d8f339271b32aa593c1` 修复 S2/S3 满队列入队语义并统一测试构建。物理 ISL 可选动作和旧容量掩码均有原生回归。S2 1× BDP 尾丢弃与头丢弃各产生 45,610 个 ISL 满队命运。S3 ISL 臂产生 44,416 个真实满队丢包，后续同轨迹网关开关使 p99 由 124.991 ms 升至 143.854 ms。
- `e31e677222af962457e24fa8121f11a4476ca85f` 修复 CUDA worker 调度、NaN 回执恢复、LLB + brick 显式跳过，增加可重复的多流流片输入。VM `v21-runner.wukoAAKy/a100-smoke` 四个 PID 共用 A100，作业重叠 25.307 s，批次 44.454 s，16 次最终冻结评估优化均为零。
- `965a14504bcbbfb0c270846f0a42ab30e8ee034b` 将目标锚点固定在因果星历时隙，移除普通在线策略的静态终点兜底；修复全量汇总和 GAT 分层 cohort。VM `v21-correctness.vV2LYOlw` 的 41 个解析作业均成功，汇总退出 0。受控单走廊 S5 的 72×22 与 24×66 均通过接入切换及拓扑相对增幅检查；同版本 S6/S9/S10 扰动机制有配对回执。旧容量比例仅为名义标记。
- `9718f8028b15d6822cf1316d69e4b7bbb708f5e6` 修复 MCF 的虚构接入星和单路径约束，S1 物理快照在两档星座的容量均为 300 Mbps。VM `v21-capacity.8K8sdM2C` 的 `capacities.json` 与 `source-manifest.json` 绑定精确源树。Mac Release/Debug 各运行 CTest 5/5 与 `pytest -q -p no:cacheprovider cpp_core/tests leo_fast/tests`，227 passed、4 skipped。VM `bash exact-with-tle.sh release` / `sanitize` 各 CTest 5/5、227 passed、4 skipped，退出 0。Debug 原生 CTest 和独立 _leo_core 生命周期使用无抑制 LSan；完整 Python 使用 `detect_leaks=0`。
- 物理定标的 G1 在 120 Mbps 下复测仍未通过，BRACE 送达 93.1278%，五臂墙钟 59.223–69.437 s。A100 八轮长训成功退出，PRIMAL λ 上升且后期平均熵降至 0.0000073，G7 联合门槛未通过。所有详细数据、配置与 VM 回执路径见 [EXPERIMENTS_V21.md](EXPERIMENTS_V21.md)。
- 未变更 `platform/main`，其 SHA 保持 `5424177c0dcd186d0149a2591c86cd0b1e64dab5`。VM `CURRENT.json` SHA-256 保持 `2a81ac966e5e35a17371b92edea585063fb4f2012cc7b532a8c862e8cad509da`。VM 当前用户 euid 1001、无 CAP_NET_ADMIN，真实 TCP 仍跳过。
- G2 物理轻载三臂未超过 95%，高负载 BRACE、SkyLink-MAB 的四个 PacketPool 失败在显式增容诊断后守恒收口，窗末仍滞留约 50 万包。G1 的 BRACE 多流流片对照已恢复送达，250 ms 控制臂仍耗时 50.831 s。G7 的熵温度复检退出 124，留有第 2 轮验证 checkpoint，缺终态回执。
- 当前恢复点是 `9718f8028b15d6822cf1316d69e4b7bbb708f5e6` 和 VM `/data/论文/leo-t1-wt/v21-isolated/v21-capacity.8K8sdM2C`。先复用 `g1-diagnostic-plan.json` 定位千星逐事件开销，再用 `g2-diagnostic-plan.json` 核对持续滞留的转发条件。A/B 解析计划中的作业数为 717/1,195。等 G1/G2/G7 全部通过，再使用同源码清单与相应解析计划运行实验，并核定 S4/S7 高负载事件池预算。B 档计划位于同目录的 `paper-analytic-plan.json`。
