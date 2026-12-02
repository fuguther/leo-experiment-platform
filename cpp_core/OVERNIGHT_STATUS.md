# C++20 / PyTorch 重构交接

工作树 `/Users/lge/Desktop/topic/platform-cpp20-pytorch-core`，分支 `feat/cpp20-pytorch-core`。Phase 0 起点 `8af49e8367e6a8be999b6f2f89fc3d5ee14e1295`。记录由 Coordinator 写入。今晚本机只做开发、编译、单元测试及一次短时端到端冒烟。VM 与正式计时等待用户确认。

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

W3 奖励后续验收覆盖严格非负等待时间。负时间显式抛错，零等待与 5 ms 等待按原奖励公式对照，Release 与 ASan/UBSan 原生复跑通过。

## 未接收候选与下一门禁

- Worker 4 候选在 `out/worker-4/cpp_core/`。Coordinator 用分支上的 Worker 1–3 源码链接 ASan/UBSan，最近一轮在控制缓存路径断言失败。独立反例 `out/coordinator-review/check-in-flight.cpp` 的硬 GSL 故障窗 `[0.0005, 0.0010)` 完全落在 12,000-bit 包的传播途中。实际 `emitted=1 delivered=1 outage_loss_in_flight=0`，期望 `emitted=1 delivered=0 outage_loss_in_flight=1`。当前快照的 pybind11 3.1 语法检查也报告 `py::is_none` 和 `array.writeable(false)` API 错误。全部已回发 Worker 4。检查交接期间的路径绑定、两向 GSL MCS 档位、等时事件、广播队列容量和缓存因果性后方可接收。
- Worker 5 严格配置、PyTorch DDQN 和 runner 已由 Coordinator 验收，提交 `e056f0fc236dec43642fb0cfddd5e8ab3dff3ad6`。基于 W4 独立暂存的真实绑定，`PYTHONPATH=out/coordinator-review/staged-binding out/venv-cpp20/bin/python -B -m pytest -q leo_fast/tests/test_pytorch_e2e.py` 通过 14/14。SP、BP、shared MLP、per_satellite MLP、per_satellite GAT 各送达 2 包、1,600 bits。学习分支各完成 2 次更新。两个逐星模型训练后完整权重逐元素相同，回载 Q 值满足 `1e-5` 误差。W4 的独立队列/传播统计尚待复验。
- 优先复现 W4 的在途故障用例。工作树根目录执行 `clang++ -std=c++20 -O2 -I cpp_core/include cpp_core/src/*.cpp out/worker-4/cpp_core/src/{event_queue,kernel}.cpp out/coordinator-review/check-in-flight.cpp -o out/coordinator-review/check-in-flight`，然后执行 `out/coordinator-review/check-in-flight`。修订后用同一套 Release/ASan/UBSan 重新验收 W4，编译真实绑定，再执行恢复命令中的 G3 和 `leo_fast/tests/test_pytorch_e2e.py`。候选留在忽略目录直至全部验收。

## Phase 3 计量合同

旧、新仿真必须复用归档的同一 trace、场景、模型契约、收口时点和随机种子，并记录仍存在的旧、新拓扑与调度语义差异。核心计时段从仿真启动至最后训练更新及收口计算完成，单独测量，不启用 cProfile 或落盘。端到端段包含解析、构建、训练与约定的全量输出，同样禁用 profiler。记录两端实际输出字段、粒度及字节数，逐包证据与聚合摘要按实测范围注明。峰值 RSS 对每个单进程独立记录，单位 MiB。旧 B0 的 594.335 s / 664.478 s 是含剖析的墙钟，需要在 VM 重新实测两套口径才能计算与新实现的比值。今晚未授权这些 VM 操作。

## Python / C++ 契约

- Python `leo_fast.config` 先解析并严格检查 YAML 或 mapping，再构造绑定对象，`leo_fast.runner.create_simulation(config, cells, arrivals, outages=())` 返回原生 `_leo_core.Simulation`。四个序列或 mapping 输入在入口转换。状态维护和推进留在原生层。
- `_leo_core` 暴露 `types.hpp`、`inference.hpp`、`observations.hpp`、`routing.hpp` 与 `kernel.hpp` 中创建 Simulation 所需的枚举、配置与输入。Python 用枚举的小写 C++ 拼写。配置与输入字段名沿用 C++。ID 字段在 Python 中为无符号整数。输入 struct 提供默认构造，字段可写。组装调用为 `Simulation(sim_config, cells, trace, outages, routing_kind, learning_config)`。
- 绑定方法为 `run_until(t)`、`run_until_train_ready() -> list[int]`、`sample_replay(agent, count) -> dict`、`sync_weights(weights, sat_ids=())`、`now()`、`done()`、`finalize() -> dict`。释放 GIL 推进，返回前重获。回放数组以 Simulation 为所有者，以只读形式暴露，行列形状见 `ReplayBatch`，字段与 C++ 一致。数组内容到下一次对相同 shard 的 sample 调用前有效，训练器须在复用缓冲前消费。
- Trainer 为 `PyTorchDDQNTrainer(config, device="cpu")`，提供 `q_values(observations, sat_ids)`、`train_step(batch, agent=0)`、`export_flat_weights(sat_ids=None)`、`save_checkpoint(path)`、`load_checkpoint(path)`。权重形状为 `[agents, stride]` 的连续 float32，shared 的 agents 为 1。完整逐星 checkpoint 必须核查卫星数、模型结构、作用域以及所有权重行。`run_until_train_ready` / replay / sync 的调度在 Python runner。
- Lean 配置默认 `flat_mean` MLP、学习关闭、短路径与每类链路的 `LinkConfig` 默认值。Python 若收到字段或类型错误应在创建 C++ 配置前报错。模型训练与冻结分支由显式 `learning.mode` 选择，后者贪心选择、无 replay 写入和梯度更新。

## 恢复命令

在工作树根目录操作。Release 和 Debug 使用独立构建目录。

```sh
. out/venv-cpp20/bin/activate
cmake -S cpp_core -B out/cpp20-release -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build out/cpp20-release -j 4
ctest --test-dir out/cpp20-release --output-on-failure
PYTHONPATH=out/cpp20-release/python python -m pytest -q cpp_core/tests
cmake -S cpp_core -B out/cpp20-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DLEO_BUILD_PYTHON=OFF -DLEO_SANITIZE=ON
cmake --build out/cpp20-sanitize -j 4
ctest --test-dir out/cpp20-sanitize --output-on-failure
```

依赖安装尚未完成时，运行 `make -C cpp_core test` 和 `make -C cpp_core MODE=sanitize test`。可用 `LEO_GEOMETRY_PROBE=out/cpp20-make-release/geometry_probe` 与 `LEO_INFERENCE_PROBE=out/cpp20-make-release/inference_probe` 指向原生门禁。

阶段整合前，pytest 的缺实现项是预期 Red。模块审查按任务书的白名单执行，候选实现留在工作树的忽略目录内，验证通过后由 Coordinator 提交。
