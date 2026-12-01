# C++20 / PyTorch 重构交接

工作树 `/Users/lge/Desktop/topic/platform-cpp20-pytorch-core`，分支 `feat/cpp20-pytorch-core`。Phase 0 起点 `8af49e8367e6a8be999b6f2f89fc3d5ee14e1295`。记录由 Coordinator 写入。今晚本机只做开发、编译、单元测试及一次短时端到端冒烟。VM 与正式计时等待用户确认。

## 阶段记录

- Phase 0 已确认。B0 与证据定位见 [BENCHMARK_BASELINE.md](BENCHMARK_BASELINE.md)。
- Phase 1 由 Coordinator 冻结十份 C++ 公共契约与三组门禁。桩模块属性为 `contract_only`，只有真实绑定可安装。构建输出位于忽略目录 `out/`。
- G1 主验收由同主机 Python 重算 100,000 组几何样本及三个 RF 参数集的 MCS 速率。ECEF、ISL、斜距绝对阈值为 `1e-10 km`，仰角 `1e-5°`，原始 `cos_z` 为 `1e-9`，三个离散结果精确相等。
- G2 对 shared 和 per_satellite 分别用 10,000 个输入测试 MLP 与 GAT，容许绝对误差严格小于 `1e-5`。G3 先以小确定性场景覆盖自然终止、包和比特守恒、到达后缓存读取、TTL、冻结时零训练及全星 checkpoint 权重回载。

Phase 1 本机门禁已实跑。十份头文件逐一独立编译，`make -C cpp_core test` 与 `make -C cpp_core MODE=sanitize test` 均通过空桩（Clang 21.0.0，Release 与 Debug ASan/UBSan）。两个测试探针通过 Clang 语法检查。`python3 -B -m pytest -q --tb=line -p no:cacheprovider cpp_core/tests` 发现并运行七项，预期 Red 为 G1 探针未构建一项、PyTorch 未装四项、Python runner 未实现两项。

隔离 Python 3.12 环境 `out/venv-cpp20` 已建立，单次 pip 安装正在下载大体积 wheel。Phase 2 可在原生构建轨道推进，直到 CMake、pybind11 和 Torch 可实跑后补齐依赖门禁。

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
