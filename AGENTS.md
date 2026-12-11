# 平台代理规则

先读 [STATUS.md](STATUS.md) 和 [CONTRIBUTING.md](CONTRIBUTING.md)。Git 的任务分支、租约、合并和收尾以贡献规程为准。一个工作树只有一个写入者，保留其他任务的未提交文件。 禁止在共享工作树执行 `reset --hard`、`clean -fdx` 或替他人 stash。改动范围内验证，禁止删测试、放宽断言或静默回退制造通过。

## 运行与证据

- 仿真、压力测试、决策计时和科研运行放 VM `/data/论文/leo-t1-wt/`。本机只编辑、轻量测试和复核已有工件。连接、环境与配置以实查为准。
- 从干净 `main` 和实时远端 `main` 一致的完整 commit 用 `CODE/scripts/remote/publish-release-remote.sh` 构造不可变 release。Mac 生成 live-main proof，VM 校验后更新 CURRENT。开发包用 `--development-release`，不得晋升 CURRENT。
- 有授权的诊断/开发运行用 `CODE/scripts/remote/run-release-remote.sh`。默认选择 CURRENT。历史复现显式用已核验 release 和 `--allow-historical-release`。运行前校验运行时和依赖锁，输入快照固定。`--config` 登记快照；位置参数仍由调用者传入。每次用新 run-id，留存失败回执。
- 用 `CODE/scripts/remote/pull-release-results-remote.sh` 回传：暂存、校验、原子落盘并登记回执。历史证据按产生它的代码、输入和回执核对。发布中断先确认无活动上传，保留 partial 并按协议查因。
- `formal` 的现行状态见 [STATUS.md](STATUS.md)。正式资格须编译、独立审阅、明确授权、自然结束回执与复算。诊断与工程测试按各自范围报告。

## 维护

- 统一 world/demand、合法信息、动作、共享服务、完整 cohort 与证据接口。实验专用逻辑接入配置、policy plugin 或小型 adapter，复用核心。
- Git 保存源码、测试与合规公开配置。凭据、私有输入、模型、运行产物留在对应存储。打包前核对数据来源与许可。
- 开工和收尾执行 `python3 -B CODE/scripts/maintenance_check.py --repo .`。回传验收加 `--verify-evidence --evidence-root <证据根>`，按 `evidence://t1/<run-id>` 核对。保留未验证状态，禁止手改 VERIFIED 或回执哈希。
- 回收前核对 owner、活动进程、未推提交、dirty/ignored 资产、消费者、证据引用和可恢复性。保留有消费者的兼容读能力与回归夹具。托管 worktree 按所属工具归档。

## 独立复核合同

- 开审前冻结 `criteria.json`（8–20 条），每条有编号、可判定主张、`check` 和 `touches`。轮内不改判据。
- 逐条判 `PASS`、`FAIL`、`UNKNOWN`；FAIL 附复现命令和实际输出，UNKNOWN 记录证据缺口。回执绑定 `reviewed_sha`、`criteria_sha256`、reviewer 和 round；任一 FAIL 则整体 FAIL，其余有 UNKNOWN 则整体 UNKNOWN，全通过才 PASS。
- 修复后复核触及 diff 的判据，给新 head 生成对应回执；新发现按影响处理。同一冻结合同最多两轮，仍有歧义交任务所有者。并行审阅使用同一提交和判据并取结果并集。
