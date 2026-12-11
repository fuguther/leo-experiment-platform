# 平台贡献规程

平台改动经任务分支、PR 和 squash 合入 `main`。不直接 push `main`，不 force-push，不删除 `main`。任务分支推荐使用 `feat/`、`fix/`、`docs/`、`chore/` 或 `hotfix/`。多个改动必须一起验收时，使用临时 `integ/` 分支，在对应 PR 描述里记录负责人、纳入的提交和退出条件，整体验收后走一个 PR。实验使用独立的不可变 release、run ID 和回执。

## 开工与写入

1. 核对仓库远端、分支、完整 HEAD、worktree、未提交文件和写入归属。只读审阅可直接开展。
2. 改动前先建立任务分支和干净 worktree，再领取写入权。同一任务只有一个写入者。并行任务分开工作树和写入范围，保留其他会话的未提交成果。
3. 在启用了 topic Git guard 的工作区，按 `claim`、`check`、`release` 管理本任务的租约，提交和推送使用该任务的 token。guard 脚本在工作区的 `_meta/tools/topic_git_guard.py`，用 `--help` 查看命令。全仓 `audit` 用于治理对账，本任务用 `check` 验证当前租约。

## 对账、测试与合并

1. 从正确的远端刷新目标分支并核对最新 `main`。任务分支已经包含目标提交时可直接验收。已分叉且需要纳入 `main` 时，在有租约的任务 worktree 完成下面的步骤。

   ```bash
   git fetch origin main
   git merge --no-ff --no-commit origin/main
   # 检查合并内容，解决冲突并完成改动范围内的验证
   git commit -m "Merge updated main into task branch"
   ```

   显式提交会触发当前 guard 的提交 hooks 并推进租约 HEAD。推送前再核对租约和 HEAD。发现意外 HEAD 漂移时暂停写入并核对现场。已推分支保持 fast-forward。

2. 做与改动相称的本机验证与相邻回归。CI 须在当前 PR head 上实际运行且成功，核对作业和结论，并满足 GitHub 针对目标分支的必需检查。任务 head 改变后，重新核验 CI 与独立审阅，旧 head 的结果只作历史记录。
3. 使用 [独立复核合同](AGENTS.md#独立复核合同)。审阅者独立于作者，回执绑定受审 head 和冻结判据。缺失证据或独立审阅时暂停自主合并，用户可担任独立审阅者。只在任务已有合并授权且门禁全部通过时合并。重大研究结论、架构路线、正式实验资格与高风险资产另需明确授权。
4. 使用 [PR 模板](.github/pull_request_template.md)记录验证。由集成人确认目标分支、现行保护规则、待解对话和受审 head。GitHub 审批与项目独立回执分别核对。合并后记录 squash 提交。

## 发布与回退

- 合并、发布和正式实验分别核对授权。由与实时远端 `main` 一致的干净本地 `main` 构建不可变 release，按平台发布协议校验并更新 VM `CURRENT`，随后运行 `verify-current`。Hotfix 也先经 PR 合入 `main`，再构建新 release。现有运行模式见 [STATUS.md](STATUS.md)。
- 轻量代码测试在本机执行。重型验证、仿真与计时在 VM。科学结论以对应运行的回执、守恒校验和独立复算为依据。
- 回退通过任务分支和 PR 提交 revert。回退 merge commit 前确认主线父提交。

## 关闭任务

- 核对 PR 实际合并状态、合并后的内容、该任务分支最后 head 和未提交、未跟踪和被忽略的文件。确认任务成果可恢复后，由持有人在干净 worktree 释放租约，再按所用工具的流程关闭 worktree。Codex 托管 worktree 使用桌面端归档流程，其他工具使用 `git worktree remove`，不加 `--force`。
- 本地分支删除按 Git 的正常检查执行。若 squash 后 `git branch -d` 拒绝，确认 PR 已合并、分支最后的 head 没有合并后追加的提交、没有仍在使用的 worktree。三项都满足后可用 `git branch -D` 删除，任一项不满足则保留并报告。远端分支清理由仓库设置或获授权的 GitHub 操作处理。
- 孤儿租约由工作区治理流程逐条对账。路径失效、会话结束或 token 缺失时，保留租约记录和任务资产，交由获授权的负责人处理。
