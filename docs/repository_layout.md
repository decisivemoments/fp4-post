# 仓库与实验文件管理

代码以 GitHub `decisivemoments/fp4-post` 的 `codex/fp4-thesis-diagnostics` 分支为准。本机是日常修改和汇总的位置。Pro 6000 和创智各保留一个运行用工作树，按相同的 commit 更新。

| 位置 | 主工作树 | 实验与模型 |
| --- | --- | --- |
| 本机 | `/Users/simmir/new_pro/fp4-post` | Git 跟踪代码、启动脚本、实验记录及 `docs/results/` 的精简结果 |
| Pro 6000 | `/home/zhangjunyi/pro/fp4-post` | `outputs` 指向 CFS 的 `/cfs/users/zhangjunyi/fp4-post-outputs`。模型在 `/cfs/users/zhangjunyi/fp4-post-models` |
| 创智 | `/inspire/wulan-hdda1/project/ultra-low-precision/public/zjy_workspace/fp4-post` | `outputs/` 随仓库放在共享盘。模型和环境放在共享工作区的对应目录。test、post1、post2、post3 共用这一个工作树 |

各环境下的 `outputs/` 都属于该环境的实验存储。两台服务器路径相同的子目录可以对应不同实验，归档时同时记录来源主机与运行目录。模型、权重、checkpoint 和环境由各自的共享盘保管，Git 中保留可复现所需的启动参数、来源版本和结果路径。 [创智路径和环境](inspire_ppu_workspace.md)

## 更新主工作树

在本机提交实验代码，检查提交内容后用 `git push origin codex/fp4-thesis-diagnostics` 更新共享分支。在服务器运行环境准备下一批实验前，从各自的主工作树执行：

```bash
git status --short --branch
test -z "$(git status --porcelain)" || exit 1
git fetch origin codex/fp4-thesis-diagnostics
git merge --ff-only FETCH_HEAD
git rev-parse HEAD
```

发现未提交文件或分支分叉时，先检查 `git diff` 和新增文件。把需要保留的修改提交到单独的分支，核对后合并到共享分支。跨机开发直接传 Git 提交及历史，历史源码快照保留在对应实验目录。

创智的 GitHub 连接不可用时，在本机从已发布的分支创建 bundle，把 bundle 传到创智，再导入同一提交。

```bash
# 本机
git bundle create /tmp/fp4-post.bundle codex/fp4-thesis-diagnostics

# 创智主工作树
git bundle verify /tmp/fp4-post.bundle
git fetch /tmp/fp4-post.bundle refs/heads/codex/fp4-thesis-diagnostics:refs/remotes/origin/codex/fp4-thesis-diagnostics
git merge --ff-only origin/codex/fp4-thesis-diagnostics
git branch --set-upstream-to=origin/codex/fp4-thesis-diagnostics
git rev-parse HEAD
```

## 启动实验

主工作树更新后，从干净的提交创建本次实验的代码快照。使用绝对路径创建实验目录内的 `outputs` 链接，令快照中的相对路径仍指向对应环境的持久输出目录。按实验脚本设置模型路径和 Python 环境。

```bash
set -euo pipefail
run_dir="outputs/grpo/experiment-name"
test -z "$(git status --porcelain)"
mkdir -p "$run_dir"
mkdir "$run_dir/code"
git rev-parse HEAD > "$run_dir/source-commit.txt"
git archive HEAD src scripts configs tools | tar -x -C "$run_dir/code"
ln -s "$(cd outputs && pwd -P)" "$run_dir/code/outputs"
```

从快照目录启动任务，原始日志和 checkpoint 写入这次实验的 `outputs/grpo/<实验名>/`。重跑使用新子目录。记录实际执行命令、参数、源码 commit 和结果路径。保留已经启动任务使用的快照，主工作树可以继续更新。

## 已核对的历史产物

- 2026-12-13 归档了 Pro 6000 的 6 份和创智的 19 份运行源码快照。两个服务器各自持久保存 `outputs/archive/source-snapshots-2026-12-13/` 下带主机名的归档，本机同一路径保存两份校验过的副本。每个归档附原路径清单 `.paths` 和 SHA-256 校验文件 `.sha256`。解包到独立目录后，按所选实验重新配置本机环境和输出路径。
- Pro 6000 当晚的冻结回放和 Moving Mean 训练分属 `outputs/grpo/nvfp4-mean-svd-2026-12-12/`、`outputs/grpo/native-small-fast-2026-12-12/` 和 `outputs/grpo/native-moving-panel-2026-12-12/`，各自保留当时使用的源码。 [冻结回放](fp4_mean_svd_replay.md) · [小模型短跑](fp4_native_small_fast.md) · [夜间对照](fp4_native_moving_panel.md)
- Pro 6000 的 12 月 3 日 Direct FP4、QDQ 和 TE 测速归档已从临时目录复制到 `outputs/archive/pro6000-speed-benchmarks-2026-12-03/`，SHA-256 校验通过。
- 12 月 13 日上午的创智和 Pro 6000 运行源码另见 [复现分支追加快照](https://github.com/decisivemoments/fp4-post/tree/246b22b043ec28b510dc5ca4455b1fa5ca7bc753)。 [原始日志位置和精简结果](results/2026-12-13-sync/README.md)

## 从 GitHub 取回历史源码

GitHub 的 `codex/repro-experiment-snapshots-2026-12-13` 复现分支收录了上述 25 份快照的 1,256 个源码、启动脚本和配置文件。目录结构为 `主机/实验名/快照目录/`。早期传输包里的代码也已展开，位于对应快照的 `_packages/`。每个文件的 SHA-256 和归档来源见该分支的 `source-provenance.tsv`。 [固定提交和实验目录索引](https://github.com/decisivemoments/fp4-post/tree/3201a3caf54b7eb696832e28e460f1bd71e66f2e)

例如，回取 Pro 6000 的 Moving Mean 夜间对照代码：

```bash
set -euo pipefail
git fetch origin codex/repro-experiment-snapshots-2026-12-13
revision=3201a3caf54b7eb696832e28e460f1bd71e66f2e
snapshot=pro6000/native-moving-panel-2026-12-12/code-panel
restore_dir=$(mktemp -d)
git archive "$revision" "$snapshot" | tar -x --strip-components=3 -C "$restore_dir"
printf '%s\n' "$restore_dir"
```

复现实验时使用索引中的固定提交，并按实验记录接入原模型、数据和环境。以后使用已提交源码启动的实验在记录里写 commit 即可。历史运行代码与共享分支存在差异时，把运行快照的源码与配置归入复现分支，并记录固定提交、原路径与校验值。
