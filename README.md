# FP4 实验历史源码

2026-12-13 从 Pro 6000 和创智保存的运行快照归档还原。源码、启动脚本和配置按原实验目录保存。
原有的 tar 和 Base64 传输包已展开为可审查的文件，位于各快照的 `_packages/`。
在 `source-provenance.tsv` 可查每个文件的 SHA-256 和原始归档条目。
模型、原始日志、环境和 checkpoint 仍存放在各实验的持久盘。

当前开发入口见 [共享分支](https://github.com/decisivemoments/fp4-post/tree/codex/fp4-thesis-diagnostics)。

## pro6000

- [pro6000/native-moving-panel-2026-12-12/code](pro6000/native-moving-panel-2026-12-12/code/)
- [pro6000/native-moving-panel-2026-12-12/code-direct](pro6000/native-moving-panel-2026-12-12/code-direct/)
- [pro6000/native-moving-panel-2026-12-12/code-panel](pro6000/native-moving-panel-2026-12-12/code-panel/)
- [pro6000/native-small-fast-2026-12-12/code](pro6000/native-small-fast-2026-12-12/code/)
- [pro6000/native-small-fast-2026-12-12/code-moving](pro6000/native-small-fast-2026-12-12/code-moving/)
- [pro6000/nvfp4-mean-svd-2026-12-12/code](pro6000/nvfp4-mean-svd-2026-12-12/code/)

## inspire

- [inspire/ppu-idle-guard-2026-12-12/code](inspire/ppu-idle-guard-2026-12-12/code/)
- [inspire/ppu-qad-7b-recovery-2026-12-11/code](inspire/ppu-qad-7b-recovery-2026-12-11/code/)
- [inspire/ppu-qad-batch512-2026-12-11/code](inspire/ppu-qad-batch512-2026-12-11/code/)
- [inspire/ppu-qad-full-vocab-2026-12-12/code](inspire/ppu-qad-full-vocab-2026-12-12/code/)
- [inspire/ppu-qad-heldout-0p6-2026-12-11/code](inspire/ppu-qad-heldout-0p6-2026-12-11/code/)
- [inspire/ppu-qad-local-model-2026-12-11/code](inspire/ppu-qad-local-model-2026-12-11/code/)
- [inspire/ppu-qad-matched-rollout-2026-12-12/code](inspire/ppu-qad-matched-rollout-2026-12-12/code/)
- [inspire/ppu-qad-math-pairs-2026-12-11/code](inspire/ppu-qad-math-pairs-2026-12-11/code/)
- [inspire/ppu-qad-math15-overnight-2026-12-11/code](inspire/ppu-qad-math15-overnight-2026-12-11/code/)
- [inspire/ppu-qad-models-2026-12-11/code](inspire/ppu-qad-models-2026-12-11/code/)
- [inspire/ppu-qad-pair-0p6-2026-12-11/code](inspire/ppu-qad-pair-0p6-2026-12-11/code/)
- [inspire/ppu-qad-post3-handoff-2026-12-11/code](inspire/ppu-qad-post3-handoff-2026-12-11/code/)
- [inspire/ppu-qad-qwen3-0p6-2026-12-11/code](inspire/ppu-qad-qwen3-0p6-2026-12-11/code/)
- [inspire/ppu-qad-qwen3-0p6-2026-12-11/code-v2](inspire/ppu-qad-qwen3-0p6-2026-12-11/code-v2/)
- [inspire/ppu-qad-resume-2026-12-12/code](inspire/ppu-qad-resume-2026-12-12/code/)
- [inspire/ppu-qad-svd-extension-2026-12-12/code](inspire/ppu-qad-svd-extension-2026-12-12/code/)
- [inspire/ppu-qad-teacher-replay-2026-12-12/code](inspire/ppu-qad-teacher-replay-2026-12-12/code/)
- [inspire/ppu-qad-three-arm-2026-12-11/code](inspire/ppu-qad-three-arm-2026-12-11/code/)
- [inspire/ppu-test-load-2026-12-12/code](inspire/ppu-test-load-2026-12-12/code/)

## 12 月 13 日上午运行快照

- [创智两卡 Direct QAD 重跑](inspire/ppu-qad-direct-rerun-2026-12-13/)
- [创智四机 QAD、GRPO 和 1.7B 接续](inspire/ppu-32way-direct-and-grpo-2026-12-13/)
- [Pro 6000 已停跑的 0.6B GRPO](pro6000/qwen06-bf16-moving64-svd-2026-12-13/)

实际运行文件的 SHA-256 见 [上午快照清单](source-provenance-2026-12-13-morning.tsv)。
