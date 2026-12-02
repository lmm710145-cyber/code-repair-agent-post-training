# Packaging validation

## Provenance addition

The provenance addition passed all 40 CPU tests on macOS with Python 3.12,
including 14 new checks for immutable run identity, SFT file hashes, local model
changes, initializer/checkpoint integrity, legacy compatibility, parent linkage,
and rejection before GPU loading. The evaluation entrypoint test verifies that
lineage reaches metrics and rollout context, and that cached metrics cannot hide
changed adapter files. Undefined-name lint and whitespace checks passed.
No teacher API, Docker task or CUDA/vLLM training was executed for this addition;
these checks do not establish model quality or GPU reproducibility.

## Dataset audit addition

The audit addition was checked on macOS with Python 3.12 and CPU PyTorch:
`PYTHONPATH=src python -m pytest -q` passed all 26 tests, including 7 new artifact
audit tests. They cover overlapping scan roots, split leakage, duplicate samples,
source/token mismatches, pending/rejected/stale reviews, shared SFT filtering,
missing files and the CLI report/exit code. Undefined-name lint also passed.
These checks did not run Docker, call a teacher API or execute GPU training.

## Original package checks

Validated for this source-package revision:

- 19 automated tests passed, including strict Action parsing, bounded context handling, source/test patch separation, repo split isolation, outcome/behavior/termination scoring, repeated-action evidence, deterministic curriculum restoration, exact-context SFT export, reasoning-field exclusion, and clipped GRPO gradient direction.
- A synthetic task passed real Docker and mini-SWE-agent integration: two certification repeats, a three-action scripted repair/test/submit trajectory, fresh-container hidden grading, and generation of the action-review packet.
- Python wheel build and installation into a separate temporary environment succeeded; the installed CLI entry point starts successfully.
- Python source compilation and local documentation-link checks passed.
- A scan of publication files found no credential patterns, private key blocks, or original-machine absolute paths. This is a targeted scan, not a universal guarantee about secrets.
- The source package contains no model weights, task snapshots, private test patches, teacher trajectories, run logs, or checkpoints.

The smoke backend is an explicitly named test double. It is not a Kimi call or a Qwen quality measurement. No paid API call or GPU training/evaluation job was launched for packaging validation. Newly refactored GPU orchestration still needs a small end-to-end acceptance run on the target training environment before large-scale use.

## Paired comparison addition

All 54 CPU tests passed, including 14 added checks for paired first/k-attempt
outcomes, percentage-point deltas, early-stop token accounting, incompatible
contracts, incomplete/corrupt summaries, legacy cost fields and the standalone
CLI. No GPU inference or new experimental results were produced.
