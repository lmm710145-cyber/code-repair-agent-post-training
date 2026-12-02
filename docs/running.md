# 运行、恢复与评测

所有命令使用 `repairlab --config <json> ...`。在长任务中可用 tmux 或自己的 systemd 服务保持进程；仓库不自动注册服务、不自动占用全部 GPU。

## SFT

先准备与学生 tokenizer 一致的审查后样本，再执行 `sft train --run <name>`。batch_size 是一次优化步的步骤级样本数，microbatch 为 1。默认学习率恒定，不启用推理端重复惩罚。

SFT 在配置的 epoch 比例对应的优化步保存 adapter 和优化器。启用 `evaluation.during_training` 时先评测初始策略，再逐里程碑评测相同 dev 任务。静态 holdout 数据单独导出，当前训练 runner 尚未自动计算 holdout NLL；不要把 dev 工具交互评测和静态 NLL 混为一谈。

## GRPO

`grpo.initial_adapter=null` 表示基座；给出兼容 SFT adapter 路径表示从它开始。后者的训练起点对照是该 SFT 策略，而不是另一次基座评测。

每一轮完成同策略采样、评分、概率重算、梯度更新与 checkpoint 提交。数据与课程状态随批次落盘，只有成功提交的 latest.json 决定已完成的更新。每次采样结束后才加载训练模型，训练结束后才重启 vLLM。

在同一配置下重新执行同一 run 命令会恢复已提交的优化器状态，完整轨迹和批次会检查身份后复用。若进程中断留下仅 started/partial 的轨迹，程序明确停止，要求将该未完成尝试另行归档并重新采集；不会把半条轨迹当成完整样本，也不会无提示重试计费 API。运行代码、模型或配置变化时应使用新的 run，不能覆盖原实验。

状态文件包括：`status.json`、`latest.json`、`training.json`、`sampling-progress.json`、`batches/`、`replay/`、`checkpoints/` 与 `evaluation/`。代码不会自动删除模型或历史 checkpoint。

`run-config.json` 的 provenance 将运行与配置、数据、模型及初始化 adapter 绑定；恢复前校验实际文件。旧版缺少 provenance 的训练目录需要另建 run，不能原地自动续训；旧 checkpoint 可独立评测，来源标记为 `legacy_unknown`。本地基座权重只记录大小/时间戳，adapter 和训练 state 才做完整文件哈希。字段及边界见 [运行来源](provenance.md)。

## 单独评测

```bash
repairlab --config configs/pipeline.local.json evaluate \
  --checkpoint /path/to/initial/metadata.json \
  --output workspace/evaluations/base-dev-pass1 --split dev --k 1

repairlab --config configs/pipeline.local.json evaluate \
  --checkpoint /path/to/checkpoint/metadata.json \
  --output workspace/evaluations/checkpoint-dev-pass1 --split dev --k 1 \
  --baseline workspace/evaluations/base-dev-pass1/metrics.json
```

将 `--k 1` 改为 `--k 5` 评测首次至第五次尝试内的成功率。某题成功后不再重复该题，因此得到的是观察到的“前 k 次任一成功”比例；不会将提前停止的可变数量样本代入固定 n 的无偏组合估计公式。格式、回归和 token 统计覆盖实际执行的尝试，不是每题固定 5 条的行为分布。

对照要求相同任务集合、k、预算及采样配置；输出逐题成功→失败和失败→成功。`--split test` 才会使用 Test；Test 不用于课程或模型选择。最终发布指标前应固定 checkpoint 与预算，再执行独立 Test。

## SWE-bench Lite 接口

当前提供官方 predictions JSONL 字段的导出，不自动下载 benchmark 或执行官方 harness：

```bash
repairlab export-swebench \
  --trajectories /path/to/one-attempt-per-instance \
  --mapping /path/to/verified-instance-map.json \
  --output workspace/predictions.jsonl --model-name your-model-label
```

mapping 为 `{ "本地task_id": "官方instance_id" }`。必须是真实对应关系；不能把自建任务改名当作 SWE-bench 任务。每个 instance 只允许一条被明确选定的预测。后续需导入官方任务、适配其依赖镜像与测试协议，并使用对应版本官方评测器；本仓库不宣称这些结果已经产生。

## Base / SFT / GRPO 配对比较

完成三个阶段相同设置的评测后，可离线生成对照报告，无需加载模型或 pipeline 配置：

```bash
repairlab compare-stages --base workspace/evaluations/base/metrics.json \
  --sft workspace/evaluations/sft/metrics.json \
  --grpo workspace/evaluations/grpo/metrics.json \
  --output workspace/comparisons/stages.json
```

三份结果必须包含相同的 split、任务集合摘要和逐题 ID、预算、sampling、seed、k。
`k=5` 的结果同时报告首次成功率和观察到的前五次成功率；`k=1` 不推算 pass@5。
不同 k 的评测需要分别比较。结果校验逐题成功标记、提前停止、实际尝试数和汇总值；
失败题未采满 k 次的记录不能作为完整评测参与比较。

报告包含 Base→SFT、Base→GRPO、SFT→GRPO 三组配对，各自输出首次/前 k 次的
新增解决、退步、共同失败、共同解决任务列表及百分点变化。
记录实际执行的输入/输出 token、每题平均总 token 和阶段成本差值，成功后提前停止
节约的尝试也计入实际成本，不虚构固定五次采样。成本只覆盖评测，不代表训练成本。
新评测逐题保存 token 数；旧结果缺少逐题成本时保留总成本并标记不可用，不填零。
报告保留源文件路径、SHA-256 与已有 checkpoint/provenance，不补造旧结果来源，
也不将一次逐题差值解释为统计显著性。
