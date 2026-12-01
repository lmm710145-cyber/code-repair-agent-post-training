# 运行来源与 checkpoint 血缘

教师采集、SFT 和 GRPO 在 `run-config.json` 的 `provenance` 中冻结运行身份。
`run_id` 由阶段、完整配置 SHA-256、实际 Python 运行源码哈希、模型身份、初始化
adapter、任务集合及数据文件哈希共同决定。记录同时保留启动时 Git commit 和工作区
是否有未提交修改；未提交代码由源码哈希标识，不能仅凭 commit 重建。
只改文档或发布 commit、而运行源码和输入不变时，继续保留原启动记录。

## 记录内容

| 位置 | 来源信息 |
|---|---|
| `run-config.json` | 配置、源码、catalog 文件、各 split 任务数量/哈希、模型身份；SFT 另含实际 train/holdout JSONL 与 manifest 哈希 |
| 教师 `result.json` | 采集 run ID、代码、配置和任务集合哈希；完整教师接口/模型声明保存在运行配置 |
| checkpoint `metadata.json`、`state.pt` | 训练 provenance、直接父 checkpoint 或初始模型/adapter；metadata 另存 adapter 权重、adapter 配置和 optimizer state 文件 SHA-256 |
| GRPO `batches/round-*.json` | 训练 run ID、本次采样 checkpoint 与课程状态 |
| GRPO 轨迹 `result.json` | 训练 run ID、adapter 权重/配置哈希及更新数；参与轨迹缓存身份检查 |
| 评测 `metrics.json` | evaluation ID、评测代码/配置/任务、基座模型、完整训练 provenance 与 checkpoint 来源 |
| 评测轨迹 `result.json` | evaluation ID 和被测 checkpoint，连接逐条轨迹与汇总结果 |

从本项目 SFT checkpoint 初始化 GRPO 时，初始 adapter 记录可追溯到 SFT 的 run ID
和源 metadata 哈希。外部 adapter 没有 metadata 时仍记录实际文件哈希，但不推断
其训练来源。checkpoint 只保存直接父引用，避免随更新次数递归复制整条历史。

## 校验与恢复

重复执行同一 run 会重新计算身份；配置、运行源码、catalog、SFT 文件、模型身份
或初始 adapter 变化时拒绝复用。worker 在加载模型前检查输入和 checkpoint，
提交新 checkpoint 前再次检查运行输入。恢复还要求 optimizer state 的 provenance
与本次运行一致，避免把相似配置下的其他训练状态混入。

评测在读取缓存指标前校验 checkpoint，并将代码、模型、任务与配置纳入 evaluation ID。
对于带 provenance 的 checkpoint，评测要求基座模型身份与训练一致。变更评测输入
后应使用新的输出目录；缓存不用于绕过完整性检查。

旧训练目录缺少 provenance 时不能自动续训，必须创建新的 run。旧 checkpoint
仍可独立评测，但明确写入 `provenance_status: legacy_unknown`；不会补造历史记录。
旧 metadata 未包含的配置或 state 哈希也无法追溯验证。

## 校验边界

本地基座模型记录配置、tokenizer、分片索引等元数据的 SHA-256，以及权重文件的
文件名、大小和修改时间。**没有逐字节计算大模型基座权重的哈希**，不能发现保持
大小和时间戳不变的权重替换。`verification` 为 `metadata_sha256_and_weight_file_stats`。
非本地目录只记录声明的模型 ID/revision，标为 `declared_model_id_only`；不联网解析
远程 revision，也不声称校验了下载权重。需要可重建实验时应使用固定 revision 和
稳定的本地模型目录。

任务身份绑定 catalog 和其中声明的 snapshot/source 信息；Docker 镜像及任务执行的
完整认证仍由原任务认证流程负责。上述记录提供追溯和常见误复用检查，不等同于
GPU 数值复现或模型效果验证。
