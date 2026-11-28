# 配置文件说明（TinyImageNet_30T5C）

本目录下是可运行的 30 tasks × 5 classes 配置。以任一文件为模板，复制修改即可。

| 文件 | agent | epochs/task | gpu | 说明 |
|---|---|---|---|---|
| `bp.json` | bp | 200 | 0 | 标准反向传播基线 |
| `cbp_nc3_rate1e3.json` | cbp | 250 | 0 | Continual Backprop（ResGnT） |
| `ewc0.json` / `ewc1.json` | ewc | 150 | 0 / 1 | EWC，双卡并行 |
| `ewc_fclamda.json` | ewc | 250 | 1 | EWC：分组 λ + Fisher 归一化 |
| `l2.json` | bp | 150 | 1 | L2 正则（`weight_decay`） |
| `predkd_tinyimagenet_5x2.json` | predkd | 200 | 0 | PredKD（配合 `run_experiment_predkd.py`） |

## 必填键

以下键是**字典下标读取**，缺了会直接 `KeyError`：

`data_path`、`stepsize`、`weight_decay`、`momentum`

## 常用键

| 键 | 说明 |
|---|---|
| `data_path` | 数据集根目录（其下需有 `train/`、`val/`）。留空 `""` = 本目录 `data/` |
| `results_dir` | 结果根目录，默认 `result`；最终写到 `<results_dir>/<experiment_name>_gpu<N>/` |
| `experiment_name` | 运行名。**同时用于 checkpoint 续跑**：改了任何影响模型形状/算法的参数，必须换名字 |
| `dataset` | `tiny_imagenet` / `cifar100`（本目录的 cfg 全部用 `tiny_imagenet`） |
| `num_classes_to_use` | 参与构任务的类别数（150 → 150/5 = 30 个任务）。必须是 5 的倍数 |
| `num_tasks` | 任务数 |
| `num_images_per_class` | 每类用于训练的图片数 |
| `num_epochs_per_task` | 每任务训练轮数 |
| `agent` | `bp` / `cbp` / `ewc`（`predkd` 需用 `run_experiment_predkd.py`） |
| `stepsize`, `momentum`, `weight_decay` | 优化器超参；`weight_decay` 由 learner 内部实现，不进优化器 |
| `lr_schedule` | `none` / `cosine` / `step`，配合 `lr_min_ratio`、`lr_decay_milestones`、`lr_decay_gamma` |
| `net_base_channels` | conv1 通道数。64 = 原始 ResNet-18（4.90M 参数）；32 = 1.23M |
| `net_stem_stride` | conv1 步长。1 = 原行为；2 = 分辨率减半，省显存 |
| `num_workers` | DataLoader 进程数，别超过 CPU 核数 |
| `gpu` | 显卡号。会写入 `CUDA_VISIBLE_DEVICES`，并作为结果目录后缀 |
| `reset_head` / `reset_network` | 每任务开始时重置输出层 / 整个网络 |
| `early_stopping`, `target_accuracy` | 早停 |
| `train_augmentation` | 训练期几何增强总开关，默认 `false`（关掉后评估更稳定） |
| `enable_independent_training` | 独立训练阶段（同时做 NC4 门控选任务） |
| `enable_joint_training` / `joint_epochs` / `joint_target_accuracy` | 联合训练阶段 |
| `enable_continual_training` | 持续训练阶段 |
| `joint_agent` | 联合阶段用哪个算法；`null` = 跟随 `agent` |
| `nc4_threshold`, `independent_*` | 独立训练与 NC4 门控相关 |
| `ewc_lambda` | EWC 强度。其余 `ewc_*` / `head_*` 为 EWC 的归一化、分组 λ、头部锚定等高级项（见 `TinyImageNet_30T5C_experiment.py` 的 `access_dict` 默认值） |
| `replacement_rate`, `utility_function`, `maturity_threshold` | Continual Backprop 参数 |
| `kd_*` | PredKD 超参，由 `run_experiment_predkd.py` 收集后传给 `PredKDLearner` |

> 以下划线包裹的键（`_comment_*`、`_model_description_`、`_autofilled_note_`）只作文档用途，
> 代码会忽略。

## 注意

- `--config` 必须显式指定。代码里默认的 `cfg/task_continual_learning.json` 不在本仓库，
  `sync_check.py` 会对这条给一个**不阻断**的 WARN。
- 同一台机器上多卡并行时，给每个进程不同的 `gpu`；结果目录会自动带上 `_gpu<N>` 后缀，不会互相覆盖。
