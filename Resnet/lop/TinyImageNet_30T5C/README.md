# TinyImageNet_30T5C（ResNet 分支）

**TinyImageNet · 30 Tasks × 5 Classes** —— ResNet-18 上的类增量持续学习实验。

TinyImageNet 共 200 类，取其中 150 类（`num_classes_to_use: 150`），
每个任务 5 类、共 30 个任务（`num_tasks: 30`）；剩余 50 类不参与构任务。

入口：
- `../../run_experiment.py` —— `bp` / `cbp` / `ewc` / `l2`
- `../../run_experiment_predkd.py` —— `predkd`（运行期注册，不改源码）

> 名称对应关系：本目录原先叫 `incremental_cifar/`，文件 `incremental_cifar_experiment.py`，
> 类 `IncrementalCIFARExperiment`；现已统一改名为 `TinyImageNet_30T5C` 系列。

---

## 1. 准备数据

解压 `tiny-imagenet-200`，使 `data_path` 指向的目录下**直接**包含：

```
<data_path>/
├── train/<wnid>/images/*.JPEG      # 200 类 × 500 张
└── val/
    ├── images/*.JPEG               # 200 类 × 50 张
    └── val_annotations.txt         # val 图片 → wnid 的映射
```

类别索引按 `train/` 下文件夹名字母序确定，`val` 通过同一顺序映射，因此 train/val 必须配套。

`cfg/*.json` 里 `data_path` 留空（`""`），代码会默认使用
`Resnet/lop/TinyImageNet_30T5C/data/`。放在别处就把 `data_path` 改成绝对路径。

## 2. 运行

```bash
cd Resnet

# bp / cbp / ewc / l2
python run_experiment.py --config lop/TinyImageNet_30T5C/cfg/bp.json --experiment-index 0

# PredKD（会先做注册自检）
python run_experiment_predkd.py --config lop/TinyImageNet_30T5C/cfg/predkd_tinyimagenet_5x2.json

# 只看自检、不训练
python run_experiment.py --check-only
python sync_check.py
```

`--experiment-index` 决定随机种子与结果文件名；`--verbose` 打印每个 epoch 的详情。
`--config` 必须显式给出（默认的 `cfg/task_continual_learning.json` 不在本仓库）。

## 3. 配置（`cfg/`）

| 文件 | agent | epochs/task | gpu | 用途 |
|---|---|---|---|---|
| `bp.json` | bp | 200 | 0 | 标准反向传播基线 |
| `cbp_nc3_rate1e3.json` | cbp | 250 | 0 | Continual Backprop（ResGnT） |
| `ewc0.json` / `ewc1.json` | ewc | 150 | 0 / 1 | EWC（双卡并行） |
| `ewc_fclamda.json` | ewc | 250 | 1 | 分组 λ + Fisher 归一化变体 |
| `l2.json` | bp（weight_decay） | 150 | 1 | L2 正则 |
| `predkd_tinyimagenet_5x2.json` | predkd | 200 | 0 | PredKD |

所有 cfg 都是 30 tasks × 5 classes；`data_path` 留空即用本目录 `data/`。
各键含义见 `cfg/README.md`。

三阶段开关：`enable_independent_training` / `enable_joint_training` /
`enable_continual_training`，只跑其中一阶段可省下大量墙钟时间。

## 4. 产物

写入 `result/<experiment_name>_gpu<显卡号>/`（目录名带 GPU 后缀，便于多卡并行）：

| 文件 | 内容 |
|---|---|
| `nc_metrics.csv` | 每任务 `task, nc1, nc2, nc3, nc3_max, nc3_min, nc4, isotropy, equinormity` |
| `0.csv` | `task_idx, isotropy, equinormity`（持续学习侧） |
| `plasticity.csv` | `task_idx, loss_pre, loss_post, delta_norm_total, P_n`（与 MLP 分支同 schema） |
| `task_accuracies/index-<run>.csv` | 任务准确率矩阵 |
| `config_files/index-<run>.json` | 生效配置快照 |
| `model_parameters/index-<run>_epoch-<e>.pt` | 逐 epoch 权重 |
| `joint/` | `joint_results.csv`、`joint_per_task_results.csv`、`joint_intermediate.csv`、`joint_model.pth`、`joint_nc3_diagnostic_*.csv` |
| `independent/` | `independent_results.csv`、`independent_intermediate.csv` |
| `nc3_saved_data/nc3_data_task_<t>.pkl` | NC3 t-SNE 数据 |
| `experiment_checkpoints/` | 断点续跑 |

> ⚠️ 续跑：同名 `experiment_name` 会从最新 checkpoint 自动继续。
> **改变任何影响模型形状或算法的参数时，必须同时换 `experiment_name`**，
> 否则会加载到形状不匹配的旧权重。

## 5. 绘图 / 分析

| 脚本 | 输入 | 用法 |
|---|---|---|
| `plot_accuracy_heatmap.py` | `task_accuracies/index-0.csv` | 改 `RESULT_DIR` |
| `plot_isotropy_equinormity.py` | `0.csv` + `joint/` | 改 `RESULT_DIR` |
| `plot_nc1_comparison.py` | `nc_metrics.csv` / `independent/` / `joint/` | `--result-dir <目录>` |
| `plot_nc3_comparison.py` | 同上 | `--result-dir <目录>` |
| `plot_nc3_tsne.py` | `nc3_saved_data/` | `--save_dir <目录>` |
| `plots/plot_nc1_bp.py` | 同 `plot_nc1_comparison` | 改 `RESULTS_DIR` |
| `post_run_analysis.py` | `model_parameters/` | `--results_dir <目录>`（需 `experiment_indices.npy`，当前主流程不产出） |
| `eval_slot_partition_nc.py` | 权重 + `config_files/index-<run>.json` | `--results-dir <目录>` |

脚本默认的 `RESULT_DIR` 是 `result/<exp_name>_gpu0` 占位，换成实际目录即可。
