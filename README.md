# Loss of Plasticity —— 论文实验代码（整理版）

本仓库把原先分属两份 fork 的代码收进**同一个仓库**，但**两条实验线彼此完全独立、互不共享代码**：

| 目录 | 实验 | 框架 |
|---|---|---|
| `MLP/` | MLP + **permuted MNIST**（在线持续学习） | 过程式脚本 `online_expr.py` |
| `Resnet/` | ResNet-18 + **TinyImageNet 30 tasks × 5 classes** | 类框架 `Experiment` + 启动器 |

两个分支各自带一份**同名的 `lop` Python 包**（代码相同但已各自冻结），这是刻意的设计：
它保证了两条实验线的数值结果**完全可复现**，不会因为共享文件被改动而漂移。

---

## ⚠️ 使用建议：请把两部分**分开**使用

> **一次只使用其中一条实验线。**
>
> - **不要**把 `MLP/` 和 `Resnet/` 同时加进 `PYTHONPATH`；
> - **不要**用 `pip install -e` 安装其中任何一个（两个发行版都叫 `lop`，会互相顶掉）；
> - **不要**在仓库根目录下直接 `python xxx.py`。
>
> 两个分支各自有启动器负责把**自己的** `lop` 放进 `sys.path[0]`，并断言加载到的是
> 本目录的副本。所以正确姿势永远是：`cd MLP` 或 `cd Resnet`，然后用启动器跑。

记住一句话：**`MLP/` 和 `Resnet/` 是两个可以独立复制出去使用的项目，只是恰好放在同一个仓库里。**

---

## 目录结构

```
papercode/
├── README.md                  # 本文件
├── requirements.txt           # 两条线共用的依赖（唯一共享的内容）
├── environment.yml            # conda 环境（备选）
├── install.sh                 # 一键建环境
├── LICENSE  citations.bib
│
├── MLP/                       # ← 分支 A：完全自包含
│   ├── run_permuted_mnist.py  #    启动器
│   └── lop/
│       ├── algos/  bp.py cbp.py ewc.py gnt.py
│       ├── nets/   deep_ffnn.py linear.py vit.py
│       ├── utils/  AdamGnT.py miscellaneous.py neural_collapse.py
│       └── permuted_mnist/
│           ├── online_expr.py          ★ 入口
│           ├── load_mnist.py           # 数据准备
│           ├── temp_cfg/*.json         # 可运行配置
│           ├── plot_*.py  visualize_nc3.py  data_preprocess.py   # 绘图
│           └── 可视化输入说明.txt       # 产物 CSV 契约
│
└── Resnet/                    # ← 分支 B：完全自包含
    ├── run_experiment.py          ★ 入口 A（bp / cbp / ewc / l2）
    ├── run_experiment_predkd.py   ★ 入口 B（PredKD，运行期注册）
    ├── sync_check.py              # 启动前自检（被入口 A 依赖）
    ├── test_predkd_unit.py        # PredKD 单元自检
    └── lop/
        ├── neural_collapse_original.py
        ├── algos/  predkd.py res_gnt.py resnet_ewc.py
        ├── nets/   torchvision_modified_resnet.py
        ├── utils/  neural_collapse.py
        └── TinyImageNet_30T5C/
            ├── TinyImageNet_30T5C_experiment.py   ★ 实验主体
            ├── learners.py  tiny_imagenet_dataset.py
            ├── cfg/*.json                          # 7 个可运行配置
            ├── plot_*.py  plots/  post_run_analysis.py  eval_slot_partition_nc.py
            └── paper_figures/
```

---

## 环境安装

两条线共用同一套依赖：

```bash
./install.sh          # 创建 ~/envs/lop 并装 requirements.txt
# 或者手动：
pip install -r requirements.txt
```

`environment.yml` 是备选的 conda 方案。

### 为什么不用 `pip install -e .`

两个分支各有一个顶层包叫 `lop`。`pip install -e MLP` 和 `pip install -e Resnet` 的
发行版名字相同，装第二个会**顶掉**第一个，之后你在 `MLP/` 里跑，实际加载的可能是
`Resnet/lop` —— 表现为 `ModuleNotFoundError` 或（更糟）静默用错版本。
因此本仓库**不提供 `setup.py`**，请在分支目录下用启动器运行。

两个启动器都会做同一件事：把**自己所在的目录**插到 `sys.path[0]`，然后断言
`lop.__file__` 指向本目录，否则直接退出（exit 2）。

---

## 分支 A：MLP + permuted MNIST

```bash
# 0) 准备数据（只需一次）
#    注意 load_mnist.py 用 cwd 相对路径写 data/mnist_，必须先 cd 进去
(cd MLP/lop/permuted_mnist && python load_mnist.py)

# 1) 跑实验
cd MLP
python run_permuted_mnist.py -c temp_cfg/0.json

# 可选：换卡 / 换输出目录名
python run_permuted_mnist.py -c temp_cfg/0.json --gpu 1 --exp_name bp_l2_30tasks
# ViT 版本
python run_permuted_mnist.py -c temp_cfg/vit.json
```

启动器会 `chdir` 到 `MLP/lop/permuted_mnist/`，因为 `online_expr.py` 用 **cwd 相对路径**
读 `data/mnist_`、写 `result/<exp_name>/`。所以**不要**直接 `python online_expr.py`，
也不要在别的目录跑它。

**产物**：`MLP/lop/permuted_mnist/result/<exp_name>/`

| 文件 | 内容 |
|---|---|
| `0.csv` | 每任务收尾指标：`nc1..nc4, nc3_max/min, isotropy, equinormity, recent_accuracy, reached_threshold, approx_rank_*, dead_neurons_*` |
| `0_0.csv` | 训练中 NC 时序（`task_idx, iter, ...`） |
| `plasticity.csv` | `task_idx, loss_pre, loss_post, delta_norm_total, P_n` |
| `continual_forward_test_results.csv` | 前向测试准确率矩阵 |
| `joint_results/` | 联合训练的 `joint_*` 系列 CSV |
| `independent_*_results.csv` | 独立训练结果 |
| `models/model_task_*.pth` | 每任务结束时的权重 |
| `nc3_saved_data/*.pkl` | NC3 t-SNE 可视化数据 |
| `params_used.json` | 本次运行的完整参数快照 |

**绘图**（脚本都在 `MLP/lop/permuted_mnist/`，文件名与 CSV 列的定义见 `可视化输入说明.txt`）：

| 脚本 | 输入 | 使用方式 |
|---|---|---|
| `plot_plasticity_metrics.py` | `plasticity.csv` | 改顶部 `CSV_PATH` / `OUTPUT_DIR` |
| `plot_compare.py` | 多份 `plasticity.csv` | 改 `ALGORITHMS` 列表（BP/EWC/CBP/L2 对比） |
| `plot_isotropy_equinormity.py` | `0.csv` + `joint_results/` + `independent_final_results.csv` | 改 `BASE_SAVE_DIR` |
| `plot_isotropy_equinormity_by_task.py` | 同上 | 改 `BASE_DIR` / `NUM_TASKS` |
| `visualize_nc3.py` | `nc3_saved_data/*.pkl` | `python visualize_nc3.py --save_dir result/<exp_name>` |
| `data_preprocess.py` → `plot_visualization.py` | 全部 CSV → `preprocessed_data/` → 论文图 | 先改 `MAIN_DIR`，按顺序跑两步 |

> 这些脚本顶部的路径常量默认写成 `result/<exp_name>/` 占位，跑图前把它换成你实际的实验目录名即可。

---

## 分支 B：ResNet-18 + TinyImageNet 30T5C

`TinyImageNet_30T5C` = **30 Tasks × 5 Classes**：TinyImageNet 的 200 类中取 150 类，
每任务 5 个类、共 30 个任务（`num_classes_to_use: 150`, `num_tasks: 30`）。

```bash
# 0) 准备数据：解压 tiny-imagenet-200，使其下直接含 train/ 与 val/
#    Resnet/lop/TinyImageNet_30T5C/data/
#        ├── train/<wnid>/images/*.JPEG
#        └── val/{images/*.JPEG, val_annotations.txt}
#    cfg 里 data_path 留空（""）即默认指向该目录。

# 1) 跑实验（bp / cbp / ewc / l2 走这个入口）
cd Resnet
python run_experiment.py --config lop/TinyImageNet_30T5C/cfg/bp.json --experiment-index 0

# 2) PredKD（运行期注册，不改源码）
python run_experiment_predkd.py --config lop/TinyImageNet_30T5C/cfg/predkd_tinyimagenet_5x2.json
#    注册自检（不训练）：
python run_experiment_predkd.py --config <cfg> --dry-run

# 3) 只跑启动前自检
python run_experiment.py --check-only
python sync_check.py
```

**注意**：`--config` 必须显式给出——代码里的默认文件名 `cfg/task_continual_learning.json`
不在本仓库中（`sync_check` 的第 8 项会对此给一条不阻断的 WARN）。

**产物**：`Resnet/lop/TinyImageNet_30T5C/result/<experiment_name>_gpu<显卡号>/`
（目录名带 GPU 后缀，方便多卡并行互不覆盖）

| 文件 | 内容 |
|---|---|
| `nc_metrics.csv` | 每任务 NC1–NC4 + isotropy + equinormity |
| `0.csv` | `task_idx, isotropy, equinormity` |
| `plasticity.csv` | 与 MLP 分支同 schema |
| `task_accuracies/index-<run>.csv` | 任务准确率矩阵（热力图数据） |
| `config_files/index-<run>.json` | 生效配置快照 |
| `model_parameters/index-<run>_epoch-<e>.pt` | 逐 epoch 权重 |
| `joint/` `independent/` | 三阶段训练的结果 CSV |
| `nc3_saved_data/*.pkl` | NC3 t-SNE 数据 |
| `experiment_checkpoints/` | 断点续跑用 |

> 续跑语义：同名 `experiment_name` 会自动从最新 checkpoint 继续。**换了任何影响模型形状
> 或算法的参数，必须同时换 `experiment_name`**，否则会加载到形状不匹配的旧权重。

**绘图**（脚本都在 `Resnet/lop/TinyImageNet_30T5C/`）：

| 脚本 | 输入 | 使用方式 |
|---|---|---|
| `plot_accuracy_heatmap.py` | `task_accuracies/index-0.csv` | 改 `RESULT_DIR` |
| `plot_isotropy_equinormity.py` | `0.csv` + `joint/` | 改 `RESULT_DIR` |
| `plot_nc1_comparison.py` | `nc_metrics.csv` / `independent/` / `joint/` | `--result-dir <目录>` |
| `plot_nc3_comparison.py` | 同上 | `--result-dir <目录>` |
| `plot_nc3_tsne.py` | `nc3_saved_data/` | `--save_dir <目录>` |
| `plots/plot_nc1_bp.py` | 同 `plot_nc1_comparison` | 改 `RESULTS_DIR` |
| `post_run_analysis.py` | `model_parameters/` | `--results_dir <目录>`（需 `experiment_indices.npy`，见下） |
| `eval_slot_partition_nc.py` | 权重 + config | `--results-dir <目录>` |

---

## 运行纪律（务必遵守）

1. **一次只用一条线**：只 `cd` 进一个分支跑，另一个不要出现在 `PYTHONPATH` 里。
2. **不要 `pip install -e`** 任何一个分支（同名 `lop` 会互相覆盖）。
3. **不要从仓库根目录**直接运行任何脚本——根目录没有 `lop`。
4. **MLP 分支必须经启动器运行**（或手工 `PYTHONPATH=MLP` 且 cwd 在 `lop/permuted_mnist/`）。
5. **ResNet 分支必须用启动器**，不要直接 `python lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py`
   （那样 `sys.path[0]` 会变成模块目录，可能加载到 site-packages 里的旧 `lop`）。

---

## 与原始两份 fork 的差异

- 上游无关代码已移除：`imagenet/`、`rl/`、`envs/`、`slowly_changing_regression/`、
  `TestFile/`、`.ipynb_checkpoints/`、`__pycache__`。
- MLP 分支只保留 **MNIST**（原 `online_expr_cifar_10/fashion/kmnist` 与 `cifar10_data.py` 已移除）。
- ResNet 分支的 `lop/incremental_cifar/` 已重命名为 `lop/TinyImageNet_30T5C/`，
  文件 `incremental_cifar_experiment.py` → `TinyImageNet_30T5C_experiment.py`，
  类 `IncrementalCIFARExperiment` → `TinyImageNet30T5CExperiment`。
- `cfg` 里的 `data_path` 从某台机器的绝对路径改成 `""`（默认 `<脚本目录>/data`）。
- 绘图脚本里的机器绝对路径（`/home/jxqi/...`）改成 `result/<exp_name>/` 占位。
- 三个环境文件（`requirements.txt` / `environment.yml` / `install.sh`）与 `LICENSE`、
  `citations.bib` 上移到仓库根目录，两条线共用。
- 已知遗留：`TinyImageNet_30T5C_experiment.py` 里有一个可选的
  `from ...nc_partition import joint_nc1_report`，该模块在原始代码里就不存在，
  被 `try/except` 包住，只影响 `joint_nc1_partition_diag.csv` 这一个附加诊断文件。
  `post_run_analysis.py` 需要 `experiment_indices.npy`，当前主流程不产出该文件。

## 引用

```latex
@article{dohare2024loss,
  title={Loss of Plasticity in Deep Continual Learning},
  author={Dohare, Shibhansh and Hernandez-Garcia, J. Fernando and Lan, Qingfeng and Rahman, Parash and Mahmood, A. Ruapm and Sutton, Richard S.},
  journal={Nature},
  volume={632},
  pages={768--774},
  year={2024},
  publisher={Nature Publishing Group UK London}
}
```

原始仓库：<https://github.com/shibhansh/loss-of-plasticity>
