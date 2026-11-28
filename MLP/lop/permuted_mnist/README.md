# permuted MNIST（MLP 分支）

在线持续学习版本的 **permuted MNIST**：网络依次学习若干个“像素排列不同”的 MNIST 任务，
任务之间没有明确边界（online / task-free），同时记录损失可塑性、NC1–NC4、等角性/等范数、
稳定秩与死亡神经元等指标。

入口脚本：`online_expr.py`（**请通过上层启动器运行**，见下）

---

## 1. 准备数据（只需一次）

```bash
python load_mnist.py
```

它用 `torchvision` 下载 MNIST，并把展平后的张量序列化成 `data/mnist_`
（`pickle.dump([x, y, x_test, y_test])`）。`online_expr.py` 读的就是这个文件。

> 目录约定：`data/` 与 `result/` 都相对于**本目录**解析，所以所有命令都必须在本目录
> （或经启动器 `chdir` 到这里）执行。

## 2. 运行

推荐从上层 `MLP/` 用启动器（它会设置好 `sys.path` 与 cwd）：

```bash
cd ../..            # 到 MLP/
python run_permuted_mnist.py -c temp_cfg/0.json
```

手工等价写法：

```bash
# cwd 必须是本目录，且 MLP/ 必须在 PYTHONPATH 上
PYTHONPATH=../.. python online_expr.py -c temp_cfg/0.json
```

命令行可覆盖的参数（详见 `online_expr.py` 的 argparse）：

| 参数 | 说明 |
|---|---|
| `-c/--cfg` | 配置文件路径，默认 `temp_cfg/0.json` |
| `--gpu` | 服务器显卡号；`-1` 表示用 CPU。会在 `import torch` 之前写入 `CUDA_VISIBLE_DEVICES` |
| `--exp_name` | 输出目录名，覆盖 cfg 里的同名键 |
| `--result_dir` | 结果根目录，覆盖 cfg |
| `--train_out` | 直接指定完整输出目录（兼容旧写法） |
| `--change_after` | 每任务样本数 |

## 3. 配置

`temp_cfg/` 下是可直接运行的配置：

| 文件 | 说明 |
|---|---|
| `0.json` | 3 隐层 × 2000 单元 + L2 的主配置（`exp_name` 决定输出目录名） |
| `vit.json` / `vit_99.json` | Vision Transformer 版本（`model_type: "vit"`） |

关键键：

| 键 | 说明 |
|---|---|
| `agent` | `bp` / `l2` / `cbp` / `ewc` / `linear` |
| `opt` | `sgd` / `adam` |
| `num_features`, `num_hidden_layers` | MLP 宽度 / 深度 |
| `num_tasks`, `change_after` | 任务数、每任务样本数 |
| `data_dir` | ⚠️ **不是**数据源路径。只被用来 `mkdir` 一个空的 `<data_dir>_NC/`；但代码里是字典下标读取，**该键不能删** |
| `result_dir`, `exp_name`, `gpu` | 输出目录与显卡（相对本目录） |
| `to_perturb`, `perturb_scale` | shrink-and-perturb |

## 4. 产物

写入 `result/<exp_name>/`：

| 文件 | 内容 |
|---|---|
| `0.csv` | 每任务收尾：`task_idx, nc1, nc2, nc3, nc3_max, nc3_min, nc4, isotropy, equinormity, recent_accuracy, reached_threshold, approx_rank_*, dead_neurons_*` |
| `0_0.csv` | 训练过程中的 NC 时序 |
| `plasticity.csv` | `task_idx, loss_pre, loss_post, delta_norm_total, P_n` |
| `continual_forward_test_results.csv` | 每训练完一个任务后对所有已见任务的前向测试 |
| `joint_results/` | 联合训练：`joint_intermediate_results.csv`、`joint_training_results.csv`、`joint_model_per_task_accuracy_<N>_tasks.csv`、`joint_model_params_*.csv` |
| `independent_intermediate_results.csv`, `independent_final_results.csv` | 独立训练 |
| `models/model_task_<t>.pth` | 每任务结束时的权重 |
| `nc3_saved_data/nc3_data_task_<t>.pkl` | NC3 t-SNE 数据 |
| `params_used.json` | 本次运行的参数快照 |
| `trajectory_maps/` | 预留目录（当前为空） |

各 CSV 的列定义见 `可视化输入说明.txt`。

## 5. 绘图

| 脚本 | 输入 | 用法 |
|---|---|---|
| `plot_plasticity_metrics.py` | `plasticity.csv` | 改顶部 `CSV_PATH` / `OUTPUT_DIR` |
| `plot_compare.py` | 多份 `plasticity.csv` | 改 `ALGORITHMS`（BP/EWC/CBP/L2 对比） |
| `plot_isotropy_equinormity.py` | `0.csv` + `joint_results/` + `independent_final_results.csv` | 改 `BASE_SAVE_DIR` |
| `plot_isotropy_equinormity_by_task.py` | 同上（逐任务版） | 改 `BASE_DIR` / `NUM_TASKS` |
| `visualize_nc3.py` | `nc3_saved_data/*.pkl` | `python visualize_nc3.py --save_dir result/<exp_name>` |
| `data_preprocess.py` → `plot_visualization.py` | 全部 CSV → `preprocessed_data/` → `paper_figures/` | 先改 `MAIN_DIR`，再依次运行 |

脚本顶部的目录常量默认写成 `result/<exp_name>/` 占位，跑图前换成实际的实验目录名。
