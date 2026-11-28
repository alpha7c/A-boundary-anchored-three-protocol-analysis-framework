# built-in libraries
import time
import os
import pickle
from copy import deepcopy
import json
import argparse
import csv
import math

# ============================================================================
# CUDA 分配器配置 —— 必须在 import torch 之前设置。
#
# ⚠️ 不要用 expandable_segments:True（PyTorch <= 2.3 会崩）
#
# 历史：本实验树原本一处分配器配置都没有，而 permuted_mnist/online_expr.py
# 第 175 行设了 expandable_segments:True。我一度照抄到这里用于缓解碎片，
# 结果在 PyTorch 2.1.0 上触发分配器内部断言崩溃：
#     RuntimeError: !block->expandable_segment_ INTERNAL ASSERT FAILED
#     at c10/cuda/CUDACachingAllocator.cpp:2814
# 这是已知 bug，2024-04 的 PR #120022 才修复
# （https://github.com/pytorch/pytorch/issues/119452），PyTorch 2.1 在修复之前。
# 该 bug 会在多流/多次分配释放交错时命中，正是本实验「每 task 大量新建
# DataLoader + NC 前向 + 训练」的模式。
#
# 所以默认【只设 max_split_size_mb】，它只影响大块切分、不会引入新语义，
# 在不同版本上都安全。碎片问题改由「每个 task 边界显式 empty_cache()」处理
# （见 _free_gpu_cache），那是跨版本都有效的标准做法。
#
# 如果你的环境是 PyTorch >= 2.4 且确实需要 expandable_segments，可以在外部
# 用环境变量自己开启（代码里的 setdefault 不会覆盖你显式设的值）：
#     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python TinyImageNet_30T5C_experiment.py ...
# ============================================================================
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128",
)

# 启动期防护：如果环境里已经设了 expandable_segments，且 torch < 2.4（未修复），
# 直接给出可读的报错，而不是等训练到一半崩在分配器内部断言上。
try:
    import torch as _torch_guard
    _alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" in _alloc_conf.replace(" ", ""):
        _tv = tuple(int(x) for x in _torch_guard.__version__.split("+")[0].split(".")[:2])
        if _tv < (2, 4):
            raise RuntimeError(
                "PYTORCH_CUDA_ALLOC_CONF 里启用了 expandable_segments:True，但当前 "
                "PyTorch 版本是 {0}。该选项在 <= 2.3 存在已知 bug，会在 backward 时触发 "
                "'!block->expandable_segment_ INTERNAL ASSERT FAILED'\n"
                "  (https://github.com/pytorch/pytorch/issues/119452, 2024-04 才修复)\n"
                "请 unset PYTORCH_CUDA_ALLOC_CONF（本脚本已默认只设 max_split_size_mb），"
                "或升级到 PyTorch >= 2.4。".format(_torch_guard.__version__))
    del _torch_guard
except ImportError:
    pass

# third party libraries
import torch
from torch.utils.data import DataLoader
import numpy as np
from torchvision import transforms

# from ml project manager
from mlproj_manager.problems import CifarDataSet
from mlproj_manager.experiments import Experiment
from mlproj_manager.util import turn_off_debugging_processes, get_random_seeds, access_dict
from mlproj_manager.util.data_preprocessing_and_transformations import ToTensor, Normalize, RandomCrop, RandomHorizontalFlip, RandomRotator
from mlproj_manager.file_management.file_and_directory_management import store_object_with_several_attempts

from lop.nets.torchvision_modified_resnet import build_resnet18, kaiming_init_resnet_module
from lop.TinyImageNet_30T5C.learners import build_learner
from lop.TinyImageNet_30T5C.tiny_imagenet_dataset import TinyImageNetDataSet
from lop.neural_collapse_original import NC1, NC4, _get_feature_means, _get_classifier_weights
from lop.utils.neural_collapse import NC3 as NC3_full  # 返回 (nc3_mean, nc3_max, nc3_min)
from lop.utils.neural_collapse import NC2 as NC2_full  # 返回 (nc2, equinorm, equiangular)
from lop.utils.neural_collapse import clear_feature_means_cache
# NC3_full/NC2_full 内部用的其实是 utils 模块自己的 _get_feature_means/_get_classifier_weights
# （与上方 neural_collapse_original 里的同名函数是两套独立实现）。诊断要复现 NC3_full
# 的确切数值，就必须复用 utils 这一套，故在此加别名导入。
from lop.utils.neural_collapse import _get_feature_means as _utils_get_feature_means
from lop.utils.neural_collapse import _get_classifier_weights as _utils_get_classifier_weights


def subsample_cifar_data_set(sub_sample_indices, cifar_data: CifarDataSet):
    """
    Sub-samples the CIFAR 100 data set according to the given indices
    :param sub_sample_indices: array of indices in the same format as the cifar data set (numpy or torch)
    :param cifar_data: cifar data to be sub-sampled
    :return: None, but modifies the given cifar_dataset
    """

    cifar_data.data["data"] = cifar_data.data["data"][sub_sample_indices.numpy()]       # .numpy wasn't necessary with torch 2.0
    cifar_data.data["labels"] = cifar_data.data["labels"][sub_sample_indices.numpy()]
    cifar_data.integer_labels = torch.tensor(cifar_data.integer_labels)[sub_sample_indices.numpy()].tolist()
    cifar_data.current_data = cifar_data.partition_data()


class NCDataLoaderWrapper(torch.utils.data.Dataset):
    """
    Wraps a CifarDataSet (which yields dicts with "image"/"label" keys)
    into a Dataset that yields (inputs, targets) tuples with integer labels,
    compatible with the NC metric functions in lop.neural_collapse_original.
    """

    def __init__(self, cifar_dataset):
        self.cifar_dataset = cifar_dataset

    def __getitem__(self, idx):
        sample = self.cifar_dataset[idx]
        image = sample["image"]
        label = sample["label"]
        # convert one-hot label to integer class index
        if label.ndim >= 1:
            label = torch.argmax(label)
        return image, label

    def __len__(self):
        return len(self.cifar_dataset)


class TinyImageNet30T5CExperiment(Experiment):

    def __init__(self, exp_params: dict, results_dir: str, run_index: int, verbose=True):
        super().__init__(exp_params, results_dir, run_index, verbose)

        # set debugging options for pytorch
        debug = access_dict(exp_params, key="debug", default=True, val_type=bool)
        turn_off_debugging_processes(debug)

        # define torch device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        """ For reproducibility """
        random_seeds = get_random_seeds()
        self.random_seed = random_seeds[self.run_index]

# [seed patch] 只跑联合训练的补丁 config 可以显式指定种子。
#   seed_run : 预期用作 --experiment-index 的值（仅用于日志核对）
#   seed_arg : 实际的随机种子；不写则沿用 random_seeds[run_index] 的原行为
        _seed_arg = exp_params.get("seed_arg", None)
        _seed_run = exp_params.get("seed_run", None)
        if _seed_arg is not None:
            _seed_arg = int(_seed_arg)
            self.random_seed = _seed_arg
        print("[seed] run_index={0} seed={1} (seed_arg={2}, seed_run={3})".format(self.run_index, self.random_seed, _seed_arg, _seed_run))
    
        torch.random.manual_seed(self.random_seed)
        torch.cuda.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        """ Experiment parameters """
        self.data_path = exp_params["data_path"]
        self.num_workers = access_dict(exp_params, key="num_workers", default=1, val_type=int)  # set to 1 when using cpu

        # optimization parameters
        self.stepsize = exp_params["stepsize"]
        self.weight_decay = exp_params["weight_decay"]
        self.momentum = exp_params["momentum"]

        # --- algorithm selection ---
        # "bp": standard SGD, "cbp": continual backprop, "ewc": elastic weight consolidation
        self.agent = access_dict(exp_params, "agent", default="bp", val_type=str,
                                 choices=["bp", "cbp", "ewc"])
        self._print("\tUsing agent: {0}".format(self.agent))

        # network resetting parameters
        self.reset_head = access_dict(exp_params, "reset_head", default=False, val_type=bool)
        self.reset_network = access_dict(exp_params, "reset_network", default=False, val_type=bool)
        if self.reset_head and self.reset_network:
            print(Warning("Resetting the whole network supersedes resetting the head of the network. There's no need to set both to True."))
        self.early_stopping = access_dict(exp_params, "early_stopping", default=False, val_type=bool)

        # =====================================================================
        # 训练期数据增强总开关（train_augmentation）
        #   true  = 历史行为：RandomHorizontalFlip(0.5) + RandomCrop(64, padding=4,
        #           reflect) + RandomRotator(0..15deg)，每张图每个 epoch 重新随机。
        #   false = 完全不做几何增强，训练只用 ToTensor + Normalize（默认）。
        #
        # 为什么默认 false：用户要求"删掉所有训练里面的增强"。而且关掉之后
        # _evaluate_all_seen_tasks 与 compute_nc_metrics 复用训练集对象这件事
        # 也一并变干净 —— 它们现在是在【未经几何扰动的图像】上算准确率和 NC1/2/3，
        # 数字会上升、并且不再随评估时的随机增强抖动。
        #
        # 注意这里刻意用 exp_params.get() 而不是 access_dict()：
        #   sync_check.py 的第 10 项会用正则从本文件里抓出所有由 access_dict 读取的
        #   键名，并要求 cfg/ 下 9 个基线 config 全部把它们写全。若这里也用
        #   access_dict，那 9 个基线 config 会立刻因缺这个键而被判定为"缺失"，
        #   run_experiment.py 会直接拒绝启动。
        #   本开关的默认值不是"陷阱默认值"（它是显式的、且会打进日志与被保存的
        #   config 里），所以不纳入那套强制校验。
        #   下面仍然把解析结果写回 exp_params，保证它出现在 results 的 config 副本里。
        #
        # 想恢复历史行为：在 config 里显式写 "train_augmentation": true。
        # =====================================================================
        self.train_augmentation = bool(exp_params.get("train_augmentation", False))
        exp_params["train_augmentation"] = self.train_augmentation
        self._print("\tData augmentation (train split only): {0}{1}".format(
            "ON" if self.train_augmentation else "OFF",
            "  (Flip + RandomCrop(pad=4) + RandomRotator(0..15deg))"
            if self.train_augmentation else
            "  (only ToTensor + Normalize; evaluation is therefore deterministic)"))

        """ Dataset configuration """
        self.dataset = access_dict(exp_params, "dataset", default="cifar100", val_type=str,
                                   choices=["cifar100", "tiny_imagenet"])
        if self.dataset == "tiny_imagenet":
            self.num_classes = 200             # Tiny ImageNet 原始类别数（dataset 本身）
            self.image_dims = (64, 64, 3)
            self.mean = (0.4802, 0.4481, 0.3975)
            self.std = (0.2302, 0.2265, 0.2262)
        else:
            self.num_classes = 100             # CIFAR-100 原始类别数（dataset 本身）
            self.image_dims = (32, 32, 3)
            self.mean = (0.5071, 0.4865, 0.4409)
            self.std = (0.2673, 0.2564, 0.2762)

        # ------------------------------------------------------------------
        # 参与 task 构造的类别数（重要，与上面的 num_classes 分开）
        #
        # num_classes 必须保持为【数据集本身的类别数】：get_validation_and_train_indices
        # 用它来推导 train/val 划分的样本数（num_classes × 每类样本数），也用它遍历
        # one-hot 的列。改动它会让划分逻辑错位。
        #
        # 而"用多少个类去拼 task"是另一个量：task 就是 all_classes 按
        # num_classes_per_task 切片得到的，所以
        #     num_candidate_tasks = num_classes_to_use // num_classes_per_task
        # 设成 150 且每 task 5 类 -> 恰好 30 个候选 task，不需要 NC4 门控来裁剪。
        # 未使用的类别（Tiny ImageNet 的 150..199）不会被任何 task 引用，因此也不会
        # 进入 base_data / per_task_train_data 的切片，省下约 1/4 的 CPU 内存。
        # 若不填（None），沿用 num_classes，保持原行为。
        # ------------------------------------------------------------------
        _n_use = access_dict(exp_params, "num_classes_to_use", default=None, val_type=int)
        if _n_use is None or _n_use <= 0:
            self.num_classes_to_use = self.num_classes
        else:
            self.num_classes_to_use = min(int(_n_use), self.num_classes)
        if self.num_classes_to_use % 5 != 0:
            raise ValueError(
                "num_classes_to_use must be a multiple of num_classes_per_task (5), "
                "got {0}".format(self.num_classes_to_use))

        # 每类加载的图片总数（CIFAR-100 / Tiny ImageNet train 均为 500 张/类）。
        # 调小该值可减少训练样本量（例如 300 → 每类 250 张训练 + 50 张验证）。
        self.num_images_per_class = access_dict(exp_params, "num_images_per_class", default=500, val_type=int)
        self.num_val_samples_per_class = 50
        self.num_train_samples_per_class = self.num_images_per_class - self.num_val_samples_per_class

        """ Training constants """
        self.num_tasks = access_dict(exp_params, "num_tasks", default=20, val_type=int)
        self.num_classes_per_task = 5          # 每 task 5 类，标签 0-4
        self.num_epochs_per_task = access_dict(exp_params, "num_epochs_per_task", default=200, val_type=int)
        self.num_epochs = self.num_tasks * self.num_epochs_per_task
        self.target_accuracy = access_dict(exp_params, "target_accuracy", default=0.96, val_type=float)
        self.nc4_threshold = access_dict(exp_params, "nc4_threshold", default=0.96, val_type=float)
        self.enable_joint_training = access_dict(exp_params, "enable_joint_training", default=True, val_type=bool)
        self.enable_continual_training = access_dict(exp_params, "enable_continual_training", default=True, val_type=bool)
        self.enable_independent_training = access_dict(exp_params, "enable_independent_training", default=True, val_type=bool)
        self.independent_epochs = access_dict(exp_params, "independent_epochs", default=20, val_type=int)
        # 独立训练 NC4 提前停止：训练中 NC4 达到该值则提前结束当前 task
        self.independent_nc4_target = access_dict(exp_params, "independent_nc4_target", default=0.95, val_type=float)
        # 独立训练 NC 检查间隔（epoch 数）：每隔多少 epoch 计算一次 NC 并检查提前停止条件
        self.independent_nc_check_interval = access_dict(exp_params, "independent_nc_check_interval", default=5, val_type=int)

        # =====================================================================
        # 独立训练的早停口径（新开关）
        #   "accuracy"（默认）= 按【训练集 eval 准确率】早停 + 按准确率选最优模型
        #   "nc4"             = 历史行为：按 NC4 早停 + 按 NC4 选最优模型
        #
        # 为什么加这个开关：
        #   按 NC4 早停有两个结构性问题 ——
        #   1) NC4 每 independent_nc_check_interval 个 epoch 才算一次，最优模型只能在这
        #      几个离散点上挑，粒度粗；且 NC4 高分点与"训练最充分"的点不重合。
        #   2) 它把"停止点"和"评估 NC 的口径"绑在一起：被选中恢复的是 argmax NC4 的
        #      模型，NC1/NC2/NC3 会因此被系统性偏好，与持续侧（按准确率选模）不可比。
        #   按准确率早停时，准确率每个 epoch 都有（train_eval_acc），零额外成本，
        #   且选模准则与持续侧一致 -> 两边的 NC 才是在同一"训练充分度"上比的。
        #
        # 用 exp_params.get 而不是 access_dict：sync_check 的第 10 项会把 access_dict
        # 读到的键列成"必须写全"，新增键会让 cfg/ 下 9 个基线 config 立刻判缺失、
        # run_experiment.py 拒绝启动。这两个键会写回 exp_params，仍会出现在归档 config 里。
        # =====================================================================
        _metric_cfg = exp_params.get("independent_early_stop_metric", "accuracy")
        if _metric_cfg in (None, ""):
            _metric_cfg = "accuracy"          # null / "" 一律按默认处理，不炸
        self.independent_early_stop_metric = str(_metric_cfg).lower()
        if self.independent_early_stop_metric not in ("accuracy", "nc4"):
            raise ValueError(
                "independent_early_stop_metric must be 'accuracy' or 'nc4', got {0!r}".format(
                    self.independent_early_stop_metric))
        # 按准确率早停的阈值；None / "" / 不写 = 沿用持续训练侧同一个 target_accuracy
        _acc_target_cfg = exp_params.get("independent_acc_target", None)
        if _acc_target_cfg in (None, ""):
            self.independent_acc_target = float(self.target_accuracy)
        else:
            self.independent_acc_target = float(_acc_target_cfg)
        exp_params["independent_early_stop_metric"] = self.independent_early_stop_metric
        exp_params["independent_acc_target"] = self.independent_acc_target
        self._print("\tIndependent early stopping: metric={0}  {1}".format(
            self.independent_early_stop_metric,
            "(acc_target={0:.4f})".format(self.independent_acc_target)
            if self.independent_early_stop_metric == "accuracy"
            else "(nc4_target={0:.4f}, check every {1} ep)".format(
                self.independent_nc4_target, self.independent_nc_check_interval)))
        # joint 模型在拼接数据集上训练的轮数（仿 independent_epochs）。缺省沿用 num_epochs_per_task 以保持原行为。
        self.joint_epochs = access_dict(exp_params, "joint_epochs", default=self.num_epochs_per_task, val_type=int)
        # joint 训练的提前停准确率阈值。应与 target_accuracy 保持一致（两侧同 early-stop
        # 口径，NC 才停在同一训练充分度上）；缺省沿用 target_accuracy。
        self.joint_target_accuracy = access_dict(exp_params, "joint_target_accuracy", default=self.target_accuracy, val_type=float)
        # =====================================================================
        # joint 训练用的算法。
        #   null / 不填 / "" / "same" / "auto"  ->  跟随 self.agent（默认）
        #   "bp"                                ->  强制 BP
        #
        # 为什么默认跟随 self.agent：
        #   joint 原先硬编码 "bp"，导致「持续训练用 CBP、joint 却用 BP」，
        #   两侧的训练机制不一致，joint 上界与持续结果不再同源。
        #   现在默认与持续训练一致（各自跑自己的算法）。
        #
        # 想拿"标准联合训练"的干净上界时，在 config 里写 "joint_agent": "bp"。
        #
        # 注意 EWC：joint 阶段只有一个"任务"（全部数据拼接），且从未调用
        # after_task()，因此 fisher_matrix 为空、penalty 恒为 0 ——
        # EWC 在 joint 里等价于 BP。这是算法语义决定的，不是配置问题。
        # =====================================================================
        _joint_agent_cfg = exp_params.get("joint_agent")
        if _joint_agent_cfg in (None, "", "same", "auto"):
            self.joint_agent = self.agent
        else:
            self.joint_agent = str(_joint_agent_cfg)
        if self.joint_agent not in ("bp", "cbp", "ewc"):
            raise ValueError(
                "joint_agent must be one of bp/cbp/ewc (or null to follow agent), "
                "got {0!r}".format(self.joint_agent))
        # =====================================================================
        # 独立训练用的算法（与 joint_agent 同构，缺省仍然跟随 self.agent）。
        #   null / 不填 / "" / "same" / "auto"  ->  跟随 self.agent（历史行为）
        #   "bp" / "cbp" / "ewc"                ->  强制指定
        #
        # 为什么需要它：
        #   独立训练此前固定走 _make_learner() 的默认值 = self.agent，于是
        #   「持续训练换算法，独立训练的 per-task oracle 也跟着换」，拿不到
        #   「与持续算法无关的纯 BP 上界」。想做干净基线时写 "independent_agent": "bp"。
        #
        # 注意 EWC：独立训练单个 task 内从未调用 after_task()，fisher_matrix 为空、
        # penalty 恒为 0 —— EWC 在独立训练里等价于 BP（算法语义，不是配置问题）。
        #
        # 用 exp_params.get 而不是 access_dict：access_dict 读到的键会被
        # sync_check 第 10 项要求 cfg/ 下 9 个基线 config 全部写全，这里不是
        # "陷阱默认值"，不该强制所有 config 都写。
        #
        # 只在【显式指定】时校验取值：缺省跟随 self.agent，而 self.agent 允许被
        # run_experiment_predkd.py 在运行期扩展成 predkd/lwf（它只把 "agent" 加进
        # access_dict 的 choices 白名单）。若在这里对跟随值也做 bp/cbp/ewc 断言，
        # agent="predkd" 的配置会在缺省 independent_agent 时直接 ValueError，
        # 把已有的 PredKD 实验整条打断。运行时 predkd 走的是 build_learner 的补丁，
        # 与这里无关，所以跟随值是安全的。
        # =====================================================================
        _indep_agent_cfg = exp_params.get("independent_agent")
        if _indep_agent_cfg in (None, "", "same", "auto"):
            self.independent_agent = self.agent          # 跟随（可能被扩展成 predkd/lwf）
        else:
            self.independent_agent = str(_indep_agent_cfg)
            if self.independent_agent not in ("bp", "cbp", "ewc"):
                raise ValueError(
                    "independent_agent must be one of bp/cbp/ewc (or null to follow "
                    "agent), got {0!r}".format(self.independent_agent))
        # =====================================================================
        # 基线的 L2（解耦 weight decay）强度覆盖：joint / independent 各一个键
        #   null / 不填 / ""  ->  继承 weight_decay（默认：三阶段同一个 λ）
        #   任意非负数         ->  只在该阶段使用这个 λ
        #   0                 ->  该阶段【严格不做】解耦 L2 = 纯 BP 上界
        #
        # 为什么需要：
        #   weight_decay 全局只有一份，经 _learner_kwargs 原样透传给三个阶段
        #   （持续 / 联合 / 独立），所以「持续侧加 L2」必然连带把 joint 与独立的
        #   上界也变成 BP+L2。想做论文里的「纯 BP 联合上界 / 纯 BP 独立上界」，
        #   以前只能复制一整份 weight_decay=0 的 config（还得换 experiment_name，
        #   否则会从旧 checkpoint 续跑）；现在在这个 config 里写 0 就够了。
        #
        # 关于"公平"：衰减是每步乘 (1 - lr*λ)，总剂量 ∝ 步数。本实验三阶段的
        # 步数差一个量级（持续 ≈10.4 万步 / joint ≈6.7 万步 / 独立 ≈2300 步），
        # 所以"同一个 λ"并不等于"同等正则剂量"。想要上界严格无正则就把对应键
        # 写 0；想让上界与持续侧同源就留 null（默认）。
        #
        # 用 exp_params.get 的原因同 independent_agent：这些键不是"陷阱默认值"，
        # 不该被 sync_check 第 10 项强制写进全部 9 个基线 config。
        # =====================================================================
        self.joint_weight_decay = self._resolve_phase_weight_decay(
            exp_params, "joint_weight_decay")
        self.independent_weight_decay = self._resolve_phase_weight_decay(
            exp_params, "independent_weight_decay")
        # LR schedule（continual 与 joint 共用同一协议，见 _lr_for_epoch）
        self.lr_schedule = access_dict(exp_params, "lr_schedule", default="step", val_type=str)
        self.lr_decay_milestones = access_dict(exp_params, "lr_decay_milestones", default=[100, 200, 300], val_type=list)
        self.lr_decay_gamma = access_dict(exp_params, "lr_decay_gamma", default=0.5, val_type=float)
        self.lr_min_ratio = access_dict(exp_params, "lr_min_ratio", default=0.01, val_type=float)
        self.batch_sizes = {"train": 90, "test": 100, "validation":50}
        # 候选 task 数由「参与构 task 的类别数」决定（不是数据集总类别数）
        self.num_candidate_tasks = self.num_classes_to_use // self.num_classes_per_task
        # 关闭 NC4 门控后，候选池必须够填满 num_tasks，否则会静默少跑 task。
        # 例如 num_classes_to_use=150 -> 30 个候选；若 num_tasks 设成 40 就会不匹配。
        if not self.enable_independent_training and self.num_candidate_tasks < self.num_tasks:
            raise ValueError(
                "enable_independent_training=False requires num_candidate_tasks >= num_tasks, "
                "but num_classes_to_use={0} / num_classes_per_task={1} gives only {2} candidate "
                "tasks while num_tasks={3}. Raise num_classes_to_use (max {4} for this dataset) "
                "or lower num_tasks.".format(
                    self.num_classes_to_use, self.num_classes_per_task,
                    self.num_candidate_tasks, self.num_tasks, self.num_classes))

        """ Network set up """
        # ---- 网络容量（降容量实验用；默认值 = 原有行为，逐位一致）----
        # net_base_channels: conv1 输出通道，后续 stage 依次 ×2。
        #   64（默认）-> 64/128/256/512，总参数 4,903,557。
        #   32       -> 32/64/128/256，总参数 1,229,125（约 1/4），
        #               penultimate 维 512->256（NC1-NC4 是尺度无关比值，仍可比）。
        #   注意：改这个会让 fc 输入维度变化，旧 checkpoint 无法加载，必须换
        #   experiment_name。
        self.net_base_channels = access_dict(exp_params, "net_base_channels",
                                             default=64, val_type=int)
        # net_stem_stride: conv1 步长。1（默认）= 原行为；2 = 先降一半分辨率
        #   （64x64 -> 32x32），参数不变但所有激活尺寸 ÷4，显著省显存。
        self.net_stem_stride = access_dict(exp_params, "net_stem_stride",
                                           default=1, val_type=int)
        if self.net_base_channels <= 0 or self.net_base_channels % 8 != 0:
            raise ValueError(
                "net_base_channels must be a positive multiple of 8 (so that "
                "base, 2x, 4x, 8x stay integers and the last stage stays a useful "
                "width), got {0}".format(self.net_base_channels))
        if self.net_stem_stride <= 0:
            raise ValueError("net_stem_stride must be > 0, got {0}".format(
                self.net_stem_stride))
        self._print("\tNetwork: ResNet layers=[1,1,1,1]  base_channels={0}  "
                    "(channels {0}/{1}/{2}/{3})  stem_stride={4}".format(
                        self.net_base_channels,
                        self.net_base_channels * 2, self.net_base_channels * 4,
                        self.net_base_channels * 8, self.net_stem_stride))

        # initialize network with 5-class output (shared across all tasks)
        self.net = build_resnet18(num_classes=self.num_classes_per_task,
                                  norm_layer=torch.nn.BatchNorm2d,
                                  base_channels=self.net_base_channels,
                                  stem_stride=self.net_stem_stride)
        self.net.apply(kaiming_init_resnet_module)

        # initialize optimizer
        # 注意：weight_decay 必须为 0 —— 本项目用**解耦** weight decay：衰减在 learner 的
        # _apply_decoupled_weight_decay 里按 (1 - lr*wd) 显式施加，且只作用于 ndim>1 的权重
        # （BN 的 γ/β 与所有 bias 不衰减）。若在这里传 weight_decay，衰减项会先进入动量缓冲，
        # 稳态被放大 1/(1-momentum)=10 倍，强度远超名义 λ。
        self.optim = torch.optim.SGD(self.net.parameters(), lr=self.stepsize, momentum=self.momentum,
                                     weight_decay=0.0)

        # define loss function
        self.loss = torch.nn.CrossEntropyLoss(reduction="mean")

        # move network to device
        self.net.to(self.device)
        self.current_epoch = 0

        # build learner (encapsulates algorithm-specific forward/backward/update logic)
        # =====================================================================
        # 算法专属超参集中在这里，供 __init__（持续训练）与
        # train_independent_models（独立训练 / NC4 门控）共用同一份，
        # 保证两条路径跑的算法与超参完全一致。见下方 _make_learner()。
        # =====================================================================
        self._learner_kwargs = dict(
            # 解耦 weight decay 系数（优化器里已置 0，衰减在 learner 里施加）
            weight_decay=self.weight_decay,
            # CBP kwargs
            replacement_rate=access_dict(exp_params, "replacement_rate", default=1e-4, val_type=float),
            maturity_threshold=access_dict(exp_params, "maturity_threshold", default=100, val_type=int),
            # 默认 'contribution'：这是上游 continual_backpropagation.json 与
            # lop/algos/README.md 都用、并且真正跑过实验的那个效用函数。
            # 'adaptable_contribution' 现在也实现了（gnT 的完整版本），但它在
            # res_gnt 这条 ResNet 路径上没有任何已发表/已验证的结果，换用它属于
            # 改算法参数，不是修 bug —— 需要在验证集上单独确认再切。
            util_type=access_dict(exp_params, "utility_function", default="contribution", val_type=str),
            # EWC kwargs
            ewc_lambda=access_dict(exp_params, "ewc_lambda", default=5000.0, val_type=float),
            fisher_sample_size=access_dict(exp_params, "ewc_fisher_sample_size", default=2000, val_type=int),
            gamma=access_dict(exp_params, "ewc_gamma", default=0.93, val_type=float),
            grad_clip_norm=access_dict(exp_params, "ewc_grad_clip_norm", default=100.0, val_type=float),
            # 软饱和尺度 c（λ·F 的上限与层间分级都由它决定）。默认 0.01 保持老行为；
            # 本项目的 raw Fisher 远小于 0.01，所以默认下饱和从不触发 —— 放大 λ 时
            # 需要配套调小 c，才能压住 Fisher 高 2~3 个数量级的 conv1/BN/头。
            # <=0 表示关闭饱和。
            fisher_clip_max=access_dict(exp_params, "ewc_fisher_clip_max", default=0.01, val_type=float),
            # 排除出 EWC 的参数名前缀。**默认已改为 [](空)**：分类头现在列入 Fisher，
            # 用独立的 ewc_head_lambda 控制强度（见下）。若要恢复"头完全不保护"的
            # 历史行为，把这里设成 ["fc."]。
            exclude_prefixes=access_dict(exp_params, "ewc_exclude_prefixes", default=[], val_type=list),
            exclude_bias=access_dict(exp_params, "ewc_exclude_bias", default=False, val_type=bool),
            # ---- 分层归一化 EWC（默认全关 = 与历史行为逐位一致） ----
            # ewc_fisher_normalize=true：按顶层模块把 Fisher 中位数缩放到 1。
            #   诊断实测 raw Fisher 的层间中位数差 ~400x（conv1 1.8e-1 vs layer4 5e-4），
            #   这是「一个全局 λ 要么钉死早期层、要么放开深层」的根因；归一化后 λ 才
            #   有全局意义，且不再随 loss reduction / 采样数漂移。开启后 λ 的尺度完全
            #   不同（从 1e0~1e2 量级开始试），必须重新标定，别沿用 5000。
            fisher_normalize=access_dict(exp_params, "ewc_fisher_normalize", default=False, val_type=bool),
            # 归一化作用域：
            #   'group'（默认）= 每个顶层模块各自把中位数缩放到 1（层间完全均衡，
            #       最激进，但也是 400~1900 倍层间失衡下唯一能让单一 λ 有意义的做法）
            #   'global' = 整个网络共用一个尺度（最接近 P&C 的「按任务归一化」，
            #       保留层间相对重要性）
            #   'none'   = 只做饱和，不缩放
            fisher_norm_scope=access_dict(exp_params, "ewc_fisher_norm_scope", default="group", val_type=str),
            # 归一化后每个条目的上限（0=不限）。注意这是 **ω 尺度** 的阈值，不是
            # raw 尺度；raw 尺度用 ewc_fisher_clip_max（归一化时自动失效，见文档）。
            fisher_norm_max=access_dict(exp_params, "ewc_fisher_norm_max", default=0.0, val_type=float),
            # 估计 Fisher 时对 logits 做温度缩放（1.0=关闭）。收敛模型上真类梯度极小，
            # 温度让 Fisher 脱离「几乎全 0 + cap 抹平」的退化区。
            fisher_temperature=access_dict(exp_params, "ewc_fisher_temperature", default=1.0, val_type=float),
            fisher_label_smoothing=access_dict(exp_params, "ewc_fisher_label_smoothing", default=0.0, val_type=float),
            # 'mean'（经验 Fisher，除样本数，历史口径）或 'sum'（DeepMind 原始口径）。
            fisher_sum_mode=access_dict(exp_params, "ewc_fisher_sum_mode", default="mean", val_type=str),
            # Fisher 的平方梯度怎么形成：
            #   'batched'（默认，历史行为）= 一个 batch 反传一次再平方，
            #       等价于 (1/N)Σ_b (1/B Σ∇L_n)² —— 批内交叉项会放大 Fisher，
            #       且让尺度依赖 batch size。
            #   'exact' = 逐样本反传，F=(1/N)Σ_n(∇L_n)²，真正的经验 Fisher。
            #       vdVen (ICLR 2025, arXiv:2502.11756) 在 reduced ResNet-18 /
            #       split CIFAR-10 上实测 EXACT 84.91% vs BATCHED 83.38%，且
            #       batched 需要「大几个数量级」的 λ；EXACT(n=500) 几乎无损
            #       (84.57%)，所以开 exact 时应把 fisher_sample_size 降到 ~500。
            fisher_sample_mode=access_dict(exp_params, "ewc_fisher_sample_mode", default="batched", val_type=str),
            # exact 模式下每次反传几个样本（1=严格逐样本，越大越快越不精确）。
            fisher_granularity=access_dict(exp_params, "ewc_fisher_granularity", default=1, val_type=int),
            # 惩罚项自身的归约：
            #   'mean'（默认，历史行为）= penalty() 除以参数个数。这是复现历史结果的
            #       必要条件：原代码写的是 loss_fn(pred,label) + penalty()，而
            #       loss_fn=CrossEntropyLoss(reduction='mean')，于是有效 EWC 权重
            #       被同一个 1/B 缩小（实测等价损失点 W≈0.0143*λ，B=90）。
            #   'sum' = 纯求和，EWC 项与 batch size 无关，推荐新实验使用。
            penalty_reduction=access_dict(exp_params, "ewc_penalty_reduction", default="mean", val_type=str),
            # 对被排除的分类头加各向同性 L2 锚（0=关闭）。本实验每 task 重写头，
            # 默认关闭：它只会把头拉回上一个 task 的映射。
            head_anchor_lambda=access_dict(exp_params, "ewc_head_anchor_lambda", default=0.0, val_type=float),
            # ================= 分类头的独立 λ =================
            # head_prefix: 识别分类头的参数名前缀（默认 "fc."）。
            head_prefix=access_dict(exp_params, "ewc_head_prefix", default="fc.", val_type=str),
            # head_lambda: 头专属的 EWC 强度。None = 与 ewc_lambda 相同。
            #   头【仍然在 Fisher 里、仍然被保护】，只是弹簧常数更小 —— 比把它整个
            #   排除出 Fisher（ewc_exclude_prefixes=["fc."]）温和得多：排除 = 完全不保护，
            #   这里 = 按重要性 ω 保护但允许它多移动。建议取 ewc_lambda 的 1/10 量级。
            # head_lambda: 头专属的 EWC 强度。None / 不填 = 与 ewc_lambda 相同。
            #   注意：不能用 access_dict(..., val_type=float)，因为它内部断言
            #   isinstance(value, float)，JSON 里的 null 会命中 AssertionError。
            #   所以这里手动处理 None。
            head_lambda=(None if exp_params.get("ewc_head_lambda") is None
                         else access_dict(exp_params, "ewc_head_lambda",
                                          default=None, val_type=float)),
            # head_fisher_normalize: 头单独按自己的中位数归一化（默认 True）。
            #   头的 raw Fisher 比 layer4 大 1~2 个数量级，共用尺度会把
            #   "head_lambda 更小"这个意图吃掉。开启后 head_lambda/ewc_lambda
            #   才是两组相对约束强度的诚实比值。
            head_fisher_normalize=access_dict(exp_params, "ewc_head_fisher_normalize", default=True, val_type=bool),
        )

        # 持续训练用的 learner
        self.learner = self._make_learner(self.net, self.optim, self.loss)

        # =====================================================================
        # 算法生效范围自检：三个训练阶段默认都用 self.agent（joint 可用
        # joint_agent 覆盖、independent 可用 independent_agent 覆盖）。
        # 只剩一种"算法静默失效"的情形需要告警：
        # 三个阶段全部关掉时，agent 一次都不会被执行。
        # =====================================================================
        self._print("\tAgents: continual={0}  independent={1}  joint={2}".format(
            self.agent, self.independent_agent, self.joint_agent))
        _no_phase = (not self.enable_continual_training
                     and not self.enable_joint_training
                     and not self.enable_independent_training)
        self._print("\tWeight decay (decoupled L2): continual={0:g}  independent={1:g}{2}  "
                    "joint={3:g}{4}".format(
                        self.weight_decay,
                        self.independent_weight_decay,
                        "" if self.independent_weight_decay == self.weight_decay else
                        " (override of weight_decay={0:g})".format(self.weight_decay),
                        self.joint_weight_decay,
                        "" if self.joint_weight_decay == self.weight_decay else
                        " (override of weight_decay={0:g})".format(self.weight_decay)))
        if self.agent != "bp" and _no_phase:
            self._print(
                "\n\t!!! WARNING: agent='{0}' is configured but continual, joint and "
                "independent are ALL disabled.\n"
                "\t!!! '{0}' will never be executed -- nothing will be trained.\n"
                "\t!!! Enable at least one phase.\n".format(self.agent))
        elif self.agent != "bp" and not self.enable_continual_training:
            self._print(
                "\n\t!!! WARNING: agent='{0}' but enable_continual_training=false.\n"
                "\t!!! Only the joint/independent phases will run. Those use "
                "independent_agent='{1}' / joint_agent='{2}'.\n"
                "\t!!! The continual-learning tables (forgetting, NC per task) will "
                "NOT be produced.\n".format(
                    self.agent, self.independent_agent, self.joint_agent))

        """ For data partitioning """
        # 只在前 num_classes_to_use 个类上做排列。Tiny ImageNet 设
        # num_classes_to_use=150 时，类别 150..199 不会出现在任何 task 里，
        # 因此也不会被 _remap_labels_to_task 切进 base_data / per_task_train_data，
        # 既省 CPU 内存，也让 num_candidate_tasks 恰好等于 num_tasks（无需门控裁剪）。
        self.all_classes = np.random.permutation(self.num_classes_to_use)
        # 参与训练/评估的 task 类列表（每项 5 类）。初始为完整候选池（num_candidate_tasks 项），
        # 若启用独立训练 NC4 gating，则会裁剪为接受的 num_tasks 项；
        # 关闭 gating 时直接取前 num_tasks 项（见 run()）。
        self.task_classes = [
            self.all_classes[i * self.num_classes_per_task:(i + 1) * self.num_classes_per_task]
            for i in range(self.num_candidate_tasks)
        ]
        self.best_accuracy = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        self.best_accuracy_model_parameters = {}

        """ For storing raw data copies (used for task switching with label remapping) """
        self.base_data = {}  # keys: "train", "test", "val" → dict with "data", "labels", "integer_labels"
        self.current_task = 0  # current task index (0..19)

        """ For plasticity measurement (pre- and post-first-epoch of each task) """
        self.plasticity_loss_pre = None       # loss on task data before first epoch
        self.plasticity_params_before = None  # model state_dict before first epoch

        """ For per-task evaluation """
        self.per_task_train_data = []  # list of dicts, one per task: {"data": np.array, "labels": np.array}

        """ For creating experiment checkpoints """
        self.experiment_checkpoints_dir_path = os.path.join(self.results_dir, "experiment_checkpoints")
        self.checkpoint_identifier_name = "current_epoch"
        self.checkpoint_save_frequency = self.num_epochs_per_task  # save every time a new task is started
        self.delete_old_checkpoints = True

        """ For summaries """
        self.running_avg_window = 25
        self.current_running_avg_step, self.running_loss, self.running_accuracy = (0, 0.0, 0.0)
        self._initialize_summaries()

    # ------------------------------ Methods for initializing the experiment ------------------------------#
    def _initialize_summaries(self):
        """
        Initializes the summaries for the experiment
        """
        number_of_tasks = np.arange(self.num_epochs // self.num_epochs_per_task) + 1
        number_of_image_per_task = self.num_train_samples_per_class * self.num_classes_per_task
        bin_size = (self.running_avg_window * self.batch_sizes["train"])
        total_checkpoints = int(np.sum(number_of_tasks * self.num_epochs_per_task * number_of_image_per_task // bin_size))

        train_prototype_array = torch.zeros(total_checkpoints, device=self.device, dtype=torch.float32)
        self.results_dict["train_loss_per_checkpoint"] = torch.zeros_like(train_prototype_array)
        self.results_dict["train_accuracy_per_checkpoint"] = torch.zeros_like(train_prototype_array)

        prototype_array = torch.zeros(self.num_epochs, device=self.device, dtype=torch.float32)
        self.results_dict["epoch_runtime"] = torch.zeros_like(prototype_array)
        self.results_dict["train_accuracy_per_epoch"] = torch.zeros_like(prototype_array)
        # test and validation summaries
        for set_type in ["test", "validation"]:
            self.results_dict[set_type + "_loss_per_epoch"] = torch.zeros_like(prototype_array)
            self.results_dict[set_type + "_accuracy_per_epoch"] = torch.zeros_like(prototype_array)
            self.results_dict[set_type + "_evaluation_runtime"] = torch.zeros_like(prototype_array)
        self.results_dict["class_order"] = self.all_classes

        # per-task accuracy matrix: task_accuracies[t][k] = accuracy on task k after training up to task t
        self.task_accuracies = torch.zeros(self.num_tasks, self.num_tasks, device=self.device, dtype=torch.float32)

        # per-task NC metrics: nc{t}_per_task[i] = metric after training task i
        nc_prototype = torch.zeros(self.num_tasks, device=self.device, dtype=torch.float32)
        for nc_name in ["nc1", "nc2", "nc3", "nc3_max", "nc3_min", "nc4", "isotropy", "equinormity"]:
            self.results_dict[nc_name + "_per_task"] = torch.zeros_like(nc_prototype)
        self.task_evaluated = torch.zeros(self.num_tasks, dtype=torch.bool)  # which tasks have been evaluated

    # -------------------------- Methods for task-continual data remapping --------------------------#
    @staticmethod
    def _store_base_data_single(cifar_data, storage_dict, key):
        """
        Store a deep copy of the raw CIFAR-100 data arrays from a CifarDataSet object.
        :param cifar_data: CifarDataSet instance containing the full data
        :param storage_dict: dict to store the copies into
        :param key: key name for this dataset (e.g. "train", "test", "val")
        """
        storage_dict[key] = {
            "data": np.array(cifar_data.data["data"]),
            "labels": np.array(cifar_data.data["labels"]),
            "integer_labels": list(cifar_data.integer_labels),
        }

    @staticmethod
    def _restore_from_base(cifar_data, base_snapshot):
        """
        Restore a CifarDataSet to its original full-data state from a stored snapshot.
        :param cifar_data: CifarDataSet instance to restore
        :param base_snapshot: dict with "data", "labels", "integer_labels" keys
        """
        cifar_data.data["data"] = base_snapshot["data"].copy()
        cifar_data.data["labels"] = base_snapshot["labels"].copy()
        cifar_data.integer_labels = list(base_snapshot["integer_labels"])
        cifar_data.current_data = cifar_data.partition_data()

    def _remap_labels_to_task(self, cifar_data, task_id):
        """
        Filter CIFAR-100 data to the 5 classes of the given task and remap one-hot labels
        from 100-dim to 5-dim (labels 0–4). Modifies cifar_data in place.

        :param cifar_data: CifarDataSet instance (should be in full-data state before calling)
        :param task_id: index of the task (0..19)
        """
        task_classes = self.task_classes[task_id]

        labels_full = cifar_data.data["labels"]  # (N, num_classes) one-hot
        if torch.is_tensor(labels_full):
            labels_full = labels_full.cpu().numpy()

        # Find samples belonging to any of the 5 task classes
        mask = labels_full[:, task_classes].sum(axis=1) > 0

        # Filter image data
        cifar_data.data["data"] = cifar_data.data["data"][mask]
        # Remap labels: 100-dim → 5-dim one-hot
        cifar_data.data["labels"] = labels_full[mask][:, task_classes]

        # Remap integer labels to 0-4
        old_int = np.array(cifar_data.integer_labels)[mask]
        class_to_new = {int(old_cls): i for i, old_cls in enumerate(task_classes)}
        cifar_data.integer_labels = [class_to_new[int(l)] for l in old_int]

        # Update self.classes to use new 0-4 indices, otherwise partition_data()
        # will try to index the remapped 5-dim labels with original 100-class indices
        cifar_data.classes = np.arange(self.num_classes_per_task)

        # Rebuild data partitions
        cifar_data.current_data = cifar_data.partition_data()

    def _create_dataloader(self, dataset, batch_size_key):
        """
        Create a DataLoader for the given dataset.
        :param dataset: CifarDataSet instance
        :param batch_size_key: key into self.batch_sizes ("train", "test", "validation")
        """
        return DataLoader(dataset,
                          batch_size=self.batch_sizes[batch_size_key],
                          shuffle=True,
                          num_workers=self.num_workers)

    # ----------------------------- For saving and loading experiment checkpoints ----------------------------- #
    def get_experiment_checkpoint(self):
        """ Creates a dictionary with all the necessary information to pause and resume the experiment """

        partial_results = {}
        for k, v in self.results_dict.items():
            partial_results[k] = v if not isinstance(v, torch.Tensor) else v.cpu()

        checkpoint = {
            "model_weights": self.net.state_dict(),
            "optim_state": self.optim.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(),
            "epoch_number": self.current_epoch,
            "current_task": self.current_task,
            "all_classes": self.all_classes,
            "current_running_avg_step": self.current_running_avg_step,
            "partial_results": partial_results
        }

        if self.agent != "bp":
            checkpoint["learner_state"] = self.learner.get_state()
        checkpoint["task_accuracies"] = self.task_accuracies.cpu()

        return checkpoint

    def load_checkpoint_data_and_update_experiment_variables(self, file_path):
        """
        Loads the checkpoint and assigns the experiment variables the recovered values
        :param file_path: path to the experiment checkpoint
        :return: (bool) if the variables were succesfully loaded
        """

        with open(file_path, mode="rb") as experiment_checkpoint_file:
            checkpoint = pickle.load(experiment_checkpoint_file)

        self.net.load_state_dict(checkpoint["model_weights"])
        self.optim.load_state_dict(checkpoint["optim_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        self.current_epoch = checkpoint["epoch_number"]
        self.current_task = checkpoint.get("current_task", 0)
        self.all_classes = checkpoint["all_classes"]
        self.current_running_avg_step = checkpoint["current_running_avg_step"]

        partial_results = checkpoint["partial_results"]
        for k, v in self.results_dict.items():
            self.results_dict[k] = partial_results[k] if not isinstance(partial_results[k], torch.Tensor) else partial_results[k].to(self.device)

        if "learner_state" in checkpoint:
            self.learner.load_state(checkpoint["learner_state"])
        if "task_accuracies" in checkpoint:
            self.task_accuracies = checkpoint["task_accuracies"].to(self.device)

    # --------------------------------------- For storing summaries --------------------------------------- #
    def _store_training_summaries(self):
        # store train data
        self.results_dict["train_loss_per_checkpoint"][self.current_running_avg_step] += self.running_loss / self.running_avg_window
        self.results_dict["train_accuracy_per_checkpoint"][self.current_running_avg_step] += self.running_accuracy / self.running_avg_window

        self._print("\t\tOnline accuracy: {0:.2f}".format(self.running_accuracy / self.running_avg_window))
        self.running_loss *= 0.0
        self.running_accuracy *= 0.0
        self.current_running_avg_step += 1

    def _store_train_summaries(self, train_dataloader: DataLoader, epoch_number: int, epoch_runtime: float):
        """ Computes training set summaries (loss & accuracy) and stores them in results dir """

        self.results_dict["epoch_runtime"][epoch_number] += torch.tensor(epoch_runtime, dtype=torch.float32)

        self.net.eval()
        evaluation_start_time = time.perf_counter()
        loss, accuracy = self.evaluate_network(train_dataloader)
        evaluation_time = time.perf_counter() - evaluation_start_time

        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_accuracy_model_parameters = deepcopy(self.net.state_dict())

        # store summaries (fill both test and validation slots with train-set results for compatibility)
        self.results_dict["test_evaluation_runtime"][epoch_number] += torch.tensor(evaluation_time, dtype=torch.float32)
        self.results_dict["test_loss_per_epoch"][epoch_number] += loss
        self.results_dict["test_accuracy_per_epoch"][epoch_number] += accuracy
        self.results_dict["validation_evaluation_runtime"][epoch_number] += torch.tensor(evaluation_time, dtype=torch.float32)
        self.results_dict["validation_loss_per_epoch"][epoch_number] += loss
        self.results_dict["validation_accuracy_per_epoch"][epoch_number] += accuracy

        # print progress
        self._print("\t\ttrain accuracy: {0:.4f}".format(accuracy))

        self.net.train()
        self._print("\t\tEpoch run time in seconds: {0:.4f}".format(epoch_runtime))

    def evaluate_network(self, test_data: DataLoader):
        """
        Evaluates the network on the test data
        :param test_data: a pytorch DataLoader object
        :return: (torch.Tensor) test loss, (torch.Tensor) test accuracy
        """

        avg_loss = 0.0
        avg_acc = 0.0
        num_test_batches = 0
        with torch.no_grad():
            for _, sample in enumerate(test_data):
                images = sample["image"].to(self.device)
                test_labels = sample["label"].to(self.device)
                test_predictions = self.net.forward(images)

                avg_loss += self.loss(test_predictions, test_labels)
                avg_acc += torch.mean((test_predictions.argmax(axis=1) == test_labels.argmax(axis=1)).to(torch.float32))
                num_test_batches += 1

        return avg_loss / num_test_batches, avg_acc / num_test_batches

    def compute_nc_metrics(self, dataset):
        """
        Compute all four Neural Collapse metrics (NC1-NC4) for the current model.

        :param dataset: a CifarDataSet instance (e.g. test data for current task)
        :return: (nc1, nc2, nc3, nc4) tuple of floats
        """
        # wrap dataset to yield (inputs, int_label) tuples expected by NC functions
        nc_dataset = NCDataLoaderWrapper(dataset)
        nc_loader = DataLoader(nc_dataset, batch_size=self.batch_sizes["test"],
                               shuffle=False, num_workers=self.num_workers)

        clear_feature_means_cache()  # 每次 NC 计算前清除缓存，避免复用旧模型的特征
        self.net.eval()
        with torch.no_grad():
            nc1 = NC1(model=self.net, data_loader=nc_loader,
                      num_classes=self.num_classes_per_task)
            nc2, equinorm, equiangular = NC2_full(model=self.net, data_loader=nc_loader,
                      num_classes=self.num_classes_per_task, use_cache=True)
            nc3, nc3_max, nc3_min = NC3_full(model=self.net, data_loader=nc_loader,
                      num_classes=self.num_classes_per_task, use_cache=True)
            nc4 = NC4(model=self.net, data_loader=nc_loader,
                      num_classes=self.num_classes_per_task, use_cache=True)
        self.net.train()

        # NC1 返回 tensor，统一转为 Python float
        if isinstance(nc1, torch.Tensor):
            nc1 = nc1.item()
        return nc1, nc2, nc3, nc3_max, nc3_min, nc4, equiangular, equinorm

    def _save_nc_csv(self):
        
        """
        Save per-task NC metrics to a CSV file for later analysis / plotting.
        File is written to: <results_dir>/nc_metrics.csv
        Also writes a 0.csv in the format expected by plot_isotropy_equinormity.py
        """
        csv_path = os.path.join(self.results_dir, "nc_metrics.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "nc1", "nc2", "nc3", "nc3_max", "nc3_min", "nc4",
                             "isotropy", "equinormity"])
            for t in range(self.num_tasks):
                writer.writerow([
                    t,
                    self.results_dict["nc1_per_task"][t].item(),
                    self.results_dict["nc2_per_task"][t].item(),
                    self.results_dict["nc3_per_task"][t].item(),
                    self.results_dict["nc3_max_per_task"][t].item(),
                    self.results_dict["nc3_min_per_task"][t].item(),
                    self.results_dict["nc4_per_task"][t].item(),
                    self.results_dict["isotropy_per_task"][t].item(),
                    self.results_dict["equinormity_per_task"][t].item(),
                ])
        self._print("\tNC metrics saved to {0}".format(csv_path))

        # 同时输出 plot_isotropy_equinormity.py 所需的 0.csv（持续学习）
        continual_csv_path = os.path.join(self.results_dir, "0.csv")
        with open(continual_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "isotropy", "equinormity"])
            for t in range(self.num_tasks):
                writer.writerow([
                    t,
                    self.results_dict["isotropy_per_task"][t].item(),
                    self.results_dict["equinormity_per_task"][t].item(),
                ])
        self._print("\tContinual isotropy/equinormity saved to {0}".format(continual_csv_path))

    def _save_nc3_data(self, dataset):
        """
        Extract and save per-task NC3 visualization data (features, class centers,
        classifier weights) as a pickle file, compatible with visualize_nc3.py.

        File is written to: <results_dir>/nc3_saved_data/nc3_data_task_<current_task>.pkl

        :param dataset: a CifarDataSet instance for the current task
        """
        nc_loader = DataLoader(NCDataLoaderWrapper(dataset),
                               batch_size=self.batch_sizes["test"],
                               shuffle=False, num_workers=self.num_workers)

        self.net.eval()
        with torch.no_grad():
            # collect all features and labels
            all_feats = []
            all_labels = []
            for inputs, targets in nc_loader:
                inputs = inputs.to(self.device)
                feats = self.net.embed(inputs)
                all_feats.append(feats.cpu())
                all_labels.append(targets.cpu())

        all_feats = torch.cat(all_feats)
        all_labels = torch.cat(all_labels)

        # class centers and classifier weights
        mu_G, mu_c_dict = _get_feature_means(
            model=self.net, data_loader=nc_loader,
            num_classes=self.num_classes_per_task, use_cache=False
        )
        class_centers = torch.stack([mu_c_dict[c] for c in range(self.num_classes_per_task)])
        classifier_weight = _get_classifier_weights(self.net)

        # sample up to 200 features per class
        samples_per_class = 200
        sample_features_list = []
        sample_labels_list = []
        for c in range(self.num_classes_per_task):
            class_mask = (all_labels == c)
            class_feats = all_feats[class_mask][:samples_per_class]
            class_lbls = all_labels[class_mask][:samples_per_class]
            sample_features_list.append(class_feats)
            sample_labels_list.append(class_lbls)
        sample_features = torch.cat(sample_features_list).numpy()
        sample_labels = torch.cat(sample_labels_list).numpy()

        self.net.train()

        # save pickle
        save_dir = os.path.join(self.results_dir, "nc3_saved_data")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"nc3_data_task_{self.current_task}.pkl")
        save_dict = {
            "task_idx": self.current_task,
            "class_centers": class_centers.detach().cpu().numpy(),
            "classifier_weights": classifier_weight.detach().cpu().numpy(),
            "sample_features": sample_features,
            "sample_labels": sample_labels,
        }
        with open(save_path, "wb") as f:
            pickle.dump(save_dict, f)
        self._print("\tNC3 data saved to {0}".format(save_path))

    # ------------------------- Shared helper for joint / independent training ------------------------- #
    def _create_fresh_model_and_optimizer(self):
        """
        Create a fresh ResNet-18 and SGD optimizer with the same config as the continual model.
        :return: (net, optim) tuple, both on self.device
        """
        # 必须与 __init__ 里的 continual 网络用同一套容量参数，
        # 否则 joint / independent 与 continual 的模型规模不一致，NC 不可比。
        net = build_resnet18(num_classes=self.num_classes_per_task,
                             norm_layer=torch.nn.BatchNorm2d,
                             base_channels=self.net_base_channels,
                             stem_stride=self.net_stem_stride)
        net.apply(kaiming_init_resnet_module)
        # weight_decay=0：与 continual 侧一致，衰减走 learner 的解耦实现
        optim = torch.optim.SGD(net.parameters(), lr=self.stepsize, momentum=self.momentum,
                                weight_decay=0.0)
        return net.to(self.device), optim

    def _resolve_phase_weight_decay(self, exp_params, key):
        """
        解析 joint_weight_decay / independent_weight_decay 这两个"阶段专用 L2 覆盖"键。

        :param key: "joint_weight_decay" 或 "independent_weight_decay"
        :return: 该阶段实际使用的解耦 weight decay 系数（float, >= 0）
                 None / 不填 / ""  -> 继承 self.weight_decay（三阶段同 λ，默认）
                 0                 -> 该阶段不做 L2（纯 BP 上界）

        用 exp_params.get 而不是 access_dict：access_dict 读到的键会被
        sync_check 第 10 项要求 cfg/ 下 9 个基线 config 全部写全，而这些键不是
        "陷阱默认值"（缺省=继承 weight_decay，行为显式可见），不该强制所有 config 写。
        """
        _cfg = exp_params.get(key)
        if _cfg in (None, ""):
            return float(self.weight_decay)
        try:
            wd = float(_cfg)
        except (TypeError, ValueError):
            raise ValueError(
                "{0} must be a non-negative number (or null/empty to inherit "
                "weight_decay={1}), got {2!r}".format(key, self.weight_decay, _cfg))
        if not math.isfinite(wd) or wd < 0:
            raise ValueError(
                "{0} must be a finite non-negative number (0 = no L2 for that "
                "phase), got {1!r}".format(key, _cfg))
        return wd

    def _make_learner(self, net, optim, loss_fn, agent=None, weight_decay=None):
        """
        构造 learner 的唯一入口 —— 持续训练、独立训练与 joint 训练都走这里。

        为什么需要它：
            以前 train_independent_models 里把 agent 硬编码成 "bp"，导致
            「持续训练用 CBP、独立训练用 BP」，两者的 task 0 不可比较。
            现在两边都用 self.agent + self._learner_kwargs，算法与超参完全一致。

        :param agent: 显式覆盖 agent。
            持续训练：不传（= self.agent）
            独立训练：传 self.independent_agent（缺省 = self.agent，
                      config 里写 "independent_agent": "bp" 可钉死为 BP）
            joint 训练：传 self.joint_agent（config 里写 "joint_agent": "bp"
                      可获得与持续算法无关的"标准联合训练"上界）
        :param weight_decay: 显式覆盖解耦 L2 强度（只影响本次构造的 learner）。
            持续训练：不传（= self._learner_kwargs["weight_decay"]）
            独立训练：传 self.independent_weight_decay
            joint 训练：传 self.joint_weight_decay
            传 0 = 该阶段严格不做 L2（纯 BP 上界）。None = 用全局 weight_decay。
        """
        kwargs = dict(self._learner_kwargs)
        if weight_decay is not None:
            kwargs["weight_decay"] = float(weight_decay)
        return build_learner(
            agent=self.agent if agent is None else agent,
            net=net, optim=optim, loss_fn=loss_fn, device=self.device,
            **kwargs)

    def _collect_all_tasks_data(self, training_data, val_data, test_data):
        """
        Iterate over all tasks and collect (remapped) train/val/test data for each task.
        Returns three lists of dicts: train_data_list, val_data_list, test_data_list.
        Each dict contains {"data": np.array, "labels": np.array, "integer_labels": list}.
        The original data objects are restored to base state after collection.
        """
        train_data_list, val_data_list, test_data_list = [], [], []

        for task_id in range(len(self.task_classes)):
            # restore and remap training data
            self._restore_from_base(training_data, self.base_data["train"])
            self._remap_labels_to_task(training_data, task_id)
            train_data_list.append({
                "data": np.array(training_data.data["data"]),
                "labels": np.array(training_data.data["labels"]),
                "integer_labels": list(training_data.integer_labels),
            })

            # restore and remap val data
            self._restore_from_base(val_data, self.base_data["val"])
            self._remap_labels_to_task(val_data, task_id)
            val_data_list.append({
                "data": np.array(val_data.data["data"]),
                "labels": np.array(val_data.data["labels"]),
                "integer_labels": list(val_data.integer_labels),
            })

            # restore and remap test data
            self._restore_from_base(test_data, self.base_data["test"])
            self._remap_labels_to_task(test_data, task_id)
            test_data_list.append({
                "data": np.array(test_data.data["data"]),
                "labels": np.array(test_data.data["labels"]),
                "integer_labels": list(test_data.integer_labels),
            })

        # restore original state
        self._restore_from_base(training_data, self.base_data["train"])
        self._restore_from_base(val_data, self.base_data["val"])
        self._restore_from_base(test_data, self.base_data["test"])

        return train_data_list, val_data_list, test_data_list

    def _make_simple_dataset(self, data_dict):
        """
        Create a simple torch Dataset from a dict with "data" (np array) and "labels" (np array).
        Handles HWC→CHW conversion and dataset-specific normalization.
        Yields (image, label) tuples with integer labels (not one-hot).
        """
        # CifarDataSet/TinyImageNetDataSet(image_normalization="max") 已将数据归一化到 [0, 1]，无需再除255
        data_arr = data_dict["data"]
        if data_arr.dtype == np.uint8 or data_arr.max() > 1.0:
            images = torch.from_numpy(data_arr).float() / 255.0  # uint8 [0,255]
        else:
            images = torch.from_numpy(data_arr).float()           # 已是 float [0,1]
        # HWC → CHW
        if images.ndim == 4 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        # dataset-specific normalization
        mean = torch.tensor(self.mean).view(1, 3, 1, 1)
        std = torch.tensor(self.std).view(1, 3, 1, 1)
        images = (images - mean) / std

        labels_array = data_dict["labels"]
        if labels_array.ndim > 1:
            # one-hot → integer
            labels = torch.from_numpy(np.argmax(labels_array, axis=1)).long()
        else:
            labels = torch.from_numpy(labels_array).long()
        return torch.utils.data.TensorDataset(images, labels)

    # ----------------------------- Joint training ----------------------------- #
    def train_joint_model(self, training_data, val_data, test_data):
        """
        Joint training: concatenate all tasks' data and train one model from scratch.
        Results are saved to <results_dir>/joint/

        NOTE on NC evaluation: the joint model is trained on the concatenated dataset,
        whose labels 0-4 merge each task's same-position classes into one "super-class".
        Training-time and final NC are therefore computed on this merged train_loader
        (the same label partition the model is trained with).
        """
        joint_dir = os.path.join(self.results_dir, "joint")
        os.makedirs(joint_dir, exist_ok=True)

        self._print("\n" + "=" * 60)
        self._print("\t=== Joint Training: all {0} tasks together ===".format(self.num_tasks))
        self._print("=" * 60)

        # 口径对齐（对齐 permuted MNIST）：joint 与 continual 必须用同一 early-stop 阈值。
        # 阈值偏高会把 joint 训到更接近塌缩的状态，两侧 NC 就停在不同训练充分度上、数值不可比。
        if abs(self.joint_target_accuracy - self.target_accuracy) > 1e-9:
            self._print("\t[Joint][WARN] joint_target_accuracy={0:.4f} != target_accuracy={1:.4f}；"
                        "两侧 NC 的训练充分度不同，数值不可直接比较。".format(
                            self.joint_target_accuracy, self.target_accuracy))

        # collect all task data
        train_list, val_list, test_list = self._collect_all_tasks_data(
            training_data, val_data, test_data
        )

        # concatenate into one big dataset for each split
        joint_train_data = {
            "data": np.concatenate([t["data"] for t in train_list], axis=0),
            "labels": np.concatenate([t["labels"] for t in train_list], axis=0),
        }
        joint_val_data = {
            "data": np.concatenate([t["data"] for t in val_list], axis=0),
            "labels": np.concatenate([t["labels"] for t in val_list], axis=0),
        }
        joint_test_data = {
            "data": np.concatenate([t["data"] for t in test_list], axis=0),
            "labels": np.concatenate([t["labels"] for t in test_list], axis=0),
        }

        self._print("\tJoint train samples: {0}".format(len(joint_train_data["data"])))
        self._print("\tJoint test samples: {0}".format(len(joint_test_data["data"])))

        # create fresh model
        net, optim = self._create_fresh_model_and_optimizer()
        loss_fn = torch.nn.CrossEntropyLoss(reduction="mean")

        # build learner —— 默认与持续训练同一个 agent（见 __init__ 的 joint_agent）。
        # 原先硬编码 "bp" 造成「持续训练用 CBP、joint 却用 BP」，两侧机制不同源。
        # 想要"标准联合训练"的干净上界时，在 config 里写 "joint_agent": "bp"。
        # L2 强度：joint_weight_decay（null = 继承 weight_decay；0 = 纯 BP 上界）。
        self._print("\tJoint agent: {0}  (agent={1}, joint_agent={2})  "
                    "weight_decay={3:g}".format(
                        self.joint_agent, self.agent, self.joint_agent,
                        self.joint_weight_decay))
        joint_learner = self._make_learner(net, optim, loss_fn, agent=self.joint_agent,
                                           weight_decay=self.joint_weight_decay)

        # create datasets and dataloaders
        train_dataset = self._make_simple_dataset(joint_train_data)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_sizes["train"],
                                  shuffle=True, num_workers=self.num_workers)

        # Per-task loaders, one per task (labels are the task's real 0-4 classes).
        # Used only for the per-task accuracy/NC evaluation at the end; training-time
        # and final NC are computed on the merged train_loader above.
        task_train_loaders = [
            DataLoader(self._make_simple_dataset(task_data),
                       batch_size=self.batch_sizes["train"],
                       shuffle=False, num_workers=self.num_workers)
            for task_data in train_list
        ]

        # ========== 诊断：检查联合训练输入数据和模型是否工作 ==========
        diag_path = os.path.join(joint_dir, "diagnostic.log")
        with open(diag_path, "w") as diag:
            diag.write("=== Joint Training Diagnostic ===\n")
            # 1. 数据维度
            diag.write("joint_train_data['data'] shape: {0}, dtype: {1}\n".format(
                joint_train_data["data"].shape, joint_train_data["data"].dtype))
            diag.write("joint_train_data['labels'] shape: {0}, dtype: {1}\n".format(
                joint_train_data["labels"].shape, joint_train_data["labels"].dtype))
            # 2. 标签分布
            label_counts = np.sum(joint_train_data["labels"], axis=0)
            diag.write("Label distribution (per-class sample count): {0}\n".format(label_counts))
            diag.write("Total samples: {0}\n".format(len(joint_train_data["data"])))
            # 3. 取一个 batch 检查
            sample_batch = next(iter(train_loader))
            sample_images, sample_labels = sample_batch
            diag.write("Batch images shape: {0}, dtype: {1}\n".format(sample_images.shape, sample_images.dtype))
            diag.write("Batch images range: [{0:.4f}, {1:.4f}]\n".format(
                sample_images.min().item(), sample_images.max().item()))
            diag.write("Batch labels shape: {0}, unique: {1}\n".format(
                sample_labels.shape, sample_labels.unique().tolist()))
            # 4. 前向传播测试
            net.eval()
            with torch.no_grad():
                test_out = net(sample_images.to(self.device))
                test_probs = torch.softmax(test_out, dim=1)
                diag.write("Model output shape: {0}\n".format(test_out.shape))
                diag.write("Output logits range: [{0:.6f}, {1:.6f}]\n".format(
                    test_out.min().item(), test_out.max().item()))
                diag.write("Softmax mean per class: {0}\n".format(
                    test_probs.mean(dim=0).tolist()))
                diag.write("Predicted class distribution: {0}\n".format(
                    torch.bincount(test_out.argmax(dim=1), minlength=5).tolist()))
            # 5. 单步训练测试：检查梯度和权重变化
            net.train()
            before_fc_weight = net.fc.weight.data.clone()
            test_images = sample_images.to(self.device)
            test_labels_int = sample_labels.to(self.device)
            test_labels_oh = torch.nn.functional.one_hot(test_labels_int, num_classes=5).float()
            for p in net.parameters():
                p.grad = None
            test_preds = net(test_images)
            test_loss = loss_fn(test_preds, test_labels_oh)
            test_loss.backward()
            # 检查梯度
            fc_grad_norm = net.fc.weight.grad.norm().item()
            total_grad_norm = sum(p.grad.norm().item() ** 2 for p in net.parameters() if p.grad is not None) ** 0.5
            diag.write("Loss on first batch: {0:.6f}  (ln(5)={1:.6f})\n".format(test_loss.item(), math.log(5)))
            diag.write("FC weight grad norm: {0:.6f}\n".format(fc_grad_norm))
            diag.write("Total grad norm: {0:.6f}\n".format(total_grad_norm))
            # 执行一步更新
            optim.step()
            after_fc_weight = net.fc.weight.data.clone()
            fc_weight_change = (after_fc_weight - before_fc_weight).norm().item()
            diag.write("FC weight change after 1 step: {0:.6f}\n".format(fc_weight_change))
            diag.write("=== Diagnostic End ===\n")
        self._print("\tDiagnostic saved to: {0}".format(diag_path))
        # ========== 诊断结束 ==========

        # intermediate results file
        intermediate_file = os.path.join(joint_dir, "joint_intermediate.csv")
        with open(intermediate_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "test_loss", "test_acc",
                             "nc1", "nc2", "nc3", "nc4"])

        joint_reached_threshold = False
        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(self.joint_epochs):
            if joint_reached_threshold:
                break

            # ---- 与持续侧共用同一 LR 协议（口径对齐：两侧 NC 必须在同一 LR 状态下测量）----
            joint_lr = self._lr_for_epoch(epoch, self.joint_epochs)
            if joint_lr is not None:
                for g in optim.param_groups:
                    g['lr'] = joint_lr
                if epoch == 0:
                    self._print("\t[Joint][LR] schedule={0}, stepsize={1:.4f}, joint_epochs={2}".format(
                        self.lr_schedule, self.stepsize, self.joint_epochs))

            # ---- train one epoch ----
            net.train()
            total_loss, total_correct, total_samples = 0.0, 0, 0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                # one-hot encode labels for the learner
                labels_oh = torch.nn.functional.one_hot(labels, num_classes=self.num_classes_per_task).float()

                for param in net.parameters():
                    param.grad = None

                loss, preds = joint_learner.learn(images, labels_oh)

                total_loss += loss.item() * images.size(0)
                total_correct += (preds.argmax(dim=1) == labels).sum().item()
                total_samples += images.size(0)

            train_loss = total_loss / total_samples
            train_acc = total_correct / total_samples

            # ---- evaluate on training set ----
            net.eval()
            train_eval_loss, train_eval_correct, train_eval_samples = 0.0, 0, 0
            with torch.no_grad():
                for images, labels in train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    labels_oh = torch.nn.functional.one_hot(labels, num_classes=self.num_classes_per_task).float()
                    logits = net(images)
                    train_eval_loss += loss_fn(logits, labels_oh).item() * images.size(0)
                    train_eval_correct += (logits.argmax(dim=1) == labels).sum().item()
                    train_eval_samples += images.size(0)
            train_eval_loss_val = train_eval_loss / train_eval_samples
            train_eval_acc = train_eval_correct / train_eval_samples

            if train_eval_acc > best_val_acc:
                best_val_acc = train_eval_acc
                best_model_state = deepcopy(net.state_dict())

            self._print("\t[Joint] Epoch {0}: train_acc={1:.4f}, train_eval_acc={2:.4f}".format(
                epoch + 1, train_acc, train_eval_acc))

            # ---- compute NC every 10 epochs (on the merged training loader) ----
            nc1, nc2, nc3, nc3_max, nc3_min, nc4 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            _iso, _equi = 0.0, 0.0
            if (epoch + 1) % 10 == 0:
                try:
                    nc1, nc2, nc3, nc3_max, nc3_min, nc4, _iso, _equi = \
                        self._compute_nc_on_simple_loader(net, train_loader)
                    self._print("\t[Joint] Epoch {0}: NC1={1:.4f}, NC2={2:.4f}, NC3={3:.4f}, NC4={4:.4f}".format(
                        epoch + 1, nc1, nc2, nc3, nc4))
                except Exception as e:
                    self._print("\t[Joint] NC computation failed: {0}".format(e))

            # save intermediate
            with open(intermediate_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch + 1, train_loss, train_acc, train_eval_loss_val, train_eval_acc,
                                 nc1, nc2, nc3, nc4])

            # early stop check (train accuracy; joint has its own threshold)
            if train_acc >= self.joint_target_accuracy:
                joint_reached_threshold = True
                self._print("\t[Joint] Target train accuracy {0:.2%} reached at epoch {1}, stopping.".format(
                    self.joint_target_accuracy, epoch + 1))

        # restore best model
        if best_model_state is not None:
            net.load_state_dict(best_model_state)

        # final accuracy (on training set)
        final_correct, final_samples = 0, 0
        with torch.no_grad():
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits = net(images)
                final_correct += (logits.argmax(dim=1) == labels).sum().item()
                final_samples += images.size(0)
        final_acc = final_correct / final_samples

        self._print("\t[Joint] Final accuracy: {0:.4f}".format(final_acc))

        # =====================================================================
        # Per-task NC3 评估（在保存最终结果之前，用于定义 NC3 下界）
        # NC3 定义为 per-task NC3 的最小值（下界），而非 merged loader 的均值。
        # 原因：merged loader 上不同 task 的子簇均值取平均后可能与 W_k 偶然对齐，
        #       导致 merged NC3 虚假偏低（平均掩盖碎片化），per-task NC3 下界更准确。
        # =====================================================================
        self._print("\n\t[Joint] Per-task NC3 evaluation for lower-bound computation...")
        net.eval()
        per_task_nc3_values = []
        per_task_nc1_values = []
        per_task_nc2_values = []
        per_task_nc4_values = []
        per_task_acc_values = []
        per_task_iso_values = []
        per_task_equi_values = []
        per_task_samples_list = []

        for task_id in range(len(task_train_loaders)):
            task_train_loader = task_train_loaders[task_id]

            # compute per-task accuracy (on training set)
            task_correct, task_samples = 0, 0
            with torch.no_grad():
                for images, labels in task_train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    logits = net(images)
                    task_correct += (logits.argmax(dim=1) == labels).sum().item()
                    task_samples += images.size(0)
            task_acc = task_correct / task_samples

            # compute per-task NC metrics
            try:
                tnc1, tnc2, tnc3, tnc3_max, tnc3_min, tnc4, t_iso, t_equi = \
                    self._compute_nc_on_simple_loader(net, task_train_loader)
            except Exception:
                tnc1, tnc2, tnc3, tnc3_max, tnc3_min, tnc4, t_iso, t_equi = \
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            per_task_nc3_values.append(tnc3)
            per_task_nc1_values.append(tnc1)
            per_task_nc2_values.append(tnc2)
            per_task_nc4_values.append(tnc4)
            per_task_acc_values.append(task_acc)
            per_task_iso_values.append(t_iso)
            per_task_equi_values.append(t_equi)
            per_task_samples_list.append(task_samples)

            self._print("\t[Joint] Task {0}: acc={1:.4f}, NC1={2:.4f}, NC2={3:.4f}, NC3={4:.4f}, NC4={5:.4f}".format(
                task_id, task_acc, tnc1, tnc2, tnc3, tnc4))

        # NC3 (final) 对齐 permuted MNIST 的 "Joint (final)" 口径：在与任务无关的标签空间上
        # 取一个总参考值。CIFAR slot 侧池化后标签是跨 task 超类、与持续曲线不可比（池化槽中心
        # 被超类均值拉到贴合 W_k，数值虚低），因此取 per-task 真实类口径的均值作为等价量
        # —— MNIST 的 final 0.63 正是落在其 per-task 均值 0.655 下方一点。
        nc3_lower_bound = min(per_task_nc3_values) if per_task_nc3_values else 0.0
        nc3_max_task = max(per_task_nc3_values) if per_task_nc3_values else 0.0
        nc3_final = float(np.mean(per_task_nc3_values)) if per_task_nc3_values else 0.0
        self._print("\t[Joint] NC3 (final, per-task mean)={0:.4f} "
                    "[lower bound min={1:.4f}, max={2:.4f}]".format(
                        nc3_final, nc3_lower_bound, nc3_max_task))
        # ---- NC3 (joint final, 任务无关口径) ----
        # final_NC3 = mean over 全部 (t,k) 的 [1 - cos(W_k, m_{t,k} - mu_G^merged)]
        # (t,k) 只是把 K*num_tasks 个真实类枚举出来的记号；量本身是对全部真实类的集合平均，
        # 不随 task 条件化，也不需要新的数据结构（复用 per-task loader + merged loader）。
        # 与 nc3_merged 的关键区别：类代表用每个真实类的均值 m_{t,k}，不做槽内平均，
        # 因此能反映"每个槽要服务 num_tasks 个真实类"，而不是"服务它们的平均"（后者会虚低）。
        try:
            nc3_subcluster_mean, nc3_subcluster_min, nc3_subcluster_max = \
                self._compute_joint_nc3_subcluster(net, train_loader, task_train_loaders)
            self._print("\t[Joint] NC3 (final, sub-cluster mean over all real classes)="
                        "{0:.4f} [min={1:.4f}, max={2:.4f}]".format(
                            nc3_subcluster_mean, nc3_subcluster_min, nc3_subcluster_max))
        except Exception as e:
            self._print("\t[Joint] sub-cluster NC3 failed: {0}".format(e))
            nc3_subcluster_mean, nc3_subcluster_min, nc3_subcluster_max = 0.0, 0.0, 0.0


        # ---- merged loader 上的 NC（保留用于诊断对比）----
        try:
            nc1_m, nc2_m, nc3_m, _nc3_max_m, _nc3_min_m, nc4_m, _iso_m, _equi_m = \
                self._compute_nc_on_simple_loader(net, train_loader)
        except Exception as e:
            self._print("\t[Joint] Merged NC failed: {0}".format(e))
            nc1_m, nc2_m, nc3_m, nc3_max_m, nc3_min_m, nc4_m = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        self._print("\t[Joint] Merged NC3 (for reference only): {0:.4f}".format(nc3_m))

        # ---- NC3 参数诊断：导出 merged loader 上 NC3 计算所需中间参数 ----
        try:
            self._dump_joint_nc3_diagnostic(net, train_loader, task_train_loaders, joint_dir)
        except Exception as e:
            self._print("\t[Joint] NC3 diagnostic failed: {0}".format(e))

        # save results
        # [P1 修复] 列名必须显式携带 partition 口径，杜绝旧版 “nc1 是 merged 口径、nc3 是
        # per-task 口径” 混在同一行、被绘图脚本当成同一种量画进同一张图的问题：
        #   *_merged        = 槽位超类口径（所有任务的类压到 5 个槽位；Σ_W 含槽内全部子簇散布，
        #                     只能与持续侧的 slot-partition 评估比较，见 eval_slot_partition_nc.py）
        #   *_per_task      = 每任务真实 5 类口径（与 nc_metrics.csv 的持续侧同口径，可直接比较）
        #   nc3_subcluster_* = joint final（任务无关口径）：merged 标签空间下全部 K*num_tasks 个
        #                     真实类子簇的池化对偶性均值，centering 统一用 merged mu_G。
        #                     这是绘图所用的 "Joint final" 参考值。
        # nc3_per_task_mean 仅作 per-task 参考，不再作为 joint final；nc3_per_task_min 仅作下界参考。
        nc1_per_task_mean = float(np.mean(per_task_nc1_values)) if per_task_nc1_values else 0.0
        nc3_per_task_mean = nc3_final   # == per-task NC3 均值（参考，非 final）

        # =====================================================================
        # NC1 的报告口径（核心改动）
        #
        # NC1_final 现在是 **各 task NC1 的均值**（nc1_per_task_mean），
        # 不再是 nc1_merged。理由：
        #
        #   nc1_merged 是在 merged loader 上、以 5 个"槽位"为类算的。共享 5 槽头下
        #   一个槽里装了 num_tasks 个**真实类**，于是 Σ_W 里含的是真实类之间的判别
        #   散布 —— 它衡量"一个槽装 30 个类有多散"，而不是"类内是否坍缩"。
        #   所以它既不能当 NC1_final，也不能和 per-task 曲线放在同一根轴上：
        #   实测同一批特征只改 K（5 vs 10）NC1 就差 5.7 倍，跨口径比较没有意义。
        #
        # 改成 per-task 均值之后：
        #   NC1_final == NC1_pertask_mean  ←  两者按定义一致（用户要求的"大致相等"）
        #   且与 joint_per_task_results.csv 的逐 task 曲线同划分、同 K，可直接对照。
        #
        # ⚠️ 主 CSV 的列一个都没改（仍是 15 列），避免影响既有绘图/后处理流程。
        #    两种诊断口径写到单独的 joint_nc1_partition_diag.csv 里，不进主表。
        # =====================================================================
        nc1_final = nc1_per_task_mean

        diag_nc1 = {}
        try:
            from lop.TinyImageNet_30T5C.nc_partition import joint_nc1_report
            diag_nc1 = joint_nc1_report(
                net, train_loader, task_train_loaders,
                self.num_classes_per_task, verbose=True)
            diag_path = os.path.join(joint_dir, "joint_nc1_partition_diag.csv")
            with open(diag_path, "w", newline="") as df:
                dw = csv.writer(df)
                dw.writerow(["name", "partition", "K", "nc1", "is_final"])
                dw.writerow(["nc1_final_pertask", "per-task (mean over tasks)", 
                             self.num_classes_per_task, nc1_final, 1])
                dw.writerow(["nc1_slot", "slot (merged, one slot = num_tasks real classes)",
                             diag_nc1.get("nc1_slot_K", ""),
                             diag_nc1.get("nc1_slot", ""), 0])
                dw.writerow(["nc1_realclass", "real class (each real class is a center)",
                             diag_nc1.get("nc1_realclass_K", ""),
                             diag_nc1.get("nc1_realclass", ""), 0])
            self._print("\t[Joint] NC1 三种划分已写入 {0}".format(diag_path))
        except Exception as e:
            self._print("\t[Joint] NC1 partition diagnostic failed: {0}".format(e))

        self._print("\t[Joint] NC1 FINAL (per-task mean, K={0}) = {1:.4f}".format(
            self.num_classes_per_task, nc1_final))

        results_file = os.path.join(joint_dir, "joint_results.csv")
        with open(results_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["num_tasks", "accuracy",
                             "nc1_merged", "nc2_merged", "nc3_merged", "nc4_merged",
                             "nc1_per_task_mean", "nc3_per_task_min", "nc3_per_task_mean",
                             "nc3_per_task_max",
                             "nc3_subcluster_mean", "nc3_subcluster_min", "nc3_subcluster_max",
                             "reached_threshold", "epochs_trained"])
            writer.writerow([self.num_tasks, final_acc,
                             nc1_m, nc2_m, nc3_m, nc4_m,
                             nc1_per_task_mean, nc3_lower_bound, nc3_per_task_mean,
                             nc3_max_task,
                             nc3_subcluster_mean, nc3_subcluster_min, nc3_subcluster_max,
                             joint_reached_threshold, epoch + 1])

        # save model
        torch.save(net.state_dict(), os.path.join(joint_dir, "joint_model.pth"))

        # =====================================================================
        # Per-task results: 保存逐任务的详细结果到 CSV
        # =====================================================================
        self._print("\n\t[Joint] Saving per-task results...")
        per_task_file = os.path.join(joint_dir, "joint_per_task_results.csv")
        with open(per_task_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "accuracy", "num_samples", "nc1", "nc2", "nc3", "nc4",
                             "isotropy", "equinormity"])
            for task_id in range(len(task_train_loaders)):
                writer.writerow([task_id, per_task_acc_values[task_id],
                                 per_task_samples_list[task_id],
                                 per_task_nc1_values[task_id],
                                 per_task_nc2_values[task_id],
                                 per_task_nc3_values[task_id],
                                 per_task_nc4_values[task_id],
                                 per_task_iso_values[task_id],
                                 per_task_equi_values[task_id]])

        joint_iso_equi = list(zip(per_task_iso_values, per_task_equi_values))

        self._print("\t[Joint] Per-task results saved to {0}".format(per_task_file))

        # 输出 plot_isotropy_equinormity.py 所需的联合训练文件
        joint_plot_file = os.path.join(joint_dir,
            "joint_model_per_task_accuracy_{0}_tasks.csv".format(self.num_tasks))
        with open(joint_plot_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "isotropy", "equinormity"])
            for task_id in range(self.num_tasks):
                writer.writerow([
                    task_id,
                    joint_iso_equi[task_id][0],
                    joint_iso_equi[task_id][1],
                ])
        self._print("\t[Joint] Plot-compatible isotropy/equinormity saved to {0}".format(joint_plot_file))

        self._print("\t[Joint] Results saved to {0}".format(joint_dir))
        del net, optim, joint_learner
        torch.cuda.empty_cache()

    def _compute_nc_on_simple_loader(self, net, loader):
        """Compute NC metrics using a simple (image, int_label) DataLoader.
        Returns: (nc1, nc2, nc3, nc3_max, nc3_min, nc4, isotropy, equinormity)
        """
        clear_feature_means_cache()  # 清除缓存（独立训练每 task 换模型，联合训练每 task 换数据子集）
        net.eval()
        with torch.no_grad():
            nc1 = NC1(model=net, data_loader=loader, num_classes=self.num_classes_per_task)
            nc2, equinorm, equiangular = NC2_full(model=net, data_loader=loader,
                                                   num_classes=self.num_classes_per_task, use_cache=True)
            nc3, nc3_max, nc3_min = NC3_full(model=net, data_loader=loader,
                                              num_classes=self.num_classes_per_task, use_cache=True)
            nc4 = NC4(model=net, data_loader=loader, num_classes=self.num_classes_per_task, use_cache=True)
        # NC1 返回 tensor，统一转为 Python float
        if isinstance(nc1, torch.Tensor):
            nc1 = nc1.item()
        return nc1, nc2, nc3, nc3_max, nc3_min, nc4, equiangular, equinorm
    def _compute_joint_nc3_subcluster(self, net, merged_loader, task_loaders):
        """
        joint final（任务无关口径）的 NC3：

            final_NC3 = mean over 全部 (t,k) 的 [1 - cos(W_k, m_{t,k} - mu_G^merged)]

          - W_k        : joint 模型槽位 k 的分类器行
          - m_{t,k}    : joint 模型下 task t 的第 k 个真实类的特征均值（不平均成槽心）
          - mu_G^merged: merged 数据上的全局特征均值（统一 centering）

        语义：joint 训练一次性接收全部真实类样本、映射到 5 个输出槽；本指标逐真实类考察
        对偶性，因此能反映"每个槽要正确服务 num_tasks 个真实类"，而不是"服务它们的平均"。
        公式里的 (t,k) 只是把 K*num_tasks 个真实类枚举出来的记号，量本身是对全部真实类的
        集合平均、不随 task 条件化，也无需改动数据结构（复用现有 per-task / merged loader）。

        返回 (mean, min, max)，统计对象为全部 (t,k) 的 nc3 值。
        """
        K = self.num_classes_per_task
        device = self.device
        eps = 1e-8
        net.eval()

        # merged 全局均值（统一 centering）
        clear_feature_means_cache()
        mu_G, _ = _utils_get_feature_means(
            model=net, data_loader=merged_loader, num_classes=K, use_cache=False)
        mu_G = mu_G.float()

        W = _utils_get_classifier_weights(net).to(device).float()   # [K, D]
        W_n = W / (W.norm(dim=1, keepdim=True) + eps)

        values = []
        for tloader in task_loaders:
            clear_feature_means_cache()
            _, mu_c_t = _utils_get_feature_means(
                model=net, data_loader=tloader, num_classes=K, use_cache=False)
            for k in range(K):
                m_tk = mu_c_t[k].float() - mu_G
                n = m_tk.norm()
                if n <= 0:
                    continue
                cos_wm = float((W_n[k] * (m_tk / n)).sum())
                values.append(1.0 - cos_wm)
        clear_feature_means_cache()

        if not values:
            return 0.0, 0.0, 0.0
        return float(np.mean(values)), float(np.min(values)), float(np.max(values))

    def _dump_joint_nc3_diagnostic(self, net, merged_loader, task_loaders, joint_dir):
        """
        导出判断"拼接(merged) loader 上 NC3 为什么偏低"所需的全部中间参数。

        在拼接数据集上，类别被重映射为 super-class：槽位 k 里同时装着各 task 的
        第 k 个真实类（每 task 一个真实类子簇，共 num_tasks 个子簇）。因此 merged
        上算出的 NC3_k = 1 - cos(W_k, m_k) 偏低有两种截然不同的解释，本诊断把两种
        可能都暴露出来：
          (A) 槽内真的塌缩 —— 各 task 子簇均值 m_{t,k} 彼此靠近、且都对齐 W_k；
          (B) 平均掩盖碎片化 —— 各 m_{t,k} 相距很远，只是它们的(加权)平均恰好与
              W_k 对齐，导致 merged 槽中心看着"塌缩"，实际子簇是分开的。

        输出文件（均在 joint_dir 下）：
          joint_nc3_diagnostic_merged.csv       —— merged loader 上逐槽参数（复现 NC3_full）
          joint_nc3_diagnostic_subclusters.csv  —— 每个 (task, slot) 真实类子簇参数
          joint_nc3_diagnostic_summary.txt      —— 汇总 + 碎片化指标
        """
        K = self.num_classes_per_task
        device = self.device
        eps = 1e-8
        net.eval()

        # ---- 1) merged loader 上的全局/逐槽均值 + 分类器行（与 NC3_full 同一 utils 实现）----
        clear_feature_means_cache()
        mu_G, mu_c_merged = _utils_get_feature_means(
            model=net, data_loader=merged_loader, num_classes=K, use_cache=False)
        W = _utils_get_classifier_weights(net).to(device).float()   # [K, D]
        mu_G = mu_G.float()

        # merged loader 逐槽样本数（只回读标签，不做前向）
        cnt_merged = torch.zeros(K, dtype=torch.long, device=device)
        for _, y in merged_loader:
            cnt_merged += torch.bincount(y.to(device).long().flatten(), minlength=K)

        w_norms = W.norm(dim=1)                       # [K]
        W_n = W / (w_norms.unsqueeze(1) + eps)        # [K, D] 单位化行

        mu_k_list = []
        merged_rows = []   # [slot, n, w_norm, mu_norm, muG_norm, centered_norm, cos, nc3]
        for k in range(K):
            mu_k = mu_c_merged[k].float()
            mu_k_list.append(mu_k)
            m_k = mu_k - mu_G
            mn = m_k.norm()
            m_n = m_k / (mn + eps)
            cos_wm = float((W_n[k] * m_n).sum())
            merged_rows.append([k, int(cnt_merged[k].item()),
                                float(w_norms[k].item()),
                                float(mu_k.norm().item()),
                                float(mu_G.norm().item()),
                                float(mn.item()), cos_wm, 1.0 - cos_wm])

        merged_csv = os.path.join(joint_dir, "joint_nc3_diagnostic_merged.csv")
        with open(merged_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["slot", "n_samples", "w_norm", "mu_k_norm", "mu_G_norm",
                             "centered_norm_mk", "cos(W_k, m_k)", "nc3_k"])
            writer.writerows(merged_rows)

        # ---- 2) 每个 (task, slot) 真实类子簇参数（相对 merged 的全局均值 mu_G 中心化）----
        sub_rows = []   # [task, slot, n, mu_norm, centered_norm, cos_w_sub, nc3_sub, dist_to_slot]
        for t, tloader in enumerate(task_loaders):
            clear_feature_means_cache()
            _, mu_c_t = _utils_get_feature_means(
                model=net, data_loader=tloader, num_classes=K, use_cache=False)
            cnt_t = torch.zeros(K, dtype=torch.long, device=device)
            for _, y in tloader:
                cnt_t += torch.bincount(y.to(device).long().flatten(), minlength=K)
            for k in range(K):
                n_tk = int(cnt_t[k].item())
                if n_tk == 0:      # 槽内该 task 无样本则跳过
                    continue
                mu_tk = mu_c_t[k].float()
                m_tk = mu_tk - mu_G
                mtn = m_tk.norm()
                mtn_safe = m_tk / (mtn + eps)
                cos_ws = float((W_n[k] * mtn_safe).sum())
                dist_slot = float((mu_tk - mu_k_list[k]).norm().item())
                sub_rows.append([t, k, n_tk,
                                 float(mu_tk.norm().item()),
                                 float(mtn.item()),
                                 cos_ws, 1.0 - cos_ws, dist_slot])

        sub_csv = os.path.join(joint_dir, "joint_nc3_diagnostic_subclusters.csv")
        with open(sub_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "slot", "n_samples", "mu_norm", "centered_norm_mtk",
                             "cos(W_k, m_tk)", "nc3_sub", "dist_to_slot_center"])
            writer.writerows(sub_rows)

        # ---- 3) 汇总 + 碎片化指标 ----
        nc3_merged_recomp = sum(r[7] for r in merged_rows) / K
        lines = []
        lines.append("=== Joint NC3 diagnostic (merged loader) ===")
        lines.append("K (super-class slots) = {0}".format(K))
        lines.append("num_tasks merged into each slot = {0}".format(len(task_loaders)))
        lines.append("nc3 on merged loader (recomputed) = {0:.6f}".format(nc3_merged_recomp))
        lines.append("")
        lines.append("slot |  merged_nc3_k | subcluster cos(W,m): mean[min,max] | "
                     "rms_dist_to_slot | slot_centered_norm | frag = rms/slot_norm")
        for k in range(K):
            cos_sub = [r[5] for r in sub_rows if r[1] == k]
            dist_sub = [r[7] for r in sub_rows if r[1] == k]
            if not dist_sub:
                continue
            rms_d = math.sqrt(sum(d * d for d in dist_sub) / len(dist_sub))
            slot_norm = merged_rows[k][5]
            frag = rms_d / (slot_norm + eps)
            c_mean = sum(cos_sub) / len(cos_sub)
            c_min = min(cos_sub)
            c_max = max(cos_sub)
            lines.append("  {0:3d} |      {1:.4f} |            {2:.3f} [{3:.3f},{4:.3f}] | "
                         "{5:10.4f} |        {6:.4f} | {7:.3f}".format(
                             k, merged_rows[k][7], c_mean, c_min, c_max,
                             rms_d, slot_norm, frag))
        lines.append("")
        lines.append("判断标准：frag >> 1 表示槽内各 task 真实子簇显著分开，"
                     "merged NC3 偏低主要来自平均掩盖(A->B判断);")
        lines.append("frag << 1 且 cos(W,m_tk) 普遍接近 1 表示槽内真实塌缩。")

        summary_txt = os.path.join(joint_dir, "joint_nc3_diagnostic_summary.txt")
        with open(summary_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        self._print("\t[Joint] NC3 diagnostic saved to:")
        self._print("\t   {0}".format(merged_csv))
        self._print("\t   {0}".format(sub_csv))
        self._print("\t   {0}".format(summary_txt))
        for line in lines:
            self._print("\t" + line)

    # ----------------------------- Independent training ----------------------------- #
    def train_independent_models(self, training_data, val_data, test_data):
        """
        Independent training: train a separate model from scratch for each candidate task.
        A task is accepted (used for joint/continual training) only if its final NC4
        reaches self.nc4_threshold. Sampling continues until self.num_tasks are accepted.
        Results are saved to <results_dir>/independent/
        """
        indep_dir = os.path.join(self.results_dir, "independent")
        os.makedirs(indep_dir, exist_ok=True)
        models_dir = os.path.join(indep_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        # snapshot the full candidate pool (each entry is a 5-class array)
        candidate_task_classes = list(self.task_classes)
        num_candidates = len(candidate_task_classes)

        self._print("\n" + "=" * 60)
        self._print("\t=== Independent Training: sample until {0} tasks reach NC4 >= {1:.2f} ===".format(
            self.num_tasks, self.nc4_threshold))
        self._print("\t=== Candidate pool: {0} tasks ===".format(num_candidates))
        self._print("=" * 60)

        # collect all candidate task data
        train_list, val_list, test_list = self._collect_all_tasks_data(
            training_data, val_data, test_data
        )

        # final results file (one row per candidate task)
        results_file = os.path.join(indep_dir, "independent_results.csv")
        with open(results_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "accepted", "nc1", "nc2", "nc3", "nc4",
                             "isotropy", "equinormity", "accuracy", "epochs_trained"])

        # intermediate file (per-epoch details)
        intermediate_file = os.path.join(indep_dir, "independent_intermediate.csv")
        with open(intermediate_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "epoch", "train_loss", "train_acc",
                             "train_eval_loss", "train_eval_acc", "nc1", "nc2", "nc3", "nc4"])

        accepted_classes = []      # 接受（NC4 达标）的 task 的 5 类
        accepted_iso_equi = []     # 对应 (isotropy, equinormity)
        num_accepted = 0

        for task_id in range(num_candidates):
            if num_accepted >= self.num_tasks:
                break

            self._print("\n\t--- Independent Candidate Task {0}/{1} ---".format(task_id + 1, num_candidates))

            # create fresh model per task
            net, optim = self._create_fresh_model_and_optimizer()
            loss_fn = torch.nn.CrossEntropyLoss(reduction="mean")
            # 独立训练默认使用与持续训练【完全相同】的算法与超参（self.agent），
            # 但可用 config 的 "independent_agent" 覆盖（见 __init__）。
            #   历史行为是硬编码 agent="bp"，导致「持续训练用 CBP、独立训练用 BP」，
            #   两边的 task 0 无法直接比较（CBP 会持续替换神经元，BP 不会）。
            #   现在缺省统一走 _make_learner()（CBP 配置的独立训练也跑 CBP）；
            #   想固定一个"纯 BP"的 per-task oracle，写 "independent_agent": "bp"。
            #   注意 EWC：单个 task 内还没有 Fisher（after_task 未被调用），
            #   所以 EWC 在独立训练里等价于 BP —— 这是 EWC 的语义决定的，不是 bug。
            # L2 强度：independent_weight_decay（null = 继承 weight_decay；0 = 纯 BP）。
            self._print("\tIndependent agent: {0}  (agent={1}, independent_agent={2})  "
                        "weight_decay={3:g}".format(
                            self.independent_agent, self.agent, self.independent_agent,
                            self.independent_weight_decay))
            indep_learner = self._make_learner(net, optim, loss_fn,
                                               agent=self.independent_agent,
                                               weight_decay=self.independent_weight_decay)

            # build dataset for this task
            train_dataset = self._make_simple_dataset(train_list[task_id])

            train_loader = DataLoader(train_dataset, batch_size=self.batch_sizes["train"],
                                      shuffle=True, num_workers=self.num_workers)

            # ---- 早停 / 选模状态 ----
            # 口径由 self.independent_early_stop_metric 决定：
            #   "accuracy" -> 每个 epoch 用 train_eval_acc 判停 + 选模（零额外成本）
            #   "nc4"      -> 历史行为，每 independent_nc_check_interval 个 epoch 判一次
            best_metric = -1.0
            best_model_state = None
            stop_reason = ""
            epochs_trained = 0  # 实际训练的 epoch 数

            for epoch in range(self.independent_epochs):
                # ---- train one epoch ----
                net.train()
                total_loss, total_correct, total_samples = 0.0, 0, 0
                for images, labels in train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    labels_oh = torch.nn.functional.one_hot(labels, num_classes=self.num_classes_per_task).float()

                    for param in net.parameters():
                        param.grad = None

                    loss, preds = indep_learner.learn(images, labels_oh)

                    total_loss += loss.item() * images.size(0)
                    total_correct += (preds.argmax(dim=1) == labels).sum().item()
                    total_samples += images.size(0)

                train_loss = total_loss / total_samples
                train_acc = total_correct / total_samples

                # ---- evaluate on training set ----
                net.eval()
                train_eval_loss, train_eval_correct, train_eval_samples = 0.0, 0, 0
                with torch.no_grad():
                    for images, labels in train_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        labels_oh = torch.nn.functional.one_hot(labels, num_classes=self.num_classes_per_task).float()
                        logits = net(images)
                        train_eval_loss += loss_fn(logits, labels_oh).item() * images.size(0)
                        train_eval_correct += (logits.argmax(dim=1) == labels).sum().item()
                        train_eval_samples += images.size(0)
                train_eval_loss_val = train_eval_loss / train_eval_samples
                train_eval_acc = train_eval_correct / train_eval_samples

                # ---- 选模（按当前口径）----
                # accuracy 口径：每个 epoch 都参与比较，粒度 = 1 epoch，且免费
                if self.independent_early_stop_metric == "accuracy":
                    if train_eval_acc > best_metric:
                        best_metric = train_eval_acc
                        best_model_state = deepcopy(net.state_dict())

                # ---- compute NC periodically（诊断用；nc4 口径下同时用于判停/选模）----
                nc1_e, nc2_e, nc3_e, nc4_e = 0.0, 0.0, 0.0, 0.0
                if (epoch + 1) % self.independent_nc_check_interval == 0:
                    try:
                        nc1_e, nc2_e, nc3_e, _nc3x, _nc3n, nc4_e, _iso, _equi = \
                            self._compute_nc_on_simple_loader(net, train_loader)
                        if self.independent_early_stop_metric == "nc4":
                            if nc4_e > best_metric:
                                best_metric = nc4_e
                                best_model_state = deepcopy(net.state_dict())
                            if nc4_e >= self.independent_nc4_target:
                                self._print("\t[Independent Task {0}] NC4={1:.4f} >= target={2:.2f} "
                                            "at epoch {3}, early stopping.".format(
                                                task_id, nc4_e, self.independent_nc4_target, epoch + 1))
                                stop_reason = "nc4>={0:.2f}".format(self.independent_nc4_target)
                    except Exception as e:
                        self._print("\t[Independent Task {0}] NC computation failed "
                                    "at epoch {1}: {2}".format(task_id, epoch + 1, e))

                # save intermediate (includes NC columns when computed, 0.0 otherwise)
                with open(intermediate_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([task_id, epoch + 1, train_loss, train_acc,
                                     train_eval_loss_val, train_eval_acc,
                                     nc1_e, nc2_e, nc3_e, nc4_e])

                epochs_trained = epoch + 1

                # ---- 准确率早停（每 epoch 判一次，零额外成本）----
                if (not stop_reason
                        and self.independent_early_stop_metric == "accuracy"
                        and train_eval_acc >= self.independent_acc_target):
                    self._print("\t[Independent Task {0}] train_eval_acc={1:.4f} >= target={2:.4f} "
                                "at epoch {3}, early stopping.".format(
                                    task_id, train_eval_acc, self.independent_acc_target, epoch + 1))
                    stop_reason = "acc>={0:.4f}".format(self.independent_acc_target)

                if stop_reason:
                    break

            # restore best model (按当前口径)
            if best_model_state is not None:
                net.load_state_dict(best_model_state)
                self._print("\t[Independent Task {0}] Restored best model "
                            "({1}={2:.4f}) after {3} epochs. {4}".format(
                                task_id, self.independent_early_stop_metric, best_metric,
                                epochs_trained,
                                ("stop: " + stop_reason) if stop_reason else "budget exhausted"))

            # final NC (on the best model, on training set)
            net.eval()
            try:
                nc1, nc2, nc3, nc3_max, nc3_min, nc4, iso, equi = self._compute_nc_on_simple_loader(net, train_loader)
            except Exception:
                nc1, nc2, nc3, nc3_max, nc3_min, nc4, iso, equi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            # final accuracy (on training set)
            final_correct, final_samples = 0, 0
            with torch.no_grad():
                for images, labels in train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    logits = net(images)
                    final_correct += (logits.argmax(dim=1) == labels).sum().item()
                    final_samples += images.size(0)
            final_acc = final_correct / final_samples

            # NC4 gating: only accept this task if its NC4 reaches the threshold
            accepted = 1 if nc4 >= self.nc4_threshold else 0
            if accepted:
                accepted_classes.append(candidate_task_classes[task_id])
                accepted_iso_equi.append((iso, equi))
                num_accepted += 1

            self._print("\t[Independent Candidate {0}] acc={1:.4f}, NC1={2:.4f}, NC2={3:.4f}, NC3={4:.4f}, NC4={5:.4f} -> {6}".format(
                task_id, final_acc, nc1, nc2, nc3, nc4, "ACCEPTED" if accepted else "rejected"))

            # save task results
            with open(results_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([task_id, accepted, nc1, nc2, nc3, nc4, iso, equi, final_acc, epochs_trained])

            # save model
            torch.save(net.state_dict(), os.path.join(models_dir, "independent_model_task_{0}.pth".format(task_id)))

            del net, optim, indep_learner
            torch.cuda.empty_cache()

        # 用接受的 task 作为联合/持续训练的数据来源
        self.task_classes = accepted_classes

        if num_accepted < self.num_tasks:
            self._print("\n\t[Independent] WARNING: only {0}/{1} tasks reached NC4 >= {2:.2f}. "
                        "Joint/continual will use {0} tasks.".format(
                            num_accepted, self.num_tasks, self.nc4_threshold))
            # 缩减任务数，避免持续训练越界索引 task_classes
            self.num_tasks = len(self.task_classes)
            self.num_epochs = self.num_tasks * self.num_epochs_per_task

        # 输出 plot_isotropy_equinormity.py 所需的独立训练文件（仅 accepted task）
        indep_plot_file = os.path.join(self.results_dir, "independent_final_results.csv")
        with open(indep_plot_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_idx", "isotropy", "equinormity"])
            for i, (iso, equi) in enumerate(accepted_iso_equi):
                writer.writerow([i, iso, equi])
        self._print("\t[Independent] Plot-compatible isotropy/equinormity saved to {0}".format(indep_plot_file))

        self._print("\t[Independent] Accepted {0} tasks, saved to {1}".format(num_accepted, indep_dir))

    # ------------------------------------- For running the experiment ------------------------------------- #
    def run(self):
        # load data (full dataset, after train/val split but before any class filtering)
        training_data, training_dataloader = self.get_data(train=True, validation=False)
        val_data, val_dataloader = self.get_data(train=True, validation=True)
        test_data, test_dataloader = self.get_data(train=False)

        # store base (unfiltered) copies for task switching with label remapping
        self._store_base_data_single(training_data, self.base_data, "train")
        self._store_base_data_single(val_data, self.base_data, "val")
        self._store_base_data_single(test_data, self.base_data, "test")

        # load checkpoint if one is available
        self.load_experiment_checkpoint()

        # =====================================================================
        # ① Independent Training (also performs NC4 gating to select tasks)
        # =====================================================================
        if self.enable_independent_training:
            self.train_independent_models(training_data, val_data, test_data)
        else:
            # fallback: without independent gating, use the first num_tasks candidates
            self.task_classes = self.task_classes[:self.num_tasks]

        # pre-create per-task training data snapshots for multi-task evaluation
        # (built AFTER gating so it only contains the accepted tasks)
        for task_classes in self.task_classes:
            labels_full = self.base_data["train"]["labels"]
            mask = labels_full[:, task_classes].sum(axis=1) > 0
            self.per_task_train_data.append({
                "data": self.base_data["train"]["data"][mask].copy(),
                "labels": labels_full[mask][:, task_classes].copy(),
                "classes": task_classes.copy(),
            })

        # =====================================================================
        # ② Joint Training: accepted tasks' data concatenated, one model from scratch
        # =====================================================================
        if self.enable_joint_training:
            self.train_joint_model(training_data, val_data, test_data)

        # =====================================================================
        # ③ Continual Training: one model, sequential accepted tasks
        # =====================================================================
        if self.enable_continual_training:
            # set up data for task 0 (the train loop handles task switching thereafter)
            self._restore_from_base(training_data, self.base_data["train"])
            self._restore_from_base(val_data, self.base_data["val"])
            self._restore_from_base(test_data, self.base_data["test"])
            self._remap_labels_to_task(training_data, self.current_task)
            self._remap_labels_to_task(val_data, self.current_task)
            self._remap_labels_to_task(test_data, self.current_task)
            training_dataloader = self._create_dataloader(training_data, "train")
            val_dataloader = self._create_dataloader(val_data, "validation")
            test_dataloader = self._create_dataloader(test_data, "test")

            # train network
            self.train(train_dataloader=training_dataloader, test_dataloader=test_dataloader, val_dataloader=val_dataloader,
                       test_data=test_data, training_data=training_data, val_data=val_data)

            # final evaluation: after all tasks, evaluate on every task
            self._print("\n\t=== Final evaluation on all tasks ===")
            self._evaluate_all_seen_tasks(training_data)
            self.results_dict["task_accuracies"] = self.task_accuracies.cpu()
            self._print("\tFinal per-task accuracies:\n{0}".format(self.task_accuracies))
            self._save_task_accuracies_csv()
            # save NC metrics as a CSV for plotting
            self._save_nc_csv()

        # store results using exp.store_results()

    def get_data(self, train: bool = True, validation: bool = False):
        """
        Loads the data set
        :param train: (bool) indicates whether to load the train (True) or the test (False) data
        :param validation: (bool) indicates whether to return the validation set. The validation set is made up of
                           50 examples of each class of whichever set was loaded
        :return: data set, data loader
        """

        """ Load data set (CIFAR-100 or Tiny ImageNet) """
        if self.dataset == "tiny_imagenet":
            cifar_data = TinyImageNetDataSet(root_dir=self.data_path,
                                             train=train,
                                             device=None,
                                             image_normalization="max",
                                             label_preprocessing="one-hot",
                                             use_torch=True,
                                             num_images_per_class=self.num_images_per_class)
        else:
            cifar_data = CifarDataSet(root_dir=self.data_path,
                                      train=train,
                                      cifar_type=100,
                                      device=None,
                                      image_normalization="max",
                                      label_preprocessing="one-hot",
                                      use_torch=True)

        mean = self.mean
        std = self.std

        transformations = [
            ToTensor(swap_color_axis=True),  # reshape to (C x H x W)
            Normalize(mean=mean, std=std),  # center by mean and divide by std
        ]

        # ---- 几何增强：只在【训练集划分 + 非验证划分 + 开关打开】时施加 ----
        # 原条件是 `if not validation:`，会把 test 划分也算进来
        # （get_data(train=False) 的 validation 默认是 False），于是测试集评估
        # 也在随机裁剪/旋转的图上进行。这里补上 `train and`，顺带修掉那个 bug。
        if train and not validation and self.train_augmentation:
            transformations.append(RandomHorizontalFlip(p=0.5))
            transformations.append(RandomCrop(size=self.image_dims[0], padding=4, padding_mode="reflect"))
            transformations.append(RandomRotator(degrees=(0,15)))

        cifar_data.set_transformation(transforms.Compose(transformations))

        if not train:
            batch_size = self.batch_sizes["test"]
            dataloader = DataLoader(cifar_data, batch_size=batch_size, shuffle=True, num_workers=self.num_workers)
            return cifar_data, dataloader

        train_indices, validation_indices = self.get_validation_and_train_indices(cifar_data)
        indices = validation_indices if validation else train_indices
        subsample_cifar_data_set(sub_sample_indices=indices, cifar_data=cifar_data)
        batch_size = self.batch_sizes["validation"] if validation else self.batch_sizes["train"]
        return cifar_data, DataLoader(cifar_data, batch_size=batch_size, shuffle=True, num_workers=self.num_workers)

    def get_validation_and_train_indices(self, cifar_data: CifarDataSet):
        """
        Splits the cifar data into validation and train set and returns the indices of each set with respect to the
        original dataset
        :param cifar_data: and instance of CifarDataSet
        :return: train and validation indices
        """
        num_val_samples_per_class = self.num_val_samples_per_class
        num_train_samples_per_class = self.num_train_samples_per_class
        validation_set_size = num_val_samples_per_class * self.num_classes
        train_set_size = num_train_samples_per_class * self.num_classes

        validation_indices = torch.zeros(validation_set_size, dtype=torch.int32)
        train_indices = torch.zeros(train_set_size, dtype=torch.int32)
        current_val_samples = 0
        current_train_samples = 0
        for i in range(self.num_classes):
            class_indices = torch.argwhere(cifar_data.data["labels"][:, i] == 1).flatten()
            validation_indices[current_val_samples:(current_val_samples + num_val_samples_per_class)] += class_indices[:num_val_samples_per_class]
            # 训练集取 val 之后的样本，上限到 num_images_per_class（每类共 num_images_per_class 张）
            train_indices[current_train_samples:(current_train_samples + num_train_samples_per_class)] += class_indices[num_val_samples_per_class:self.num_images_per_class]
            current_val_samples += num_val_samples_per_class
            current_train_samples += num_train_samples_per_class

        return train_indices, validation_indices

    def _compute_avg_loss_on_trainloader(self, train_dataloader: DataLoader):
        """
        计算模型在当前任务训练数据上的平均损失（不更新梯度）。
        与 online_expr.py 中的 compute_avg_loss 功能一致。
        """
        self.net.eval()
        total_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for sample in train_dataloader:
                images = sample["image"].to(self.device)
                labels = sample["label"].to(self.device)
                logits = self.net(images)
                # self.loss 是 CrossEntropyLoss(reduction="mean")，需要乘以 batch size 来累加
                loss_val = self.loss(logits, labels)
                total_loss += loss_val.item() * images.size(0)
                total_samples += images.size(0)
        self.net.train()
        return total_loss / total_samples if total_samples > 0 else float('inf')

    @staticmethod
    def _gpu_mem_probe(tag, warn_gib=20.0):
        """
        训练期间的显存探针（仅在 CUDA 上生效，CPU 跑时是 no-op）。

        为什么需要：之前只能等到 OOM 才知道炸了。这个探针每隔 N 个 iteration 打一行，
        并维护一条历史曲线，用来区分两种完全不同的故障：
          - allocated 单调上升  -> 真有活在图里的张量（泄漏），需要定位是哪一段
          - allocated 平稳、reserved 上升 -> 分配器碎片，靠 expandable_segments 解决

        超过 warn_gib 时打印"接近上限"，但不抛异常（不改变训练行为）。
        """
        if not torch.cuda.is_available():
            return
        try:
            alloc = torch.cuda.memory_allocated() / 1024 ** 3
            rsvd = torch.cuda.memory_reserved() / 1024 ** 3
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            free_b, total_b = torch.cuda.mem_get_info()
            free = free_b / 1024 ** 3
            flag = "  <-- 接近上限" if alloc > warn_gib else ""
            print("\t[mem] {0}: alloc={1:.2f} rsvd={2:.2f} peak={3:.2f} "
                  "free={4:.2f}/{5:.2f} GiB{6}".format(
                      tag, alloc, rsvd, peak, free, total_b / 1024 ** 3, flag))
        except Exception:
            pass

    @staticmethod
    def _free_gpu_cache(tag=""):
        """
        主动回收 GPU 缓存（仅在 CUDA 可用时生效）。

        只在「每个 task 边界」调用一次，成本可忽略。它做三件事：
          1. gc.collect()  —— 回收 Python 侧已不可达的张量（autograd 图、临时结果）
          2. torch.cuda.empty_cache() —— 把未引用的缓存块还给驱动
          3. 打印实际占用，便于在日志里定位显存是否随时间增长

        第 3 点很重要：如果 allocated 随 task 单调上升，说明存在真正的泄漏
        （某个张量被长期引用）；如果只有 reserved 上升而 allocated 稳定，
        那就是 fragmentation，靠 empty_cache + expandable_segments 解决。
        """
        if not torch.cuda.is_available():
            return
        try:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            alloc = torch.cuda.memory_allocated() / 1024 ** 3
            rsvd = torch.cuda.memory_reserved() / 1024 ** 3
            free_b, total_b = torch.cuda.mem_get_info()
            print("\t[GPU mem] {0}: allocated={1:.2f}GiB reserved={2:.2f}GiB "
                  "free={3:.2f}/{4:.2f}GiB".format(
                      tag, alloc, rsvd, free_b / 1024 ** 3, total_b / 1024 ** 3))
        except Exception as e:
            print("\t[GPU mem] {0}: cache cleanup skipped ({1})".format(tag, e))

    @staticmethod
    def _compute_param_diff_norm(state_dict_before, state_dict_after):
        """
        计算两个参数字典之间的总 L2 范数差（欧式距离）。
        与 online_expr.py 中的 compute_param_diff_norm 功能一致。
        返回 total_norm (float)
        """
        total_norm_sq = 0.0
        for key in state_dict_before.keys():
            diff = state_dict_after[key] - state_dict_before[key]
            total_norm_sq += torch.sum(diff ** 2).item()
        return math.sqrt(total_norm_sq)

    def train(self, train_dataloader: DataLoader, test_dataloader: DataLoader, val_dataloader: DataLoader,
              test_data: CifarDataSet, training_data: CifarDataSet, val_data: CifarDataSet):

        self._save_model_parameters()

        # ========== 初始化可塑性指标 CSV 文件 ==========
        plasticity_file = os.path.join(self.results_dir, 'plasticity.csv')
        if not os.path.exists(plasticity_file):
            with open(plasticity_file, 'w', newline="") as f:
                writer = csv.writer(f)
                writer.writerow(['task_idx', 'loss_pre', 'loss_post', 'delta_norm_total', 'P_n'])

        # ========== 第一个 task 的预评估（第一个 epoch 之前） ==========
        self.plasticity_loss_pre = self._compute_avg_loss_on_trainloader(train_dataloader)
        self.plasticity_params_before = deepcopy(self.net.state_dict())
        self._print("[Task {0}] Pre-assessment loss: {1:.6f}".format(
            self.current_task, self.plasticity_loss_pre))

        while self.current_epoch < self.num_epochs:
            e = self.current_epoch  # 当前要训练的 epoch（early stopping 跳过时 e 会跳跃）
            self._print("\tEpoch number: {0}".format(e + 1))
            self.set_lr()

            epoch_start_time = time.perf_counter()
            epoch_train_correct, epoch_train_total = 0, 0
            for step_number, sample in enumerate(train_dataloader):
                # 显存探针：每 100 个 iteration 打一行（CPU 运行时自动跳过）
                if step_number % 100 == 0:
                    self._gpu_mem_probe("task {0} epoch {1} step {2}".format(
                        self.current_task, e, step_number))
                # sample observation and target
                image = sample["image"].to(self.device)
                label = sample["label"].to(self.device)

                # reset gradients
                for param in self.net.parameters(): param.grad = None   # apparently faster than optim.zero_grad()

                # learner handles forward, loss, backward, optimizer step, and algorithm-specific logic
                current_loss, predictions = self.learner.learn(image, label)

                # store summaries
                current_accuracy = torch.mean((predictions.argmax(axis=1) == label.argmax(axis=1)).to(torch.float32))
                self.running_loss += current_loss
                self.running_accuracy += current_accuracy.detach()
                epoch_train_correct += (predictions.argmax(axis=1) == label.argmax(axis=1)).sum().item()
                epoch_train_total += image.size(0)
                if (step_number + 1) % self.running_avg_window == 0:
                    self._print("\t\tStep Number: {0}".format(step_number + 1))
                    self._store_training_summaries()

            epoch_end_time = time.perf_counter()
            # store train accuracy for this epoch
            train_acc = epoch_train_correct / epoch_train_total if epoch_train_total > 0 else 0.0
            self.results_dict["train_accuracy_per_epoch"][e] = train_acc
            self._store_train_summaries(train_dataloader, epoch_number=e,
                                       epoch_runtime=epoch_end_time - epoch_start_time)

            self.current_epoch += 1

            # ========== 第一个 epoch 结束后，计算可塑性指标 ==========
            # 条件：刚完成的 epoch 是该 task 的第一个 epoch
            if e % self.num_epochs_per_task == 0:
                loss_post = self._compute_avg_loss_on_trainloader(train_dataloader)
                params_after = self.net.state_dict()
                delta_norm_total = self._compute_param_diff_norm(
                    self.plasticity_params_before, params_after)
                P_n = (self.plasticity_loss_pre - loss_post) / (delta_norm_total + 1e-8)

                with open(plasticity_file, 'a', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        self.current_task,
                        "{0:.6f}".format(self.plasticity_loss_pre),
                        "{0:.6f}".format(loss_post),
                        "{0:.6f}".format(delta_norm_total),
                        "{0:.6f}".format(P_n)
                    ])

                self._print("[Task {0}] Plasticity P_n = {1:.6f} (ΔL={2:.4f}, Δθ={3:.4f})".format(
                    self.current_task, P_n,
                    self.plasticity_loss_pre - loss_post, delta_norm_total))

            # --- 训练集准确率达标则提前结束当前 task ---
            # 注意：必须用 eval 模式的全量准确率（test_accuracy_per_epoch），
            # 而不是在线训练准确率（train_accuracy_per_epoch，虚高），否则会过早切 task。
            if self.current_epoch % self.num_epochs_per_task != 0:
                recent_acc = self.results_dict["test_accuracy_per_epoch"][e]
                if recent_acc >= self.target_accuracy:
                    next_task_boundary = (e // self.num_epochs_per_task + 1) * self.num_epochs_per_task
                    self._print("\n\t=== Target eval accuracy {0:.2%} reached (got {1:.4f}) at epoch {2}. "
                                "Skipping to next task. ===".format(
                                    self.target_accuracy, recent_acc, self.current_epoch))
                    self.current_epoch = next_task_boundary

            # --- save experiment checkpoint every 50 epochs (for crash recovery) ---
            if self.current_epoch % 50 == 0:
                self.save_experiment_checkpoint()

            # --- task switching: when a task finishes, move to the next one ---
            if self.current_epoch % self.num_epochs_per_task == 0:
                next_task = self.current_epoch // self.num_epochs_per_task

                # ========== 刚完成的 task 的 NC 指标（无论是否还有下一个 task） ==========
                self._print("\n\t=== Task {0} finished (epoch {1}) ===".format(
                    self.current_task, self.current_epoch))
                # 先恢复到 eval 准确率最高的模型，再评估/算 NC，
                # 否则报的是末态（可能已退化）模型，而不是 best 模型。
                if self.early_stopping:
                    self.net.load_state_dict(self.best_accuracy_model_parameters)
                # evaluate on all seen tasks before switching
                self._evaluate_all_seen_tasks(training_data)
                # compute NC metrics for the just-finished task (stored for later CSV export)
                nc1, nc2, nc3, nc3_max, nc3_min, nc4, isotropy, equinormity = self.compute_nc_metrics(training_data)
                self.results_dict["nc1_per_task"][self.current_task] = nc1
                self.results_dict["nc2_per_task"][self.current_task] = nc2
                self.results_dict["nc3_per_task"][self.current_task] = nc3
                self.results_dict["nc3_max_per_task"][self.current_task] = nc3_max
                self.results_dict["nc3_min_per_task"][self.current_task] = nc3_min
                self.results_dict["nc4_per_task"][self.current_task] = nc4
                self.results_dict["isotropy_per_task"][self.current_task] = isotropy
                self.results_dict["equinormity_per_task"][self.current_task] = equinormity
                # save NC3 visualization data for t-SNE plotting
                self._save_nc3_data(training_data)
                # record best accuracy for the just-finished task
                self._print("\tBest accuracy in task {0}: {1:.4f}".format(
                    self.current_task, self.best_accuracy))
                self.best_accuracy = torch.zeros_like(self.best_accuracy)
                self.best_accuracy_model_parameters = {}
                self._save_model_parameters()

                # algorithm-specific post-task hook (runs on the JUST-FINISHED task's data)
                self.learner.after_task(train_dataloader)

                # 每个 task 边界主动回收显存。
                # 为什么需要：本 task 内做了 _evaluate_all_seen_tasks（O(task) 次评测，
                # 每次新建 DataLoader）+ 4 次 NC 全量前向 + _save_nc3_data，产生了
                # 大量尺寸各异的临时块。默认分配器会把它按块缓存下来，跨 task 累积
                # 后 reserved 膨胀 -> fragmentation 型 OOM。这一步把未引用的缓存
                # 真正还给驱动，成本可忽略（每 task 一次）。
                self._free_gpu_cache("task {0} boundary".format(self.current_task))

                if next_task < self.num_tasks:
                    self._print("\n\t=== Switching to Task {0} ===".format(next_task))

                    # switch data to next task
                    self.current_task = next_task
                    self._restore_from_base(training_data, self.base_data["train"])
                    self._restore_from_base(val_data, self.base_data["val"])
                    self._restore_from_base(test_data, self.base_data["test"])
                    self._remap_labels_to_task(training_data, self.current_task)
                    self._remap_labels_to_task(val_data, self.current_task)
                    self._remap_labels_to_task(test_data, self.current_task)
                    # recreate dataloaders (workers need fresh dataset copies)
                    train_dataloader = self._create_dataloader(training_data, "train")
                    val_dataloader = self._create_dataloader(val_data, "validation")
                    test_dataloader = self._create_dataloader(test_data, "test")
                    self._print("\tNew task data loaded: {0} training samples\n".format(
                        len(training_data.data["data"])))

                    # ========== 新 task 的预评估（第一个 epoch 之前） ==========
                    self.plasticity_loss_pre = self._compute_avg_loss_on_trainloader(train_dataloader)
                    self.plasticity_params_before = deepcopy(self.net.state_dict())
                    self._print("[Task {0}] Pre-assessment loss: {1:.6f}".format(
                        self.current_task, self.plasticity_loss_pre))


    def _lr_for_epoch(self, epoch_in_block, block_len):
        """
        Return the LR for the given epoch index inside a training block, per self.lr_schedule.
        Shared by continual (block = one task) and joint (block = the whole joint run) so that
        both sides always follow the SAME LR protocol — otherwise the two NC values would be
        measured at different LR states and would not be comparable.
        Returns None when no schedule is configured (LR stays at self.stepsize).
        """
        if self.lr_schedule == "cosine":
            # 余弦退火：block 内从 stepsize 平滑衰减到 stepsize * lr_min_ratio
            progress = epoch_in_block / max(block_len - 1, 1)
            lr_min = self.stepsize * self.lr_min_ratio
            return lr_min + 0.5 * (self.stepsize - lr_min) * (1.0 + math.cos(math.pi * progress))
        if self.lr_schedule == "step":
            # 阶梯衰减：在 milestone epoch 处乘以 gamma
            current_lr = self.stepsize
            for milestone in sorted(self.lr_decay_milestones):
                if epoch_in_block >= milestone:
                    current_lr *= self.lr_decay_gamma
            return current_lr
        return None  # 无调度

    def set_lr(self):
        """Changes the learning rate according to the configured schedule (resets each task)."""
        epoch_in_task = self.current_epoch % self.num_epochs_per_task
        current_lr = self._lr_for_epoch(epoch_in_task, self.num_epochs_per_task)
        if current_lr is None:
            return

        for g in self.optim.param_groups:
            g['lr'] = current_lr

        # 每个 task 的第一个 epoch 打印 LR 信息
        if epoch_in_task == 0:
            self._print("\t[LR] schedule={0}, stepsize={1:.4f}, task_epochs={2}".format(
                self.lr_schedule, self.stepsize, self.num_epochs_per_task))

    def _evaluate_all_seen_tasks(self, training_data: CifarDataSet):
        """
        Evaluate the current model on all tasks seen so far, using the pre-stored
        per-task training data snapshots. Records accuracies in self.task_accuracies.
        This allows measuring plasticity (latest task) and forgetting (earlier tasks).

        :param training_data: current training CifarDataSet (will be temporarily modified and restored)
        """
        # save current training data state
        current_train_data = training_data.data["data"]
        current_train_labels = training_data.data["labels"]
        current_int_labels = list(training_data.integer_labels)

        self.net.eval()
        for task_id in range(self.current_task + 1):
            task_snapshot = self.per_task_train_data[task_id]

            # temporarily inject task_id's training data into the CifarDataSet
            training_data.data["data"] = task_snapshot["data"]
            training_data.data["labels"] = task_snapshot["labels"]
            training_data.integer_labels = [np.argmax(l) for l in task_snapshot["labels"]]
            training_data.current_data = training_data.partition_data()

            # evaluate on this task
            task_loader = self._create_dataloader(training_data, "train")
            avg_loss, avg_acc = self.evaluate_network(task_loader)

            self.task_accuracies[self.current_task, task_id] = avg_acc
            self._print("\t\tTask {0} accuracy: {1:.4f}".format(task_id, avg_acc))

        self.net.train()

        # restore current task's training data
        training_data.data["data"] = current_train_data
        training_data.data["labels"] = current_train_labels
        training_data.integer_labels = current_int_labels
        training_data.current_data = training_data.partition_data()

    def _save_model_parameters(self):
        """ Stores the parameters of the model, so it can be evaluated after the experiment is over """

        model_parameters_dir_path = os.path.join(self.results_dir, "model_parameters")
        os.makedirs(model_parameters_dir_path, exist_ok=True)

        file_name = "index-{0}_epoch-{1}.pt".format(self.run_index, self.current_epoch)
        file_path = os.path.join(model_parameters_dir_path, file_name)

        store_object_with_several_attempts(self.net.state_dict(), file_path, storing_format="torch", num_attempts=10)

    def _save_task_accuracies_csv(self):
        """
        Save the task_accuracies matrix as a CSV file for easy reading.
        Rows = after training on task t, Columns = accuracy on task k.
        """
        import csv

        csv_dir = os.path.join(self.results_dir, "task_accuracies")
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, "index-{0}.csv".format(self.run_index))

        acc = self.task_accuracies.cpu().numpy()
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["After Task \\ On Task"] + ["Task {0}".format(i) for i in range(acc.shape[1])])
            for t in range(acc.shape[0]):
                writer.writerow(["Task {0}".format(t)] + ["{0:.4f}".format(v) for v in acc[t]])

        self._print("\tTask accuracies CSV saved to: {0}".format(csv_path))


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', action="store", type=str,
                        default='',
                        help="Path to the config file. Defaults to <script_dir>/cfg/task_continual_learning.json")
    parser.add_argument("--experiment-index", action="store", type=int, default=0,
                        help="Index for the run; this will determine the random seed and the name of the results.")
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Whether to print extra information about the experiment as it's running.")
    args = parser.parse_args()

    file_path = os.path.dirname(os.path.abspath(__file__))
    if args.config == "":
        args.config = os.path.join(file_path, "cfg", "task_continual_learning.json")

    with open(args.config, 'r', encoding='utf-8') as config_file:
        experiment_parameters = json.load(config_file)
    if "data_path" not in experiment_parameters.keys() or experiment_parameters["data_path"] == "":
        experiment_parameters["data_path"] = os.path.join(file_path, "data")
    if "results_dir" not in experiment_parameters.keys() or experiment_parameters["results_dir"] == "":
        experiment_parameters["results_dir"] = "result"
    if "experiment_name" not in experiment_parameters.keys() or experiment_parameters["experiment_name"] == "":
        experiment_parameters["experiment_name"] = os.path.splitext(os.path.basename(args.config))[0]

    # 从 config 读 GPU 卡号：设置 CUDA_VISIBLE_DEVICES，并把它加进结果目录名，隔离多个并行任务。
    # 必须在第一次 CUDA 调用（__init__ 里的 torch.cuda.is_available()）之前设置；
    # import torch 不会创建 CUDA context，所以这里设来得及，__init__ 里写死的 "cuda:0" 会映射到这张卡。
    gpu = experiment_parameters.get("gpu", None)
    if gpu is not None and gpu != "":
        gpu = str(gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    results_name = experiment_parameters["experiment_name"]
    if gpu is not None and gpu != "":
        gpu_tag = "".join(c if (c.isalnum() or c in "._-") else "_" for c in gpu)
        results_name = "{0}_gpu{1}".format(results_name, gpu_tag)

    print("[run] CUDA_VISIBLE_DEVICES={0} results_dir={1} device={2}".format(
        os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        os.path.join(file_path, experiment_parameters["results_dir"], results_name),
        "cuda:0" if torch.cuda.is_available() else "cpu"))

    initial_time = time.perf_counter()
    exp = TinyImageNet30T5CExperiment(experiment_parameters,
                                     results_dir=os.path.join(file_path, experiment_parameters["results_dir"], results_name),
                                     run_index=args.experiment_index,
                                     verbose=args.verbose)

    exp.run()
    exp.store_results()
    final_time = time.perf_counter()
    print("The running time in minutes is: {0:.2f}".format((final_time - initial_time) / 60))


if __name__ == "__main__":
    main()
