"""
PredKD —— 用「函数空间（logits）约束」替代「参数空间约束」的持续学习算法块。

===========================================================================
为什么需要它（本项目实测的动机）
===========================================================================
本仓库原先的 EWC 用 (lambda/2)·Σ ω·(θ−θ*)² 保护旧任务。在被测的
Tiny-ImageNet 5+5、共享 5 类头设置上，实测结论是**惩罚的对象错了**：

  * 换掉分类头、保留新骨干：旧任务准确率 0.9855 → 0.9755（只掉 1%）
    => 遗忘不是"头被覆盖"。
  * 换掉骨干、保留旧头：旧任务准确率 0.9855 → 0.3410（崩）
    => 遗忘几乎全在骨干（layer4 相对漂移 86.5%）。
  * 冻结最终骨干、重新解一次**同形状**的 5 类头：joint 0.508 → 0.615
    => 信息还在，只是读出层对不上新特征。
  * **决定性证据**：骨干参数漂移量级相同（31.2% vs 32.1%）时，
    无约束的旧任务保留率是 0.1515，加 logit 蒸馏后是 0.8645。
    => ‖Δθ‖ 根本不是决定遗忘的量。

所以本模块约束的是 **输入→输出这个映射**，不是权重本身：
网络可以自由重新参数化（特征可以旋转、尺度可以变），
只要它在**新任务的输入**上给出的 logits 仍然与旧模型一致。

===========================================================================
算法（逐步）
===========================================================================
对每个 task t = 1..T：
  1. 学完 task t-1 后（本类的 after_task 钩子）：
         teacher ← copy.deepcopy(net).eval()，冻结全部参数
         （teacher = θ_{t-1}，正是本项目每个 task 边界都会存的 checkpoint）
  2. 训练 task t 的每个 batch (x, y)：
         z      = net(x)                       # 学生
         z_t    = teacher(x)                   # 教师，no_grad，同一批（含同样的数据增强）
         L_ce   = CE(z, y)                     # 原任务损失（soft-label 或 sigmoid BCE）
         L_kd   = T² · KL( log_softmax(z/T) ‖ softmax(z_t/T) )
         loss   = L_ce + kd_alpha · L_kd  (+ λ·EWC penalty，可选)
         backward → clip_grad_norm_ → optim.step() → 解耦 weight decay
  3. 到下一个 task 边界时 teacher 被更新为 θ_t。

task 0 没有 teacher，L_kd 项自动跳过（等价于纯 BP）。

---------------------------------------------------------------------------
关于温度（与 LwF 原文的等价性）
---------------------------------------------------------------------------
LwF 原文 Eq.4 写的是对**概率**做 y'=(y)^{1/T}/Σ(y)^{1/T}，再算交叉熵 H(y', ŷ')。
因为 softmax(z/T) = (e^z)^{1/T} / Σ(e^z)^{1/T}，二者完全等价；而
−H(y',ŷ') = KL(y'‖ŷ') + H(y')，末项对 θ 是常数，所以**对 logits 做 KL 与 LwF 的
交叉熵梯度相同**。乘 T² 只是把梯度量级拉回（Hinton 的约定）；T 固定时该常数
会被 kd_alpha 吸收。

===========================================================================
超参（本仓库数据上的实测建议值）
===========================================================================
kd_alpha : "旧答案必须保留多少"的配重。实测（2 task，100 epoch，3 seeds）
           0.0  → T0 0.15 / T1 1.00
           0.3  → T0 0.65 / T1 0.98    joint 0.8185
           0.5  → T0 0.78 / T1 0.89    joint 0.8195  ← 推荐起点
           0.7  → T0 0.83 / T1 0.67    joint 0.7508
           1.0  → T0 0.86 / T1 0.47    joint 0.6678
           ≥3.0 → 新任务学不动，且可能发散
kd_temp  : 2.0（LwF 原文网格搜索的结果）。
kd_bce   : False = softmax 交叉熵；True = sigmoid BCE。Smith et al. (CVPRW 2023)
           指出无 replay 时 softmax 会系统性压低旧类 logits，改用 BCE 能显著缓解；
           这是本模块留出的第一个可试增量。
kd_ewc_lambda>0 : 额外叠加 EWC 惩罚。**实测在本项目上叠加更差**
           （λ=1 + α=0.5 → joint 0.638，而纯蒸馏 0.833），默认关闭；
           留出这个开关只为复现"PredKD+EWC"这条文献对照。

===========================================================================
与其他损失的语义差别（免责声明）
===========================================================================
LwF / Smith 的实验里分类头是**逐 task 扩增**的，蒸馏只作用于旧类那几列。
本仓库 `num_classes=5` + 每 task 标签重映射到 0–4，头是**同一个对象**，
所以这里蒸馏全部 5 列 —— 这正是"保住旧读出"该做的事（旧任务依赖的就是这 5 列），
但冲突比 LwF 更尖锐，因此 kd_alpha 的可用区间比 LwF 的 λ_o=1 更靠下（0.3–0.5）。

===========================================================================
参考文献
===========================================================================
Li & Hoiem, Learning without Forgetting, ECCV 2016 / TPAMI 2018.
    arXiv:1606.09282           （算法流程 Fig.3、温度 Eq.4、λ_o 权衡曲线）
Smith et al., A Closer Look at Rehearsal-Free Continual Learning, CVPRW 2023.
    arXiv:2203.17269           （ResNet-18/CIFAR-100 上 PredKD vs EWC vs FeatKD，
                                以及 sigmoid BCE 的作用）
Hinton et al., Distilling the Knowledge in a Neural Network, 2015.
    arXiv:1503.02531           （温度 + T² 的出处）
"""

import copy

import torch
import torch.nn.functional as F
from torch import Tensor


class PredKDLearner:
    """预测空间（logits）蒸馏 + 可选的 EWC。

    接口与 `lop.TinyImageNet_30T5C.learners.BaseResNetLearner` 一致：
        learn(images, labels) -> (task_loss, predictions)
        after_task(dataloader)
        get_state() / load_state(state)

    刻意**不**继承 BaseResNetLearner，也不从 learners.py 导入任何东西：
    这样本文件是一个自包含的算法块，既可以由 run_experiment_predkd.py
    在运行时注册，也可以在需要时把整个类原样粘进 learners.py。

    :param net:      正在训练的 ResNet
    :param optim:    SGD（weight_decay 必须为 0，衰减由本类按解耦方式施加）
    :param loss_fn:  主损失（CrossEntropyLoss(reduction="mean")）；kd_bce=True 时忽略
    :param device:   torch.device
    :param kd_alpha: 蒸馏项权重；0 = 关闭蒸馏（退化为 BP，除非开了 kd_ewc_lambda）
    :param kd_temp:  蒸馏温度 T
    :param kd_bce:   True = 用 sigmoid BCE 作主损失（Smith et al. 的做法）
    :param kd_grad_clip_norm: 对总梯度做 clip_grad_norm_ 的阈值；0 = 关闭
    :param weight_decay: 解耦 weight decay 系数（只作用于 ndim>1 的参数）
    :param kd_ewc_lambda: >0 时额外叠加 EWC（默认 0，实测叠加更差）
    :param kd_teacher: 'every_task'（默认，每个 task 边界更新 teacher）或 'never'
    """

    def __init__(self, net, optim, loss_fn, device,
                 kd_alpha: float = 0.5,
                 kd_temp: float = 2.0,
                 kd_bce: bool = False,
                 kd_grad_clip_norm: float = 100.0,
                 weight_decay: float = 0.0,
                 kd_teacher: str = "every_task",
                 # ---- 可选：叠加 EWC（默认关闭）----
                 kd_ewc_lambda: float = 0.0,
                 kd_ewc_head_lambda: float = None,
                 kd_ewc_fisher_sample_size: int = 500,
                 kd_ewc_gamma: float = 0.93,
                 kd_ewc_fisher_normalize: bool = True,
                 kd_ewc_fisher_norm_scope: str = "group",
                 kd_ewc_penalty_reduction: str = "sum",
                 kd_ewc_fisher_sample_mode: str = "exact",
                 kd_ewc_fisher_clip_max: float = 0.01):
        self.net = net
        self.optim = optim
        self.loss_fn = loss_fn
        self.device = device

        self.kd_alpha = float(kd_alpha)
        self.kd_temp = float(kd_temp)
        self.kd_bce = bool(kd_bce)
        self.grad_clip_norm = float(kd_grad_clip_norm)
        self.weight_decay = float(weight_decay)
        self.teacher_mode = str(kd_teacher)

        if self.kd_temp <= 0:
            raise ValueError("kd_temp must be > 0, got {0}".format(self.kd_temp))
        if self.kd_alpha < 0:
            raise ValueError("kd_alpha must be >= 0, got {0}".format(self.kd_alpha))

        # teacher 在第一次 after_task 之后才存在；task 0 期间为 None
        self.teacher = None
        self._tasks_finished = 0

        # ---- 可选 EWC 分支 ----
        self.ewc = None
        self.kd_ewc_lambda = float(kd_ewc_lambda)
        if self.kd_ewc_lambda > 0:
            from lop.algos.resnet_ewc import ResNetEWC
            self.ewc = ResNetEWC(
                net=net, device=device,
                ewc_lambda=self.kd_ewc_lambda,
                fisher_sample_size=kd_ewc_fisher_sample_size,
                gamma=kd_ewc_gamma,
                fisher_clip_max=kd_ewc_fisher_clip_max,
                exclude_prefixes=[],
                fisher_normalize=kd_ewc_fisher_normalize,
                fisher_norm_scope=kd_ewc_fisher_norm_scope,
                penalty_reduction=kd_ewc_penalty_reduction,
                fisher_sample_mode=kd_ewc_fisher_sample_mode,
                head_lambda=kd_ewc_head_lambda,
            )

        self._print_config()

    # ------------------------------------------------------------------ #
    def _print_config(self):
        print("\n[PredKDLearner] 预测空间蒸馏（logit distillation）")
        print("     kd_alpha={0:g}  kd_temp={1:g}  kd_bce={2}  grad_clip={3:g}  "
              "weight_decay={4:g}  teacher={5}".format(
                  self.kd_alpha, self.kd_temp, self.kd_bce, self.grad_clip_norm,
                  self.weight_decay, self.teacher_mode))
        if self.kd_ewc_lambda > 0:
            print("     (+) 叠加 EWC: kd_ewc_lambda={0:g}（注意：实测叠加比纯蒸馏更差）".format(
                self.kd_ewc_lambda))
        else:
            print("     (+) 不叠加 EWC（推荐）")
        print("     task 0 没有 teacher，等价于纯 BP；之后每个 task 边界更新 teacher。\n")

    # ------------------------------------------------------------------ #
    def _task_loss(self, predictions: Tensor, labels: Tensor) -> Tensor:
        """主损失。kd_bce=True 时用 sigmoid BCE（Smith et al. 的做法）。"""
        if self.kd_bce:
            return F.binary_cross_entropy_with_logits(predictions, labels.float())
        return self.loss_fn(predictions, labels)

    def _kd_loss(self, logits: Tensor, teacher_logits: Tensor) -> Tensor:
        """T²·KL( softmax(z/T) ‖ softmax(z_t/T) )，与 LwF 的 Eq.4 梯度等价。"""
        t = self.kd_temp
        return F.kl_div(
            F.log_softmax(logits / t, dim=1),
            F.softmax(teacher_logits / t, dim=1),
            reduction="batchmean",
        ) * (t * t)

    # ------------------------------------------------------------------ #
    def learn(self, images: Tensor, labels: Tensor):
        """一步训练：前向 → 主损失 + 蒸馏(+EWC) → 反传 → 裁剪 → 更新。

        :return: (task_loss, predictions) —— 两者都 detached。
                 **返回的是主损失（不含蒸馏与 EWC）**，理由与 EWCLearner 相同：
                 蒸馏/potential penalty 的数值随漂移变化，不应污染训练 loss 曲线。
        """
        predictions = self.net.forward(images)
        task_loss = self._task_loss(predictions, labels)
        total_loss = task_loss

        # 蒸馏：只在有 teacher 且权重非零时生效
        if self.kd_alpha > 0.0 and self.teacher is not None:
            with torch.no_grad():
                teacher_logits = self.teacher(images)
            total_loss = total_loss + self.kd_alpha * self._kd_loss(predictions, teacher_logits)

        # 可选 EWC
        if self.ewc is not None:
            total_loss = total_loss + self.ewc.penalty()

        total_loss.backward()

        # 与 EWCLearner 一致：对**总**梯度裁剪（CE 与蒸馏/EWC 两支一起）
        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=self.grad_clip_norm)

        self.optim.step()
        self._apply_decoupled_weight_decay()

        return task_loss.detach().clone(), predictions.detach()

    # ------------------------------------------------------------------ #
    def after_task(self, dataloader=None):
        """task 结束时调用：把当前网络冻结成下个 task 的 teacher。

        调用时机（experiment 保证）：在本 task 的全部训练 + 评测 + 存 checkpoint
        之后、切换到下一个 task 之前。所以快照正好是 θ_t，也就是本项目
        `model_parameters/index-0_epoch-*.pt` 里的那个模型。

        :param dataloader: 刚结束的 task 的 dataloader（EWC 估 Fisher 用；蒸馏不需要）
        """
        # EWC 分支必须在 deepcopy 之前/之后都一样（anchor 取的是当前参数）
        if self.ewc is not None and dataloader is not None:
            self.ewc.after_task(dataloader, self.loss_fn)

        self._tasks_finished += 1
        if self.teacher_mode != "every_task":
            return

        self.teacher = copy.deepcopy(self.net)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        print("[PredKDLearner] teacher 已更新为 task {0} 结束时的权重"
              "（{1} 参数，已冻结）".format(
                  self._tasks_finished - 1,
                  format(sum(p.numel() for p in self.teacher.parameters()), ",")))

    # ------------------------------------------------------------------ #
    def _apply_decoupled_weight_decay(self):
        """解耦 weight decay（AdamW 语义），与 BaseResNetLearner 完全一致。

        为什么解耦：把 (λ/2)‖θ‖² 写进 loss 时衰减项会先进动量缓冲，
        稳态被放大 1/(1-momentum)=10 倍；解耦后每步精确收缩 lr*wd。
        只衰减 ndim>1 的参数（卷积/全连接权重），BN 的 γ/β 与 bias 不衰减。
        """
        if self.weight_decay <= 0:
            return
        lr = self.optim.param_groups[0]["lr"]
        if lr == 0:
            return
        factor = 1.0 - lr * self.weight_decay
        with torch.no_grad():
            for p in self.net.parameters():
                if p.ndim > 1:
                    p.mul_(factor)

    # ------------------------------------------------------------------ #
    def get_state(self) -> dict:
        """序列化（写进 experiment checkpoint）。teacher 只存 state_dict。"""
        return {
            "kd_teacher": (None if self.teacher is None else self.teacher.state_dict()),
            "tasks_finished": self._tasks_finished,
            "hparams": {
                "kd_alpha": self.kd_alpha,
                "kd_temp": self.kd_temp,
                "kd_bce": self.kd_bce,
                "kd_grad_clip_norm": self.grad_clip_norm,
                "weight_decay": self.weight_decay,
                "kd_ewc_lambda": self.kd_ewc_lambda,
            },
            "ewc": (None if self.ewc is None else self.ewc.get_state()),
        }

    def load_state(self, state: dict):
        """从 experiment checkpoint 恢复（断点续跑）。"""
        if not state:
            return
        if "tasks_finished" in state:
            self._tasks_finished = state["tasks_finished"]
        kd_teacher = state.get("kd_teacher", None)
        if kd_teacher is not None:
            # 用当前网络的结构重建 teacher，再灌入权重（形状必然一致）
            self.teacher = copy.deepcopy(self.net)
            self.teacher.load_state_dict(kd_teacher)
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            print("[PredKDLearner] 已从 checkpoint 恢复 teacher")
        if self.ewc is not None and state.get("ewc") is not None:
            self.ewc.load_state(state["ewc"])
