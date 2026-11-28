"""
Unified Learner classes for the ResNet continual learning experiment.

Each Learner encapsulates a specific algorithm's forward/backward/update logic,
exposing a clean `learn(images, labels)` interface to the training loop.

Supported algorithms:
    - bp  : standard SGD backpropagation
    - cbp : Continual Backprop (neuron generate-and-test)
    - ewc : Elastic Weight Consolidation (Fisher regularization)

To add a new algorithm:
    1. Subclass BaseResNetLearner (or an existing Learner)
    2. Implement learn(images, labels) → (loss, predictions)
    3. Optionally override after_task(dataloader) for post-task hooks
    4. Add the Learner to the agent_map in the experiment class
"""

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from lop.algos.res_gnt import ResGnT
from lop.algos.resnet_ewc import ResNetEWC


class BaseResNetLearner:
    """
    Base class for all ResNet learners.

    :param net: ResNet model
    :param optim: torch optimizer (SGD)
    :param loss_fn: loss function (e.g. CrossEntropyLoss)
    :param device: torch device
    :param weight_decay: 解耦 weight decay 系数；优化器自身的 weight_decay 必须为 0，
                         衰减由 _apply_decoupled_weight_decay 在 step 之后显式施加。
    """

    def __init__(self, net: torch.nn.Module, optim: torch.optim.Optimizer,
                 loss_fn, device: torch.device, weight_decay: float = 0.0):
        self.net = net
        self.optim = optim
        self.loss_fn = loss_fn
        self.device = device
        self.weight_decay = weight_decay

    # ------------------------------------------------------------------ #
    def _apply_decoupled_weight_decay(self):
        """
        解耦 weight decay（AdamW 语义）：在 optim.step() 之后把参数按 (1 - lr * wd) 收缩。

        为什么要解耦：
          把 (λ/2)‖θ‖² 写进 loss（= 优化器的 weight_decay）时，衰减项会先进入动量缓冲，
          稳态被放大 1/(1-momentum) 倍；本项目 momentum=0.9 即 10 倍，实际正则强度远大于
          名义值。解耦后每步精确收缩 lr*wd，没有放大。
          两者固定点相同（∇CE + wd*θ = 0），所以 λ 在目标函数中的语义不变。

        只衰减 ndim > 1 的参数（卷积/全连接权重）：BN 的 γ/β 与所有 bias 不衰减，
        这是标准 ResNet 配方的做法（BN 网络对权重尺度不敏感，衰减 γ/β 只会缩小
        各层输出尺度、间接压低有效学习率）。
        """
        if self.weight_decay <= 0:
            return
        lr = self.optim.param_groups[0]["lr"]   # set_lr() 会改它，不能缓存
        if lr == 0:
            return
        factor = 1.0 - lr * self.weight_decay
        with torch.no_grad():
            for p in self.net.parameters():
                if p.ndim > 1:
                    p.mul_(factor)

    # ------------------------------------------------------------------ #
    def learn(self, images: Tensor, labels: Tensor):
        """
        Execute one training step: forward, loss, backward, update.

        Subclasses MUST override this method.

        :param images: batch of images (B, 3, H, W)
        :param labels: batch of labels (B, num_classes) one-hot
        :return: (loss, predictions) — both detached
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    def after_task(self, dataloader: DataLoader):
        """
        Post-task hook. Called after a task's training is complete.
        Override in subclasses that need task-level bookkeeping (e.g. EWC).

        :param dataloader: DataLoader for the just-finished task
        """
        pass

    # ------------------------------------------------------------------ #
    def get_state(self) -> dict:
        """Return serializable state for checkpointing."""
        return {}

    # ------------------------------------------------------------------ #
    def load_state(self, state: dict):
        """Restore learner state from checkpoint."""
        pass


# ====================================================================== #
class BPLearner(BaseResNetLearner):
    """Standard SGD backpropagation."""

    def learn(self, images: Tensor, labels: Tensor):
        predictions = self.net.forward(images)
        loss = self.loss_fn(predictions, labels)
        loss.backward()
        self.optim.step()
        self._apply_decoupled_weight_decay()
        return loss.detach().clone(), predictions.detach()


# ====================================================================== #
class CBPLearner(BaseResNetLearner):
    """
    Continual Backprop: after each gradient step, low-utility neurons are
    replaced via the Generate-and-Test algorithm (ResGnT).
    """

    def __init__(self, net, optim, loss_fn, device,
                 hidden_activation: str = "relu",
                 replacement_rate: float = 1e-4,
                 decay_rate: float = 0.99,
                 util_type: str = "weight",
                 maturity_threshold: int = 100,
                 reset_optim_state: bool = False,
                 weight_decay: float = 0.0):
        super().__init__(net, optim, loss_fn, device, weight_decay=weight_decay)
        self.resgnt = ResGnT(
            net=net,
            hidden_activation=hidden_activation,
            replacement_rate=replacement_rate,
            decay_rate=decay_rate,
            util_type=util_type,
            maturity_threshold=maturity_threshold,
            device=device,
        )
        self.reset_optim_state = reset_optim_state
        self._current_features = []  # reused across steps to avoid reallocation

    def _reset_optim_state_for_replaced(self, features_to_replace, num_features_to_replace):
        """
        清掉被替换通道在优化器里的动量缓冲。**默认关闭**（reset_optim_state=False）。

        为什么默认关闭 —— 这是与上游 CBP 对齐的关键：
          上游 lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py 的 CBP 路径里，
          gen_and_test 之后完全不动优化器状态（只有 lop/algos/gnt.py 的 Adam 分支重置
          exp_avg，SGD+momentum 分支不重置）。而 gen_new_features 把输出权重置零后，
          动量缓冲仍指向"把这个通道写大"的方向，下一步就会把它顶起来 —— 这恰恰是
          新神经元能迅速长回来的机制。把它清零等于掐掉这个助推，实测中并不会让 CBP
          更好，反而偏离了被验证过的实现。

        保留这个开关是为了可复现地做对比实验（reset_optim_state=True），不是默认行为。

        两种通道轴必须分开处理：
          - current_layer.weight / .bias 的第 0 维是输出通道 -> 直接按 idx 清零
          - next_layer.weight (out, in, ...) 的第 1 维才是本层通道 -> 整列清零
        """
        if not self.reset_optim_state:
            return
        for i in range(len(num_features_to_replace)):
            if num_features_to_replace[i] == 0:
                continue
            idx = features_to_replace[i]
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, dtype=torch.long)
            idx = idx.to("cpu").long().flatten()
            if idx.numel() == 0:
                continue

            cur_w = self.resgnt.weight_layers[i].weight
            cur_b = self.resgnt.weight_layers[i].bias
            nxt_w = self.resgnt.weight_layers[i + 1].weight
            for p, channel_axis in ((cur_w, 0), (cur_b, 0), (nxt_w, 1)):
                state = self.optim.state.get(p, None)
                if not state:
                    continue
                for key, buf in state.items():
                    if not torch.is_tensor(buf) or buf.dim() == 0:
                        continue   # 标量（step 等）没有 per-channel 结构
                    if buf.shape == p.shape:
                        if channel_axis == 0:
                            index = (idx,) + (slice(None),) * (buf.dim() - 1)
                        else:
                            index = (slice(None), idx) + (slice(None),) * (buf.dim() - 2)
                        state[key][index] = 0
                    else:
                        state[key] = torch.zeros_like(buf)   # 兜底：整体重置

    def learn(self, images: Tensor, labels: Tensor):
        # collect intermediate features for CBP
        self._current_features.clear()
        predictions = self.net.forward(images, self._current_features)
        loss = self.loss_fn(predictions, labels)
        loss.backward()
        self.optim.step()
        self._apply_decoupled_weight_decay()
        features_to_replace, num_features_to_replace = self.resgnt.test_features(
            features=self._current_features)
        self._reset_optim_state_for_replaced(features_to_replace, num_features_to_replace)
        self.resgnt.gen_new_features(features_to_replace, num_features_to_replace)
        return loss.detach().clone(), predictions.detach()

    def get_state(self) -> dict:
        return {"resgnt": self.resgnt}

    def load_state(self, state: dict):
        if "resgnt" in state:
            self.resgnt = state["resgnt"]
            # ResGnT 是整对象 pickle 的，它内部的 net 是反序列化出来的副本。
            # 不重新绑定，之后所有 generate-and-test 都会打在副本上，正在训练的网络
            # 一个神经元都不会被替换（静默退化成 BP）。见 ResGnT.rebind 的说明。
            self.resgnt.rebind(self.net)


# ====================================================================== #
class EWCLearner(BaseResNetLearner):
    """
    Elastic Weight Consolidation: adds a Fisher-weighted regularization term
    to the loss to protect parameters that were important for previous tasks.
    """

    def __init__(self, net, optim, loss_fn, device,
                 ewc_lambda: float = 5000,
                 fisher_sample_size: int = 2000,
                 gamma: float = 0.93,
                 grad_clip_norm: float = 100.0,
                 fisher_clip_max: float = 0.01,
                 exclude_prefixes: tuple = (),
                 exclude_bias: bool = False,
                 fisher_normalize: bool = False,
                 fisher_norm_scope: str = "group",
                 fisher_norm_max: float = 0.0,
                 fisher_temperature: float = 1.0,
                 fisher_label_smoothing: float = 0.0,
                 fisher_sum_mode: str = "mean",
                 fisher_sample_mode: str = "batched",
                 fisher_granularity: int = 1,
                 penalty_reduction: str = "mean",
                 head_anchor_lambda: float = 0.0,
                 head_prefix: str = "fc.",
                 head_lambda: float = None,
                 head_fisher_normalize: bool = True,
                 weight_decay: float = 0.0):
        super().__init__(net, optim, loss_fn, device, weight_decay=weight_decay)
        self.grad_clip_norm = grad_clip_norm
        self.ewc = ResNetEWC(
            net=net,
            ewc_lambda=ewc_lambda,
            device=device,
            fisher_sample_size=fisher_sample_size,
            gamma=gamma,
            # 软饱和尺度 c：这是与 ewc_lambda 配套的第二个强度旋钮。本项目的 Fisher
            # （拟合完成后估计、再除以 n_samples）量级极小，conv1/BN/头的 Fisher 比
            # 深层高 2~3 个数量级；放大 λ 会先把早期层钉死，而调小 c 只压缩高 Fisher
            # 的早期层、深层不受影响。可经 ewc_fisher_clip_max 从 config 下发。
            fisher_clip_max=fisher_clip_max,
            # 分类头：现在【列入 Fisher 保护范围】，但用独立的小 λ（head_lambda）。
            # 若想让头完全不受保护（历史行为），把 exclude_prefixes 设成 ["fc."]。
            # 详见 ResNetEWC.__init__ 的 head_lambda / exclude_prefixes 说明。
            exclude_prefixes=exclude_prefixes,
            exclude_bias=exclude_bias,
            # ---- 以下四项默认关闭，打开即为「分层归一化 EWC」，见 resnet_ewc.py ----
            # fisher_normalize: 按顶层模块把 Fisher 中位数缩放到 1，修掉 raw Fisher
            #   层间差 ~400x 的问题（本项目的核心失效原因）。
            fisher_normalize=fisher_normalize,
            fisher_norm_scope=fisher_norm_scope,
            fisher_norm_max=fisher_norm_max,
            fisher_temperature=fisher_temperature,
            fisher_label_smoothing=fisher_label_smoothing,
            fisher_sum_mode=fisher_sum_mode,
            # 逐样本精确 Fisher（vdVen, ICLR 2025：EXACT 84.91 vs BATCHED 83.38，
            # 且 batched 需要大几个数量级的 λ）。默认 'batched' = 历史行为。
            fisher_sample_mode=fisher_sample_mode,
            fisher_granularity=fisher_granularity,
            # 惩罚项自身的归约：'mean'（历史行为：除以参数个数，等价于让
            # 有效 EWC 权重变成 λ/B）或 'sum'（与 batch size 无关，推荐新实验用）。
            penalty_reduction=penalty_reduction,
            head_anchor_lambda=head_anchor_lambda,
            # ---- 分类头的独立 λ（头仍在 Fisher 内，只是约束更松）----
            head_prefix=head_prefix,
            head_lambda=head_lambda,
            head_fisher_normalize=head_fisher_normalize,
        )

    def learn(self, images: Tensor, labels: Tensor):
        predictions = self.net.forward(images)
        task_loss = self.loss_fn(predictions, labels)
        ewc_loss = self.ewc.penalty()
        total_loss = task_loss + ewc_loss
        total_loss.backward()
        # EWC 的二次 penalty 无上界（修掉旧 clamp 死区后），裁剪作为瞬时保险；
        # 与 legacy lop/algos/ewc.py 的 max_norm=100 对齐。0 = 关闭。
        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), max_norm=self.grad_clip_norm)
        self.optim.step()
        self._apply_decoupled_weight_decay()
        # 返回 task_loss（不含 EWC penalty）：penalty 是优化装置、数值随漂移
        # 增长，不应进入训练 loss 曲线 —— 否则与 BP/CBP 的曲线不可比。
        # accuracy / early-stop 用 argmax，本就不受影响。
        return task_loss.detach().clone(), predictions.detach()

    def after_task(self, dataloader: DataLoader):
        self.ewc.after_task(dataloader, self.loss_fn)

    def get_state(self) -> dict:
        return {"ewc": self.ewc.get_state()}

    def load_state(self, state: dict):
        if "ewc" in state:
            self.ewc.load_state(state["ewc"])


# ====================================================================== #
# Factory
# ====================================================================== #
def build_learner(agent: str, net: torch.nn.Module, optim: torch.optim.Optimizer,
                  loss_fn, device: torch.device, **kwargs) -> BaseResNetLearner:
    """
    Factory function to create a learner from a string identifier.

    :param agent: one of "bp", "cbp", "ewc"
    :param net: ResNet model
    :param optim: torch optimizer
    :param loss_fn: loss function
    :param device: torch device
    :param kwargs: algorithm-specific parameters (see each Learner's __init__)
    :return: BaseResNetLearner instance
    """
    agent_map = {
        "bp": BPLearner,
        "cbp": CBPLearner,
        "ewc": EWCLearner,
    }

    if agent not in agent_map:
        raise ValueError(
            "Unknown agent '{0}'. Supported: {1}".format(
                agent, list(agent_map.keys())
            )
        )

    learner_cls = agent_map[agent]

    # 解耦 weight decay 系数（优化器自身的 weight_decay 必须为 0，见 BaseResNetLearner）
    weight_decay = float(kwargs.get("weight_decay", 0.0))

    # filter kwargs to only pass relevant params to each learner
    if agent == "bp":
        return learner_cls(net=net, optim=optim, loss_fn=loss_fn, device=device,
                           weight_decay=weight_decay)

    elif agent == "cbp":
        cbp_kwargs = {
            k: kwargs[k] for k in
            ["hidden_activation", "replacement_rate", "decay_rate",
             "util_type", "maturity_threshold"]
            if k in kwargs
        }
        return learner_cls(net=net, optim=optim, loss_fn=loss_fn,
                           device=device, weight_decay=weight_decay, **cbp_kwargs)

    elif agent == "ewc":
        ewc_kwargs = {
            k: kwargs[k] for k in
            ["ewc_lambda", "fisher_sample_size", "gamma", "grad_clip_norm",
             "fisher_clip_max", "exclude_prefixes", "exclude_bias",
             "fisher_normalize", "fisher_norm_scope", "fisher_norm_max",
             "fisher_temperature",
             "fisher_label_smoothing", "fisher_sum_mode", "fisher_sample_mode",
             "fisher_granularity", "head_anchor_lambda", "penalty_reduction",
             "head_prefix", "head_lambda", "head_fisher_normalize"]
            if k in kwargs
        }
        return learner_cls(net=net, optim=optim, loss_fn=loss_fn,
                           device=device, weight_decay=weight_decay, **ewc_kwargs)
