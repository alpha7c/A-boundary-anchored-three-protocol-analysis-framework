"""
ResNet-compatible EWC (Elastic Weight Consolidation) implementation.

Adapted from lop/algos/ewc.py to work with ResNet's forward() interface
instead of DeepFFNN's predict() interface. Handles the CifarDataSet data
format {"image": ..., "label": ...} in the Fisher estimation dataloader.

Key differences from lop/algos/ewc.py:
    - Uses net.forward(x) instead of net.predict(x) for Fisher computation
    - Accepts a loss_fn callable instead of using self.loss_func internally
    - Handles dict-style dataloader output {"image": ..., "label": ...}
    - No dependency on Backprop base class
    - Fisher entries are soft-saturated (c*tanh(F/c)) instead of hard-clamped:
      importance stays graded and gamma is not fully cancelled on saturated
      entries
    - The penalty is the plain quadratic -- no per-parameter dead zone

--------------------------------------------------------------------------
Diagnosed failure mode of the plain "diagonal empirical Fisher + one global
lambda" recipe on this ResNet-18 task-continual setup (measured, see
.tmp_ewc_analysis/fisher_scale_and_variants.py):

    group      median(F)     lambda*F (lambda=5000)
    conv1      1.78e-01      8.9e+02
    layer1     4.26e-02      2.1e+02
    layer2     3.04e-02      1.5e+02
    layer3     5.15e-03      2.6e+01
    layer4     4.99e-04      2.5e+00

  The Fisher is not uniformly "too small": it is *layer-dependent by ~400x*.
  conv1/bn1 hold 2-3 orders of magnitude more importance mass than layer4,
  so a global lambda either pins the early layers (large lambda) or leaves
  the deep representation effectively unconstrained (small lambda). On top of
  that, the raw Fisher of a converged model is small in absolute terms, its
  scale drifts with the number of tasks, and 17% of entries were sitting on
  the soft cap -- i.e. relative importance inside conv1/bn1 was already
  flattened.

Fixes implemented below (all opt-in, defaults reproduce the old behaviour):
    1. `fisher_normalize` (+ `fisher_norm_scope`) -- rescale every new Fisher
       into a dimensionless relative importance omega. 'group' (default) puts
       the median of each top-level module at 1, which is the direct remedy for
       the ~400-1900x layer imbalance; 'global' uses one scale for the whole
       network (closest to Schwarz et al.'s per-task normalisation, preserving
       relative layer importance); 'none' only saturates. After normalization
       the penalty reads  0.5 * lambda * sum_i omega_i (theta_i - theta*_i)^2
       with omega dimensionless, so lambda ~ O(1) is the right order and the
       numbers stop depending on the loss reduction, the sampling budget and
       how converged the model is.
    2. `fisher_norm_max` -- ceiling on omega, on the NORMALISED scale (0=off).
       The raw-unit `fisher_clip_max` must not be applied to omega: that mixes
       two scales and was measured to squash 99.7% of all entries.
    3. `fisher_sample_mode` -- 'exact' computes F = (1/N) sum_n (grad L_n)^2,
       the empirical Fisher proper; 'batched' (default, historical) squares the
       batch-mean gradient instead and understates the per-sample Fisher by
       about the batch size (measured 300x at B=16, and van de Ven's ICLR 2025
       study reports the same on a reduced ResNet-18 / split CIFAR-10).
    4. `fisher_temperature` (+ `fisher_label_smoothing`) -- compute the Fisher
       from a temperature-scaled / smoothed softmax. On a converged model the
       true-class gradient is tiny, which is what makes the raw Fisher collapse;
       tempering keeps it well conditioned. Under normalization the global
       1/T^2 scale cancels, so this is a second-order correction (default 1.0).
    5. `fisher_sum_mode` -- 'mean' (per-sample average, this project's
       historical behaviour) or 'sum' (the un-normalized sum used by the
       original DeepMind-style implementations). They differ by exactly B^2*N,
       so 'sum' is just a rescaled lambda; documented for reproducibility.
    6. `penalty_reduction` -- 'mean' (historical) or 'sum' for the penalty
       itself. The original implementation wrote the penalty as
       `loss_fn(pred, label) + penalty()`, and `loss_fn` is
       CrossEntropyLoss(reduction='mean'), so the EWC term silently shared the
       CE term's 1/B factor: the effective EWC weight was lambda/B. 'sum'
       removes that batch-size coupling.
    7. `head_anchor_lambda` -- optional plain-L2 anchor on the excluded
       classification head. Every task here rewrites the 5-way head, and the
       head can only hurt the new task, so this defaults to 0 (off).

--------------------------------------------------------------------------
Measured scaling relations (see .tmp_ewc_analysis/replay_batches_test.py,
which replays identical batches against hand-computed references):

    F_exact / F_batched = B * (1 + (B-1) * rho)   rho = mean pairwise grad
                                                  cosine inside a batch
    F_sum   / F_batched = B^2 * N                 (exact identity)

  Both are large: at the project's B=90 the batched estimator understates the
  per-sample Fisher by roughly two orders of magnitude, and its value depends
  on the batch size. Combined with the penalty's own silent 1/B factor
  (`penalty_reduction='mean'`), the historical lambda=5000 acted like a
  lambda of order 1e-4 in the normalized scale. Measured end to end on the
  trained checkpoint (.tmp_ewc_analysis/compare_on_checkpoint.py):

    legacy  : ||grad EWC|| / ||grad CE|| = 1.6e-08   penalty/CE = 9.3e-08
    v2 l=1.0: ||grad EWC|| / ||grad CE|| = 1.98      penalty/CE = 8.8e+01

  i.e. EWC went from being invisible in the update to being comparable to the
  task loss. `fisher_normalize=True` plus `penalty_reduction='sum'` plus
  `fisher_sample_mode='exact'` removes all three scale distortions, after
  which lambda is a meaningful global knob of order 0.1-1.
--------------------------------------------------------------------------
"""

import math
import torch
import numpy as np
import torch.nn.functional as F
from torch import Tensor


def _param_group(name: str) -> str:
    """Top-level module of a parameter name ('layer3.0.conv1.weight' -> 'layer3').

    Used to group the drift / gradient-stiffness diagnostics by module, so the
    penetration of the penalty can be read layer by layer instead of as one
    global number that early layers dominated by BN/conv1 would hide. Also the
    grouping unit of `fisher_normalize`.
    """
    return name.split(".")[0]


class ResNetEWC:
    """
    Elastic Weight Consolidation for ResNet-based continual learning.

    After each task, call after_task(dataloader, loss_fn) to:
    1. Estimate the Fisher information matrix on the current task's data
    2. Optionally normalize it per parameter group (see `fisher_normalize`)
    3. Accumulate it into the global Fisher matrix (with decay γ=0.93)
    4. Save a snapshot of the current parameters

    During training, call penalty() to get the EWC regularization loss term
    to add to the standard classification loss.
    """

    def __init__(self, net: torch.nn.Module, ewc_lambda: float = 5000,
                 device: torch.device = torch.device("cpu"),
                 fisher_sample_size: int = 2000,
                 gamma: float = 0.93,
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
                 head_fisher_normalize: bool = True):
        """
        :param net: the ResNet model
        :param ewc_lambda: EWC regularization strength
        :param device: torch device
        :param fisher_sample_size: max samples for Fisher estimation (efficiency)
        :param gamma: decay factor when accumulating Fisher across tasks.
            Applied BEFORE soft-saturation: below the soft-cap band gamma
            acts unmodified, and saturated entries keep a small downward
            adjustment (0.93*c + c -> ~0.96*c) instead of being pinned back
            to exactly c by a hard clamp. (The soft cap still compresses
            strongly near the ceiling, so gamma's main leverage stays on
            sub-saturated entries; watch the after_task diagnostics.)
        :param fisher_clip_max: soft-saturation scale c (NOT a hard clamp):
            entries << c are unchanged, entries >> c approach c, in-between
            stays strictly monotone. The stiffness ceiling of the penalty is
            ewc_lambda * c per unit displacement -- identical to the old hard
            clamp -- so existing ewc_lambda values keep their meaning.
            With `fisher_normalize=True` this raw-unit threshold is NOT used:
            saturation then happens on the normalised scale and is governed by
            `fisher_norm_max`, because a raw-unit cap on a dimensionless omega
            (whose per-group median is 1) would squash almost every entry onto
            c. Mixing the two scales is a silent, catastrophic failure mode --
            it was measured at 99.7% of entries at cap.
        :param exclude_prefixes: parameter-name prefixes excluded from BOTH the
            Fisher estimate and the penalty. Default ("fc.",) drops the final
            classification head: in this task-continual setup every task remaps
            its classes to labels 0-4, so the head MUST be rewritten each task.
            Protecting it pins it to an early task's mapping and the new task
            can no longer be fit (observed: fc movement collapsed from ~4x its
            norm at task 1 to <10% by task 6). Excluding it keeps EWC on the
            representation, where consolidation is actually wanted.
        :param exclude_bias: also exclude every "*.bias" parameter (they are
            low-dimensional and a zero anchor can pin them at their init).
        :param fisher_normalize: rescale the new task's Fisher so that its
            median is 1 *within each parameter group* before accumulation.
            Removes the ~400x layer-wise imbalance of the raw Fisher (and its
            dependence on loss reduction / dataset size), which is what makes
            a single global lambda meaningful for a ResNet. Groups are
            top-level modules, so `layer3.*` is normalized as one unit.
            Default False = faithful old behaviour.
        :param fisher_norm_max: hard ceiling on each normalized Fisher entry
            (0 = no ceiling). Only meaningful together with `fisher_normalize`;
            it is the safety net against one group/task dominating the sum.
        :param fisher_temperature: T used as `softmax(logits / T)` when
            computing the Fisher (1.0 = off). Tempering keeps the gradient
            signal of a converged model from collapsing to ~0. Note that the
            global 1/T^2 scale cancels under `fisher_normalize`; what remains
            is the change in the *relative* weighting between the correct and
            incorrect classes, which is what keeps the Fisher informative.
        :param fisher_label_smoothing: label smoothing applied to the CE loss
            used for the Fisher (0.0 = off). Same rationale as temperature.
        :param fisher_sum_mode: 'mean' (divide the accumulated squared
            gradients by the number of samples; the empirical Fisher proper)
            or 'sum' (no division; the original DeepMind implementation's
            convention). 'sum' makes the penalty scale with the sampling
            budget, so it is only recommended together with
            `fisher_normalize=True`. Ignored when `fisher_sample_mode='exact'`
            (exact mode is always mean-normalized).
        :param fisher_sample_mode: how the squared gradient is formed.
            'batched' (default, historical behaviour) backprops the batch-mean
            loss once, so F = (1/N)Σ_b (1/B Σ_{n∈b} ∇L_n)² -- the cross terms
            ∇L_n·∇L_m inside each batch inflate it and make it batch-size
            dependent. 'exact' backprops per sample (or per
            `fisher_granularity` samples), giving F = (1/N)Σ_n (∇L_n)², the
            empirical Fisher proper. van de Ven (ICLR 2025 blogpost,
            arXiv:2502.11756) measured EWC on a reduced ResNet-18 / split
            CIFAR-10 at 84.91% with exact Fisher vs 83.38% batched -- and
            reports that batched needs a lambda "orders of magnitude larger".
            Exact costs one backward pass per sample, so combine it with a
            smaller `fisher_sample_size` (n=500 was nearly lossless there).
        :param fisher_granularity: samples per backward pass in 'exact' mode
            (1 = strictly per sample). Raise it to trade exactness for speed.
        :param head_anchor_lambda: if > 0, add a plain isotropic L2 anchor on
            the parameters that `exclude_prefixes` removed from the Fisher
            (0.0 = off). Only meaningful when something IS excluded (e.g. an
            `exclude_bias` sweep); when the head is inside the Fisher, use
            `head_lambda` instead -- that one is Fisher-weighted.
        :param head_prefix: parameter-name prefix identifying the classification
            head (`"fc."` by default). Only used to split the penalty's lambda
            into a backbone part and a head part (see `head_lambda`).
        :param head_lambda: separate EWC strength for the head group. `None`
            (default) means "same as `ewc_lambda`". Setting a smaller value
            keeps the head inside the Fisher / penalty -- so it IS protected --
            while letting it drift further than the backbone so each new task
            can still be fitted. This replaces the more brutal alternative of
            dropping the head from the Fisher entirely (`exclude_prefixes=["fc."]`).
        :param head_fisher_normalize: if True (default), normalise the head's
            Fisher by its OWN median instead of by the backbone's scale. Needed
            because the head's raw Fisher is 1-2 orders of magnitude LARGER
            than layer4's (its features are the inputs to that layer, not the
            small gradients of an early conv), so a shared scale would make the
            same `head_lambda` bite much harder on the head than on the body.
            With this on, "head_lambda / ewc_lambda" is an honest ratio of
            relative constraint strength. Set False to keep one global scale.
        """
        self.net = net
        self.ewc_lambda = ewc_lambda
        self.device = device
        self.fisher_sample_size = fisher_sample_size
        self.gamma = gamma
        self.fisher_clip_max = fisher_clip_max
        self.exclude_prefixes = tuple(exclude_prefixes) if exclude_prefixes else ()
        self.exclude_bias = exclude_bias
        self.fisher_normalize = bool(fisher_normalize)
        self.fisher_norm_scope = str(fisher_norm_scope)
        self.fisher_norm_max = float(fisher_norm_max)
        self.fisher_temperature = float(fisher_temperature)
        self.fisher_label_smoothing = float(fisher_label_smoothing)
        self.fisher_sum_mode = str(fisher_sum_mode)
        self.fisher_sample_mode = str(fisher_sample_mode)
        self.fisher_granularity = int(fisher_granularity)
        self.penalty_reduction = str(penalty_reduction)
        self.head_anchor_lambda = float(head_anchor_lambda)
        self.head_prefix = str(head_prefix)
        self.head_lambda = (None if head_lambda is None else float(head_lambda))
        self.head_fisher_normalize = bool(head_fisher_normalize)

        if self.fisher_temperature <= 0:
            raise ValueError("fisher_temperature must be > 0, got {0}".format(
                self.fisher_temperature))
        if self.fisher_sum_mode not in ("mean", "sum"):
            raise ValueError("fisher_sum_mode must be 'mean' or 'sum', got '{0}'"
                             .format(self.fisher_sum_mode))
        if self.fisher_sample_mode not in ("batched", "exact"):
            raise ValueError("fisher_sample_mode must be 'batched' or 'exact', got '{0}'"
                             .format(self.fisher_sample_mode))
        if self.penalty_reduction not in ("mean", "sum"):
            raise ValueError("penalty_reduction must be 'mean' or 'sum', got '{0}'"
                             .format(self.penalty_reduction))
        if self.fisher_norm_scope not in ("group", "global", "none"):
            raise ValueError("fisher_norm_scope must be 'group', 'global' or 'none', "
                             "got '{0}'".format(self.fisher_norm_scope))
        if self.head_lambda is not None and self.head_lambda < 0:
            raise ValueError("head_lambda must be >= 0 or None, got {0}".format(
                self.head_lambda))
        # 常见配置错误：设了 head_lambda 但头被 exclude_prefixes 排除了 ——
        # 此时 head_lambda 完全不生效（头既不在 Fisher 里，也不在惩罚里），
        # 表现为"改了参数但没有任何区别"。提前告警而不是静默。
        if self.head_lambda is not None and any(
                n.startswith(self.head_prefix) for n in self.exclude_prefixes):
            import warnings
            warnings.warn(
                "head_lambda={0} is set but '{1}' is in exclude_prefixes={2}: the head "
                "is completely unprotected, so head_lambda has NO effect. Remove "
                "'{1}' from exclude_prefixes to protect the head with its own lambda."
                .format(self.head_lambda, self.head_prefix, list(self.exclude_prefixes)),
                RuntimeWarning)

        self.fisher_matrix = None       # {param_name: fisher_tensor}
        self.previous_params = None     # {param_name: param_tensor}
        # 被 exclude 的参数（分类头）的快照，供 head_anchor_lambda 使用。
        self.previous_excluded_params = None
        # raw Fisher 的全局中位数（每 task 估计后更新）。归一化开关打开时用来把
        # fisher_clip_max 从 raw 尺度换算到归一化尺度（见 _soft_saturate）。
        self._norm_cap_scale = 1.0
        # 上一次 penalty() 的纯 penalty 数值（不含 CE），供日志/探针使用。
        self.last_penalty_value = 0.0

    # ------------------------------------------------------------------ #
    def _is_excluded(self, name: str) -> bool:
        """True if `name` is kept OUT of the Fisher / penalty."""
        if self.exclude_bias and name.endswith(".bias"):
            return True
        return any(name.startswith(p) for p in self.exclude_prefixes)

    def _protected_named_parameters(self):
        """(name, param) pairs that EWC actually constrains."""
        return [(n, p) for n, p in self.net.named_parameters()
                if not self._is_excluded(n)]

    def _excluded_named_parameters(self):
        """(name, param) pairs that EWC leaves free (e.g. the re-mapped head)."""
        return [(n, p) for n, p in self.net.named_parameters()
                if self._is_excluded(n)]

    # ------------------------------------------------------------------ #
    def _soft_saturate(self, X: Tensor, cap: float = None) -> Tensor:
        """
        Soft saturation used in place of a hard clamp:
            X <- c * tanh(X / c)

        - X << c  ->  unchanged (matches the old hard-clamp behavior below c)
        - X >> c  ->  ~c (same ceiling as the old hard clamp)
        - in between: strictly monotone and smooth, so importance stays
          graded (a hard clamp is non-injective above c and pins every large
          entry to exactly c, which flattens relative importance)
        Bounded by c for any input; no division, so an all-zero Fisher or a
        single outlier entry is harmless.

        Two scales are in play. `fisher_clip_max=c` is expressed in RAW Fisher
        units (it is the same knob the project has always used, and it defaults
        to 0.01 = "about 10x the raw median"). When `fisher_normalize` is on,
        the saturation is applied AFTER normalisation, where the scale is set
        by `fisher_norm_max` instead -- so a raw-unit threshold must never be
        used there. That mistake is exactly what the checkpoint comparison
        caught: with c=0.01 and a raw median of ~2e-6, the normalised median of
        1 was ~100x above the threshold and 99.7% of all entries were squashed
        to ~c, silently destroying the layer balance the normalisation had just
        created. Hence: `cap` is authoritative when given, otherwise the
        threshold is chosen from whichever scale the caller is working in.
        """
        c = cap
        if c is None:
            if self.fisher_normalize:
                c = self.fisher_norm_max
            else:
                c = self.fisher_clip_max
        if c is None or c <= 0:
            # c<=0 表示关闭饱和（否则 tanh(F/0) -> NaN）。此时熵/重要性完全保持原值，
            # λ 是唯一的强度旋钮 —— sweep 里用它作「不压缩早期层」的对照臂。
            return X
        return c * torch.tanh(X / c)

    # ------------------------------------------------------------------ #
    def _normalize_fisher(self, fisher: dict) -> dict:
        """
        把新估出的 Fisher 缩放到无量纲的「相对重要度」ω。

        这是修掉「raw Fisher 尺度不可比」的核心变换。两个尺度问题一次解决：
          (a) 绝对尺度：收敛模型上的 raw Fisher 中位数只有 ~1e-5（甚至 1e-8），
              λ 的可用范围因此依赖 loss reduction、采样数、模型收敛程度；
          (b) 层间尺度：raw Fisher 的组间中位数差 400~1900 倍，一个全局 λ
              要么钉死早期层、要么放开深层。
        归一化后 ω 无量纲，惩罚项变成  0.5*λ*Σ ω_i (θ_i-θ*_i)^2，
        λ 的含义不再依赖实现细节 —— 这正是 Schwarz et al. (P&C, ICML 2018)
        §4 要求的做法（"normalising the Fisher information matrices F_i for
        each task ... treating each task equally rather than through an
        arbitrary scale of the original Fisher matrix"）。

        归一化作用在「累加与 gamma 衰减之前」：这样历史任务的权重比例不会被
        各 task Fisher 的绝对尺度差异污染。

        :param fisher: {param_name: fisher_tensor}
        :return: {param_name: omega_tensor}
        """
        scope = self.fisher_norm_scope
        if scope == "none":
            out = dict(fisher)
        else:
            body = {n: f for n, f in fisher.items() if not self._is_head(n)}
            head = {n: f for n, f in fisher.items() if self._is_head(n)}

            if scope == "global":
                # 任务级：整个网络共用一个尺度。保留层间相对重要性（与 P&C 的
                # 「按任务归一化」最接近），但不再抹平层间差异。
                # head_fisher_normalize=True 时头单独用自己尺度（见下），
                # 所以这里的 global 尺度只由 backbone 决定。
                ref = body if (self.head_fisher_normalize and head) else fisher
                allv = torch.cat([f.flatten() for f in ref.values()])
                scale = allv.median()
                if scale.item() <= 0:
                    scale = allv.mean()
                safe = scale.item() > 0
                out = {n: (f / scale if safe else f) for n, f in fisher.items()}
            else:
                # 层级（默认）：每个顶层模块各自把中位数缩放到 1。层间重要度被
                # 完全均衡化 —— 最激进，但也是唯一能让「一个全局 λ」在
                # 400~1900 倍的层间失衡下仍然有意义的做法。
                groups = {}
                for name, f in fisher.items():
                    groups.setdefault(_param_group(name), []).append(f.flatten())
                medians = {}
                for g, tensors in groups.items():
                    allv = torch.cat(tensors)
                    med = allv.median()
                    medians[g] = med if med.item() > 0 else None
                out = {}
                for name, f in fisher.items():
                    med = medians[_param_group(name)]
                    out[name] = f if med is None else f / med

            # 头的 Fisher 单独归一化到自己的中位数 = 1。
            # 为什么需要：头的原始 Fisher 比 layer4 大 1~2 个数量级（因为它的"输入"
            # 是 512 维特征本身，而早期卷积的梯度要小得多）。若和 backbone 共用尺度，
            # 同一个 head_lambda 打在头上会比打在 body 上重得多，"head_lambda 更小"
            # 这个意图就被尺度吃掉了。单独归一化之后，head_lambda / ewc_lambda
            # 才是两组【相对约束强度】的诚实比值。
            #
            # 注意：这里必须用【已经过上一级归一化的 out】来算中位数，不能再用 raw
            # 的 head 值 —— 否则头会被缩放两次（先在 global 里除一次尺度，再在
            # 这里除一次 raw 中位数），头的 ω 会变成 1/scale 量级的巨大数。
            # 这个 bug 会让 head_lambda 的有效强度偏小 1e9 倍，必须避免。
            if self.head_fisher_normalize and head:
                hv = torch.cat([out[n].flatten() for n in head])
                hmed = hv.median()
                if hmed.item() > 0:
                    for n in head:
                        out[n] = out[n] / hmed
                # 若头本身退化（中位数 0），保持原样，避免除 0

        # 归一化后的上限：ω 是无量纲的，组内中位数 = 1（层级）或全局中位数 = 1
        # （任务级），所以这个上限是「相对中位数的倍数」，与模型/数据尺度无关。
        if self.fisher_norm_max > 0:
            out = {n: f.clamp(max=self.fisher_norm_max) for n, f in out.items()}
        return out

    # ------------------------------------------------------------------ #
    def _is_head(self, name: str) -> bool:
        """True for parameters belonging to the classification head."""
        return bool(self.head_prefix) and name.startswith(self.head_prefix)

    def _lambda_for(self, name: str) -> float:
        """该参数所属组的 EWC 强度。

        分类头（head_prefix，默认 "fc."）用 `head_lambda`，其余用 `ewc_lambda`。
        `head_lambda=None` 表示与 ewc_lambda 相同（默认，向后兼容）。

        这样头仍然在 Fisher 里、仍然被惩罚，只是"弹簧常数"小一些 —— 比把它
        整个排除出 Fisher（exclude_prefixes=["fc."]）温和得多：排除等于完全不保护，
        而这里仍然按重要性 ω 加权保护，只是允许它为了适配新 task 多移动一些。
        """
        if self.head_lambda is not None and self._is_head(name):
            return self.head_lambda
        return self.ewc_lambda

    def effective_lambdas(self) -> dict:
        """{组名: 生效的 λ}，供日志核对配置是否真的传进来了。"""
        out = {}
        for name, _ in self._protected_named_parameters():
            g = "HEAD({0})".format(self.head_prefix) if self._is_head(name) \
                else _param_group(name)
            out.setdefault(g, self._lambda_for(name))
        return out

    # ------------------------------------------------------------------ #
    def penalty(self) -> Tensor:
        """
        Compute the EWC regularization loss:
            sum_groups (lambda_group / 2) * sum_{i in group} F_i * (theta_i - theta_i_old)^2

        `lambda_group` is `head_lambda` for the classification head and
        `ewc_lambda` for everything else (see `_lambda_for`), so the head stays
        inside the Fisher / penalty while being allowed to move further. With
        `head_lambda=None` this reduces exactly to a single global lambda.

        When `fisher_normalize=True`, F_i is replaced by the normalized omega_i
        (dimensionless relative importance), so the stiffness lambda*omega is
        comparable across the network.

        `penalty_reduction='mean'` divides the sum by the number of parameters
        (the historical behaviour needed to reproduce the published numbers:
        the original code added this term to a *mean*-reduced CE loss, which
        quietly made the effective EWC weight lambda / B for batch size B).
        `'sum'` keeps the plain sum and makes lambda batch-size independent.

        Plain quadratic on purpose -- the pull-back force grows with the
        drift, which is what keeps the shared 5-way head anchored in the
        task-continual setup. (An earlier version clamped the squared
        difference at 1.0, which silently zeroed the gradient for every
        parameter that had drifted more than 1.0 from the anchor -- exactly
        the ones EWC should pull back hardest.)

        :return: scalar tensor (0.0 if no Fisher has been accumulated yet)
        """
        if self.fisher_matrix is None or self.previous_params is None:
            return torch.tensor(0.0, device=self.device)

        # 按 λ 分组累加（用组内参数个数加权，而不是逐参数乘 —— 这样每个组各自
        # 求和一次再乘自己的 λ，避免在 4.9M 个元素上逐元素乘一个标量）。
        per_lambda = {}
        n_terms = 0
        for name, param in self._protected_named_parameters():
            # 双保险：从旧 checkpoint 恢复的 fisher/previous_params 可能是用另一套
            # exclude 集合建的，此时两个字典的键集合可能不一致 —— 直接索引会 KeyError。
            if name in self.fisher_matrix and name in self.previous_params:
                lam = self._lambda_for(name)
                acc = per_lambda.setdefault(lam, torch.tensor(0.0, device=self.device))
                per_lambda[lam] = acc + (
                    self.fisher_matrix[name] * (param - self.previous_params[name]).pow(2)
                ).sum()
                n_terms += param.numel()

        # 可选：对被排除的参数施加各向同性 L2 锚（默认关闭）。
        # 只有 exclude_prefixes 真的排除了东西时才有意义；头在 Fisher 里时用 head_lambda。
        if self.head_anchor_lambda > 0 and self.previous_excluded_params is not None:
            for name, param in self._excluded_named_parameters():
                if name in self.previous_excluded_params:
                    acc = per_lambda.setdefault(0.0, torch.tensor(0.0, device=self.device))
                    per_lambda[0.0] = acc + (param - self.previous_excluded_params[name]).pow(2).sum()
                    n_terms += param.numel()

        loss = torch.tensor(0.0, device=self.device)
        for lam, acc in per_lambda.items():
            # λ=0.0 这个键专门留给 head_anchor_lambda 的那一项（见上），它由
            # head_anchor_lambda 单独加权，不由 ewc_lambda/head_lambda 加权。
            w = self.head_anchor_lambda if lam == 0.0 and self.head_anchor_lambda > 0 else lam
            loss = loss + w * acc

        if self.penalty_reduction == "mean":
            loss = loss / max(n_terms, 1)

        return (1.0 / 2.0) * loss

    # ------------------------------------------------------------------ #
    def after_task(self, dataloader, loss_fn):
        """
        Call after finishing a task: estimate Fisher on the task's data,
        (optionally normalize it per group,) accumulate into the global Fisher
        matrix, and save parameter snapshot.

        :param dataloader: DataLoader yielding {"image": Tensor, "label": Tensor}
        :param loss_fn: callable(predictions, labels) -> scalar loss
        """
        print("  -> Computing Fisher matrix (sample_size={0})...".format(
            self.fisher_sample_size))
        raw_fisher, n_samples = self._estimate_fisher(dataloader, loss_fn)

        # Diagnostics: how far parameters moved during THIS task relative to
        # the previous anchor. Under the old clamp(diff_sq, max=1.0) every
        # element counted here received ZERO EWC gradient.
        # 同时按顶层模块分组统计相对漂移：全局 max|delta| 会被早期层（conv1/BN）
        # 主导，分层比值才能看出惩罚到底有没有按住深层表征。
        if self.previous_params is not None:
            max_delta = 0.0
            n_dead_zone = 0
            group_drift_sq, group_norm_sq = {}, {}
            for name, param in self._protected_named_parameters():
                if name in self.previous_params:
                    prev = self.previous_params[name]
                    d = param.data - prev
                    max_delta = max(max_delta, d.abs().max().item())
                    n_dead_zone += (d.abs() > 1.0).sum().item()
                    g = _param_group(name)
                    group_drift_sq[g] = group_drift_sq.get(g, 0.0) + d.pow(2).sum().item()
                    group_norm_sq[g] = group_norm_sq.get(g, 0.0) + prev.pow(2).sum().item()
            print("  -> Anchor drift: max|theta-theta*|={0:.4f}, "
                  "elements |delta|>1 (would be dead zone under old clamp): "
                  "{1}  [EWC-excluded: {2}]".format(
                      max_delta, n_dead_zone,
                      ",".join(self.exclude_prefixes) or "-"))
            print("  -> Relative drift |dtheta|/|theta*| by group: {0}".format(
                " ".join("{0}={1:.4f}".format(
                    g, math.sqrt(group_drift_sq[g]) / max(math.sqrt(group_norm_sq[g]), 1e-12))
                    for g in sorted(group_drift_sq))))
            # 梯度配平探针：用「本 task 期间真正生效的 anchor/Fisher」测量惩罚梯度
            # 与 CE 梯度的量级比 —— 这是判定 λ 是否够大、以及哪一层被过钉/欠保护的依据。
            self._probe_gradient_balance(dataloader, loss_fn)

        # 归一化 + （可选）在归一化尺度上做软饱和，都写在累加之前：这样累加与
        # gamma 衰减作用在「无量纲重要度」上，历史任务的权重比例不会被各 task
        # Fisher 的绝对尺度差异污染。
        new_fisher = (self._normalize_fisher(raw_fisher) if self.fisher_normalize
                      else raw_fisher)
        if self.fisher_normalize and self.fisher_norm_max > 0:
            new_fisher = {n: self._soft_saturate(f, cap=self.fisher_norm_max)
                          for n, f in new_fisher.items()}

        if self.fisher_matrix is None:
            self.fisher_matrix = new_fisher
        else:
            # 累加而非覆盖：保护所有历史任务，gamma 让久远任务的重要性指数衰减。
            # 累积后用软饱和（而非硬 clamp）：硬 clamp 会把 0.93c + F_new(≈c)
            # 直接压回 c，饱和条目上 gamma 完全失效；软饱和下饱和条目落在
            # ~0.96c 且随重复重要性演化，不再是硬性钉死。
            # 被保护集合可能变化（例如 sweep 切 ewc_exclude_bias）：不存在的键要删掉，
            # 新增的要补进来，否则 new_fisher[name] 直接 KeyError。
            for name in list(self.fisher_matrix.keys()):
                if name not in new_fisher:
                    del self.fisher_matrix[name]
                    continue
                self.fisher_matrix[name] = self._soft_saturate(
                    self.gamma * self.fisher_matrix[name] + new_fisher[name]
                )
            for name, f in new_fisher.items():
                if name not in self.fisher_matrix:
                    self.fisher_matrix[name] = f

        self.previous_params = {
            name: param.data.clone()
            for name, param in self._protected_named_parameters()
        }
        self.previous_excluded_params = {
            name: param.data.clone()
            for name, param in self._excluded_named_parameters()
        }

        fisher_norm = sum(t.norm().item() for t in self.fisher_matrix.values())
        print("  -> Accumulated Fisher matrix norm: {0:.6f}".format(fisher_norm))
        self._fisher_summary()

    # ------------------------------------------------------------------ #
    def _grad_norm_sq_by_group(self) -> dict:
        """被保护参数当前梯度的平方和，按顶层模块分组。"""
        out = {}
        for name, param in self._protected_named_parameters():
            if param.grad is None:
                continue
            g = _param_group(name)
            out[g] = out.get(g, 0.0) + param.grad.data.pow(2).sum().item()
        return out

    # ------------------------------------------------------------------ #
    def _probe_gradient_balance(self, dataloader, loss_fn):
        """
        一次性诊断：在「本 task 结束时、anchor 还没刷新」的参数上分别反传 task loss
        和 EWC penalty，比较两者的梯度范数。

        为什么需要它：本代码的 Fisher 是「已经拟合到 ~100% train acc 的模型」上的
        逐样本平方梯度均值，会随收敛迅速变小；λ·F 可能比 CE 梯度小几个数量级，
        这时惩罚对优化没有任何影响（历史两次跑就是这样：λ·F 中位数仅 0.04）。
        打印的 ||grad EWC||/||grad CE|| 就是「λ 是否够大」的直接判据，
        分组表则能区分「早期层过钉」与「深层欠保护」两种失效模式。

        成本：每 task 一次前向 + 两次反传（单个 batch）。不调用 optim.step()，
        不修改 fisher_matrix/previous_params，训练步随后会把 grad 置 None。
        """
        if self.previous_params is None or self.fisher_matrix is None:
            return
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            return
        if isinstance(batch, dict):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
        else:
            images, labels = batch
            images = images.to(self.device)
            labels = labels.to(self.device)

        was_training = self.net.training
        self.net.eval()   # 与 _estimate_fisher 一致；避免更新 BN 的 running stats
        ce_sq, ewc_sq = {}, {}
        try:
            self.net.zero_grad(set_to_none=True)
            task_loss = loss_fn(self._forward_for_loss(images), labels)
            task_loss.backward()
            ce_sq = self._grad_norm_sq_by_group()

            self.net.zero_grad(set_to_none=True)
            ewc_loss = self.penalty()
            if ewc_loss.requires_grad:
                ewc_loss.backward()
                ewc_sq = self._grad_norm_sq_by_group()
        finally:
            self.net.zero_grad(set_to_none=True)
            if was_training:
                self.net.train()

        ce_total = math.sqrt(sum(ce_sq.values()))
        ewc_total = math.sqrt(sum(ewc_sq.values()))
        print("  -> Gradient balance probe (batch={0}): ||grad EWC||/||grad CE|| = "
              "{1:.4g}  (||grad EWC||={2:.4g}, ||grad CE||={3:.4g})".format(
                  len(images), ewc_total / max(ce_total, 1e-12), ewc_total, ce_total))
        groups = sorted(set(ce_sq) | set(ewc_sq))
        print("     per-group ||grad EWC||/||grad CE||: {0}".format(
            " ".join("{0}={1:.3g}".format(
                g, math.sqrt(ewc_sq.get(g, 0.0)) / max(math.sqrt(ce_sq.get(g, 0.0)), 1e-12))
                for g in groups)))

    # ------------------------------------------------------------------ #
    def _fisher_summary(self):
        """
        报告惩罚项真正施加的「等效刚度」λ·F（软饱和之后）的整体分位数与分组中位数。

        这是标定 ewc_lambda / ewc_fisher_clip_max 时该读的数字：它就是二次惩罚
        每单位²位移的弹簧常数。同时给出命中 cap 的比例 —— cap 命中的比例高说明
        软饱和已经在抹平层间重要性差异（早期层 conv1/BN 是 Fisher 的最大持有者）。
        """
        if not self.fisher_matrix:
            return
        all_f = torch.cat([f.flatten() for f in self.fisher_matrix.values()]).float()
        lam_f = self.ewc_lambda * all_f
        print("  -> Effective stiffness lambda*F: p50={0:.4g} p90={1:.4g} p99={2:.4g}"
              "  (lambda={3:g}, cap c={4:g}, at cap: {5:.3%})".format(
                  lam_f.median().item(), lam_f.quantile(0.9).item(),
                  lam_f.quantile(0.99).item(), self.ewc_lambda,
                  self.fisher_clip_max,
                  self._cap_hit_fraction(all_f)))
        # 分组时用【该组真正生效的 λ】（头用 head_lambda），否则头那一行会误导。
        by_group = {}
        for name, f in self.fisher_matrix.items():
            by_group.setdefault(_param_group(name), []).append(
                self._lambda_for(name) * f.median().item())
        print("     per-group median lambda_eff*F: {0}".format(
            " ".join("{0}={1:.3g}".format(g, float(np.median(by_group[g])))
                     for g in sorted(by_group))))
        # 明确打印生效的 λ 配置 —— 用于核对 config 是否真的传进来了
        print("  -> Effective lambda per group: {0}   "
              "(ewc_lambda={1:g}, head_lambda={2}, head_fisher_normalize={3})".format(
                  " ".join("{0}={1:g}".format(g, v)
                           for g, v in sorted(self.effective_lambdas().items())),
                  self.ewc_lambda,
                  "None(=ewc_lambda)" if self.head_lambda is None else "{0:g}".format(self.head_lambda),
                  self.head_fisher_normalize))
        if self.head_lambda is None:
            print("     [WARN] head_lambda 未设置：头与 backbone 用同一个 λ。"
                  "若要让头被保护但更松，请设 ewc_head_lambda（例如 ewc_lambda 的 1/10）。")
        elif not any(self._is_head(n) for n, _ in self._protected_named_parameters()):
            print("     [WARN] head_lambda 已设置，但没有任何参数匹配 head_prefix='{0}' —— "
                  "头可能被 exclude_prefixes 排除了，此时 head_lambda 不生效。".format(
                      self.head_prefix))

    def _cap_hit_fraction(self, all_f: Tensor) -> float:
        """
        软饱和 cap 的命中比例。

        fisher_matrix 里存的是「当前尺度」的 Fisher：未归一化时是 raw（阈值
        fisher_clip_max），归一化时是 ω（阈值 fisher_norm_max）。两者必须分开，
        否则会把 raw 尺度的阈值套到 ω 上、误报 99%+。
        """
        cap = self.fisher_norm_max if self.fisher_normalize else self.fisher_clip_max
        if not cap or cap <= 0:
            return 0.0
        return (all_f >= 0.99 * cap).float().mean().item()

    # ------------------------------------------------------------------ #
    def _forward_for_loss(self, images):
        """
        计算 CE 损失前的前向：与训练一致，但在 _estimate_fisher / 梯度探针里
        需要按 `fisher_temperature` 对 logits 做温度缩放。
        """
        logits = self.net.forward(images)
        if self.fisher_temperature != 1.0:
            logits = logits / self.fisher_temperature
        return logits

    # ------------------------------------------------------------------ #
    def _estimate_fisher(self, dataloader, loss_fn) -> dict:
        """
        Estimate the diagonal Fisher information matrix on the given dataloader.

        Fisher is approximated as the squared gradient of the loss w.r.t. each
        parameter, accumulated over the (sampled) dataset and divided by the
        number of samples when `fisher_sum_mode == 'mean'` (which makes it the
        empirical Fisher proper; 'sum' keeps the raw sum, matching the original
        DeepMind implementation's convention).

        The loss whose gradient is squared is  CE(softmax(logits / T))  with
        optional label smoothing -- see `fisher_temperature` /
        `fisher_label_smoothing`.

        :param dataloader: DataLoader yielding {"image": ..., "label": ...}
        :param loss_fn: callable(predictions, labels) -> scalar loss
        :return: (fisher dict, number of samples used)
        """
        self.net.eval()

        # initialize Fisher dict (only for parameters EWC actually constrains;
        # the excluded head/`fc` is never tracked, so it stays fully plastic)
        fisher = {}
        for name, param in self._protected_named_parameters():
            fisher[name] = torch.zeros_like(param.data).to(self.device)

        # sample a subset for efficiency
        total_samples = len(dataloader.dataset)
        sample_indices = np.random.choice(
            total_samples,
            min(self.fisher_sample_size, total_samples),
            replace=False
        )
        sampled_data = torch.utils.data.Subset(dataloader.dataset, sample_indices)
        sample_loader = torch.utils.data.DataLoader(
            sampled_data,
            batch_size=dataloader.batch_size,
            shuffle=False,
            num_workers=0
        )

        n_samples = 0
        for batch in sample_loader:
            # 兼容两种 dataloader 格式：
            #   - CifarDataSet 风格的 dict: {"image": ..., "label": ...}
            #   - TensorDataset 风格的元组: (images, labels)
            if isinstance(batch, dict):
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
            else:
                images, labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
            if labels.dim() > 1:
                labels = labels.argmax(dim=1)
            labels = labels.long()

            if self.fisher_sample_mode == "exact":
                # 逐样本反传：F = (1/N) Σ_n (∇L_n)²  —— 真正的经验 Fisher。
                # 批内平均会把 (1/B²)Σ_n ∇L_n² + (1/B²)Σ_{n≠m} ∇L_n·∇L_m 混进来，
                # 交叉项在 batch 很大时不可忽略；vdVen 2025（ICLR blogpost）
                # 在 reduced ResNet-18 / split CIFAR-10 上实测 exact 明显优于
                # batched。这里用 granularity 控制每步反传几个样本（1 = 严格 exact）。
                g = max(int(self.fisher_granularity), 1)
                # 注意：这里【不要】用 loss = loss + l.detach() 累积 —— 那样会
                # 让每一步的 autograd 图通过 Python 引用链一直活着，500 个单样本
                # 反传就是 500 份前向激活驻留显存（实测能把 23GB 卡打爆）。
                # 只需要一个标量做日志，用 .item() 立刻脱图。
                loss_sum = 0.0
                for k in range(0, len(images), g):
                    self.net.zero_grad(set_to_none=True)
                    sub = images[k:k + g]
                    logits = self._forward_for_loss(sub)
                    l = F.cross_entropy(logits, labels[k:k + g],
                                        reduction="sum" if g > 1 else "none",
                                        label_smoothing=self.fisher_label_smoothing)
                    if g == 1:
                        l = l.reshape(())
                    l.backward()
                    for name, param in self._protected_named_parameters():
                        if param.grad is not None:
                            fisher[name] += param.grad.data.pow(2)
                    loss_sum += float(l.detach())
                    del l, logits                     # 立刻释放这一步的图
                loss = torch.tensor(loss_sum, device=self.device)
            else:
                self.net.zero_grad()
                logits = self._forward_for_loss(images)
                #   'batched' -> 批内平均（等价于原实现的 loss_fn(logits, labels)）
                #   'sum'     -> 批内求和（DeepMind 口径的梯度平方和）
                loss = F.cross_entropy(
                    logits, labels,
                    reduction="sum" if self.fisher_sum_mode == "sum" else "mean",
                    label_smoothing=self.fisher_label_smoothing)
                loss.backward()
                for name, param in self._protected_named_parameters():
                    if param.grad is not None:
                        fisher[name] += param.grad.data.pow(2)

            n_samples += len(images)

        # 'batched'/'exact' 模式除以样本数得到经验 Fisher；'sum' 模式保留原始和。
        if self.fisher_sum_mode == "mean" or self.fisher_sample_mode == "exact":
            for name in fisher:
                fisher[name] /= max(n_samples, 1)

        # 全部参数都被 exclude 时 fisher 为空，下面的 max() 会崩 —— 直接返回空字典。
        if not fisher:
            print("  -> Fisher is empty (every parameter is excluded) -- no penalty this task.")
            self.net.train()
            return fisher, n_samples

        # diagnostics on the RAW (pre-saturation) Fisher: tells whether the
        # soft cap is actually binding (e.g. on the head / late layers)
        n_total = sum(f.numel() for f in fisher.values())
        raw_max = max(f.max().item() for f in fisher.values())
        if self.fisher_clip_max > 0:
            n_above = sum((f > self.fisher_clip_max).sum().item()
                          for f in fisher.values())
            print("  -> Raw Fisher: max={0:.6f}, entries > c({1:g}): {2}/{3} ({4:.3%})".format(
                raw_max, self.fisher_clip_max, n_above, n_total,
                n_above / max(n_total, 1)))
        else:
            print("  -> Raw Fisher: max={0:.6f}, soft cap disabled (c={1:g})".format(
                raw_max, self.fisher_clip_max))

        # RAW 状态下的分层尺度：这是 `fisher_normalize` 针对的问题本身
        # （raw Fisher 的层间中位数差 400~1900x）。归一化前后都打印，便于核对。
        raw_by_group = {}
        for name, f in fisher.items():
            raw_by_group.setdefault(_param_group(name), []).append(f.flatten())
        raw_all = torch.cat([t for ts in raw_by_group.values() for t in ts])
        raw_global_median = raw_all.median().item()
        print("  -> Raw Fisher median by group: {0}".format(
            " ".join("{0}={1:.3e}".format(g, torch.cat(raw_by_group[g]).median().item())
                     for g in sorted(raw_by_group))))
        print("  -> Raw Fisher global median = {0:.3e}  (imbalance p50 ratio "
              "max/min group = {1:.1f}x)".format(
                  raw_global_median,
                  (max(torch.cat(raw_by_group[g]).median().item() for g in raw_by_group)
                   / max(min(torch.cat(raw_by_group[g]).median().item()
                             for g in raw_by_group), 1e-30))))

        # 饱和。两种尺度严格分开：
        #   未归一化 -> cap 就是 fisher_clip_max（raw 尺度，历史语义）
        #   已归一化 -> cap 用 fisher_norm_max（ω 尺度，组内中位数=1）
        # 绝不能用 raw 尺度的阈值去压归一化后的 ω，否则 99%+ 的条目会被 tanh
        # 压到 c 上、归一化刚建立起来的层间平衡被抹平（已在 checkpoint 上实测到）。
        if self.fisher_normalize:
            print("  -> Soft cap deferred to the normalised scale "
                  "(fisher_norm_max={0:g}, 0=off); raw-unit fisher_clip_max={1:g} "
                  "is NOT applied to omega.".format(
                      self.fisher_norm_max, self.fisher_clip_max))
        else:
            for name in fisher:
                fisher[name] = self._soft_saturate(fisher[name])

        self.net.train()
        self._maybe_free_cuda_cache("after Fisher estimation")
        return fisher, n_samples

    # ------------------------------------------------------------------ #
    def _maybe_free_cuda_cache(self, where=""):
        """
        主动回收显存。

        为什么需要：`exact` 模式会做 n_samples 次单样本反传，每一步都会向
        PyTorch 的缓存分配器申请/归还不同尺寸的块。30 个 task 累积下来，
        `reserved but unallocated` 会持续膨胀（实测能到几百 MiB 甚至更多），
        最终触发 fragmentation 型的 OOM —— 此时 `torch.cuda.memory_allocated()`
        看起来不高，但新的分配拿不到连续空间。

        这个函数只在每个 task 结束时调用一次（成本可忽略），把未被引用的
        缓存块真正还给驱动。
        """
        if self.device.type != "cuda":
            return
        try:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            free_b, total_b = torch.cuda.mem_get_info()
            alloc = torch.cuda.memory_allocated() / 1024 ** 3
            rsvd = torch.cuda.memory_reserved() / 1024 ** 3
            print("  -> GPU mem {0} freed: allocated={1:.2f}GiB reserved={2:.2f}GiB "
                  "free={3:.2f}GiB/{4:.2f}GiB".format(
                      (where + " ") if where else "",
                      alloc, rsvd, free_b / 1024 ** 3, total_b / 1024 ** 3))
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Checkpoint support
    # ------------------------------------------------------------------ #
    def get_state(self) -> dict:
        """Return serializable state for checkpointing."""
        return {
            "fisher_matrix": self.fisher_matrix,
            "previous_params": self.previous_params,
            "previous_excluded_params": self.previous_excluded_params,
        }

    def load_state(self, state: dict):
        """Restore state from a checkpoint."""
        self.fisher_matrix = state.get("fisher_matrix", None)
        self.previous_params = state.get("previous_params", None)
        self.previous_excluded_params = state.get("previous_excluded_params", None)
