"""同步完整性自检 —— 一次性确认服务器上的代码是否包含了全部改动。

为什么需要这个：
    之前反复出现"文件改了但运行的是旧副本 / 只同步了一部分文件"，
    表现成 TypeError / AttributeError 这类看不出根因的错误，浪费了很多轮。
    这个模块把本次所有改动编码成可执行的断言，任何一项缺失都会明确报出来。

用法：
    # 单独检查（不启动训练）
    python sync_check.py

    # 在启动器里自动调用（run_experiment.py 已集成）
    from sync_check import check
    problems = check()

退出码：0 = 全部就位；1 = 有缺失（会列出具体项）。
"""
import importlib
import inspect
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


class _Warn(Exception):
    """非阻断项：会打印出来，但不阻止启动。"""


def _has_param(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False


def _has_attr(obj, name):
    return hasattr(obj, name)


def _src_contains(module, needle):
    try:
        return needle in inspect.getsource(module)
    except (OSError, TypeError):
        return False


def _func_has_no_grad(func):
    """函数是否被 @torch.no_grad() 装饰。"""
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        return False
    # 取 def 之前最近的非空行
    lines = [l.strip() for l in src.splitlines()]
    for i, l in enumerate(lines):
        if l.startswith("def "):
            for prev in reversed(lines[:i]):
                if prev:
                    return "no_grad" in prev
            return False
    return False


# 每一项: (文件, 描述, 检查函数)
def _checks():
    out = []

    # ---------- 1. lop/nets/torchvision_modified_resnet.py ----------
    def c1():
        from lop.nets.torchvision_modified_resnet import build_resnet18, ResNet
        assert _has_param(build_resnet18, "base_channels"), \
            "build_resnet18 没有 base_channels 参数"
        assert _has_param(build_resnet18, "stem_stride"), \
            "build_resnet18 没有 stem_stride 参数"
        assert _has_param(ResNet.__init__, "base_channels"), \
            "ResNet.__init__ 没有 base_channels 参数"
        return "base_channels / stem_stride"

    out.append(("lop/nets/torchvision_modified_resnet.py", "网络容量参数（降容量必需）", c1))

    # ---------- 2. lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py ----------
    def c2():
        import lop.TinyImageNet_30T5C.TinyImageNet_30T5C_experiment as E
        cls = E.TinyImageNet30T5CExperiment
        assert _has_attr(cls, "_gpu_mem_probe"), "_gpu_mem_probe 不存在（显存探针）"
        assert _has_attr(cls, "_free_gpu_cache"), "_free_gpu_cache 不存在（task 边界回收）"
        src = inspect.getsource(cls.__init__)
        assert "net_base_channels" in src, "__init__ 里没有 net_base_channels"
        assert "num_classes_to_use" in src, "__init__ 里没有 num_classes_to_use"
        assert "head_lambda" in src, "__init__ 里没有 head_lambda 透传"
        return "探针 / 回收 / 容量 / 类别数 / 头λ"

    out.append(("lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py",
                "实验主流程改动", c2))

    # ---------- 3. 分配器配置不能含 expandable_segments ----------
    def c3():
        import lop.TinyImageNet_30T5C.TinyImageNet_30T5C_experiment as E
        src = inspect.getsource(E)
        # 只检查真正赋值的地方（注释里提到是允许的）
        for line in src.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            if "PYTORCH_CUDA_ALLOC_CONF" in s and "setdefault" in s:
                continue
            if "expandable_segments" in s and ("=" in s) and not s.startswith("#"):
                # 允许出现在字符串常量/注释性说明中，但不允许作为配置值
                if '"expandable_segments' in s or "'expandable_segments" in s:
                    raise AssertionError(
                        "默认配置里仍然启用了 expandable_segments（PyTorch<=2.3 会崩）: " + s)
        return "未启用 expandable_segments"

    out.append(("lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py",
                "CUDA 分配器安全配置", c3))

    # ---------- 4. lop/neural_collapse_original.py ----------
    def c4():
        import lop.neural_collapse_original as N
        assert _func_has_no_grad(N._get_feature_means), \
            "_get_feature_means 缺少 @torch.no_grad()（OOM 主因之一）"
        assert _func_has_no_grad(N.NC1), "NC1 缺少 @torch.no_grad()"
        assert _func_has_no_grad(N.NC4), "NC4 缺少 @torch.no_grad()"
        return "_get_feature_means / NC1 / NC4 均有 no_grad"

    out.append(("lop/neural_collapse_original.py", "NC 计算的 no_grad（显存）", c4))

    # ---------- 5. lop/algos/resnet_ewc.py ----------
    def c5():
        from lop.algos.resnet_ewc import ResNetEWC
        params = inspect.signature(ResNetEWC.__init__).parameters
        need = ["fisher_normalize", "fisher_norm_scope", "fisher_norm_max",
                "fisher_sample_mode", "fisher_granularity", "penalty_reduction",
                "head_lambda", "head_prefix", "head_fisher_normalize"]
        missing = [n for n in need if n not in params]
        assert not missing, "ResNetEWC 缺少参数: %s" % missing
        assert _has_attr(ResNetEWC, "_probe_gradient_balance"), \
            "缺少 _probe_gradient_balance"
        return "分组λ / 独立归一化 / exact / 探针"

    out.append(("lop/algos/resnet_ewc.py", "EWC 算法改动", c5))

    # ---------- 6. lop/algos/res_gnt.py（CBP）----------
    def c6():
        from lop.algos.res_gnt import ResGnT
        assert _has_attr(ResGnT, "rebind"), "ResGnT 缺少 rebind（CBP 从 checkpoint 恢复必需）"
        assert _has_attr(ResGnT, "__setstate__"), "ResGnT 缺少 __setstate__"
        return "rebind / __setstate__"
    out.append(("lop/algos/res_gnt.py", "CBP 恢复修复", c6))

    # ---------- 7. lop/TinyImageNet_30T5C/learners.py ----------
    def c7():
        import lop.TinyImageNet_30T5C.learners as L
        src = inspect.getsource(L)
        assert "head_lambda" in src, "learners.py 没有 head_lambda 透传"
        assert "rebind" in src, "learners.py 没调用 resgnt.rebind"
        # build_learner 白名单要包含新参数
        assert "fisher_sample_mode" in src, "build_learner 白名单缺 fisher_sample_mode"
        return "头λ透传 / rebind 调用 / 白名单"
    out.append(("lop/TinyImageNet_30T5C/learners.py", "learner 改动", c7))

    # ---------- 8. 配置文件存在 ----------
    #   注意：这一项只作为【警告】，不阻断启动 —— 因为你可能在服务器上改过名字。
    def c8():
        cfg_dir = os.path.join(REPO_ROOT, "lop", "TinyImageNet_30T5C", "cfg")
        need = ["ewc_base32_lam1_head0p1.json",
                "ewc_normalized_layernorm.json",
                "task_continual_learning.json"]
        missing = [f for f in need if not os.path.exists(os.path.join(cfg_dir, f))]
        if missing:
            raise _Warn("缺失 %s（如果你在服务器上改过名，可忽略）" % missing)
        return "%d 个 config 齐全" % len(need)
    out.append(("lop/TinyImageNet_30T5C/cfg/*.json", "配置文件", c8))

    # ---------- 9. 确认 lop 来自本仓库 ----------
    def c9():
        import lop
        got = os.path.abspath(getattr(lop, "__file__", "") or "")
        want = os.path.join(REPO_ROOT, "lop", "__init__.py")
        assert got == os.path.abspath(want), \
            "lop 不是从本仓库加载的\n     期望: %s\n     实际: %s" % (want, got)
        return got
    out.append(("<import path>", "lop 来自本仓库", c9))

    return out


def check(verbose=True):
    """返回 problems 列表（空 = 全部通过）。警告项只打印，不计入 problems。"""
    problems = []
    warnings = []
    results = []
    for target, desc, fn in _checks():
        try:
            info = fn()
            results.append(("ok", target, desc, info))
        except _Warn as e:
            results.append(("warn", target, desc, str(e)))
            warnings.append((target, desc, str(e)))
        except AssertionError as e:
            results.append(("miss", target, desc, str(e)))
            problems.append((target, desc, str(e)))
        except Exception as e:
            msg = "%s: %s" % (type(e).__name__, e)
            results.append(("miss", target, desc, msg))
            problems.append((target, desc, msg))

    if verbose:
        mark = {"ok": "[OK]  ", "warn": "[WARN]", "miss": "[MISS]"}
        print("=" * 78)
        print("同步完整性自检  (仓库: %s)" % REPO_ROOT)
        print("=" * 78)
        for st, target, desc, info in results:
            print("  %s  %-46s %s" % (mark[st], target, desc))
            if info:
                for line in str(info).splitlines():
                    print("        %s" % line)
        print("-" * 78)
        n_ok = sum(1 for r in results if r[0] == "ok")
        if problems:
            print("结果: %d/%d 通过，%d 项缺失，%d 项警告" % (
                n_ok, len(results), len(problems), len(warnings)))
            print("请同步上面标 [MISS] 对应的文件后重试。")
        elif warnings:
            print("结果: %d/%d 通过，%d 项警告（不阻断启动）" % (
                n_ok, len(results), len(warnings)))
        else:
            print("结果: %d/%d 全部通过 —— 代码同步完整，可以启动训练。" % (
                n_ok, len(results)))
        print("=" * 78)
        sys.stdout.flush()

    return problems


if __name__ == "__main__":
    sys.exit(0 if not check() else 1)
