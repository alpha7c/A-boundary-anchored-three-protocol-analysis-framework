#!/usr/bin/env python
"""
PredKD 启动器 —— 在不修改仓库任何原有文件的前提下，注册 `lop/algos/predkd.py`。

为什么需要这个启动器
--------------------------------------------------------------------------
`TinyImageNet_30T5C_experiment.py` 里有两处**封闭的写死逻辑**，任何新算法都无法
只靠加文件接进去：

  1. 第 152-153 行：
         self.agent = access_dict(..., choices=["bp", "cbp", "ewc"])
     access_dict 里是 `assert value in choices` —— 写 `"agent": "predkd"`
     会直接 AssertionError。

  2. 第 869 行 `_make_learner()` 调用 `build_learner(agent=...)`，而
     `learners.build_learner` 里的 agent_map 只有 bp/cbp/ewc → ValueError。

本启动器在**运行期**替换上面两处的行为（只在本次进程内生效，磁盘上什么都不改）：

  * 包一层 `access_dict`：仅当 key=="agent" 时把 "predkd"/"lwf" 加进 choices，
    其它键原样透传，行为完全不变。
  * 包一层 `build_learner`：agent 命中 predkd/lwf 时返回 PredKDLearner，
    否则原样转交给原来的工厂函数（bp/cbp/ewc 一字不改）。

如果将来你愿意直接改源码（更"原生"，也不依赖这个启动器），
README 里有一份 3 处的精确改动清单。

用法（在任意目录都可以）
--------------------------------------------------------------------------
    # 训练
    python run_experiment_predkd.py --config lop/TinyImageNet_30T5C/cfg/predkd_tinyimagenet_5x2.json

    # 换随机种子 / 结果子目录
    python run_experiment_predkd.py --config ... --experiment-index 1

    # 只检查注册是否成功、不真正训练
    python run_experiment_predkd.py --config ... --dry-run

注意：`--dry-run` 是本启动器自己的开关，会在真正开始训练前退出。
"""

import argparse
import inspect
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ #
# 0) 本启动器自己的开关（要在 experiment 的 argparse 之前摘掉）
# ------------------------------------------------------------------ #
_DRY_RUN = "--dry-run" in sys.argv
sys.argv = [a for a in sys.argv if a != "--dry-run"]

# ------------------------------------------------------------------ #
# 1) 仓库根目录优先，避免命中 site-packages 里的旧 lop 副本
# ------------------------------------------------------------------ #
if not sys.path or sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

import lop  # noqa: E402

_loaded = os.path.abspath(getattr(lop, "__file__", "") or "")
_expected = os.path.abspath(os.path.join(REPO_ROOT, "lop", "__init__.py"))
if _loaded != _expected:
    sys.stderr.write(
        "\n[run_experiment_predkd] FATAL: imported the WRONG 'lop' package.\n"
        "  期望: {0}\n  实际: {1}\n"
        "  修法: PYTHONPATH={2} python run_experiment_predkd.py ...\n".format(
            _expected, _loaded, REPO_ROOT))
    sys.exit(2)

# ------------------------------------------------------------------ #
# 2) 读 config 里的 kd_* 超参（experiment 自己不认这些键，所以由本启动器读）
# ------------------------------------------------------------------ #
def _parse_config_path(argv):
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return None


_cfg_path = _parse_config_path(sys.argv)
if not _cfg_path:
    sys.stderr.write(
        "\n[run_experiment_predkd] 必须显式给 --config。\n"
        "  例: python run_experiment_predkd.py "
        "--config lop/TinyImageNet_30T5C/cfg/predkd_tinyimagenet_5x2.json\n\n")
    sys.exit(2)

with open(_cfg_path, "r", encoding="utf-8") as _f:
    _CFG = json.load(_f)

# 所有 kd_* 键都当作 PredKDLearner 的超参；未知的过滤掉并提示，避免服务器上
# 因为 config 多写了一个键就直接 TypeError 挂掉。
from lop.algos.predkd import PredKDLearner  # noqa: E402

_valid = set(inspect.signature(PredKDLearner.__init__).parameters) - {"self", "net", "optim",
                                                                     "loss_fn", "device"}
KD_KWARGS = {}
for _k, _v in _CFG.items():
    if not _k.startswith("kd_"):
        continue
    if _k in _valid:
        KD_KWARGS[_k] = _v
    else:
        sys.stderr.write("[run_experiment_predkd] 警告: config 里的 '%s' 不是 "
                         "PredKDLearner 的参数，已忽略\n" % _k)

KD_AGENTS = ("predkd", "lwf")

if _CFG.get("agent") not in KD_AGENTS:
    sys.stderr.write(
        "\n[run_experiment_predkd] 警告: config 里 agent=%r，不是 %s 之一。\n"
        "  本启动器只注册 PredKD；这次运行会走原来 bp/cbp/ewc 的路径。\n\n"
        % (_CFG.get("agent"), "/".join(repr(a) for a in KD_AGENTS)))

# ------------------------------------------------------------------ #
# 3) 打补丁（只改本进程内存里的引用，磁盘文件不动）
# ------------------------------------------------------------------ #
import lop.TinyImageNet_30T5C.TinyImageNet_30T5C_experiment as _exp  # noqa: E402
import lop.TinyImageNet_30T5C.learners as _learners  # noqa: E402

_orig_access_dict = _exp.access_dict
_orig_build_learner = _learners.build_learner


def _access_dict_patched(dict_to_check, key, default, val_type=None, choices=None):
    """仅在 key=="agent" 时把 PredKD 的名字加进白名单，其余完全透传。"""
    if key == "agent" and choices is not None:
        choices = list(choices) + [a for a in KD_AGENTS if a not in choices]
    return _orig_access_dict(dict_to_check, key, default, val_type=val_type, choices=choices)


def _build_learner_patched(agent, net, optim, loss_fn, device, **kwargs):
    """agent 命中 PredKD 时返回 PredKDLearner，否则原样转交原工厂。"""
    if agent in KD_AGENTS:
        # experiment 的 _learner_kwargs 里带过来的 weight_decay 优先（与 bp/cbp/ewc 同源）
        kw = dict(KD_KWARGS)
        if "weight_decay" in kwargs:
            kw["weight_decay"] = kwargs["weight_decay"]
        return PredKDLearner(net=net, optim=optim, loss_fn=loss_fn,
                             device=device, **kw)
    return _orig_build_learner(agent=agent, net=net, optim=optim, loss_fn=loss_fn,
                               device=device, **kwargs)


# 两处都要打：experiment 模块在第 72 行把 build_learner import 进了自己的命名空间
_exp.build_learner = _build_learner_patched
_learners.build_learner = _build_learner_patched
_exp.access_dict = _access_dict_patched


# ------------------------------------------------------------------ #
# 3b) 第三处封闭校验：__init__ 里 joint_agent 也写死了白名单
#         if self.joint_agent not in ("bp", "cbp", "ewc"): raise ValueError
#     而 joint_agent 缺省时是 "null -> 跟随 agent"，于是 agent="predkd" 会在这里
#     再炸一次。joint 阶段本来就不会调用 after_task，PredKD 在 joint 里等价于 BP，
#     所以直接把缺省的 joint_agent 落成 "bp" 是语义正确的（也是 bp_base32.json
#     里注释推荐的"干净上界"做法）。
#     实现上只包装本进程的 json.load，且只对 agent 属于 PredKD 的配置生效。
# ------------------------------------------------------------------ #
_orig_json_load = json.load


def _json_load_patched(fp, *args, **kwargs):
    data = _orig_json_load(fp, *args, **kwargs)
    try:
        if isinstance(data, dict) and data.get("agent") in KD_AGENTS:
            if data.get("joint_agent") in (None, "", "same", "auto"):
                data["joint_agent"] = "bp"
                print("[run_experiment_predkd] joint_agent 缺省 -> 自动设为 'bp'"
                      "（joint 阶段无 after_task，PredKD 与 BP 等价）")
    except Exception:
        pass
    return data


json.load = _json_load_patched

# ------------------------------------------------------------------ #
# 4) 自检（只用来看，不中止；sync_check 是仓库自带的同步完整性检查）
# ------------------------------------------------------------------ #
print("=" * 78)
print("[run_experiment_predkd] python : {0}".format(sys.executable))
print("[run_experiment_predkd] lop    : {0}".format(_loaded))
print("[run_experiment_predkd] config : {0}".format(os.path.abspath(_cfg_path)))
print("[run_experiment_predkd] agent  : {0!r}".format(_CFG.get("agent")))
print("[run_experiment_predkd] kd_*   : {0}".format(
    json.dumps(KD_KWARGS, ensure_ascii=False, sort_keys=True)))
print("=" * 78)
sys.stdout.flush()

try:
    from sync_check import check as _sync_check
    _problems = _sync_check(verbose=False)
    if _problems:
        sys.stderr.write("[run_experiment_predkd] sync_check 报告 {0} 项，"
                         "仅为提示，不中止（新文件不影响原有同步）:\n".format(len(_problems)))
        for _p in _problems:
            sys.stderr.write("    {0}\n".format(_p))
except Exception as _e:
    sys.stderr.write("[run_experiment_predkd] sync_check 跳过: {0}: {1}\n"
                     % (type(_e).__name__, _e))

if _DRY_RUN:
    print("\n[run_experiment_predkd] --dry-run：注册检查（未开始训练）")
    ok = True
    if _exp.build_learner is not _build_learner_patched:
        print("  [FAIL] experiment 模块的 build_learner 未被替换")
        ok = False
    else:
        print("  [ok] experiment.build_learner -> PredKD 工厂")
    if _exp.access_dict is not _access_dict_patched:
        print("  [FAIL] experiment 模块的 access_dict 未被替换")
        ok = False
    else:
        print("  [ok] experiment.access_dict -> 白名单补丁")
    # 真正验证白名单不会再 assert
    try:
        _probe = {"agent": "predkd"}
        _got = _exp.access_dict(_probe, "agent", "bp", str, choices=["bp", "cbp", "ewc"])
        print("  [ok] agent='predkd' 通过白名单检查（返回 {0!r}）".format(_got))
    except AssertionError:
        print("  [FAIL] agent='predkd' 仍被白名单 assert 拦下")
        ok = False
    print("\n  结论: {0}".format("注册成功，可以去掉 --dry-run 正式训练"
                                 if ok else "注册失败，请把上面的输出发回来"))
    sys.exit(0 if ok else 1)

# ------------------------------------------------------------------ #
# 5) 正式启动（experiment 自己的 argparse 会解析剩下的参数）
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    _exp.main()
