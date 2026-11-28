#!/usr/bin/env python
"""启动器 —— 强制从本仓库的 lop 包导入，并在启动前做同步完整性自检。

为什么需要它：
    直接 `python lop/TinyImageNet_30T5C/TinyImageNet_30T5C_experiment.py` 时，
    Python 把 sys.path[0] 设成【脚本所在目录】(lop/TinyImageNet_30T5C/)，
    而 cwd 不在 sys.path 里。于是脚本里的 `from lop.nets... import ...`
    会去 site-packages 或别处找 lop，可能命中一个**旧副本**，表现为
        TypeError: build_resnet18() got an unexpected keyword argument 'base_channels'
    这类"文件明明改过却报旧签名"的诡异错误。

本启动器做的事（对标 Docker 离线环境，零环境改动、不需要 pip / 网络）：
    1. 把仓库根目录插到 sys.path[0]（比 site-packages 优先）
    2. 断言 lop 确实来自本仓库，否则给出可读错误 + 修复建议
    3. 跑 sync_check 的完整自检（9 项），任何改动缺失都会明确列出
    4. 再调用真正的 main()，命令行参数原样透传

用法（在任意目录都可以）：
    python run_experiment.py --config lop/TinyImageNet_30T5C/cfg/<config>.json

    # 只看自检、不启动训练
    python run_experiment.py --check-only

    # 参数不对时跳过自检（不建议）
    python run_experiment.py --skip-check --config ...
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ #
# 0) 解析本项目自己的两个开关（要与 experiment 的 argparse 分开处理）
# ------------------------------------------------------------------ #
_check_only = "--check-only" in sys.argv
_skip_check = "--skip-check" in sys.argv
sys.argv = [a for a in sys.argv if a not in ("--check-only", "--skip-check")]

# ------------------------------------------------------------------ #
# 1) 仓库根目录优先
# ------------------------------------------------------------------ #
if not sys.path or sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

# ------------------------------------------------------------------ #
# 2) 先校验 lop 包本身，避免后面出现难以理解的报错
# ------------------------------------------------------------------ #
import lop  # noqa: E402

_loaded = os.path.abspath(getattr(lop, "__file__", "") or "")
_expected = os.path.abspath(os.path.join(REPO_ROOT, "lop", "__init__.py"))

if _loaded != _expected:
    sys.stderr.write(
        "\n" + "=" * 78 + "\n"
        "[run_experiment] FATAL: imported the WRONG 'lop' package.\n"
        "  期望: {0}\n"
        "  实际: {1}\n"
        "\n"
        "说明 site-packages 里有一份旧的 lop 抢先被加载了。三种修法：\n"
        "  A) 卸载旧副本（需要能跑 pip，离线可用 --no-build-isolation）:\n"
        "         pip uninstall lop -y\n"
        "  B) 在 site-packages 里放一个 .pth 指向本仓库（纯离线，推荐）:\n"
        "         echo {2} | sudo tee $(python -c \"import site;print(site.getsitepackages()[0])\")/lop_repo.pth\n"
        "  C) 设置 PYTHONPATH（临时）:\n"
        "         PYTHONPATH={2} python run_experiment.py ...\n"
        "".format(_expected, _loaded, REPO_ROOT)
        + "=" * 78 + "\n"
    )
    sys.exit(2)

# ------------------------------------------------------------------ #
# 3) 同步完整性自检
# ------------------------------------------------------------------ #
problems = []
if not _skip_check:
    try:
        from sync_check import check as _check
        problems = _check(verbose=True)
    except Exception as _e:
        sys.stderr.write("[run_experiment] 自检本身出错: %s: %s\n" % (type(_e).__name__, _e))
        problems = [("sync_check.py", "自检模块", str(_e))]

if _check_only:
    sys.exit(0 if not problems else 1)

if problems:
    sys.stderr.write(
        "\n[run_experiment] 有 {0} 项改动缺失，为避免用错代码跑实验，已中止。\n"
        "  确认要强行启动请加 --skip-check\n\n".format(len(problems)))
    sys.exit(3)

# ------------------------------------------------------------------ #
# 4) 正式启动
# ------------------------------------------------------------------ #
from lop.TinyImageNet_30T5C.TinyImageNet_30T5C_experiment import main  # noqa: E402

if __name__ == "__main__":
    print("[run_experiment] python : {0}".format(sys.executable))
    print("[run_experiment] lop    : {0}".format(_loaded))
    sys.stdout.flush()
    main()
