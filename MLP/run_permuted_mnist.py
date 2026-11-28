#!/usr/bin/env python
"""permuted MNIST 启动器 —— 保证「用对代码 + 用对工作目录」。

为什么需要它
--------------------------------------------------------------------------
1) `lop/permuted_mnist/online_expr.py` 里是 `from lop.algos... import ...`，
   而直接 `python lop/permuted_mnist/online_expr.py` 时 sys.path[0] 被设成
   【脚本所在目录】(lop/permuted_mnist/)，`MLP/` 本身不在 sys.path 上。
   本仓库**不建议** `pip install`（两个分支各带一份同名 `lop` 包，安装会互相顶掉），
   所以这里把 `MLP/` 插到 sys.path[0]，并断言 `lop` 确实来自本目录。

2) `online_expr.py` 用 **cwd 相对路径**读 `data/mnist_`、写 `result/<exp_name>/`，
   所以必须先 chdir 到 `lop/permuted_mnist/`。

用法（在任意目录都可以）
--------------------------------------------------------------------------
    python run_permuted_mnist.py -c temp_cfg/0.json
    python run_permuted_mnist.py -c temp_cfg/vit.json --gpu 1 --exp_name my_run

首次使用前先生成数据：
    python lop/permuted_mnist/load_mnist.py
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(HERE, "lop", "permuted_mnist")
SCRIPT = os.path.join(RUN_DIR, "online_expr.py")

# ------------------------------------------------------------------ #
# 1) 本目录优先于 site-packages
# ------------------------------------------------------------------ #
if not sys.path or os.path.abspath(sys.path[0]) != os.path.abspath(HERE):
    sys.path.insert(0, HERE)

import lop  # noqa: E402

_loaded = os.path.abspath(getattr(lop, "__file__", "") or "")
_expected = os.path.abspath(os.path.join(HERE, "lop", "__init__.py"))

if _loaded != _expected:
    sys.stderr.write(
        "\n" + "=" * 78 + "\n"
        "[run_permuted_mnist] FATAL: imported the WRONG 'lop' package.\n"
        "  期望: {0}\n"
        "  实际: {1}\n"
        "\n"
        "说明 site-packages 里有一份 lop（可能是 Resnet/ 分支装的）抢先被加载了。\n"
        "修法（任选其一）：\n"
        "  A) 卸载：pip uninstall lop -y\n"
        "  B) 临时指定：PYTHONPATH={2} python run_permuted_mnist.py ...\n"
        "".format(_expected, _loaded, HERE)
        + "=" * 78 + "\n")
    sys.exit(2)

if not os.path.isfile(SCRIPT):
    sys.stderr.write("[run_permuted_mnist] 找不到入口脚本: {0}\n".format(SCRIPT))
    sys.exit(2)

# ------------------------------------------------------------------ #
# 2) chdir：data/ 与 result/ 都是相对它解析的
# ------------------------------------------------------------------ #
os.chdir(RUN_DIR)

if __name__ == "__main__":
    print("[run_permuted_mnist] python : {0}".format(sys.executable))
    print("[run_permuted_mnist] lop    : {0}".format(_loaded))
    print("[run_permuted_mnist] cwd    : {0}".format(os.getcwd()))
    sys.stdout.flush()
    # 以 __main__ 方式执行原脚本：它的 `if __name__ == "__main__"` 分支会正常触发，
    # sys.argv 原样透传（-c / --gpu / --exp_name ...）。
    runpy.run_path(SCRIPT, run_name="__main__")
