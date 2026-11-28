#!/usr/bin/env bash
# ============================================================
# 环境安装脚本（两条实验线共用）
#
# 本仓库**不需要** `pip install -e .`：
#   MLP/   与 Resnet/   各自内置一份同名 `lop` 包，
#   安装任意一个都会顶掉另一个（两个发行版都叫 lop）。
#   运行方式见 README.md「运行纪律」。
#
# 用法：
#   ./install.sh            # 创建 ~/envs/lop 并安装 requirements.txt
#   ./install.sh --cpu      # 同上，但装 CPU 版 torch
# ============================================================
set -euo pipefail

ENV_NAME="${ENV_NAME:-lop}"
ENV_ROOT="${ENV_ROOT:-$HOME/envs}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TORCH_INDEX=""
if [[ "${1:-}" == "--cpu" ]]; then
    TORCH_INDEX="--index-url https://download.pytorch.org/whl/cpu"
fi

echo "[1/3] 创建虚拟环境: $ENV_ROOT/$ENV_NAME"
mkdir -p "$ENV_ROOT"
python3 -m venv "$ENV_ROOT/$ENV_NAME"
# shellcheck disable=SC1091
source "$ENV_ROOT/$ENV_NAME/bin/activate"

echo "[2/3] 升级 pip"
pip install --upgrade pip

echo "[3/3] 安装依赖"
if [[ -n "$TORCH_INDEX" ]]; then
    pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 $TORCH_INDEX
fi
pip install -r "$REPO_ROOT/requirements.txt"

cat <<EOF

安装完成。

请把下面一行加入 ~/.bashrc 或 ~/.zshrc：
    source $ENV_ROOT/$ENV_NAME/bin/activate

然后按 README.md 分别运行两条实验线，例如：
    cd MLP    && python run_permuted_mnist.py -c temp_cfg/0.json
    cd Resnet && python run_experiment.py --config lop/TinyImageNet_30T5C/cfg/bp.json

注意：两个分支各自带一份 `lop` 包，请一次只使用其中一个。
EOF
