# The Geometry of Forgetting and Plasticity in Continual Learning

Code for *The geometry of forgetting and plasticity in continual learning: A
boundary-anchored three-protocol analysis framework*.

The repository contains two independent experiment tracks, `MLP/` and `Resnet/`.
Each ships its own copy of a package named `lop`, so **use one track at a time**.

## Setup

```bash
pip install -r requirements.txt          # torch 2.1.0, torchvision 0.16.0, ...
# or: ./install.sh                       # creates a venv at ~/envs/lop
# or: conda env create -f environment.yml
```

Do **not** run `pip install -e` on either track: both would install a distribution
named `lop` and overwrite each other.

## Track A — MLP on permuted MNIST

```bash
# 1) Prepare data (once). Must run from this directory: it writes data/mnist_ relatively.
cd MLP/lop/permuted_mnist
python load_mnist.py
cd ../../..

# 2) Run
cd MLP
python run_permuted_mnist.py -c temp_cfg/0.json

# Options
python run_permuted_mnist.py -c temp_cfg/0.json --gpu 1 --exp_name my_run
python run_permuted_mnist.py -c temp_cfg/vit.json     # ViT variant
```

Results: `MLP/lop/permuted_mnist/result/<exp_name>/`.

## Track B — ResNet-18 on TinyImageNet 30T5C

```bash
# 1) Prepare data (once): extract tiny-imagenet-200 so that
#    Resnet/lop/TinyImageNet_30T5C/data/ directly contains train/ and val/.
#    An empty data_path in the config means this default location.

# 2) Run (bp / cbp / ewc / l2)
cd Resnet
python run_experiment.py --config lop/TinyImageNet_30T5C/cfg/bp.json --experiment-index 0
#   other configs: cbp_nc3_rate1e3.json, ewc0.json, ewc1.json, ewc_fclamda.json, l2.json

# PredKD (registered at runtime, sources untouched)
python run_experiment_predkd.py --config lop/TinyImageNet_30T5C/cfg/predkd_tinyimagenet_5x2.json

# Pre-flight checks only (no training)
python run_experiment.py --check-only
python run_experiment_predkd.py --config <cfg> --dry-run
```

Results: `Resnet/lop/TinyImageNet_30T5C/result/<experiment_name>_gpu<id>/`.
Re-running with the same `experiment_name` resumes from the latest checkpoint; use a
new name whenever you change anything that affects model shape or algorithm.

## Rules

1. `cd` into one track and stay there; never put both tracks on `PYTHONPATH`.
2. Always use the launchers above — they pin `sys.path` and the working directory.
   Running `online_expr.py` or `TinyImageNet_30T5C_experiment.py` directly may load a
   stale `lop` from `site-packages`.
3. Do not run scripts from the repository root (there is no `lop` package there).
