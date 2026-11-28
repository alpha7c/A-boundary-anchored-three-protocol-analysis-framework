#!/usr/bin/env python
"""
PredKD 算法块自检 —— 在服务器上部署后先跑这个，确认数学与接口都对。

    python test_predkd_unit.py

覆盖 7 项：
  1. _kd_loss 与手写公式一致（T²·KL，概率口径）
  2. teacher==student 时 KD 损失与梯度都为 0
  3. kd_alpha>0 确实改变了参数更新（KD 不是死代码）
  4. 没有 teacher（task 0）时，一次更新与纯 SGD+CE 完全一致
  5. after_task 快照 teacher，权重一致且 requires_grad=False
  6. get_state / load_state 往返（断点续跑）
  7. kd_bce=True 与可选的 EWC 分支都能构造并通过一步
退出码 0 = 全过。
"""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path and sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

from lop.algos.predkd import PredKDLearner

torch.manual_seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K, D = 5, 16

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print("  [{0}] {1}{2}".format("PASS" if ok else "FAIL", name,
                                  ("  " + detail) if detail else ""))


class TinyNet(nn.Module):
    """最小可训练模块（只要 forward / parameters / state_dict 就够 PredKD 用）。"""

    def __init__(self, d=D, k=K):
        super().__init__()
        self.fc = nn.Linear(d, k)

    def forward(self, x):
        return self.fc(x)


def make(net=None, alpha=0.5, temp=2.0, bce=False, clip=0.0, ewc=0.0):
    net = TinyNet().to(DEV) if net is None else net
    optim = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.0)
    learner = PredKDLearner(net, optim, nn.CrossEntropyLoss(), DEV,
                            kd_alpha=alpha, kd_temp=temp, kd_bce=bce,
                            kd_grad_clip_norm=clip, weight_decay=0.0,
                            kd_ewc_lambda=ewc, kd_ewc_fisher_sample_size=8)
    return net, optim, learner


x = torch.randn(8, D, device=DEV)
y_idx = torch.randint(0, K, (8,), device=DEV)
y_oh = F.one_hot(y_idx, K).float()

print("\n" + "=" * 74)
print("PredKD 自检   device={0}  K={1}  D={2}".format(DEV, K, D))
print("=" * 74)

# ---------------------------------------------------------------- 1
net, optim, learner = make()
with torch.no_grad():
    z = net(x)
    zt = z + 0.3 * torch.randn_like(z)
T = learner.kd_temp
manual = F.kl_div(F.log_softmax(z / T, dim=1), F.softmax(zt / T, dim=1),
                  reduction="batchmean") * (T * T)
got = learner._kd_loss(z, zt)
check("1) _kd_loss == T^2 * KL(log_softmax(z/T) || softmax(zt/T))",
      torch.allclose(got, manual, atol=1e-6),
      "got={0:.8f} manual={1:.8f}".format(float(got), float(manual)))

# 概率口径的等价性：LwF 的 (p)^{1/T} 归一化 == softmax(logit/T)
p_t = F.softmax(zt, dim=1)
lwf_like = (p_t ** (1.0 / T)) / (p_t ** (1.0 / T)).sum(1, keepdim=True)
same = torch.allclose(lwf_like, F.softmax(zt / T, dim=1), atol=1e-6)
check("1b) LwF Eq.4 的 (p)^(1/T) 归一化 == softmax(logit/T)", same)

# ---------------------------------------------------------------- 2
zero = learner._kd_loss(z, z.clone())
check("2) teacher==student 时 KD 损失为 0", float(zero) < 1e-7,
      "loss={0:.2e}".format(float(zero)))

# ---------------------------------------------------------------- 3
def one_step(alpha, teacher_state=None):
    torch.manual_seed(1)
    net, optim, learner = make(alpha=alpha)
    if teacher_state is not None:
        learner.teacher = copy.deepcopy(net)
        learner.teacher.load_state_dict(teacher_state)
        learner.teacher.eval()
        for p in learner.teacher.parameters():
            p.requires_grad_(False)
    before = copy.deepcopy(net.state_dict())
    learner.learn(x, y_oh)
    return {k: (net.state_dict()[k] - before[k]) for k in before}


# 先造一个"旧模型"作为 teacher：与当前模型不同
torch.manual_seed(7)
old_net = TinyNet().to(DEV)
old_sd = copy.deepcopy(old_net.state_dict())

d_a0 = one_step(0.0, old_sd)
d_a5 = one_step(0.5, old_sd)
delta = max(float((d_a0[k] - d_a5[k]).abs().max()) for k in d_a0)
check("3) kd_alpha>0 改变了参数更新（KD 生效）", delta > 1e-6,
      "max|ΔW(alpha0)-ΔW(alpha.5)| = {0:.3e}".format(delta))

# ---------------------------------------------------------------- 4
torch.manual_seed(3)
net_a, optim_a, learner_a = make(alpha=0.5)          # 无 teacher
sd0 = copy.deepcopy(net_a.state_dict())
learner_a.learn(x, y_oh)                              # == 纯 SGD + CE
torch.manual_seed(3)
net_b = TinyNet().to(DEV)
net_b.load_state_dict(sd0)
optim_b = torch.optim.SGD(net_b.parameters(), lr=0.1, momentum=0.0)
optim_b.zero_grad()
nn.CrossEntropyLoss()(net_b(x), y_oh).backward()
optim_b.step()
same4 = all(torch.allclose(net_a.state_dict()[k], net_b.state_dict()[k], atol=1e-7)
            for k in sd0)
check("4) task 0（无 teacher）== 纯 SGD+CE", same4)

# ---------------------------------------------------------------- 5
net, optim, learner = make()
learner.after_task(None)
ok5 = (learner.teacher is not None
       and all(torch.equal(learner.teacher.state_dict()[k], net.state_dict()[k]) for k in net.state_dict())
       and all(not p.requires_grad for p in learner.teacher.parameters())
       and not learner.teacher.training)
check("5) after_task 快照 teacher（权重一致 / 冻结 / eval 模式）", ok5)

# ---------------------------------------------------------------- 6
state = learner.get_state()
net2, optim2, learner2 = make()
learner2.load_state(state)
ok6 = (learner2.teacher is not None
       and all(torch.equal(learner2.teacher.state_dict()[k], learner.teacher.state_dict()[k])
               for k in learner.teacher.state_dict()))
check("6) get_state / load_state 往返（teacher 恢复）", ok6)

# ---------------------------------------------------------------- 7
ok7 = True
try:
    n7, o7, l7 = make(bce=True)
    l7.after_task(None)
    l7.learn(x, y_oh)
except Exception as e:
    ok7 = False
    print("     kd_bce 异常:", e)
try:
    n8, o8, l8 = make(ewc=1.0)
    l8.ewc.after_task(torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y_idx), batch_size=8), nn.CrossEntropyLoss())
    l8.after_task(None)
    l8.learn(x, y_oh)
except Exception as e:
    ok7 = False
    print("     kd_ewc 异常:", e)
check("7) kd_bce=True / kd_ewc_lambda>0 都能走完一步", ok7)

# ---------------------------------------------------------------- 汇总
n_pass = sum(1 for _, ok, _ in results if ok)
print("=" * 74)
print("结果: {0}/{1} 通过".format(n_pass, len(results)))
print("=" * 74 + "\n")
sys.exit(0 if n_pass == len(results) else 1)
