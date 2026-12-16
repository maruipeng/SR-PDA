# cd_utils.py
# ---------------------------------------------------------------------------
# 第 5 章跨域实验共享工具库
#   - 数据集加载 (ChannelMatDataset, 与 baseline_dualncfa.py 一致)
#   - DualNCFA-Net 主干构建/加载 (与 train_sr_c2pda.py 一致)
#   - 信号增广 (weak/strong/相位/频偏/多径/加噪), 供无监督对比方法使用
#   - 源域类别原型
#   - 通用 DA 损失基元: 多核 MMD / Deep CORAL / 梯度反转层 / 熵 / MCC
#   - 统一评估 evaluate_snr -> 标准 JSON block (对齐 baseline / SR-PDA 口径)
#   - JSON / npz 保存
#
# 说明: 本文件不依赖缺失的 train_sgc2pda(sg) 模块, 仅依赖 DualNCFA 模型文件与
#       viz_metrics.py, 便于第 5 章对比实验独立运行.
# ---------------------------------------------------------------------------
from __future__ import annotations

import math
import os
import random

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset, DataLoader, Subset

# ============================================================================
# 全局常量 (类序须与 SR-PDA / baseline 完全一致)
# 0=BPSK 1=QPSK 2=8PSK 3=16QAM 4=64QAM 5=PAM4 6=GFSK 7=CPFSK 8=WBFM 9=AM-DSB 10=AM-SSB
# ============================================================================
MODULATION_TYPES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4",
                    "GFSK", "CPFSK", "WBFM", "AM-DSB", "AM-SSB"]
NUM_CLASSES = len(MODULATION_TYPES)
SNR_FULL = list(range(-20, 19, 2))            # -20, -18, ..., 18

CONFUSION_PAIRS = ((1, 2), (3, 4))            # (QPSK,8PSK), (16QAM,64QAM)
CONFUSION_GROUPS = ([1, 2], [3, 4])
CONFUSION_CLASSES = sorted({c for p in CONFUSION_PAIRS for c in p})

EPS = 1e-8


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# 数据集
# ============================================================================
class ChannelMatDataset(Dataset):
    """通用 .mat 调制数据集加载器 (与 baseline_dualncfa.py 完全一致)."""

    def __init__(self, mat_path, normalize=True):
        with h5py.File(mat_path, 'r') as f:
            iq_key = label_key = snr_key = None
            for key in f.keys():
                if key.startswith('IQ_'):
                    iq_key = key
                    prefix = key[3:]
                    label_key = f'labels_{prefix}'
                    snr_key = f'snr_{prefix}'
                    break
            if iq_key is None:
                raise KeyError(f"No 'IQ_*' dataset found in {mat_path}")
            IQ = f[iq_key][()]
            labels = f[label_key][()]
            snr = f[snr_key][()]

            if IQ.ndim == 3:
                if IQ.shape[0] == 128 and IQ.shape[1] == 2:
                    IQ = np.transpose(IQ, (2, 1, 0))
                elif IQ.shape[1] == 128 and IQ.shape[2] == 2:
                    IQ = np.transpose(IQ, (0, 2, 1))

            if labels.ndim == 2:
                labels = labels.flatten()
            if snr.ndim == 2:
                snr = snr.flatten()

            IQ = np.asarray(IQ, dtype=np.float32)
            if normalize:
                pow_ = (IQ ** 2).mean(axis=(1, 2), keepdims=True).clip(min=1e-8)
                IQ = IQ / np.sqrt(pow_)

            self.IQ = torch.from_numpy(IQ)
            self.labels = torch.tensor(np.asarray(labels).squeeze(), dtype=torch.long)
            self.snr = torch.tensor(np.asarray(snr).squeeze(), dtype=torch.float32)
            assert len(self.IQ) == len(self.labels) == len(self.snr)

        print(f"[Mat] {os.path.basename(mat_path)}: N={len(self.labels)}, "
              f"shape={tuple(self.IQ.shape)}, "
              f"snr=[{int(self.snr.min())},{int(self.snr.max())}], "
              f"classes={int(self.labels.max()) + 1}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.IQ[idx], self.labels[idx], self.snr[idx]


class IndexedTargetDataset(Dataset):
    """目标域包装: 额外返回样本全局索引 (供伪标签写回)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y, snr = self.base[idx]
        return x, idx, snr, y


def split_source(source_dataset, seed=42):
    labels = source_dataset.labels.numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, temp_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_rel, test_rel = next(StratifiedShuffleSplit(
        n_splits=1, test_size=0.5, random_state=seed
    ).split(np.zeros(len(temp_idx)), labels[temp_idx]))
    return (Subset(source_dataset, train_idx),
            Subset(source_dataset, temp_idx[val_rel]),
            Subset(source_dataset, temp_idx[test_rel]))


# ============================================================================
# 模型构建 / 加载
# ============================================================================
def build_model(sig_size, device, num_classes=NUM_CLASSES):
    create = None
    for imp in (
        lambda: __import__("models.DualNCFA.DualNCFA_Net_triexpert_syncqam_v3plus_features",
                           fromlist=["create_DualNCFA_Net"]).create_DualNCFA_Net,
        lambda: __import__("DualNCFA_Net_triexpert_syncqam_v3plus_features",
                           fromlist=["create_DualNCFA_Net"]).create_DualNCFA_Net,
    ):
        try:
            create = imp(); break
        except Exception:
            continue
    if create is None:
        raise ImportError("找不到 create_DualNCFA_Net, 请确认 DualNCFA 模型文件在路径中.")
    return create(num_classes=num_classes, signal_length=sig_size).to(device)


def load_state_flexible(path, model, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ["model_state_dict", "base_model_state", "state_dict", "model"]:
            if key in state and isinstance(state[key], dict):
                state = state[key]; break
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Load] {os.path.basename(path)} | missing={len(missing)} unexpected={len(unexpected)}")
    return model


# ============================================================================
# 信号增广 (供无监督对比方法: SHOT / AFLNet / PMSPDMC / 一致性)
# ============================================================================
def power_norm(iq):
    p = iq.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=EPS)
    return iq / p.sqrt()


def rotate_phase(iq, max_phase=math.pi):
    B = iq.size(0); dev = iq.device
    phi = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * max_phase
    c, s = torch.cos(phi), torch.sin(phi)
    I, Q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([c * I - s * Q, s * I + c * Q], dim=1)


def freq_offset(iq, max_norm_freq=0.01):
    B, _, L = iq.shape; dev = iq.device
    f = (torch.rand(B, 1, 1, device=dev) * 2 - 1) * max_norm_freq
    n = torch.arange(L, device=dev).view(1, 1, L)
    ph = 2 * math.pi * f * n
    c, s = torch.cos(ph), torch.sin(ph)
    I, Q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([c * I - s * Q, s * I + c * Q], dim=1)


def add_awgn(iq, snr_range=(-5.0, 15.0)):
    B = iq.size(0); dev = iq.device
    sig_p = iq.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=EPS)
    snr_db = torch.empty(B, 1, 1, device=dev).uniform_(*snr_range)
    npow = sig_p / (10.0 ** (snr_db / 10.0))
    return iq + torch.randn_like(iq) * npow.sqrt()


def weak_aug(iq):
    """弱增广: 小相位 + 轻噪声 (教师视图)."""
    out = rotate_phase(iq, max_phase=math.pi / 18)
    if random.random() < 0.5:
        out = add_awgn(out, snr_range=(15.0, 30.0))
    return power_norm(out)


def strong_aug(iq):
    """强增广: 大相位 + 时移 + 噪声 (学生视图)."""
    out = rotate_phase(iq, max_phase=math.pi / 6)
    if random.random() < 0.5:
        out = torch.roll(out, shifts=random.randint(-6, 6), dims=-1)
    out = add_awgn(out, snr_range=(5.0, 20.0))
    return power_norm(out)


# ============================================================================
# 源域类别原型
# ============================================================================
@torch.no_grad()
def compute_source_prototypes(model, loader, device, num_classes=NUM_CLASSES,
                              max_batches=None):
    model.eval()
    feat_sum = torch.zeros(num_classes, 0)
    cnt = torch.zeros(num_classes)
    feats_by_cls, dim = None, None
    for bi, batch in enumerate(loader):
        x, y = batch[0].to(device), batch[1]
        feat = model(x, return_features=True).detach().cpu()
        if feats_by_cls is None:
            dim = feat.size(1)
            feat_sum = torch.zeros(num_classes, dim)
        for c in range(num_classes):
            m = y == c
            if m.any():
                feat_sum[c] += feat[m].sum(0)
                cnt[c] += int(m.sum())
        if max_batches is not None and bi + 1 >= max_batches:
            break
    protos = feat_sum / cnt.clamp(min=1).unsqueeze(1)
    return protos.to(device)


# ============================================================================
# 通用 DA 损失基元
# ============================================================================
def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    t0 = total.unsqueeze(0).expand(n, n, total.size(1))
    t1 = total.unsqueeze(1).expand(n, n, total.size(1))
    L2 = ((t0 - t1) ** 2).sum(2)
    if fix_sigma:
        bw = fix_sigma
    else:
        bw = L2.detach().sum() / (n ** 2 - n + EPS)
    bw /= kernel_mul ** (kernel_num // 2)
    bws = [bw * (kernel_mul ** i) for i in range(kernel_num)]
    kernels = [torch.exp(-L2 / (b + EPS)) for b in bws]
    return sum(kernels)


def mmd_rbf(source, target, kernel_mul=2.0, kernel_num=5):
    """多核最大均值差异 (DAN)."""
    bs = int(source.size(0))
    kernels = gaussian_kernel(source, target, kernel_mul, kernel_num)
    XX = kernels[:bs, :bs]
    YY = kernels[bs:, bs:]
    XY = kernels[:bs, bs:]
    YX = kernels[bs:, :bs]
    return (XX + YY - XY - YX).mean()


def coral_loss(source, target):
    """Deep CORAL: 二阶统计量对齐."""
    d = source.size(1)
    xm = source - source.mean(0, keepdim=True)
    cs = xm.t() @ xm / (source.size(0) - 1 + EPS)
    ym = target - target.mean(0, keepdim=True)
    ct = ym.t() @ ym / (target.size(0) - 1 + EPS)
    return (cs - ct).pow(2).sum() / (4 * d * d)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.alpha * g, None


def grad_reverse(x, alpha=1.0):
    return GradReverse.apply(x, alpha)


def dann_alpha(step, total):
    """DANN/CDAN 中 GRL 系数的经典退火调度."""
    p = min(1.0, step / max(1, total))
    return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0


def entropy(prob):
    return -(prob * torch.log(prob + EPS)).sum(1)


def mcc_loss(logits_t, temperature=2.5):
    """Minimum Class Confusion (Jin et al.)."""
    B, C = logits_t.shape
    P = F.softmax(logits_t / temperature, dim=1)
    H = entropy(P)
    W = 1.0 + torch.exp(-H)
    W = B * W / W.sum().clamp(min=EPS)
    Cmat = (P * W.unsqueeze(1)).t() @ P                  # C x C
    Cmat = Cmat / Cmat.sum(1, keepdim=True).clamp(min=EPS)
    return (Cmat.sum() - torch.diag(Cmat).sum()) / C


class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        logp = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            td = torch.zeros_like(pred)
            td.fill_(self.smoothing / (n - 1))
            td.scatter_(1, target.unsqueeze(1), 1 - self.smoothing)
        return torch.mean(torch.sum(-td * logp, dim=1))


def ema_update(student, teacher, alpha=0.996):
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()):
            pt.data.mul_(alpha).add_(ps.data, alpha=1 - alpha)
        for bs, bt in zip(student.buffers(), teacher.buffers()):
            bt.data.copy_(bs.data)


# ============================================================================
# 统一评估 -> 标准 block (对齐 baseline / SR-PDA JSON 口径)
# ============================================================================
@torch.no_grad()
def evaluate_snr(model, dataset, device, batch_size=512, collect_features=True):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, labels, snrs, feats = [], [], [], []
    for x, y, snr in loader:
        x = x.to(device)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(y.numpy())
        snrs.append(snr.numpy())
        if collect_features:
            feats.append(model(x, return_features=True).cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    snrs = np.concatenate(snrs)
    features = np.concatenate(feats, 0) if collect_features else None
    return preds, labels, snrs, features


def _avg_range(snr_vals, acc_vals, lo, hi):
    vs = [a for s, a in zip(snr_vals, acc_vals) if lo <= s <= hi]
    return float(np.mean(vs)) if vs else 0.0


def build_block(preds, labels, snrs):
    """把预测/标签/信噪比整理为标准 JSON block + 逐类召回 + 混淆矩阵."""
    snr_vals = sorted(np.unique(snrs).tolist())
    acc_vals = [float((preds[snrs == s] == labels[snrs == s]).mean())
                if (snrs == s).sum() > 0 else 0.0 for s in snr_vals]
    d = dict(zip(snr_vals, acc_vals))
    snr_full_acc = [d.get(s, 0.0) for s in SNR_FULL]

    acc = float((preds == labels).mean())
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)),
                          normalize='true')
    per_class_recall = [float(cm[i, i]) if not np.isnan(cm[i, i]) else 0.0
                        for i in range(NUM_CLASSES)]
    return {
        "snr_full": SNR_FULL,
        "snr": snr_full_acc,
        "metrics": {
            "accuracy": acc, "precision": float(p), "recall": float(r), "f1": float(f1),
            "low_snr": _avg_range(snr_vals, acc_vals, -20, 0),
            "high_snr": _avg_range(snr_vals, acc_vals, 0, 18),
        },
        "per_class_recall": per_class_recall,
        "confusion_true": cm.tolist(),
    }


def save_npz(path, preds, labels, snrs, features):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, preds=preds, labels=labels, snrs=snrs,
                        features=features if features is not None else np.zeros((0,)))
