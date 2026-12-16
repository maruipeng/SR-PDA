# train_sgc2pda.py
# ---------------------------------------------------------------------------
# SG-C2PDA: SNR-Guided Conservative Class-Conditional Prototype Domain Adaptation
# ---------------------------------------------------------------------------
# A communication-specific UDA method for cross-channel automatic modulation
# recognition (AWGN source -> Rayleigh/Rician/RayTracing target).
#
# Why not MMD/CORAL/Wasserstein/DANN?
#   These methods align global marginal feature distributions p(f_s) and p(f_t).
#   In AMC, different modulations react differently to multipath/CFO/Doppler:
#   QAM is more sensitive to phase/amplitude distortion, FSK/FM is more robust.
#   Global alignment may mix QPSK/8PSK and 16QAM/64QAM clusters.
#
# Core ideas:
#   1) Source-anchored class prototypes:
#      Keep class geometry learned on AWGN. Target samples are aligned only to
#      their predicted class prototype. No domain discriminator and no global
#      source-target distribution forcing.
#
#   2) SNR-guided curriculum pseudo-labeling:
#      Synthetic/estimated SNR is used only as metadata, not as a label.
#      Adaptation starts from high-SNR target samples, then gradually includes
#      lower-SNR target samples. This is crucial for AMC because pseudo-labels
#      at -20 dB are unreliable and can destroy the feature space.
#
#   3) Conservative dual-consensus pseudo-labels:
#      A target sample is accepted only when classifier prediction and
#      prototype prediction agree, confidence is high, and source-prototype
#      similarity is within a class-specific radius.
#
#   4) Channel-consistent teacher-student learning:
#      Teacher sees weak target IQ; student sees strong channel-augmented IQ.
#      The student is forced to keep the same prediction under multipath,
#      CFO, time shift, IQ imbalance, and noise augmentations.
#
#   5) Confusion-pair margin protection:
#      Extra prototype-margin loss protects QPSK-vs-8PSK and 16QAM-vs-64QAM
#      decision boundaries. This directly targets the class scrambling observed
#      after ordinary DA.
#
# Output:
#   results/<model>_sgc2pda/
#      *_before_*.png / *_after_*.png
#      DualNCFA_Net_sgc2pda.json
#
# Usage example:
#   python train_sgc2pda.py \
#     --source_path dataset/modulation_dataset_AWGN.mat \
#     --targets rayleigh:dataset/modulation_dataset_Rayleigh.mat \
#               rician:dataset/modulation_dataset_Rician.mat \
#               RayTracing:dataset/modulation_dataset_RayTracing.mat \
#     --source_model weights/DualNCFA_Net_baseline_best.pth \
#     --sig_size 128 --epochs_da 25 --batch_size 256
#
# If --source_model does not exist, the script trains a source model first.
# ---------------------------------------------------------------------------

import argparse
import copy
import json
import math
import os
import random
import sys
from itertools import cycle

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

try:
    from viz_metrics import (
        setup_plot_style,
        measure_inference_time,
        plot_snr_curve,
        plot_confusion,
        plot_train_curves,
    )
except Exception:
    setup_plot_style = lambda: None
    measure_inference_time = None

    def plot_snr_curve(*args, **kwargs):
        pass

    def plot_confusion(*args, **kwargs):
        pass

    def plot_train_curves(*args, **kwargs):
        pass


sys.path.append("./models")

MODULATION_TYPES = [
    "BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4",
    "GFSK", "CPFSK", "B-FM", "DSB-AM", "SSB-AM"
]
NUM_CLASSES = len(MODULATION_TYPES)
SNR_FULL = list(range(-20, 19, 2))


# ============================================================================
# Dataset
# ============================================================================
class ChannelMatDataset(Dataset):
    """通用 .mat 调制数据集加载器."""

    def __init__(self, mat_path, normalize=True):
        with h5py.File(mat_path, 'r') as f:
            iq_key, label_key, snr_key = None, None, None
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
            self.labels = torch.tensor(np.asarray(labels).squeeze(),
                                       dtype=torch.long)
            self.snr = torch.tensor(np.asarray(snr).squeeze(),
                                    dtype=torch.float32)

        print(f"[Mat] {os.path.basename(mat_path)}: "
              f"N={len(self.labels)}, shape={tuple(self.IQ.shape)}, "
              f"snr_range=[{int(self.snr.min())}, {int(self.snr.max())}], "
              f"classes={int(self.labels.max()) + 1}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.IQ[idx], self.labels[idx], self.snr[idx]


class IndexedTargetDataset(Dataset):
    """Target wrapper returning index for pseudo-label arrays."""

    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y, snr = self.base[idx]
        return x, idx, snr, y  # y is only for monitoring/evaluation, never used in loss


class PseudoTargetDataset(Dataset):
    """Selected target samples with pseudo-labels and confidence weights."""

    def __init__(self, base_dataset, indices, pseudo_labels, confidence):
        self.base = base_dataset
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.pseudo_labels = torch.as_tensor(pseudo_labels, dtype=torch.long)
        self.confidence = torch.as_tensor(confidence, dtype=torch.float32)

    def __len__(self):
        return int(self.indices.numel())

    def __getitem__(self, j):
        idx = int(self.indices[j])
        x, _, snr = self.base[idx]
        return x, self.pseudo_labels[j], self.confidence[j], snr, idx


# ============================================================================
# Losses and metrics
# ============================================================================
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        log_probs = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.full_like(pred, self.smoothing / max(n - 1, 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))


def entropy_loss(logits):
    p = F.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-8)).sum(dim=1).mean()


def information_maximization_loss(logits):
    p = F.softmax(logits, dim=1)
    ent_each = -(p * torch.log(p + 1e-8)).sum(dim=1).mean()
    p_mean = p.mean(dim=0)
    ent_mean = -(p_mean * torch.log(p_mean + 1e-8)).sum()
    return ent_each - ent_mean


def weighted_ce(logits, labels, weights):
    ce = F.cross_entropy(logits, labels, reduction="none")
    weights = weights.detach().clamp(0.05, 1.0)
    return (ce * weights).sum() / weights.sum().clamp(min=1e-6)


def prototype_ce_loss(feats, labels, weights, prototypes, tau=0.08):
    feats = F.normalize(feats, dim=1)
    prototypes = F.normalize(prototypes, dim=1)
    logits = feats @ prototypes.t() / tau
    ce = F.cross_entropy(logits, labels, reduction="none")
    weights = weights.detach().clamp(0.05, 1.0)
    return (ce * weights).sum() / weights.sum().clamp(min=1e-6)


def pair_margin_loss(feats, labels, prototypes, pairs=((1, 2), (3, 4)), margin=0.15):
    """Protect confusion pairs: QPSK/8PSK and 16QAM/64QAM by prototype margin."""
    if feats.numel() == 0:
        return torch.tensor(0.0, device=feats.device)

    feats = F.normalize(feats, dim=1)
    prototypes = F.normalize(prototypes, dim=1)
    sim = feats @ prototypes.t()
    losses = []
    for a, b in pairs:
        mask_a = labels == a
        mask_b = labels == b
        if mask_a.any():
            losses.append(F.relu(margin - (sim[mask_a, a] - sim[mask_a, b])).mean())
        if mask_b.any():
            losses.append(F.relu(margin - (sim[mask_b, b] - sim[mask_b, a])).mean())
    if not losses:
        return torch.tensor(0.0, device=feats.device)
    return torch.stack(losses).mean()


def class_balance_kl(logits):
    """Small anti-collapse term with uniform class prior."""
    p = F.softmax(logits, dim=1).mean(dim=0)
    u = torch.full_like(p, 1.0 / p.numel())
    return F.kl_div(torch.log(p + 1e-8), u, reduction="batchmean")


# ============================================================================
# Signal augmentations
# ============================================================================
def power_norm(iq):
    p = iq.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    return iq / p.sqrt()


def rotate_phase(iq, max_phase=math.pi):
    B = iq.size(0)
    device = iq.device
    phi = (torch.rand(B, 1, 1, device=device) * 2 - 1) * max_phase
    c, s = torch.cos(phi), torch.sin(phi)
    I, Q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([c * I - s * Q, s * I + c * Q], dim=1)


def freq_offset(iq, max_norm_freq=0.015):
    B, _, L = iq.shape
    device = iq.device
    df = (torch.rand(B, 1, 1, device=device) * 2 - 1) * max_norm_freq
    n = torch.arange(L, device=device).float().view(1, 1, L)
    ph = 2 * math.pi * df * n
    c, s = torch.cos(ph), torch.sin(ph)
    I, Q = iq[:, 0:1], iq[:, 1:2]
    return torch.cat([c * I - s * Q, s * I + c * Q], dim=1)


def iq_imbalance(iq, amp_db=1.0, phase_deg=2.0):
    B = iq.size(0)
    device = iq.device
    amp = (torch.rand(B, 1, 1, device=device) * 2 - 1) * amp_db
    gI = 10 ** (amp / 20.0)
    gQ = 10 ** (-amp / 20.0)
    ph = (torch.rand(B, 1, 1, device=device) * 2 - 1) * (phase_deg * math.pi / 180.0)
    I, Q = iq[:, 0:1] * gI, iq[:, 1:2] * gQ
    # Approximate quadrature leakage.
    return torch.cat([I, Q * torch.cos(ph) + I * torch.sin(ph)], dim=1)


def add_awgn_torch(iq, snr_range=(-8.0, 18.0)):
    B = iq.size(0)
    device = iq.device
    sig_p = iq.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    snr_db = torch.empty(B, 1, 1, device=device).uniform_(snr_range[0], snr_range[1])
    noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    return iq + torch.randn_like(iq) * noise_p.sqrt()


def multipath_roll(iq, max_paths=4, max_delay=12, max_gain=0.45):
    """Random complex FIR using integer-sample delays; stable and fast."""
    B, _, L = iq.shape
    device = iq.device
    out = iq.clone()
    n_paths = random.randint(1, max_paths)
    for _ in range(n_paths):
        d = random.randint(1, max_delay)
        gain = random.uniform(0.08, max_gain)
        ph = random.random() * 2 * math.pi
        shifted = torch.roll(iq, shifts=d, dims=-1)
        cp, sp = math.cos(ph), math.sin(ph)
        I, Q = shifted[:, 0:1], shifted[:, 1:2]
        out[:, 0:1] = out[:, 0:1] + gain * (cp * I - sp * Q)
        out[:, 1:2] = out[:, 1:2] + gain * (sp * I + cp * Q)
    return power_norm(out)


def weak_aug(iq):
    out = iq
    if random.random() < 0.3:
        out = rotate_phase(out, max_phase=math.pi / 18)
    if random.random() < 0.3:
        out = add_awgn_torch(out, snr_range=(22, 35))
    return power_norm(out)


def strong_channel_aug(iq, snr_range=(-8, 18), max_delay=12, max_freq=0.015):
    out = iq
    if random.random() < 0.75:
        out = rotate_phase(out, max_phase=math.pi)
    if random.random() < 0.75:
        out = freq_offset(out, max_norm_freq=max_freq)
    if random.random() < 0.55:
        shift = random.randint(-16, 16)
        out = torch.roll(out, shifts=shift, dims=-1)
    if random.random() < 0.70:
        out = multipath_roll(out, max_paths=4, max_delay=max_delay, max_gain=0.40)
    if random.random() < 0.60:
        out = iq_imbalance(out, amp_db=1.0, phase_deg=2.0)
    out = add_awgn_torch(out, snr_range=snr_range)
    return power_norm(out)


# ============================================================================
# Model helpers
# ============================================================================
def build_model(args, device):
    try:
        from models.DualNCFA.DualNCFA_Net_triexpert_syncqam_v3plus_features import create_DualNCFA_Net
    except Exception:
        from DualNCFA_Net_triexpert_syncqam_v3plus_features import create_DualNCFA_Net
    model = create_DualNCFA_Net(num_classes=NUM_CLASSES, signal_length=args.sig_size).to(device)
    return model


def infer_feat_dim(model, loader, device):
    model.eval()
    with torch.no_grad():
        x, _, _ = next(iter(loader))
        x = x[:2].to(device)
        f = model(x, apply_rotation=False, return_features=True)
    return int(f.size(1))


def load_state(path, model, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Strip DataParallel prefix if needed.
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] missing keys when loading {path}: {len(missing)}")
    if unexpected:
        print(f"[WARN] unexpected keys when loading {path}: {len(unexpected)}")


def set_adaptable_params(model, scope="all"):
    """
    scope:
      all      : update all parameters with conservative LR groups
      bn_head  : update BN and classifier/head-like modules only
    """
    if scope == "all":
        for p in model.parameters():
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = False

    key_words = ["bn", "batchnorm", "norm", "classifier", "head", "fc", "cmgf", "fusion", "proj"]
    opened = 0
    for n, p in model.named_parameters():
        lname = n.lower()
        if any(k in lname for k in key_words):
            p.requires_grad = True
            opened += p.numel()

    if opened == 0:
        print("[WARN] no BN/head params found; falling back to all parameters.")
        for p in model.parameters():
            p.requires_grad = True


def build_da_optimizer(model, args):
    fast, slow = [], []
    fast_keys = ["bn", "batchnorm", "norm", "classifier", "head", "fc", "cmgf", "fusion", "proj"]
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n.lower() for k in fast_keys):
            fast.append(p)
        else:
            slow.append(p)
    groups = []
    if slow:
        groups.append({"params": slow, "lr": args.lr_da_slow})
    if fast:
        groups.append({"params": fast, "lr": args.lr_da_fast})
    return optim.AdamW(groups, weight_decay=args.weight_decay)


@torch.no_grad()
def ema_update(student, teacher, alpha=0.999):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(alpha).add_(ps.data, alpha=1 - alpha)
    for bs, bt in zip(student.buffers(), teacher.buffers()):
        if bs.dtype.is_floating_point:
            bt.data.mul_(alpha).add_(bs.data, alpha=1 - alpha)
        else:
            bt.data.copy_(bs.data)


# ============================================================================
# Prototype computation and pseudo-labeling
# ============================================================================
@torch.no_grad()
def compute_source_prototypes(model, loader, num_classes, device, max_batches=None):
    model.eval()
    feats_all, labels_all = [], []
    for bi, (x, y, _) in enumerate(tqdm(loader, desc="Compute source prototypes", leave=False)):
        x, y = x.to(device), y.to(device)
        f = model(x, apply_rotation=False, return_features=True)
        feats_all.append(F.normalize(f, dim=1).cpu())
        labels_all.append(y.cpu())
        if max_batches is not None and bi + 1 >= max_batches:
            break

    feats = torch.cat(feats_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    D = feats.size(1)
    prototypes = torch.zeros(num_classes, D)
    sim_thresholds = torch.zeros(num_classes)

    for c in range(num_classes):
        mask = labels == c
        if mask.sum() == 0:
            prototypes[c] = torch.randn(D)
            sim_thresholds[c] = -1.0
            continue
        proto = F.normalize(feats[mask].mean(dim=0), dim=0)
        prototypes[c] = proto
        sim = (feats[mask] @ proto)
        # 10th percentile source radius; target beyond it is risky.
        sim_thresholds[c] = torch.quantile(sim, 0.10)

    return F.normalize(prototypes, dim=1).to(device), sim_thresholds.to(device)


@torch.no_grad()
def collect_target_predictions(model, target_dataset, prototypes, args, device):
    model.eval()
    loader = DataLoader(
        IndexedTargetDataset(target_dataset),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    N = len(target_dataset)
    pred_clf = torch.empty(N, dtype=torch.long)
    pred_proto = torch.empty(N, dtype=torch.long)
    conf_joint = torch.empty(N, dtype=torch.float32)
    conf_clf = torch.empty(N, dtype=torch.float32)
    sim_own = torch.empty(N, dtype=torch.float32)
    snrs = torch.empty(N, dtype=torch.float32)

    for x, idx, snr, _ in tqdm(loader, desc="Target pseudo-label scan", leave=False):
        x = x.to(device)
        idx_dev = idx.to(device)
        logits, feats = model(weak_aug(x), apply_rotation=False, return_all=True)
        prob = F.softmax(logits / args.pl_temp, dim=1)
        feats_n = F.normalize(feats, dim=1)
        proto_logits = feats_n @ F.normalize(prototypes, dim=1).t() / args.proto_temp
        proto_prob = F.softmax(proto_logits, dim=1)

        # Geometric ensemble: both classifier and source class prototypes must agree.
        joint = torch.sqrt((prob + 1e-8) * (proto_prob + 1e-8))
        joint = joint / joint.sum(dim=1, keepdim=True).clamp(min=1e-8)

        c_joint = joint.max(dim=1)
        c_clf = prob.max(dim=1)
        c_proto = proto_prob.max(dim=1)
        sim_vals = (feats_n * F.normalize(prototypes, dim=1)[c_joint.indices]).sum(dim=1)

        pred_clf[idx] = c_clf.indices.cpu()
        pred_proto[idx] = c_proto.indices.cpu()
        conf_joint[idx] = c_joint.values.cpu()
        conf_clf[idx] = c_clf.values.cpu()
        sim_own[idx] = sim_vals.cpu()
        snrs[idx] = snr.cpu()

    return {
        "pred_clf": pred_clf,
        "pred_proto": pred_proto,
        "conf_joint": conf_joint,
        "conf_clf": conf_clf,
        "sim_own": sim_own,
        "snr": snrs,
    }


def snr_floor_for_epoch(epoch, total_epochs, snr_min=-20, snr_max=18, start_floor=8):
    """
    Start adaptation from high-SNR target samples, then include lower-SNR bins.
    Example: epoch 1 floor=8 dB, last epoch floor=-20 dB.
    """
    if total_epochs <= 1:
        return snr_min
    r = (epoch - 1) / (total_epochs - 1)
    return start_floor + r * (snr_min - start_floor)


def select_pseudo_labels(scan, sim_thresholds, epoch, total_epochs, args, num_classes):
    pred = scan["pred_clf"]
    pred_proto = scan["pred_proto"]
    conf = scan["conf_joint"]
    sim = scan["sim_own"]
    snr = scan["snr"]

    snr_floor = snr_floor_for_epoch(
        epoch, total_epochs,
        snr_min=args.curriculum_min_snr,
        snr_max=max(SNR_FULL),
        start_floor=args.curriculum_start_snr,
    )
    thr = args.conf_thr_start + (args.conf_thr_end - args.conf_thr_start) * min(1.0, (epoch - 1) / max(1, total_epochs - 1))

    agree = pred == pred_proto
    snr_ok = snr >= snr_floor

    # Source prototype radius check with slack. Slack increases a bit over epochs.
    slack = args.sim_slack_start + (args.sim_slack_end - args.sim_slack_start) * min(1.0, (epoch - 1) / max(1, total_epochs - 1))
    sim_thr_by_sample = sim_thresholds.detach().cpu()[pred].float() - slack
    sim_ok = sim >= sim_thr_by_sample

    base_mask = agree & snr_ok & sim_ok & (conf >= thr)

    # Class-balanced top-k: prevents pseudo labels from collapsing to robust classes.
    selected_idx = []
    selected_y = []
    selected_conf = []
    max_per_class = args.max_pseudo_per_class

    for c in range(num_classes):
        idx_c = torch.where(base_mask & (pred == c))[0]
        if idx_c.numel() == 0:
            continue
        order = torch.argsort(conf[idx_c], descending=True)
        idx_c = idx_c[order]
        if max_per_class > 0:
            idx_c = idx_c[:max_per_class]
        selected_idx.append(idx_c)
        selected_y.append(torch.full((idx_c.numel(),), c, dtype=torch.long))
        selected_conf.append(conf[idx_c])

    if not selected_idx:
        return None, {
            "snr_floor": float(snr_floor), "threshold": float(thr),
            "selected": 0, "coverage": 0.0, "per_class": [0] * num_classes,
        }

    indices = torch.cat(selected_idx)
    y = torch.cat(selected_y)
    c = torch.cat(selected_conf)

    # Shuffle selected samples.
    perm = torch.randperm(indices.numel())
    indices, y, c = indices[perm], y[perm], c[perm]

    per_class = torch.bincount(y, minlength=num_classes).tolist()
    info = {
        "snr_floor": float(snr_floor),
        "threshold": float(thr),
        "selected": int(indices.numel()),
        "coverage": float(indices.numel() / len(pred)),
        "per_class": [int(v) for v in per_class],
        "mean_conf": float(c.mean()) if c.numel() else 0.0,
    }
    return (indices.numpy(), y.numpy(), c.numpy()), info


# ============================================================================
# Source training fallback
# ============================================================================
def train_source_model(model, train_loader, val_loader, args, device, save_path):
    print("[Source] Training source model because no valid source_model was found.")
    try:
        from models.DualNCFA.DualNCFA_Net import SupConLoss
    except Exception:
        from DualNCFA_Net import SupConLoss

    criterion_ce = LabelSmoothingCrossEntropy(smoothing=0.05)
    supcon_loss_fn = SupConLoss(temperature=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr_source, weight_decay=args.weight_decay)

    warm = LinearLR(optimizer, start_factor=0.1, total_iters=max(1, args.warmup_epochs))
    cos = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_source - args.warmup_epochs))
    scheduler = SequentialLR(optimizer, [warm, cos], milestones=[args.warmup_epochs])

    best_val, best_state = 0.0, copy.deepcopy(model.state_dict())
    train_losses, val_losses, val_accs = [], [], []

    for epoch in range(1, args.epochs_source + 1):
        model.train()
        total_loss = correct = total = 0
        if epoch <= args.ncfa_warmup:
            w_sup, w_rec = 0.0, 0.0
            noise_range = (-5.0, 10.0)
        elif epoch <= args.ncfa_warmup + args.ncfa_ramp:
            r = (epoch - args.ncfa_warmup) / float(max(1, args.ncfa_ramp))
            w_sup, w_rec = 0.5 * r, 0.1 * r
            noise_range = (-10.0, 10.0)
        else:
            w_sup, w_rec = 0.5, 0.1
            noise_range = (-15.0, 10.0)

        for x, y, _ in tqdm(train_loader, desc=f"Source epoch {epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            # Mild channel augmentation for source model robustness.
            x_clean = x
            x_noisy = add_awgn_torch(x_clean, snr_range=noise_range)
            x_cat = torch.cat([x_clean, x_noisy], dim=0)
            y_cat = torch.cat([y, y], dim=0)

            optimizer.zero_grad()
            if w_sup > 0 or w_rec > 0:
                logits, feat, proj, feat_rec = model(x_cat, apply_rotation=True, return_contrast=True)
                loss_ce = criterion_ce(logits, y_cat)
                loss_center = model.center_loss_fn(feat, y_cat) * model.lambda_c
                loss_sep = model.sep_loss_fn(model.center_loss_fn.centers) * model.lambda_s
                loss_sup = supcon_loss_fn(proj, y_cat)
                N = x_clean.size(0)
                loss_rec = F.mse_loss(feat_rec[N:], feat[:N].detach())
                loss = loss_ce + loss_center + loss_sep + w_sup * loss_sup + w_rec * loss_rec
                pred = logits[:N].argmax(1)
            else:
                logits, feat = model(x_clean, apply_rotation=True, return_all=True)
                loss_ce = criterion_ce(logits, y)
                loss_center = model.center_loss_fn(feat, y) * model.lambda_c
                loss_sep = model.sep_loss_fn(model.center_loss_fn.centers) * model.lambda_s
                loss = loss_ce + loss_center + loss_sep
                pred = logits.argmax(1)

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            correct += (pred == y).sum().item()
            total += bs

        scheduler.step()
        val_loss, val_acc = validate(model, val_loader, device)
        tr_loss, tr_acc = total_loss / max(total, 1), correct / max(total, 1)
        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        print(f"[Source] E{epoch:03d}: train={tr_acc:.4f}/{tr_loss:.4f}, val={val_acc:.4f}/{val_loss:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

    model.load_state_dict(best_state)
    print(f"[Source] Best val acc={best_val:.4f}, saved to {save_path}")
    return model


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = correct = total = 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, apply_rotation=False)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


# ============================================================================
# Evaluation
# ============================================================================
@torch.no_grad()
def evaluate_full(model, dataset, device, batch_size=256):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_preds, all_labels, all_snr = [], [], []
    for x, y, snr in loader:
        x = x.to(device)
        logits = model(x, apply_rotation=False)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_labels.append(y.numpy())
        all_snr.append(snr.numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    snrs = np.concatenate(all_snr)

    snr_vals = sorted(np.unique(snrs).tolist())
    acc_vals = [
        float((preds[snrs == s] == labels[snrs == s]).mean()) if (snrs == s).sum() > 0 else 0.0
        for s in snr_vals
    ]
    return snr_vals, acc_vals, preds, labels, snrs


def compute_metrics(preds, labels):
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return float((preds == labels).mean()), float(p), float(r), float(f)


def build_acc_list_full(snr_vals, acc_vals, snr_full=SNR_FULL):
    d = dict(zip(snr_vals, acc_vals))
    return [float(d.get(s, 0.0)) for s in snr_full]


def avg_in_range(snr_vals, acc_vals, lo, hi):
    vs = [a for s, a in zip(snr_vals, acc_vals) if lo <= s <= hi]
    return float(np.mean(vs)) if vs else 0.0


def evaluate_and_plot(model, dataset, device, save_dir, name_prefix, tag, args):
    snr_vals, acc_vals, preds, labels, _ = evaluate_full(model, dataset, device, args.eval_batch_size)
    acc, prec, rec, f1 = compute_metrics(preds, labels)
    low_snr = avg_in_range(snr_vals, acc_vals, -20, 0)
    high_snr = avg_in_range(snr_vals, acc_vals, 0, 18)

    os.makedirs(save_dir, exist_ok=True)
    try:
        plot_snr_curve(snr_vals, acc_vals,
                       f"{name_prefix} {tag} Accuracy vs SNR",
                       f"{save_dir}/{name_prefix}_{tag}_snr.png")
        plot_confusion(labels, preds,
                       f"{name_prefix} {tag} Confusion Matrix",
                       f"{save_dir}/{name_prefix}_{tag}_cm.png",
                       class_names=MODULATION_TYPES)
    except Exception as e:
        print(f"[WARN] plotting failed for {tag}: {e}")

    print(f"  [{tag}] Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f} Low={low_snr:.4f} High={high_snr:.4f}")
    return {
        "snr_full": SNR_FULL,
        "snr": build_acc_list_full(snr_vals, acc_vals),
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "low_snr": low_snr,
            "high_snr": high_snr,
        }
    }


def compute_complexity(model, sig_size, device):
    n_params = sum(p.numel() for p in model.parameters())
    flops = 0
    try:
        from thop import profile
        model.eval()
        dummy = torch.randn(1, 2, sig_size).to(device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
    except Exception as e:
        print(f"[WARN] FLOPs failed: {e}")
    return n_params, flops


# ============================================================================
# SG-C2PDA adaptation
# ============================================================================
def adabn_warmup(model, target_dataset, device, args):
    if args.adabn_iters <= 0:
        return
    loader = DataLoader(target_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    model.train()
    with torch.no_grad():
        it = cycle(loader)
        for _ in tqdm(range(args.adabn_iters), desc="AdaBN target warmup", leave=False):
            x, _, _ = next(it)
            x = x.to(device)
            _ = model(x, apply_rotation=False)
    model.eval()


def da_train_one_target(source_model, source_train_set, source_proto_loader, target_dataset, target_name, args, device, save_dir):
    print("\n" + "=" * 80)
    print(f"SG-C2PDA target adaptation: {target_name}")
    print("=" * 80)

    # Before adaptation evaluation.
    before = evaluate_and_plot(source_model, target_dataset, device, save_dir, args.model_name, f"before_{target_name}", args)

    student = copy.deepcopy(source_model).to(device)
    teacher = copy.deepcopy(source_model).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    # AdaBN on student, then sync teacher.
    if args.use_adabn:
        adabn_warmup(student, target_dataset, device, args)
        teacher.load_state_dict(student.state_dict())

    # Fixed source prototypes from source model/after AdaBN student.
    proto_loader = DataLoader(source_proto_loader, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    prototypes, sim_thresholds = compute_source_prototypes(student, proto_loader, NUM_CLASSES, device, max_batches=args.proto_batches)
    print(f"[Proto] source similarity thresholds: {sim_thresholds.detach().cpu().numpy().round(3).tolist()}")

    set_adaptable_params(student, args.adapt_scope)
    optimizer = build_da_optimizer(student, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_da))

    src_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
    ce_smooth = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)

    best_unsup_score = -1e9
    best_state_unsup = copy.deepcopy(student.state_dict())
    history = []

    for epoch in range(1, args.epochs_da + 1):
        # Update pseudo labels every epoch.
        scan = collect_target_predictions(teacher, target_dataset, prototypes, args, device)
        selected, pl_info = select_pseudo_labels(scan, sim_thresholds, epoch, args.epochs_da, args, NUM_CLASSES)
        print(f"[PL] E{epoch:03d}: snr_floor={pl_info['snr_floor']:.1f}, "
              f"thr={pl_info['threshold']:.2f}, selected={pl_info['selected']} "
              f"coverage={pl_info['coverage']:.3f}, mean_conf={pl_info.get('mean_conf', 0.0):.3f}")
        print(f"     per_class={pl_info['per_class']}")

        if selected is None or pl_info["selected"] < max(NUM_CLASSES * 8, args.batch_size // 2):
            print("[WARN] too few pseudo labels; relaxing by lowering confidence for this epoch.")
            args_tmp = copy.deepcopy(args)
            args_tmp.conf_thr_start = max(0.50, args.conf_thr_start - 0.10)
            args_tmp.conf_thr_end = max(0.50, args.conf_thr_end - 0.10)
            selected, pl_info = select_pseudo_labels(scan, sim_thresholds, epoch, args.epochs_da, args_tmp, NUM_CLASSES)
            if selected is None:
                print("[WARN] still no pseudo labels; skipping target update this epoch.")
                continue

        idx_np, y_np, conf_np = selected
        pseudo_dataset = PseudoTargetDataset(target_dataset, idx_np, y_np, conf_np)
        pseudo_loader = DataLoader(pseudo_dataset, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.num_workers, pin_memory=True, drop_last=True)

        student.train()
        teacher.eval()
        total = 0
        meters = {"src": 0.0, "pl": 0.0, "proto": 0.0, "cons": 0.0, "pair": 0.0, "im": 0.0, "acc_src": 0.0}
        src_iter = cycle(src_loader)

        for x_t, y_p, conf, _, _ in tqdm(pseudo_loader, desc=f"DA epoch {epoch}", leave=False):
            x_s, y_s, _ = next(src_iter)
            x_s, y_s = x_s.to(device), y_s.to(device)
            x_t, y_p, conf = x_t.to(device), y_p.to(device), conf.to(device)

            optimizer.zero_grad()

            # Source preservation branch. Mild channel augmentation prevents overfitting source-only geometry.
            x_s_aug = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_aug = strong_channel_aug(x_s_aug, snr_range=(0, 24), max_delay=8, max_freq=0.006)
            logits_s, feat_s = student(x_s_aug, apply_rotation=True, return_all=True)
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = loss_src + student.center_loss_fn(feat_s, y_s) * student.lambda_c \
                           + student.sep_loss_fn(student.center_loss_fn.centers) * student.lambda_s

            # Target teacher-student consistency.
            with torch.no_grad():
                logits_tw = teacher(weak_aug(x_t), apply_rotation=False)
                prob_tw = F.softmax(logits_tw / args.kd_temp, dim=1)

            x_ts = strong_channel_aug(
                x_t,
                snr_range=(args.strong_snr_min, args.strong_snr_max),
                max_delay=args.strong_max_delay,
                max_freq=args.strong_max_freq,
            )
            logits_t, feat_t = student(x_ts, apply_rotation=False, return_all=True)

            loss_pl = weighted_ce(logits_t, y_p, conf)
            loss_proto = prototype_ce_loss(feat_t, y_p, conf, prototypes, tau=args.proto_temp)
            loss_cons = F.kl_div(F.log_softmax(logits_t / args.kd_temp, dim=1),
                                 prob_tw, reduction="batchmean") * (args.kd_temp ** 2)
            loss_pair_s = pair_margin_loss(feat_s, y_s, prototypes, margin=args.pair_margin)
            loss_pair_t = pair_margin_loss(feat_t, y_p, prototypes, margin=args.pair_margin)
            loss_pair = 0.5 * (loss_pair_s + loss_pair_t)
            loss_im = information_maximization_loss(logits_t)

            # Ramp target losses in first epochs to avoid pseudo-label shock.
            ramp = min(1.0, epoch / max(1, args.target_ramp_epochs))
            loss = (
                args.lambda_src * loss_src
                + ramp * args.lambda_pl * loss_pl
                + ramp * args.lambda_proto * loss_proto
                + ramp * args.lambda_cons * loss_cons
                + ramp * args.lambda_pair * loss_pair
                + ramp * args.lambda_im * loss_im
            )

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            optimizer.step()
            ema_update(student, teacher, alpha=args.ema_alpha)

            bs = x_t.size(0)
            total += bs
            meters["src"] += float(loss_src.detach()) * bs
            meters["pl"] += float(loss_pl.detach()) * bs
            meters["proto"] += float(loss_proto.detach()) * bs
            meters["cons"] += float(loss_cons.detach()) * bs
            meters["pair"] += float(loss_pair.detach()) * bs
            meters["im"] += float(loss_im.detach()) * bs
            meters["acc_src"] += float((logits_s.argmax(1) == y_s).float().mean().detach()) * bs

        scheduler.step()

        for k in meters:
            meters[k] /= max(total, 1)

        # Unsupervised score for safe checkpointing:
        # high confidence + coverage + class balance - source forgetting penalty approximation.
        per_class = np.array(pl_info["per_class"], dtype=np.float32)
        if per_class.sum() > 0:
            pc = per_class / per_class.sum()
            balance = float(-(pc * np.log(pc + 1e-8)).sum() / math.log(NUM_CLASSES))
        else:
            balance = 0.0
        unsup_score = float(pl_info.get("mean_conf", 0.0)) + 0.5 * balance + 0.3 * pl_info["coverage"] + 0.1 * meters["acc_src"]

        history.append({
            "epoch": epoch,
            "pseudo": pl_info,
            "loss": meters,
            "unsup_score": unsup_score,
        })

        print(f"[DA] E{epoch:03d}: "
              f"src={meters['src']:.4f}, pl={meters['pl']:.4f}, proto={meters['proto']:.4f}, "
              f"cons={meters['cons']:.4f}, pair={meters['pair']:.4f}, im={meters['im']:.4f}, "
              f"src_acc_batch={meters['acc_src']:.4f}, score={unsup_score:.4f}")

        if unsup_score > best_unsup_score:
            best_unsup_score = unsup_score
            best_state_unsup = copy.deepcopy(teacher.state_dict())

    # Use EMA teacher best checkpoint for final evaluation.
    teacher.load_state_dict(best_state_unsup)
    after = evaluate_and_plot(teacher, target_dataset, device, save_dir, args.model_name, f"after_{target_name}", args)

    model_path = os.path.join(save_dir, f"{args.model_name}_sgc2pda_{target_name}.pth")
    torch.save(teacher.state_dict(), model_path)
    print(f"[Save] adapted model for {target_name}: {model_path}")

    return {
        "before": before,
        "after": after,
        "history": history,
        "model_path": model_path,
    }


# ============================================================================
# Main
# ============================================================================
def parse_targets(items):
    targets = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"Target must be name:path, got {item}")
        name, path = item.split(":", 1)
        targets.append((name, path))
    return targets


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args):
    setup_plot_style()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("weights", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("=" * 80)
    print("SG-C2PDA: SNR-Guided Conservative Class-Conditional Prototype DA")
    print(f"Device      : {device}")
    print(f"Source      : {args.source_path}")
    print(f"Signal size : {args.sig_size}")
    print(f"Adapt scope : {args.adapt_scope}")
    print("=" * 80)

    source_dataset = ChannelMatDataset(args.source_path)
    labels_np = source_dataset.labels.numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=args.seed)
    train_idx, temp_idx = next(sss.split(np.zeros(len(labels_np)), labels_np))
    val_rel, test_rel = next(StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
                             .split(np.zeros(len(temp_idx)), labels_np[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    source_train_set = Subset(source_dataset, train_idx)
    source_val_set = Subset(source_dataset, val_idx)
    source_test_set = Subset(source_dataset, test_idx)

    train_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(source_val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = build_model(args, device)
    if args.source_model and os.path.exists(args.source_model):
        print(f"[Load] source model: {args.source_model}")
        load_state(args.source_model, model, device)
    else:
        source_model_path = args.source_model or os.path.join("weights", f"{args.model_name}_source_sgc2pda_best.pth")
        model = train_source_model(model, train_loader, val_loader, args, device, source_model_path)

    n_params, flops = compute_complexity(model, args.sig_size, device)
    source_test_metrics = evaluate_and_plot(model, source_test_set, device, args.save_dir, args.model_name, "source_test", args)

    results = {
        "exp_id": f"{args.model_name}_sgc2pda",
        "method": "SG-C2PDA",
        "description": "SNR-guided conservative class-conditional prototype domain adaptation for cross-channel AMC.",
        "source_path": args.source_path,
        "signal_length": args.sig_size,
        "num_classes": NUM_CLASSES,
        "class_names": MODULATION_TYPES,
        "complexity": {
            "Parameters(M)": n_params / 1e6,
            "FLOPs(M)": flops / 1e6 if flops else 0.0,
        },
        "source_test": source_test_metrics,
        "targets": {},
        "args": vars(args),
    }

    for target_name, target_path in parse_targets(args.targets):
        target_dataset = ChannelMatDataset(target_path)
        target_result = da_train_one_target(
            source_model=model,
            source_train_set=source_train_set,
            source_proto_loader=source_train_set,
            target_dataset=target_dataset,
            target_name=target_name,
            args=args,
            device=device,
            save_dir=args.save_dir,
        )
        results["targets"][target_name] = target_result

    json_path = os.path.join(args.save_dir, f"{args.model_name}_sgc2pda.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"[Done] results saved to {json_path}")


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--source_path", type=str, default="dataset/modulation_dataset_AWGN.mat")
    p.add_argument("--targets", nargs="+", default=[
        "rayleigh:dataset/modulation_dataset_Rayleigh.mat",
        "rician:dataset/modulation_dataset_Rician.mat",
        "RayTracing:dataset/modulation_dataset_RayTracing.mat",
    ])
    p.add_argument("--source_model", type=str, default="weights/DualNCFA_Net_baseline_best.pth")
    p.add_argument("--model_name", type=str, default="DualNCFA_Net")
    p.add_argument("--save_dir", type=str, default="results/DualNCFA_Net_sgc2pda")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")

    # Data / training
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--epochs_source", type=int, default=80)
    p.add_argument("--epochs_da", type=int, default=25)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--ncfa_warmup", type=int, default=10)
    p.add_argument("--ncfa_ramp", type=int, default=20)

    # Optimization
    p.add_argument("--lr_source", type=float, default=1e-3)
    p.add_argument("--lr_da_slow", type=float, default=2e-5)
    p.add_argument("--lr_da_fast", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--adapt_scope", type=str, default="all", choices=["all", "bn_head"])
    p.add_argument("--label_smoothing", type=float, default=0.05)

    # Pseudo-labeling
    p.add_argument("--pl_temp", type=float, default=1.0)
    p.add_argument("--proto_temp", type=float, default=0.08)
    p.add_argument("--conf_thr_start", type=float, default=0.88)
    p.add_argument("--conf_thr_end", type=float, default=0.72)
    p.add_argument("--sim_slack_start", type=float, default=0.02)
    p.add_argument("--sim_slack_end", type=float, default=0.10)
    p.add_argument("--max_pseudo_per_class", type=int, default=6000)
    p.add_argument("--curriculum_start_snr", type=float, default=8.0)
    p.add_argument("--curriculum_min_snr", type=float, default=-20.0)
    p.add_argument("--proto_batches", type=int, default=None)

    # DA loss weights
    p.add_argument("--lambda_src", type=float, default=1.0)
    p.add_argument("--lambda_pl", type=float, default=0.45)
    p.add_argument("--lambda_proto", type=float, default=0.35)
    p.add_argument("--lambda_cons", type=float, default=0.25)
    p.add_argument("--lambda_pair", type=float, default=0.20)
    p.add_argument("--lambda_im", type=float, default=0.03)
    p.add_argument("--target_ramp_epochs", type=int, default=5)
    p.add_argument("--pair_margin", type=float, default=0.12)

    # Teacher / augmentation
    p.add_argument("--ema_alpha", type=float, default=0.995)
    p.add_argument("--kd_temp", type=float, default=2.0)
    p.add_argument("--use_adabn", action="store_true", default=True)
    p.add_argument("--adabn_iters", type=int, default=100)
    p.add_argument("--src_channel_aug_p", type=float, default=0.25)
    p.add_argument("--strong_snr_min", type=float, default=-6.0)
    p.add_argument("--strong_snr_max", type=float, default=16.0)
    p.add_argument("--strong_max_delay", type=int, default=10)
    p.add_argument("--strong_max_freq", type=float, default=0.012)

    return p


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
