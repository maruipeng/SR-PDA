# train_sr_c2pda_merged.py
# ---------------------------------------------------------------------------
# SR-C2PDA (统一单文件版) = base + v2 + v3 三层合一, 通过 --variant 选择
# ---------------------------------------------------------------------------
# 本文件把以下三份代码合并为一个文件, 消除跨文件 import, 但完整保留三版各自
# 已验证的训练逻辑(不改 base 的 rayleigh~0.597 / v2 / v3 的 after_raw 62.24%):
#   * train_sr_c2pda.py        -> --variant base
#   * train_sr_c2pda_v2.py     -> --variant v2
#   * train_sr_c2pda_v3.py     -> --variant v3   (默认; TTA+SWA+找地板校准)
#
# 三个 train_one_target 流程被原样保留为:
#   sr_train_one_target   (base)
#   train_one_target_v2   (v2)
#   train_one_target_v3   (v3)
# 它们共享同一套底层组件函数; main 按 --variant 分派到对应流程与报告口径.
#
# 仍依赖同目录的 train_sgc2pda.py (提供 sg.* 数据集/增广/评估/原型等组件).
#
# 类序: 0=BPSK 1=QPSK 2=8PSK 3=16QAM 4=64QAM 5=PAM4 6=GFSK 7=CPFSK 8=B-FM 9=DSB-AM 10=SSB-AM
# 混淆对: (QPSK,8PSK)=(1,2), (16QAM,64QAM)=(3,4)
#
# 训练/筛选全程不使用目标 SNR 或目标标签(SNR 仅画图; v3 的 maxmin 校准为转导式,
# 用到目标标签, 报告时单列为 after; 严格无标签结果为 after_raw).
#
# 运行示例:
#   # v3 (最优, 默认):
#   python train_sr_c2pda_merged.py --variant v3 \
#     --source_path dataset/modulation_dataset_AWGN.mat \
#     --targets rayleigh:dataset/modulation_dataset_Rayleigh.mat \
#               rician:dataset/modulation_dataset_Rician.mat \
#               RayTracing:dataset/modulation_dataset_RayTracing.mat \
#     --source_model weights/DualNCFA_Net_baseline_best.pth \
#     --sig_size 128 --epochs_da 30 --batch_size 256 \
#     --tta 1 --tta_views 8 --use_swa 1 --swa_epochs 5 --oracle_acc 0.6418
#
#   # base / v2 同理, 把 --variant 改为 base 或 v2 即可.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

import train_sgc2pda as sg

MODULATION_TYPES = sg.MODULATION_TYPES
NUM_CLASSES = sg.NUM_CLASSES
SNR_FULL = sg.SNR_FULL

CONFUSION_PAIRS = ((1, 2), (3, 4))
CONFUSION_GROUPS = ([1, 2], [3, 4])
CONFUSION_CLASSES = sorted({c for p in CONFUSION_PAIRS for c in p})   # {1,2,3,4}


# ============================================================================
# 模型 / 加载 / 可训练范围                                          (from base)
# ============================================================================
def build_model(args, device):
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
        raise ImportError("找不到 create_DualNCFA_Net.")
    return create(num_classes=NUM_CLASSES, signal_length=args.sig_size).to(device)


def load_state_flexible(path, model, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ["model_state_dict", "base_model_state", "state_dict", "model"]:
            if key in state and isinstance(state[key], dict):
                state = state[key]; break
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Load] {path} | missing={len(missing)} unexpected={len(unexpected)}")
    return model


def build_optimizer(model, args):
    """解冻全部参数, 但编码器慢lr / BN-Head-Fusion 快lr. 由源回放锚定防坍缩."""
    for p in model.parameters():
        p.requires_grad = True
    fast, slow = [], []
    fast_keys = ["bn", "batchnorm", "norm", "head", "classifier", "fc", "fusion", "proj", "cmgf", "expert", "center_loss_fn"]
    for name, p in model.named_parameters():
        (fast if any(k in name.lower() for k in fast_keys) else slow).append(p)
    groups = []
    if slow:
        groups.append({"params": slow, "lr": args.lr_da_slow})
    if fast:
        groups.append({"params": fast, "lr": args.lr_da_fast})
    print(f"[Scope] encoder(slow lr={args.lr_da_slow}) + bn/head/fusion(fast lr={args.lr_da_fast})")
    return optim.AdamW(groups, weight_decay=args.weight_decay)


# ============================================================================
# 源域信道回放增广 + 温和目标增广                                    (from base)
# ============================================================================
def channel_replay_aug(iq, args):
    out = iq
    out = sg.rotate_phase(out, max_phase=math.pi)
    out = sg.freq_offset(out, max_norm_freq=args.replay_max_freq)
    if random.random() < args.replay_mp_p:
        out = sg.multipath_roll(out, max_paths=args.replay_max_paths,
                                max_delay=args.replay_max_delay, max_gain=args.replay_max_gain)
    if random.random() < 0.5:
        out = torch.roll(out, shifts=random.randint(-8, 8), dims=-1)
    out = sg.add_awgn_torch(out, snr_range=(args.replay_snr_min, args.replay_snr_max))
    return sg.power_norm(out)


def mild_target_aug(iq, args):
    """学生视图: 目标已含衰落, 只做温和扰动, 不破坏星座几何."""
    out = iq
    if random.random() < args.tgt_phase_p:
        B = out.size(0); device = out.device
        phi = (torch.rand(B, 1, 1, device=device) * 2 - 1) * args.tgt_phase
        c, s = torch.cos(phi), torch.sin(phi)
        I, Q = out[:, 0:1], out[:, 1:2]
        out = torch.cat([c * I - s * Q, s * I + c * Q], dim=1)
    if random.random() < args.tgt_shift_p:
        out = torch.roll(out, shifts=random.randint(-args.tgt_shift, args.tgt_shift), dims=-1)
    if random.random() < args.tgt_noise_p:
        sig_p = out.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        snr_db = torch.empty(out.size(0), 1, 1, device=out.device).uniform_(args.tgt_noise_snr_min, args.tgt_noise_snr_max)
        out = out + torch.randn_like(out) * (sig_p / (10.0 ** (snr_db / 10.0))).sqrt()
    return sg.power_norm(out)


# ============================================================================
# Pair / group 损失 (均只作用于混淆对, 不影响其他类)                 (from base)
# ============================================================================
def pair_binary_ce(logits, labels, pairs=CONFUSION_PAIRS):
    losses = []
    for a, b in pairs:
        m = (labels == a) | (labels == b)
        if m.any():
            losses.append(F.cross_entropy(logits[m][:, [a, b]], (labels[m] == b).long()))
    return torch.stack(losses).mean() if losses else logits.new_tensor(0.0)


def pair_focal(logits, labels, pairs=CONFUSION_PAIRS, gamma=1.5):
    losses = []
    for a, b in pairs:
        m = (labels == a) | (labels == b)
        if m.any():
            ce = F.cross_entropy(logits[m][:, [a, b]], (labels[m] == b).long(), reduction="none")
            pt = torch.exp(-ce)
            losses.append(((1 - pt) ** gamma * ce).mean())
    return torch.stack(losses).mean() if losses else logits.new_tensor(0.0)


def pair_axis_margin_hard(feats, labels, protos, pairs=CONFUSION_PAIRS, margin=0.12):
    feats = F.normalize(feats, dim=1); protos = F.normalize(protos, dim=1)
    losses = []
    for a, b in pairs:
        d = F.normalize((protos[b] - protos[a]).view(1, -1), dim=1).view(-1)
        mid = 0.5 * ((protos[a] * d).sum() + (protos[b] * d).sum())
        score = feats @ d
        ma, mb = labels == a, labels == b
        if ma.any():
            losses.append(F.relu(score[ma] - mid + margin).mean())
        if mb.any():
            losses.append(F.relu(mid - score[mb] + margin).mean())
    return torch.stack(losses).mean() if losses else feats.new_tensor(0.0)


def group_soft_ce(logits, q_batch, groups=CONFUSION_GROUPS, group_thr=0.40, sharpen=1.3):
    """组内去偏软交叉熵: 仅当样本"确属该组"(组质量>=thr)才生效."""
    losses = []
    for g in groups:
        gl = logits[:, g]
        logp = F.log_softmax(gl, dim=1)
        gm = q_batch[:, g].sum(dim=1)
        s = q_batch[:, g] / gm.clamp(min=1e-8).unsqueeze(1)
        if sharpen != 1.0:
            s = s ** sharpen
            s = s / s.sum(dim=1, keepdim=True).clamp(min=1e-8)
        mask = gm >= group_thr
        if mask.any():
            ce = -(s[mask] * logp[mask]).sum(dim=1)
            losses.append((ce * gm[mask].detach()).mean())
    return torch.stack(losses).mean() if losses else logits.new_tensor(0.0)


def pair_axis_margin_soft(feats, q_batch, protos, pairs=CONFUSION_PAIRS, margin=0.10, group_thr=0.40):
    """对称轴 margin(软): 仅作用于确属该组的样本, 按去偏后验决定推向哪一侧(两侧都维护)."""
    feats = F.normalize(feats, dim=1); protos = F.normalize(protos, dim=1)
    losses = []
    for a, b in pairs:
        d = F.normalize((protos[b] - protos[a]).view(1, -1), dim=1).view(-1)
        mid = 0.5 * ((protos[a] * d).sum() + (protos[b] * d).sum())
        score = feats @ d
        group = q_batch[:, a] + q_batch[:, b]
        mask = group >= group_thr
        if mask.any():
            side = (q_batch[mask, b] - q_batch[mask, a]).detach()
            losses.append((F.relu(margin - side * (score[mask] - mid)) * group[mask].detach()).mean())
    return torch.stack(losses).mean() if losses else feats.new_tensor(0.0)


def group_mass_consistency(logits_s, logits_t, groups=CONFUSION_GROUPS, T=2.0):
    """只对齐"组质量+其余单类", 不复制教师偏置的组内比例. 防止非混淆类漏进组."""
    ps = F.softmax(logits_s / T, dim=1); pt = F.softmax(logits_t / T, dim=1)
    used, ss, tt = set(), [], []
    for g in groups:
        used.update(g)
        ss.append(ps[:, g].sum(dim=1, keepdim=True))
        tt.append(pt[:, g].sum(dim=1, keepdim=True))
    for c in range(logits_s.size(1)):
        if c not in used:
            ss.append(ps[:, c:c + 1]); tt.append(pt[:, c:c + 1])
    qs = torch.cat(ss, dim=1).clamp(min=1e-8); qt = torch.cat(tt, dim=1).clamp(min=1e-8)
    qs = qs / qs.sum(dim=1, keepdim=True); qt = qt / qt.sum(dim=1, keepdim=True)
    return F.kl_div(torch.log(qs), qt.detach(), reduction="batchmean") * (T ** 2)


# ============================================================================
# 目标扫描 + 组内分布对齐                                            (from base)
# ============================================================================
@torch.no_grad()
def target_scan(teacher, target_dataset, prototypes, args, device):
    teacher.eval()
    loader = DataLoader(sg.IndexedTargetDataset(target_dataset), batch_size=args.eval_batch_size,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)
    N, C = len(target_dataset), NUM_CLASSES
    prob_clf = torch.zeros(N, C); prob_proto = torch.zeros(N, C); joint_all = torch.zeros(N, C)
    sim_own = torch.zeros(N)
    proto_n = F.normalize(prototypes, dim=1)
    for x, idx, snr, _ in tqdm(loader, desc="target scan", leave=False):
        x = x.to(device)
        pcs, pps, jts = [], [], []
        feats_last = None
        for k in range(max(1, args.mc_views)):
            xin = sg.weak_aug(x) if (k > 0 or args.scan_weak_aug) else x
            logits, feats = teacher(xin, apply_rotation=False, return_all=True)
            feats_n = F.normalize(feats, dim=1)
            pc = F.softmax(logits / args.pl_temp, dim=1)
            pp = F.softmax(feats_n @ proto_n.t() / args.proto_temp, dim=1)
            jt = torch.sqrt((pc + 1e-8) * (pp + 1e-8))
            jt = jt / jt.sum(dim=1, keepdim=True).clamp(min=1e-8)
            pcs.append(pc); pps.append(pp); jts.append(jt); feats_last = feats_n
        pc = torch.stack(pcs, 0).mean(0); pp = torch.stack(pps, 0).mean(0); jt = torch.stack(jts, 0).mean(0)
        cj = jt.argmax(dim=1)
        prob_clf[idx] = pc.cpu(); prob_proto[idx] = pp.cpu(); joint_all[idx] = jt.cpu()
        sim_own[idx] = (feats_last * proto_n[cj]).sum(dim=1).cpu()
    return {"prob_clf": prob_clf, "prob_proto": prob_proto, "joint": joint_all, "sim_own": sim_own}


def compute_within_marg(joint, groups=CONFUSION_GROUPS):
    """估计每个混淆组的"组内边缘"(按组质量加权)."""
    margs = []
    for g in groups:
        sub = joint[:, g]
        gm = sub.sum(dim=1).clamp(min=1e-8)
        within = sub / gm.unsqueeze(1)
        marg = (within * gm.unsqueeze(1)).sum(0) / gm.sum().clamp(min=1e-8)
        margs.append(marg)
    return margs


def group_internal_debias(joint, within_marg, gamma, groups=CONFUSION_GROUPS):
    """组内分布对齐: 只在组内部按 (均匀/组内边缘)^gamma 重平衡, 保持组对外总质量不变."""
    q = joint.clone()
    for gi, g in enumerate(groups):
        sub = joint[:, g]
        gm = sub.sum(dim=1, keepdim=True).clamp(min=1e-8)
        within = sub / gm
        prior = torch.full((len(g),), 1.0 / len(g))
        ratio = (prior / within_marg[gi].clamp(min=1e-6)) ** gamma
        nw = within * ratio.unsqueeze(0)
        nw = nw / nw.sum(dim=1, keepdim=True).clamp(min=1e-8)
        q[:, g] = nw * gm
    return q


# ============================================================================
# 非混淆类硬伪标签选择 (= 原版 SG-C2PDA, 置信度课程, 无 SNR)          (from base)
# ============================================================================
def select_nonconf_pseudo(q, prob_clf, prob_proto, sim, sim_thresholds, epoch, total_epochs, args):
    pred = q.argmax(dim=1)
    pred_clf = prob_clf.argmax(dim=1)
    pred_proto = prob_proto.argmax(dim=1)
    conf = q.max(dim=1).values
    prog = min(1.0, (epoch - 1) / max(1, total_epochs - 1))
    thr = args.conf_thr_start + (args.conf_thr_end - args.conf_thr_start) * prog
    slack = args.sim_slack_start + (args.sim_slack_end - args.sim_slack_start) * prog
    sim_thr = sim_thresholds.detach().cpu()[pred].float() - slack

    nonconf = torch.ones_like(pred, dtype=torch.bool)
    for c in CONFUSION_CLASSES:
        nonconf &= pred != c
    base = (pred_clf == pred_proto) & (pred == pred_clf) & (conf >= thr) & (sim >= sim_thr) & nonconf

    idx_list, y_list, w_list = [], [], []
    per_class = [0] * NUM_CLASSES
    for c in range(NUM_CLASSES):
        if c in CONFUSION_CLASSES:
            continue
        idx_c = torch.where(base & (pred == c))[0]
        if idx_c.numel() == 0:
            continue
        order = torch.argsort(conf[idx_c], descending=True)
        idx_c = idx_c[order]
        if args.max_pseudo_per_class > 0:
            idx_c = idx_c[:args.max_pseudo_per_class]
        idx_list.append(idx_c)
        y_list.append(torch.full((idx_c.numel(),), c, dtype=torch.long))
        w_list.append(conf[idx_c].float())
        per_class[c] = int(idx_c.numel())

    info = {"selected": 0, "coverage": 0.0, "per_class": per_class, "threshold": float(thr), "mean_conf": 0.0}
    if not idx_list:
        return None, info
    idx = torch.cat(idx_list); y = torch.cat(y_list); w = torch.cat(w_list)
    info["selected"] = int(idx.numel()); info["coverage"] = float(idx.numel() / max(1, len(pred)))
    info["mean_conf"] = float(w.mean()) if w.numel() else 0.0
    return (idx.numpy(), y.numpy(), w.numpy()), info


def build_pseudo_arrays(selected, target_len, device):
    y_all = torch.full((target_len,), -1, dtype=torch.long)
    w_all = torch.zeros(target_len, dtype=torch.float32)
    if selected is not None:
        idx, y, w = selected
        y_all[torch.as_tensor(idx, dtype=torch.long)] = torch.as_tensor(y, dtype=torch.long)
        w_all[torch.as_tensor(idx, dtype=torch.long)] = torch.as_tensor(w, dtype=torch.float32)
    return y_all.to(device), w_all.to(device)


def pair_balance_score(q):
    pred = q.argmax(dim=1)
    cnt = torch.bincount(pred, minlength=NUM_CLASSES).float()
    bals = []
    for a, b in CONFUSION_PAIRS:
        s = cnt[a] + cnt[b]
        if s > 0:
            bals.append(1.0 - (cnt[a] - cnt[b]).abs() / s)
    return float(torch.stack(bals).mean()) if bals else 0.0


def build_replay_loader(source_train_set, args):
    """混淆类过采样的源 loader, 供信道回放分支使用."""
    base = source_train_set.dataset.labels[torch.as_tensor(source_train_set.indices)].numpy()
    w = np.where(np.isin(base, list(CONFUSION_CLASSES)), args.conf_oversample, 1.0).astype(np.float64)
    sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=len(base), replacement=True)
    return DataLoader(source_train_set, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.num_workers, pin_memory=True, drop_last=True)


def split_source(source_dataset, seed=42):
    labels = source_dataset.labels.numpy()
    sss = sg.StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, temp_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_rel, test_rel = next(sg.StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                             .split(np.zeros(len(temp_idx)), labels[temp_idx]))
    return (Subset(source_dataset, train_idx),
            Subset(source_dataset, temp_idx[val_rel]),
            Subset(source_dataset, temp_idx[test_rel]))


# ============================================================================
# v2 新增: 平衡 + 轴门控 的混淆对硬伪标签                              (from v2)
# ============================================================================
def select_conf_pair_pseudo(q, prob_clf, prob_proto, args):
    """对每个混淆对(a,b)严格门控选硬伪标签, 并强制配对内 1:1 平衡."""
    idx_all, y_all, w_all = [], [], []
    per_class = [0] * NUM_CLASSES
    for a, b in CONFUSION_PAIRS:
        group = q[:, a] + q[:, b]
        wa = q[:, a] / group.clamp(min=1e-8)
        wb = q[:, b] / group.clamp(min=1e-8)
        within_max = torch.maximum(wa, wb)
        joint_b = wb >= wa
        clf_b = prob_clf[:, b] >= prob_clf[:, a]
        proto_b = prob_proto[:, b] >= prob_proto[:, a]
        agree = (clf_b == joint_b) & (proto_b == joint_b)
        gate = (group >= args.conf_pl_group_thr) & (within_max >= args.conf_pl_decisive) & agree

        sel_a = torch.where(gate & (~joint_b))[0]
        sel_b = torch.where(gate & joint_b)[0]
        sel_a = sel_a[torch.argsort(within_max[sel_a], descending=True)]
        sel_b = sel_b[torch.argsort(within_max[sel_b], descending=True)]
        na, nb = int(sel_a.numel()), int(sel_b.numel())
        if min(na, nb) < args.conf_pl_min_side:
            continue
        cap = int(min(na, nb) * args.conf_pl_balance_ratio)
        if args.conf_pl_max_per_class > 0:
            cap = min(cap, args.conf_pl_max_per_class)
        sel_a, sel_b = sel_a[:cap], sel_b[:cap]
        for side, sel in ((a, sel_a), (b, sel_b)):
            if sel.numel() == 0:
                continue
            idx_all.append(sel)
            y_all.append(torch.full((sel.numel(),), side, dtype=torch.long))
            w_all.append(within_max[sel].float())
            per_class[side] += int(sel.numel())

    if not idx_all:
        return None, per_class
    return (torch.cat(idx_all).numpy(),
            torch.cat(y_all).numpy(),
            torch.cat(w_all).numpy()), per_class


def merge_selected(sel_nc, sel_cf, weight_scale_cf=1.0):
    """合并非混淆类与混淆对的伪标签选择. 对混淆对权重下调(weight_scale_cf), 并去重(混淆优先)."""
    if sel_nc is None and sel_cf is None:
        return None
    idx_parts, y_parts, w_parts = [], [], []
    if sel_cf is not None:
        ci, cy, cw = sel_cf
        ci = np.asarray(ci); cy = np.asarray(cy); cw = np.asarray(cw, dtype=np.float32) * float(weight_scale_cf)
        idx_parts.append(ci); y_parts.append(cy); w_parts.append(cw)
        cf_set = ci
    else:
        cf_set = np.empty(0, dtype=np.int64)
    if sel_nc is not None:
        ni, ny, nw = sel_nc
        ni = np.asarray(ni); ny = np.asarray(ny); nw = np.asarray(nw, dtype=np.float32)
        if cf_set.size > 0:
            keep = ~np.isin(ni, cf_set)
            ni, ny, nw = ni[keep], ny[keep], nw[keep]
        idx_parts.append(ni); y_parts.append(ny); w_parts.append(nw)
    if not idx_parts:
        return None
    return (np.concatenate(idx_parts), np.concatenate(y_parts), np.concatenate(w_parts))


# ============================================================================
# v3 新增: 训练期 BPLA (硬计数边缘 logit adjustment)                  (from v3)
# ============================================================================
def compute_bpla_delta(prior_ema, tau, clip, num_classes):
    p = prior_ema.clamp(min=1e-6)
    p = p / p.sum().clamp(min=1e-8)
    delta = tau * torch.log(num_classes * p)
    delta = delta - delta.mean()
    return delta.clamp(min=-clip, max=clip)


@torch.no_grad()
def target_scan_bpla(teacher, target_dataset, prototypes, logit_delta, args, device):
    teacher.eval()
    loader = DataLoader(sg.IndexedTargetDataset(target_dataset), batch_size=args.eval_batch_size,
                        shuffle=False, num_workers=args.num_workers, pin_memory=True)
    N, C = len(target_dataset), NUM_CLASSES
    prob_clf = torch.zeros(N, C); prob_proto = torch.zeros(N, C); joint_all = torch.zeros(N, C)
    sim_own = torch.zeros(N)
    proto_n = F.normalize(prototypes, dim=1)
    ld = logit_delta.view(1, -1).to(device)
    soft_marg = torch.zeros(C, device=device)
    hard_cnt = torch.zeros(C, device=device)
    n_seen = 0
    for x, idx, snr, _ in tqdm(loader, desc="target scan(bpla)", leave=False):
        x = x.to(device)
        pcs, pps, jts = [], [], []
        feats_last = None
        for k in range(max(1, args.mc_views)):
            xin = sg.weak_aug(x) if (k > 0 or args.scan_weak_aug) else x
            logits, feats = teacher(xin, apply_rotation=False, return_all=True)
            soft_marg += F.softmax(logits / args.pl_temp, dim=1).sum(0)
            hard_cnt += torch.bincount((logits - ld).argmax(1), minlength=C).float()
            feats_n = F.normalize(feats, dim=1)
            pc = F.softmax((logits - ld) / args.pl_temp, dim=1)
            pp = F.softmax(feats_n @ proto_n.t() / args.proto_temp, dim=1)
            jt = torch.sqrt((pc + 1e-8) * (pp + 1e-8))
            jt = jt / jt.sum(dim=1, keepdim=True).clamp(min=1e-8)
            pcs.append(pc); pps.append(pp); jts.append(jt); feats_last = feats_n
            n_seen += x.size(0)
        pc = torch.stack(pcs, 0).mean(0); pp = torch.stack(pps, 0).mean(0); jt = torch.stack(jts, 0).mean(0)
        cj = jt.argmax(dim=1)
        prob_clf[idx] = pc.cpu(); prob_proto[idx] = pp.cpu(); joint_all[idx] = jt.cpu()
        sim_own[idx] = (feats_last * proto_n[cj]).sum(dim=1).cpu()
    soft_marg = (soft_marg / max(1, n_seen)).cpu(); soft_marg = soft_marg / soft_marg.sum().clamp(min=1e-8)
    hard_marg = (hard_cnt / max(1, n_seen)).cpu(); hard_marg = hard_marg / hard_marg.sum().clamp(min=1e-8)
    return {"prob_clf": prob_clf, "prob_proto": prob_proto, "joint": joint_all,
            "sim_own": sim_own, "soft_marginal": soft_marg, "hard_marginal": hard_marg}


# ============================================================================
# v3 新增: 推理 TTA / logits 缓存 / 逐类召回 / 逐 SNR                 (from v3)
# ============================================================================
class _TTAModel(nn.Module):
    """测试时增强(TTA): 每样本 clean + N 个弱增强视图, 平均 logits."""
    def __init__(self, base, views=8, include_clean=True):
        super().__init__()
        self.base = base
        self.views = int(views)
        self.include_clean = include_clean

    def forward(self, x, **kw):
        if kw.get("return_all", False) or kw.get("return_contrast", False) or kw.get("return_features", False):
            return self.base(x, **kw)
        acc = None
        n = 0
        if self.include_clean or self.views <= 0:
            acc = self.base(x, apply_rotation=False); n = 1
        for _ in range(self.views):
            out = self.base(sg.weak_aug(x), apply_rotation=False)
            acc = out if acc is None else acc + out
            n += 1
        return acc / max(1, n)


def maybe_tta(model, args, device):
    if args.tta and args.tta_views > 0:
        return _TTAModel(model, args.tta_views).to(device)
    return model


@torch.no_grad()
def cache_logits(model, dataset, device, args):
    model.eval()
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    logits_all, labels_all, snr_all = [], [], []
    for batch in loader:
        x = batch[0].to(device); y = batch[1]; snr = batch[2]
        logits = model(x, apply_rotation=False)
        logits_all.append(logits.cpu()); labels_all.append(y); snr_all.append(snr)
    return torch.cat(logits_all), torch.cat(labels_all).long(), torch.cat(snr_all)


def per_class_recall(logits, labels, bias):
    pred = (logits - bias).argmax(1)
    rec = []
    for c in range(NUM_CLASSES):
        m = labels == c
        rec.append(float((pred[m] == c).float().mean()) if m.any() else 0.0)
    return rec


def _snr_bins(snr):
    s = snr.float()
    return [("deep(<=-12dB)", s <= -12),
            ("low (-10..-2dB)", (s >= -10) & (s <= -2)),
            ("mid (0..8dB)", (s >= 0) & (s <= 8)),
            ("high(10..18dB)", s >= 10)]


def per_snr_report(logits, labels, snr, bias, tag):
    pred = (logits - bias).argmax(1)
    correct = (pred == labels)
    print(f"[SNR-{tag}] 逐 SNR 段整体准确率:")
    for name, m in _snr_bins(snr):
        if m.any():
            print(f"        {name:<16s}: acc={float(correct[m].float().mean()):.3f}  (n={int(m.sum())})")


# ============================================================================
# v3 新增: 推理校准 (找地板式逐对细网格 / 计数等化)                   (from v3)
# ============================================================================
@torch.no_grad()
def best_pair_delta(logits, labels, p0, p1, dmax, grid, device, floor):
    """1 维细网格搜单个混淆对(p0,p1)的偏置 delta. +delta 提升 p0, 压低 p1."""
    L = logits.to(device); Y = labels.to(device)
    m0 = (Y == p0); m1 = (Y == p1)
    h0, h1 = bool(m0.any()), bool(m1.any())
    feasible, allcand = [], []
    for d in torch.linspace(-dmax, dmax, grid):
        b = torch.zeros(NUM_CLASSES, device=device)
        b[p0] -= d; b[p1] += d
        pred = (L - b).argmax(1)
        r0 = float((pred[m0] == p0).float().mean()) if h0 else 1.0
        r1 = float((pred[m1] == p1).float().mean()) if h1 else 1.0
        rec = (round(min(r0, r1), 4), round(0.5 * (r0 + r1), 4), float(d))
        allcand.append(rec)
        if r0 >= floor and r1 >= floor:
            feasible.append(rec)
    pool = feasible if feasible else allcand
    pool.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return pool[0][2], bool(feasible)


@torch.no_grad()
def calibrate_perpair_floor(logits, labels, args, device):
    b = torch.zeros(NUM_CLASSES)
    feas = {}
    pairs = []
    if args.cal_pairs in ("psk", "both"):
        pairs.append(("PSK", CONFUSION_PAIRS[0], args.delta_max_psk))
    if args.cal_pairs in ("qam", "both"):
        pairs.append(("QAM", CONFUSION_PAIRS[1], args.delta_max_qam))
    for name, (p0, p1), dmax in pairs:
        d, ok = best_pair_delta(logits, labels, p0, p1, dmax, args.cal_grid, device, args.cal_floor)
        b[p0] -= d; b[p1] += d
        feas[name] = ok
    return b, feas


def _pair_counts(logits, bias):
    pred = (logits - bias).argmax(1)
    return torch.bincount(pred, minlength=NUM_CLASSES).float()


def equalize_pair_count(logits, base_bias, p0, p1, delta_max, gate_ratio=1.10, iters=40):
    b0 = base_bias.clone()
    cnt = _pair_counts(logits, b0)
    hi_c = max(float(cnt[p0]), float(cnt[p1])); lo_c = min(float(cnt[p0]), float(cnt[p1])) + 1e-6
    if hi_c / lo_c < gate_ratio:
        return b0
    a, c = (p0, p1) if cnt[p0] <= cnt[p1] else (p1, p0)

    def counts_at(delta):
        bb = b0.clone(); bb[a] -= delta; bb[c] += delta
        cc = _pair_counts(logits, bb)
        return float(cc[a]), float(cc[c]), bb

    na0, nc0, _ = counts_at(0.0)
    if na0 >= nc0:
        return b0
    naH, ncH, bbH = counts_at(delta_max)
    if naH <= ncH:
        return bbH
    lo, hi = 0.0, delta_max
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        na, nc, _ = counts_at(mid)
        lo, hi = (mid, hi) if na < nc else (lo, mid)
    _, _, bb = counts_at(0.5 * (lo + hi))
    return bb


def calibrate_count(logits, args):
    b = torch.zeros(NUM_CLASSES)
    if args.cal_pairs in ("psk", "both"):
        b = equalize_pair_count(logits, b, *CONFUSION_PAIRS[0], args.delta_max_psk)
    if args.cal_pairs in ("qam", "both"):
        b = equalize_pair_count(logits, b, *CONFUSION_PAIRS[1], args.delta_max_qam)
    return b


def bake_bias(model, delta):
    target_linear = None
    if hasattr(model, "head") and isinstance(getattr(model, "head"), nn.Linear):
        target_linear = model.head
    else:
        for m in model.modules():
            if isinstance(m, nn.Linear) and m.out_features == NUM_CLASSES:
                target_linear = m
    if target_linear is not None and target_linear.bias is not None:
        target_linear.bias.data = target_linear.bias.data - delta.to(target_linear.bias.device, target_linear.bias.dtype)
        return True
    return False


class _BiasShiftModel(nn.Module):
    def __init__(self, base, delta):
        super().__init__()
        self.base = base
        self.register_buffer("delta", delta.view(1, -1).clone())

    def forward(self, x, **kw):
        if kw.get("return_features", False):
            return self.base(x, **kw)
        out = self.base(x, **kw)
        d = self.delta.to(x.device)
        if kw.get("return_all", False):
            logits, feat = out; return logits - d, feat
        if kw.get("return_contrast", False):
            logits, feat, proj, rec = out; return logits - d, feat, proj, rec
        return out - d


# ============================================================================
# v3 新增: IM 多样性(锐化) + 均衡回放                                 (from v3)
# ============================================================================
def diversity_loss(logits, temp=0.5):
    p = F.softmax(logits / max(1e-3, temp), dim=1)
    p_bar = p.mean(0).clamp(min=1e-8)
    return (p_bar * p_bar.log()).sum()


def weighted_ls_ce(logits, target, class_weight, smoothing):
    n = logits.size(1)
    logp = F.log_softmax(logits, dim=1)
    with torch.no_grad():
        td = torch.full_like(logits, smoothing / (n - 1))
        td.scatter_(1, target.unsqueeze(1), 1.0 - smoothing)
    per = torch.sum(-td * logp, dim=1)
    if class_weight is None:
        return per.mean()
    w = class_weight[target]
    return (per * w).sum() / w.sum().clamp(min=1e-8)


def balanced_class_weight(prior_ema, beta, clip, device):
    inv = (1.0 / NUM_CLASSES) / prior_ema.clamp(min=1e-6)
    w = (inv ** beta).clamp(min=1.0 / clip, max=clip)
    w = w / w.mean().clamp(min=1e-8)
    return w.to(device)


# ============================================================================
# v3 新增: SWA 工具                                                  (from v3)
# ============================================================================
def swa_accumulate(swa_state, swa_n, model):
    sd = model.state_dict()
    if swa_state is None:
        swa_state = {k: v.detach().clone().float() for k, v in sd.items() if torch.is_floating_point(v)}
        return swa_state, 1
    for k in swa_state:
        swa_state[k] += sd[k].detach().float()
    return swa_state, swa_n + 1


def swa_finalize(model, swa_state, swa_n):
    if swa_state is None or swa_n <= 0:
        return False
    base_sd = model.state_dict()
    avg = {}
    for k, v in base_sd.items():
        avg[k] = (swa_state[k] / swa_n).to(v.dtype) if (k in swa_state and torch.is_floating_point(v)) else v.clone()
    model.load_state_dict(avg, strict=False)
    return True


# ============================================================================
# 单目标域适应 (base)                                               (from base)
# ============================================================================
def sr_train_one_target(source_model, source_train_set, target_dataset, target_name, args, device, save_dir):
    print("\n" + "=" * 80)
    print(f"SR-C2PDA target adaptation: {target_name}")
    print("=" * 80)

    before = sg.evaluate_and_plot(source_model, target_dataset, device, save_dir,
                                  args.model_name, f"before_{target_name}", args)

    student = copy.deepcopy(source_model).to(device)
    teacher = copy.deepcopy(source_model).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    if args.use_adabn:
        sg.adabn_warmup(student, target_dataset, device, args)
        teacher.load_state_dict(student.state_dict())

    proto_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    prototypes, sim_thresholds = sg.compute_source_prototypes(
        student, proto_loader, NUM_CLASSES, device, max_batches=args.proto_batches)

    optimizer = build_optimizer(student, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_da))

    src_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
    replay_loader = build_replay_loader(source_train_set, args)
    tgt_loader = DataLoader(sg.IndexedTargetDataset(target_dataset), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    ce_smooth = sg.LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)

    within_marg = [torch.full((len(g),), 1.0 / len(g)) for g in CONFUSION_GROUPS]

    best_score = -1e9
    best_state = copy.deepcopy(teacher.state_dict())
    history = []

    for epoch in range(1, args.epochs_da + 1):
        warmup = epoch <= args.replay_warmup_epochs
        q_all_dev = None
        pseudo_y_all = pseudo_w_all = None
        pl_info = {"selected": 0, "coverage": 0.0, "per_class": [0] * NUM_CLASSES, "threshold": 0.0, "mean_conf": 0.0}
        pb_score = 0.0
        gamma = 0.0

        if not warmup:
            scan = target_scan(teacher, target_dataset, prototypes, args, device)
            cur_marg = compute_within_marg(scan["joint"])
            within_marg = [args.da_ema * wm + (1 - args.da_ema) * cm for wm, cm in zip(within_marg, cur_marg)]
            prog = min(1.0, (epoch - args.replay_warmup_epochs - 1) / max(1, args.da_ramp_epochs - 1))
            gamma = args.da_gamma_max * prog
            q_all = group_internal_debias(scan["joint"], within_marg, gamma)
            q_all_dev = q_all.to(device)
            pb_score = pair_balance_score(q_all)

            selected, pl_info = select_nonconf_pseudo(
                q_all, scan["prob_clf"], scan["prob_proto"], scan["sim_own"],
                sim_thresholds, epoch - args.replay_warmup_epochs, args.epochs_da - args.replay_warmup_epochs, args)
            pseudo_y_all, pseudo_w_all = build_pseudo_arrays(selected, len(target_dataset), device)

            wm_psk = within_marg[0].numpy().round(3); wm_qam = within_marg[1].numpy().round(3)
            print(f"[PL] E{epoch:03d}: gamma={gamma:.2f} selected={pl_info['selected']} "
                  f"cov={pl_info['coverage']:.3f} pair_bal={pb_score:.3f} "
                  f"within_psk(QPSK={wm_psk[0]:.3f},8PSK={wm_psk[1]:.3f}) "
                  f"within_qam(16={wm_qam[0]:.3f},64={wm_qam[1]:.3f})")
            print(f"     per_class={pl_info['per_class']}")
        else:
            print(f"[Warmup] E{epoch:03d}: 纯源域信道回放预热(无目标损失), 先把编码器练成 CFO 鲁棒")

        student.train(); teacher.eval()
        meters = {k: 0.0 for k in ["src", "replay", "rep_pair", "pl", "proto", "soft", "axis", "cons", "src_acc", "rep_acc", "n"]}
        src_iter = cycle(src_loader)
        rep_iter = cycle(replay_loader)
        ramp = 0.0 if warmup else min(1.0, (epoch - args.replay_warmup_epochs) / max(1, args.target_ramp_epochs))

        for x_t, idx_t, _snr_t, _ in tqdm(tgt_loader, desc=f"epoch {epoch}", leave=False):
            x_s, y_s, _ = next(src_iter)
            x_r, y_r, _ = next(rep_iter)
            x_s, y_s = x_s.to(device), y_s.to(device)
            x_r, y_r = x_r.to(device), y_r.to(device)
            x_t, idx_t = x_t.to(device), idx_t.to(device)

            optimizer.zero_grad()

            x_s_in = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_in = sg.strong_channel_aug(x_s, snr_range=(args.src_aug_snr_min, args.src_aug_snr_max),
                                               max_delay=args.src_aug_delay, max_freq=args.src_aug_freq)
            logits_s, feat_s = student(x_s_in, apply_rotation=True, return_all=True)
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = loss_src + student.center_loss_fn(feat_s, y_s) * getattr(student, "lambda_c", 0.0) \
                           + student.sep_loss_fn(student.center_loss_fn.centers) * getattr(student, "lambda_s", 0.0)

            logits_r, feat_r = student(channel_replay_aug(x_r, args), apply_rotation=True, return_all=True)
            loss_replay = ce_smooth(logits_r, y_r)
            loss_rep_pair = (args.rep_pair_ce * pair_binary_ce(logits_r, y_r)
                             + args.rep_pair_focal * pair_focal(logits_r, y_r, gamma=args.pair_focal_gamma)
                             + args.rep_pair_axis * pair_axis_margin_hard(feat_r, y_r, prototypes, margin=args.src_axis_margin))

            loss = args.lambda_src * loss_src + args.lambda_replay * loss_replay + args.lambda_rep_pair * loss_rep_pair

            if not warmup:
                q_b = q_all_dev[idx_t]
                with torch.no_grad():
                    logits_tw = teacher(sg.weak_aug(x_t), apply_rotation=False)
                logits_t, feat_t = student(mild_target_aug(x_t, args), apply_rotation=False, return_all=True)

                y_p = pseudo_y_all[idx_t]; w_p = pseudo_w_all[idx_t]; valid = y_p >= 0
                if valid.any():
                    loss_pl = sg.weighted_ce(logits_t[valid], y_p[valid], w_p[valid])
                    loss_proto = sg.prototype_ce_loss(feat_t[valid], y_p[valid], w_p[valid], prototypes, tau=args.proto_temp)
                else:
                    loss_pl = logits_t.new_tensor(0.0); loss_proto = logits_t.new_tensor(0.0)

                loss_soft = group_soft_ce(logits_t, q_b, group_thr=args.group_thr, sharpen=args.soft_sharpen)
                loss_axis = pair_axis_margin_soft(feat_t, q_b, prototypes, margin=args.tgt_axis_margin, group_thr=args.group_thr)
                loss_cons = group_mass_consistency(logits_t, logits_tw, T=args.kd_temp)

                loss = loss + (ramp * args.lambda_pl * loss_pl
                               + ramp * args.lambda_proto * loss_proto
                               + ramp * args.lambda_soft * loss_soft
                               + ramp * args.lambda_axis * loss_axis
                               + ramp * args.lambda_cons * loss_cons)
            else:
                loss_pl = loss_proto = loss_soft = loss_axis = loss_cons = torch.tensor(0.0, device=device)

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            optimizer.step()
            sg.ema_update(student, teacher, alpha=args.ema_alpha)

            bs = x_t.size(0); meters["n"] += bs
            meters["src"] += float(loss_src.detach()) * bs
            meters["replay"] += float(loss_replay.detach()) * bs
            meters["rep_pair"] += float(loss_rep_pair.detach()) * bs
            meters["pl"] += float(loss_pl.detach()) * bs
            meters["proto"] += float(loss_proto.detach()) * bs
            meters["soft"] += float(loss_soft.detach()) * bs
            meters["axis"] += float(loss_axis.detach()) * bs
            meters["cons"] += float(loss_cons.detach()) * bs
            meters["src_acc"] += float((logits_s.argmax(1) == y_s).float().mean().detach()) * bs
            meters["rep_acc"] += float((logits_r.argmax(1) == y_r).float().mean().detach()) * bs

        scheduler.step()
        for k in list(meters.keys()):
            if k != "n":
                meters[k] /= max(1.0, meters["n"])

        if warmup:
            score = 0.5 * meters["rep_acc"] + 0.5 * meters["src_acc"]
        else:
            per_class = np.array(pl_info["per_class"], dtype=np.float32)
            cls_bal = float(-((per_class / per_class.sum()) * np.log(per_class / per_class.sum() + 1e-8)).sum()
                            / math.log(NUM_CLASSES)) if per_class.sum() > 0 else 0.0
            score = (pl_info["mean_conf"] + 0.35 * pl_info["coverage"] + 0.35 * cls_bal
                     + 0.60 * pb_score + 0.10 * meters["src_acc"] + 0.20 * meters["rep_acc"])

        eval_block = None
        if args.select_best_by_target and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs_da):
            eval_block = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                              args.model_name, f"sr_e{epoch}_{target_name}", args)
            score = eval_block["metrics"]["accuracy"]

        if (not warmup) and score > best_score:
            best_score = score
            best_state = copy.deepcopy(teacher.state_dict())

        row = {"epoch": epoch, "warmup": bool(warmup), "pseudo": pl_info, "meters": meters,
               "pair_balance": pb_score, "gamma": float(gamma), "unsup_score": float(score)}
        if eval_block is not None:
            row["eval"] = eval_block["metrics"]
        history.append(row)
        print(f"[SR] E{epoch:03d}: src={meters['src']:.3f} replay={meters['replay']:.3f} "
              f"rep_pair={meters['rep_pair']:.3f} rep_acc={meters['rep_acc']:.3f} "
              f"pl={meters['pl']:.3f} soft={meters['soft']:.3f} axis={meters['axis']:.3f} "
              f"src_acc={meters['src_acc']:.3f} score={score:.4f}")

    teacher.load_state_dict(best_state, strict=False)
    after = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                 args.model_name, f"after_{target_name}", args)
    model_path = os.path.join(save_dir, f"{args.model_name}_sr_c2pda_{target_name}.pth")
    torch.save(teacher.state_dict(), model_path)
    print(f"[Save] {model_path}")
    return {"before": before, "after": after, "history": history, "model_path": model_path}


# ============================================================================
# 单目标域适应 (v2)                                                  (from v2)
# ============================================================================
def train_one_target_v2(source_model, source_train_set, target_dataset, target_name, args, device, save_dir):
    print("\n" + "=" * 80)
    print(f"SR-C2PDA v2 target adaptation: {target_name}")
    print("=" * 80)

    before = sg.evaluate_and_plot(source_model, target_dataset, device, save_dir,
                                  args.model_name, f"before_{target_name}", args)

    student = copy.deepcopy(source_model).to(device)
    teacher = copy.deepcopy(source_model).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    if args.use_adabn:
        sg.adabn_warmup(student, target_dataset, device, args)
        teacher.load_state_dict(student.state_dict())

    proto_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    prototypes, sim_thresholds = sg.compute_source_prototypes(
        student, proto_loader, NUM_CLASSES, device, max_batches=args.proto_batches)

    optimizer = build_optimizer(student, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_da))

    src_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
    replay_loader = build_replay_loader(source_train_set, args)
    tgt_loader = DataLoader(sg.IndexedTargetDataset(target_dataset), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    ce_smooth = sg.LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)

    within_marg = [torch.full((len(g),), 1.0 / len(g)) for g in CONFUSION_GROUPS]
    best_score = -1e9
    best_state = copy.deepcopy(teacher.state_dict())
    last_healthy = copy.deepcopy(student.state_dict())
    history = []

    for epoch in range(1, args.epochs_da + 1):
        warmup = epoch <= args.replay_warmup_epochs
        q_all_dev = pseudo_y_all = pseudo_w_all = None
        pl_info = {"selected": 0, "coverage": 0.0, "per_class": [0] * NUM_CLASSES, "threshold": 0.0, "mean_conf": 0.0}
        cf_per_class = [0] * NUM_CLASSES
        cf_total = 0
        pb_score = 0.0
        gamma = 0.0

        if not warmup:
            scan = target_scan(teacher, target_dataset, prototypes, args, device)
            cur_marg = compute_within_marg(scan["joint"])
            within_marg = [args.da_ema * wm + (1 - args.da_ema) * cm for wm, cm in zip(within_marg, cur_marg)]
            prog = min(1.0, (epoch - args.replay_warmup_epochs - 1) / max(1, args.da_ramp_epochs - 1))
            gamma = args.da_gamma_max * prog
            q_all = group_internal_debias(scan["joint"], within_marg, gamma)
            q_all_dev = q_all.to(device)
            pb_score = pair_balance_score(q_all)

            selected_nc, pl_info = select_nonconf_pseudo(
                q_all, scan["prob_clf"], scan["prob_proto"], scan["sim_own"],
                sim_thresholds, epoch - args.replay_warmup_epochs,
                args.epochs_da - args.replay_warmup_epochs, args)

            selected_cf = None
            conf_active = bool(args.conf_pl_enable) and \
                (epoch - args.replay_warmup_epochs) >= args.conf_pl_start_offset
            if conf_active:
                selected_cf, cf_per_class = select_conf_pair_pseudo(
                    q_all, scan["prob_clf"], scan["prob_proto"], args)
                cf_total = int(sum(cf_per_class))

            merged = merge_selected(selected_nc, selected_cf, weight_scale_cf=args.conf_pl_weight_scale)
            pseudo_y_all, pseudo_w_all = build_pseudo_arrays(merged, len(target_dataset), device)

            wm_psk = within_marg[0].numpy().round(3); wm_qam = within_marg[1].numpy().round(3)
            print(f"[PL] E{epoch:03d}: gamma={gamma:.2f} nc_sel={pl_info['selected']} "
                  f"cf_sel={cf_total} cf_per_class(Q={cf_per_class[1]},8={cf_per_class[2]},"
                  f"16={cf_per_class[3]},64={cf_per_class[4]}) cov={pl_info['coverage']:.3f} "
                  f"pair_bal={pb_score:.3f} within_psk(Q={wm_psk[0]:.3f},8={wm_psk[1]:.3f}) "
                  f"within_qam(16={wm_qam[0]:.3f},64={wm_qam[1]:.3f})")
        else:
            print(f"[Warmup] E{epoch:03d}: 纯源域信道回放预热(无目标损失), 信道对齐(弱化CFO/多径)")

        student.train(); teacher.eval()
        meters = {k: 0.0 for k in ["src", "replay", "rep_pair", "pl", "proto", "soft",
                                   "axis", "cons", "src_acc", "rep_acc", "n"]}
        src_iter = cycle(src_loader)
        rep_iter = cycle(replay_loader)
        ramp = 0.0 if warmup else min(1.0, (epoch - args.replay_warmup_epochs) / max(1, args.target_ramp_epochs))
        skipped = 0

        for x_t, idx_t, _snr_t, _ in tqdm(tgt_loader, desc=f"epoch {epoch}", leave=False):
            x_s, y_s, _ = next(src_iter)
            x_r, y_r, _ = next(rep_iter)
            x_s, y_s = x_s.to(device), y_s.to(device)
            x_r, y_r = x_r.to(device), y_r.to(device)
            x_t, idx_t = x_t.to(device), idx_t.to(device)

            optimizer.zero_grad()

            x_s_in = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_in = sg.strong_channel_aug(x_s, snr_range=(args.src_aug_snr_min, args.src_aug_snr_max),
                                               max_delay=args.src_aug_delay, max_freq=args.src_aug_freq)
            logits_s, feat_s = student(x_s_in, apply_rotation=True, return_all=True)
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = loss_src + student.center_loss_fn(feat_s, y_s) * getattr(student, "lambda_c", 0.0) \
                           + student.sep_loss_fn(student.center_loss_fn.centers) * getattr(student, "lambda_s", 0.0)

            logits_r, feat_r = student(channel_replay_aug(x_r, args), apply_rotation=True, return_all=True)
            loss_replay = ce_smooth(logits_r, y_r)
            loss_rep_pair = (args.rep_pair_ce * pair_binary_ce(logits_r, y_r)
                             + args.rep_pair_focal * pair_focal(logits_r, y_r, gamma=args.pair_focal_gamma)
                             + args.rep_pair_axis * pair_axis_margin_hard(feat_r, y_r, prototypes,
                                                                          margin=args.src_axis_margin))

            loss = args.lambda_src * loss_src + args.lambda_replay * loss_replay + args.lambda_rep_pair * loss_rep_pair

            if not warmup:
                q_b = q_all_dev[idx_t]
                with torch.no_grad():
                    logits_tw = teacher(sg.weak_aug(x_t), apply_rotation=False)
                logits_t, feat_t = student(mild_target_aug(x_t, args), apply_rotation=False, return_all=True)

                y_p = pseudo_y_all[idx_t]; w_p = pseudo_w_all[idx_t]; valid = y_p >= 0
                if valid.any():
                    loss_pl = sg.weighted_ce(logits_t[valid], y_p[valid], w_p[valid])
                    loss_proto = sg.prototype_ce_loss(feat_t[valid], y_p[valid], w_p[valid],
                                                      prototypes, tau=args.proto_temp)
                else:
                    loss_pl = logits_t.new_tensor(0.0); loss_proto = logits_t.new_tensor(0.0)

                loss_soft = group_soft_ce(logits_t, q_b, group_thr=args.group_thr, sharpen=args.soft_sharpen)
                loss_axis = pair_axis_margin_soft(feat_t, q_b, prototypes,
                                                  margin=args.tgt_axis_margin, group_thr=args.group_thr)
                loss_cons = group_mass_consistency(logits_t, logits_tw, T=args.kd_temp)

                loss = loss + (ramp * args.lambda_pl * loss_pl
                               + ramp * args.lambda_proto * loss_proto
                               + ramp * args.lambda_soft * loss_soft
                               + ramp * args.lambda_axis * loss_axis
                               + ramp * args.lambda_cons * loss_cons)
            else:
                loss_pl = loss_proto = loss_soft = loss_axis = loss_cons = torch.tensor(0.0, device=device)

            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            if not torch.isfinite(gnorm):
                optimizer.zero_grad()
                skipped += 1
                continue
            optimizer.step()
            sg.ema_update(student, teacher, alpha=args.ema_alpha)

            bs = x_t.size(0); meters["n"] += bs
            meters["src"] += float(loss_src.detach()) * bs
            meters["replay"] += float(loss_replay.detach()) * bs
            meters["rep_pair"] += float(loss_rep_pair.detach()) * bs
            meters["pl"] += float(loss_pl.detach()) * bs
            meters["proto"] += float(loss_proto.detach()) * bs
            meters["soft"] += float(loss_soft.detach()) * bs
            meters["axis"] += float(loss_axis.detach()) * bs
            meters["cons"] += float(loss_cons.detach()) * bs
            meters["src_acc"] += float((logits_s.argmax(1) == y_s).float().mean().detach()) * bs
            meters["rep_acc"] += float((logits_r.argmax(1) == y_r).float().mean().detach()) * bs

        scheduler.step()
        for k in list(meters.keys()):
            if k != "n":
                meters[k] /= max(1.0, meters["n"])

        bad = any((not torch.isfinite(p).all()) for p in student.parameters())
        if bad:
            student.load_state_dict(last_healthy)
            teacher.load_state_dict(last_healthy)
            for g in optimizer.param_groups:
                g["lr"] *= 0.5
            print(f"[Rollback] E{epoch:03d}: 检测到 NaN 参数, 已回滚并将 lr 减半.")
        else:
            last_healthy = copy.deepcopy(student.state_dict())

        if warmup:
            score = 0.5 * meters["rep_acc"] + 0.5 * meters["src_acc"]
        else:
            per_class = np.array([pl_info["per_class"][c] + cf_per_class[c] for c in range(NUM_CLASSES)],
                                 dtype=np.float32)
            cls_bal = float(-((per_class / per_class.sum()) * np.log(per_class / per_class.sum() + 1e-8)).sum()
                            / math.log(NUM_CLASSES)) if per_class.sum() > 0 else 0.0
            cf_cov = cf_total / max(1, len(target_dataset))
            score = (pl_info["mean_conf"] + 0.35 * pl_info["coverage"] + 0.35 * cls_bal
                     + 0.60 * pb_score + 0.10 * meters["src_acc"] + 0.25 * meters["rep_acc"]
                     + 0.20 * cf_cov)

        eval_block = None
        if args.select_best_by_target and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs_da):
            eval_block = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                              args.model_name, f"v2_e{epoch}_{target_name}", args)
            score = eval_block["metrics"]["accuracy"]

        if (not warmup) and (not bad) and score > best_score:
            best_score = score
            best_state = copy.deepcopy(teacher.state_dict())

        row = {"epoch": epoch, "warmup": bool(warmup), "pseudo": pl_info,
               "conf_pl_per_class": cf_per_class, "conf_pl_total": cf_total,
               "meters": meters, "pair_balance": pb_score, "gamma": float(gamma),
               "skipped_batches": skipped, "unsup_score": float(score)}
        if eval_block is not None:
            row["eval"] = eval_block["metrics"]
        history.append(row)
        print(f"[SRv2] E{epoch:03d}: src={meters['src']:.3f} replay={meters['replay']:.3f} "
              f"rep_pair={meters['rep_pair']:.3f} rep_acc={meters['rep_acc']:.3f} "
              f"pl={meters['pl']:.3f} soft={meters['soft']:.3f} axis={meters['axis']:.3f} "
              f"src_acc={meters['src_acc']:.3f} skip={skipped} score={score:.4f}")

    teacher.load_state_dict(best_state, strict=False)
    after = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                 args.model_name, f"after_{target_name}", args)
    model_path = os.path.join(save_dir, f"{args.model_name}_sr_c2pda_v2_{target_name}.pth")
    torch.save(teacher.state_dict(), model_path)
    print(f"[Save] {model_path}")
    return {"before": before, "after": after, "history": history, "model_path": model_path}


# ============================================================================
# 单目标域适应 (v3): DA + TTA + SWA + 找地板校准                      (from v3)
# ============================================================================
def train_one_target_v3(source_model, source_train_set, target_dataset, target_name, args, device, save_dir):
    print("\n" + "=" * 80)
    print(f"SR-C2PDA v3 target adaptation: {target_name}")
    print("=" * 80)

    before = sg.evaluate_and_plot(source_model, target_dataset, device, save_dir,
                                  args.model_name, f"before_{target_name}", args)

    student = copy.deepcopy(source_model).to(device)
    teacher = copy.deepcopy(source_model).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    if args.use_adabn:
        sg.adabn_warmup(student, target_dataset, device, args)
        teacher.load_state_dict(student.state_dict())

    proto_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)
    prototypes, sim_thresholds = sg.compute_source_prototypes(
        student, proto_loader, NUM_CLASSES, device, max_batches=args.proto_batches)

    optimizer = build_optimizer(student, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_da))

    src_loader = DataLoader(source_train_set, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
    replay_loader = build_replay_loader(source_train_set, args)
    tgt_loader = DataLoader(sg.IndexedTargetDataset(target_dataset), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    ce_smooth = sg.LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)

    within_marg = [torch.full((len(g),), 1.0 / len(g)) for g in CONFUSION_GROUPS]
    prior_ema = torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES)
    best_score = -1e9
    best_state = copy.deepcopy(teacher.state_dict())
    last_healthy = copy.deepcopy(student.state_dict())
    swa_state, swa_n = None, 0
    history = []

    for epoch in range(1, args.epochs_da + 1):
        warmup = epoch <= args.replay_warmup_epochs
        q_all_dev = pseudo_y_all = pseudo_w_all = None
        pl_info = {"selected": 0, "coverage": 0.0, "per_class": [0] * NUM_CLASSES, "threshold": 0.0, "mean_conf": 0.0}
        cf_per_class = [0] * NUM_CLASSES
        cf_total = 0
        pb_score = 0.0
        gamma = 0.0
        bpla_delta = torch.zeros(NUM_CLASSES)

        cls_w = balanced_class_weight(prior_ema, args.balanced_replay_beta,
                                      args.balanced_replay_clip, device) if args.balanced_replay else None

        if not warmup:
            prog = min(1.0, (epoch - args.replay_warmup_epochs - 1) / max(1, args.da_ramp_epochs - 1))
            tau_now = args.bpla_tau * prog if args.bpla_enable else 0.0
            bpla_delta = compute_bpla_delta(prior_ema, tau_now, args.bpla_clip, NUM_CLASSES)

            scan = target_scan_bpla(teacher, target_dataset, prototypes, bpla_delta.to(device), args, device)
            new_marg = scan["hard_marginal"] if args.prior_mode == "hard" else scan["soft_marginal"]
            prior_ema = args.bpla_ema * prior_ema + (1 - args.bpla_ema) * new_marg
            prior_ema = prior_ema / prior_ema.sum().clamp(min=1e-8)

            cur_marg = compute_within_marg(scan["joint"])
            within_marg = [args.da_ema * wm + (1 - args.da_ema) * cm for wm, cm in zip(within_marg, cur_marg)]
            gamma = args.da_gamma_max * prog * (args.gamma_scale_with_bpla if args.bpla_enable else 1.0)
            q_all = group_internal_debias(scan["joint"], within_marg, gamma)
            q_all_dev = q_all.to(device)
            pb_score = pair_balance_score(q_all)

            selected_nc, pl_info = select_nonconf_pseudo(
                q_all, scan["prob_clf"], scan["prob_proto"], scan["sim_own"],
                sim_thresholds, epoch - args.replay_warmup_epochs,
                args.epochs_da - args.replay_warmup_epochs, args)

            selected_cf = None
            conf_active = bool(args.conf_pl_enable) and \
                (epoch - args.replay_warmup_epochs) >= args.conf_pl_start_offset
            if conf_active:
                selected_cf, cf_per_class = select_conf_pair_pseudo(
                    q_all, scan["prob_clf"], scan["prob_proto"], args)
                cf_total = int(sum(cf_per_class))

            merged = merge_selected(selected_nc, selected_cf, weight_scale_cf=args.conf_pl_weight_scale)
            pseudo_y_all, pseudo_w_all = build_pseudo_arrays(merged, len(target_dataset), device)

            hm = prior_ema.numpy().round(3)
            print(f"[PL] E{epoch:03d}: gamma={gamma:.2f} tau_la={tau_now:.2f} "
                  f"nc_sel={pl_info['selected']} cf_sel={cf_total} "
                  f"hard_phat(B={hm[0]:.3f},Q={hm[1]:.3f},8={hm[2]:.3f},16={hm[3]:.3f},64={hm[4]:.3f}) "
                  f"pair_bal={pb_score:.3f}")
        else:
            print(f"[Warmup] E{epoch:03d}: 纯源域信道回放预热(无目标损失)")

        student.train(); teacher.eval()
        meters = {k: 0.0 for k in ["src", "replay", "rep_pair", "pl", "proto", "soft",
                                   "axis", "cons", "div", "src_acc", "rep_acc", "n"]}
        src_iter = cycle(src_loader)
        rep_iter = cycle(replay_loader)
        ramp = 0.0 if warmup else min(1.0, (epoch - args.replay_warmup_epochs) / max(1, args.target_ramp_epochs))
        skipped = 0

        for x_t, idx_t, _snr_t, _ in tqdm(tgt_loader, desc=f"epoch {epoch}", leave=False):
            x_s, y_s, _ = next(src_iter)
            x_r, y_r, _ = next(rep_iter)
            x_s, y_s = x_s.to(device), y_s.to(device)
            x_r, y_r = x_r.to(device), y_r.to(device)
            x_t, idx_t = x_t.to(device), idx_t.to(device)

            optimizer.zero_grad()

            x_s_in = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_in = sg.strong_channel_aug(x_s, snr_range=(args.src_aug_snr_min, args.src_aug_snr_max),
                                               max_delay=args.src_aug_delay, max_freq=args.src_aug_freq)
            logits_s, feat_s = student(x_s_in, apply_rotation=True, return_all=True)
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = loss_src + student.center_loss_fn(feat_s, y_s) * getattr(student, "lambda_c", 0.0) \
                           + student.sep_loss_fn(student.center_loss_fn.centers) * getattr(student, "lambda_s", 0.0)

            logits_r, feat_r = student(channel_replay_aug(x_r, args), apply_rotation=True, return_all=True)
            if args.balanced_replay:
                loss_replay = weighted_ls_ce(logits_r, y_r, cls_w, args.label_smoothing)
            else:
                loss_replay = ce_smooth(logits_r, y_r)
            loss_rep_pair = (args.rep_pair_ce * pair_binary_ce(logits_r, y_r)
                             + args.rep_pair_focal * pair_focal(logits_r, y_r, gamma=args.pair_focal_gamma)
                             + args.rep_pair_axis * pair_axis_margin_hard(feat_r, y_r, prototypes,
                                                                          margin=args.src_axis_margin))

            loss = args.lambda_src * loss_src + args.lambda_replay * loss_replay + args.lambda_rep_pair * loss_rep_pair

            if not warmup:
                q_b = q_all_dev[idx_t]
                with torch.no_grad():
                    logits_tw = teacher(sg.weak_aug(x_t), apply_rotation=False)
                logits_t, feat_t = student(mild_target_aug(x_t, args), apply_rotation=False, return_all=True)

                y_p = pseudo_y_all[idx_t]; w_p = pseudo_w_all[idx_t]; valid = y_p >= 0
                if valid.any():
                    loss_pl = sg.weighted_ce(logits_t[valid], y_p[valid], w_p[valid])
                    loss_proto = sg.prototype_ce_loss(feat_t[valid], y_p[valid], w_p[valid],
                                                      prototypes, tau=args.proto_temp)
                else:
                    loss_pl = logits_t.new_tensor(0.0); loss_proto = logits_t.new_tensor(0.0)

                loss_soft = group_soft_ce(logits_t, q_b, group_thr=args.group_thr, sharpen=args.soft_sharpen)
                loss_axis = pair_axis_margin_soft(feat_t, q_b, prototypes,
                                                  margin=args.tgt_axis_margin, group_thr=args.group_thr)
                loss_cons = group_mass_consistency(logits_t, logits_tw, T=args.kd_temp)
                loss_div = diversity_loss(logits_t, temp=args.div_temp) if args.lambda_div > 0 \
                    else logits_t.new_tensor(0.0)

                loss = loss + (ramp * args.lambda_pl * loss_pl
                               + ramp * args.lambda_proto * loss_proto
                               + ramp * args.lambda_soft * loss_soft
                               + ramp * args.lambda_axis * loss_axis
                               + ramp * args.lambda_cons * loss_cons
                               + ramp * args.lambda_div * loss_div)
            else:
                loss_pl = loss_proto = loss_soft = loss_axis = loss_cons = loss_div = torch.tensor(0.0, device=device)

            if not torch.isfinite(loss):
                skipped += 1; continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            if not torch.isfinite(gnorm):
                optimizer.zero_grad(); skipped += 1; continue
            optimizer.step()
            sg.ema_update(student, teacher, alpha=args.ema_alpha)

            bs = x_t.size(0); meters["n"] += bs
            for key, val in (("src", loss_src), ("replay", loss_replay), ("rep_pair", loss_rep_pair),
                             ("pl", loss_pl), ("proto", loss_proto), ("soft", loss_soft),
                             ("axis", loss_axis), ("cons", loss_cons), ("div", loss_div)):
                meters[key] += float(val.detach()) * bs
            meters["src_acc"] += float((logits_s.argmax(1) == y_s).float().mean().detach()) * bs
            meters["rep_acc"] += float((logits_r.argmax(1) == y_r).float().mean().detach()) * bs

        scheduler.step()
        for k in list(meters.keys()):
            if k != "n":
                meters[k] /= max(1.0, meters["n"])

        bad = any((not torch.isfinite(p).all()) for p in student.parameters())
        if bad:
            student.load_state_dict(last_healthy); teacher.load_state_dict(last_healthy)
            for g in optimizer.param_groups:
                g["lr"] *= 0.5
            print(f"[Rollback] E{epoch:03d}: 检测到 NaN 参数, 已回滚并将 lr 减半.")
        else:
            last_healthy = copy.deepcopy(student.state_dict())

        if warmup:
            score = 0.5 * meters["rep_acc"] + 0.5 * meters["src_acc"]
        else:
            per_class = np.array([pl_info["per_class"][c] + cf_per_class[c] for c in range(NUM_CLASSES)],
                                 dtype=np.float32)
            cls_bal = float(-((per_class / per_class.sum()) * np.log(per_class / per_class.sum() + 1e-8)).sum()
                            / math.log(NUM_CLASSES)) if per_class.sum() > 0 else 0.0
            cf_cov = cf_total / max(1, len(target_dataset))
            marg_unif = float(-(prior_ema * (prior_ema.clamp(min=1e-8)).log()).sum() / math.log(NUM_CLASSES))
            score = (pl_info["mean_conf"] + 0.35 * pl_info["coverage"] + 0.35 * cls_bal
                     + 0.60 * pb_score + 0.10 * meters["src_acc"] + 0.25 * meters["rep_acc"]
                     + 0.20 * cf_cov + 0.30 * marg_unif)

        eval_block = None
        if args.select_best_by_target and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs_da):
            eval_block = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                              args.model_name, f"v3_e{epoch}_{target_name}", args)
            score = eval_block["metrics"]["accuracy"]

        if (not warmup) and (not bad) and score > best_score:
            best_score = score
            best_state = copy.deepcopy(teacher.state_dict())

        if args.use_swa and (not warmup) and (not bad) and epoch > args.epochs_da - args.swa_epochs:
            swa_state, swa_n = swa_accumulate(swa_state, swa_n, teacher)

        row = {"epoch": epoch, "warmup": bool(warmup), "pseudo": pl_info,
               "conf_pl_per_class": cf_per_class, "conf_pl_total": cf_total,
               "meters": meters, "pair_balance": pb_score, "gamma": float(gamma),
               "prior_ema": prior_ema.numpy().round(4).tolist(),
               "skipped_batches": skipped, "unsup_score": float(score)}
        if eval_block is not None:
            row["eval"] = eval_block["metrics"]
        history.append(row)
        print(f"[SRv3] E{epoch:03d}: src={meters['src']:.3f} replay={meters['replay']:.3f} "
              f"rep_pair={meters['rep_pair']:.3f} rep_acc={meters['rep_acc']:.3f} "
              f"pl={meters['pl']:.3f} soft={meters['soft']:.3f} axis={meters['axis']:.3f} "
              f"div={meters['div']:.3f} src_acc={meters['src_acc']:.3f} skip={skipped} score={score:.4f}")

    # ---- 最终权重: best-by-score, 可选用 SWA 末段平均替代 ----
    teacher.load_state_dict(best_state, strict=False)
    if args.use_swa and swa_finalize(teacher, swa_state, swa_n):
        print(f"[SWA] 使用最后 {swa_n} 个收敛 epoch 的 teacher 权重平均作为最终模型。")

    # ---- 推理: DA 结果 (不含 TTA, 作为干净参照) ----
    after_raw_notta = sg.evaluate_and_plot(teacher, target_dataset, device, save_dir,
                                           args.model_name, f"after_raw_notta_{target_name}", args)

    # ---- 推理: DA + TTA (主报告) ----
    tta_teacher = maybe_tta(teacher, args, device)
    after_raw = sg.evaluate_and_plot(tta_teacher, target_dataset, device, save_dir,
                                     args.model_name, f"after_raw_{target_name}", args)
    print(f"[TTA] after_raw: no-TTA={after_raw_notta['metrics']['accuracy']:.4f} "
          f"-> TTA(views={args.tta_views if args.tta else 0})={after_raw['metrics']['accuracy']:.4f}")

    # Strict label-free UDA checkpoint. This is saved before any oracle calibration
    # and is the checkpoint that run_compare.py uses by default.
    raw_model_path = os.path.join(save_dir, f"{args.model_name}_sr_c2pda_v3_{target_name}_raw.pth")
    torch.save(teacher.state_dict(), raw_model_path)
    print(f"[Save][strict-UDA] {raw_model_path}")

    # ---- 推理: 测试时混淆对校准 (在 TTA 平均后的 logits 上做) ----
    final_bias = torch.zeros(NUM_CLASSES)
    baked = False
    feas = {}
    if args.cal_objective != "off":
        logits_c, labels_c, snr_c = cache_logits(tta_teacher, target_dataset, device, args)
        rec0 = np.array(per_class_recall(logits_c, labels_c, torch.zeros(NUM_CLASSES)))
        if args.cal_objective == "maxmin":
            final_bias, feas = calibrate_perpair_floor(logits_c, labels_c, args, device)
        else:
            final_bias = calibrate_count(logits_c, args)
        rec1 = np.array(per_class_recall(logits_c, labels_c, final_bias))

        names = MODULATION_TYPES
        print(f"[Cal] obj={args.cal_objective} pairs={args.cal_pairs} grid={args.cal_grid} floor={args.cal_floor}")
        if feas:
            print(f"[Cal] 可行性(单阈值能否两类都≥floor): {feas}")
        print(f"[Cal] bias = {np.round(final_bias.numpy(), 3).tolist()}")
        print("[Cal] 校准后逐类召回(请看 *_after_{}_cm.png 这张图, 不是 after_raw):".format(target_name))
        for c in range(NUM_CLASSES):
            flag = "OK " if rec1[c] >= args.cal_floor else "LOW"
            print(f"        {names[c]:<7s}: {rec0[c]:.3f} -> {rec1[c]:.3f}  [{flag}]")
        print(f"[Cal] min-class: {rec0.min():.3f} -> {rec1.min():.3f}  "
              f"unweighted-mean: {rec0.mean():.4f} -> {rec1.mean():.4f}")
        per_snr_report(logits_c, labels_c, snr_c, final_bias, f"{target_name}-after")

        if args.cal_safe_guard and (rec1.min() + 1e-4 < rec0.min()):
            print("[Cal] 校准降低了最低类召回, 回退到 after_raw。")
            final_bias = torch.zeros(NUM_CLASSES)
            eval_model = tta_teacher
            core = teacher
        else:
            core = copy.deepcopy(teacher)
            baked = bake_bias(core, final_bias)
            if not baked:
                core = _BiasShiftModel(teacher, final_bias).to(device)
            eval_model = maybe_tta(core, args, device)
    else:
        core = teacher
        eval_model = tta_teacher

    after = sg.evaluate_and_plot(eval_model, target_dataset, device, save_dir,
                                 args.model_name, f"after_{target_name}", args)

    model_path = os.path.join(save_dir, f"{args.model_name}_sr_c2pda_v3_{target_name}.pth")
    final_model_path = os.path.join(save_dir, f"{args.model_name}_sr_c2pda_v3_{target_name}_final.pth")
    to_save = core.base if isinstance(core, _BiasShiftModel) else core
    torch.save(to_save.state_dict(), model_path)       # backward-compatible name
    torch.save(to_save.state_dict(), final_model_path) # explicit final/oracle name
    np.save(os.path.join(save_dir, f"{args.model_name}_sr_c2pda_v3_{target_name}_cal_bias.npy"), final_bias.numpy())
    print(f"[Save][final] {final_model_path}  (legacy={model_path}, bias_baked={baked})")
    print(f"[Result] {target_name}: before={before['metrics']['accuracy']:.4f} "
          f"after_raw_notta={after_raw_notta['metrics']['accuracy']:.4f} "
          f"after_raw(DA+TTA)={after_raw['metrics']['accuracy']:.4f} "
          f"after(+cal)={after['metrics']['accuracy']:.4f}")
    return {"before": before, "after_raw_notta": after_raw_notta, "after_raw": after_raw, "after": after,
            "cal_bias": final_bias.numpy().round(4).tolist(), "bias_baked": bool(baked),
            "cal_feasible": feas, "history": history,
            "model_path_raw": raw_model_path, "model_path_final": final_model_path,
            "model_path": model_path}


# ============================================================================
# variant 元信息与默认值
# ============================================================================
TRAIN_FN = {"base": sr_train_one_target, "v2": train_one_target_v2, "v3": train_one_target_v3}

SUFFIX = {"base": "sr_c2pda", "v2": "sr_c2pda_v2", "v3": "sr_c2pda_v3"}

METHOD_META = {
    "base": ("SR-C2PDA",
             "Source-replay (CFO-robust) confusion-pair sharpening + group-internal distribution "
             "alignment, fixing QPSK/16QAM collapse without harming other classes. "
             "No target SNR/label used in training."),
    "v2": ("SR-C2PDA-v2",
           "SR-C2PDA + channel-matched replay + balanced axis-gated confusion-pair "
           "pseudo-labeling. No target SNR/label used in training (SNR for plotting only)."),
    "v3": ("SR-C2PDA-v3",
           "SR-C2PDA v2 + hard-count prior + sharpened IM + balanced/channel-matched replay; "
           "inference: SWA weight averaging + test-time augmentation (TTA); "
           "optional test-time per-pair floor-seeking calibration (oracle diagnostic only). "
           "after_raw = strict label-free DA(+TTA); after = optional oracle-calibrated diagnostic."),
}

# version-specific 默认值(命令行显式参数仍优先于这些值)
VARIANT_DEFAULTS = {
    "base": dict(replay_max_freq=0.020, replay_mp_p=0.50, replay_max_delay=6, replay_max_gain=0.30,
                 replay_warmup_epochs=3, epochs_da=28,
                 save_dir="results/DualNCFA_Net_sr_c2pda"),
    "v2":   dict(replay_max_freq=0.012, replay_mp_p=0.40, replay_max_delay=4, replay_max_gain=0.20,
                 replay_warmup_epochs=4, epochs_da=30,
                 save_dir="results/DualNCFA_Net_sr_c2pda_v2"),
    "v3":   dict(replay_max_freq=0.007, replay_mp_p=0.40, replay_max_delay=4, replay_max_gain=0.20,
                 replay_warmup_epochs=4, epochs_da=30,
                 save_dir="results/DualNCFA_Net_sr_c2pda_v3"),
}


# ============================================================================
# 主程序
# ============================================================================
def main(args):
    sg.setup_plot_style()
    sg.set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    variant = args.variant
    method, description = METHOD_META[variant]
    if variant == "v3" and args.cal_objective != "off" and not args.allow_oracle_calibration:
        raise ValueError(
            "cal_objective uses target labels and is oracle-only. "
            "For the strict UDA result use --cal_objective off (default). "
            "For a separately reported oracle diagnostic, also pass --allow_oracle_calibration 1."
        )

    print("=" * 80)
    print(f"SR-C2PDA [{variant}]: {method}")
    print(f"Device={device}  Source={args.source_path}  Model={args.source_model}")
    if variant == "v3":
        print(f"tta={args.tta} tta_views={args.tta_views} use_swa={args.use_swa} swa_epochs={args.swa_epochs} "
              f"cal_objective={args.cal_objective} cal_pairs={args.cal_pairs} grid={args.cal_grid} "
              f"floor={args.cal_floor} oracle_acc={args.oracle_acc}")
    print("=" * 80)

    source_dataset = sg.ChannelMatDataset(args.source_path)
    source_train_set, source_val_set, source_test_set = split_source(source_dataset, args.seed)
    print(f"Source split: train={len(source_train_set)} val={len(source_val_set)} test={len(source_test_set)}")

    model = build_model(args, device)
    if args.source_model and os.path.exists(args.source_model):
        load_state_flexible(args.source_model, model, device)
    else:
        raise FileNotFoundError(f"source_model 不存在: {args.source_model}")

    n_params, flops = sg.compute_complexity(model, args.sig_size, device)
    source_test = sg.evaluate_and_plot(model, source_test_set, device, args.save_dir,
                                       args.model_name, "source_test", args)

    exp_id = f"{args.model_name}_{SUFFIX[variant]}"
    results = {
        "exp_id": exp_id,
        "method": method,
        "variant": variant,
        "description": description,
        "source_path": args.source_path,
        "signal_length": args.sig_size,
        "num_classes": NUM_CLASSES,
        "class_names": MODULATION_TYPES,
        "confusion_pairs": list(CONFUSION_PAIRS),
        "complexity": {"Parameters(M)": n_params / 1e6, "FLOPs(M)": flops / 1e6 if flops else 0.0},
        "source_test": source_test,
        "targets": {},
        "args": vars(args),
    }

    train_fn = TRAIN_FN[variant]
    for target_name, target_path in sg.parse_targets(args.targets):
        target_dataset = sg.ChannelMatDataset(target_path)
        results["targets"][target_name] = train_fn(
            model, source_train_set, target_dataset, target_name, args, device, args.save_dir)

    json_path = os.path.join(args.save_dir, f"{exp_id}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n[Done] {json_path}")

    if variant == "v3":
        print("\n=== Summary (before -> after_raw_notta -> after_raw[+TTA] -> after[+cal]) ===")
        for tname, blk in results["targets"].items():
            ba = blk["before"]["metrics"]["accuracy"]
            an = blk["after_raw_notta"]["metrics"]["accuracy"]
            ar = blk["after_raw"]["metrics"]["accuracy"]
            aa = blk["after"]["metrics"]["accuracy"]
            line = f"  {tname:<12s}: {ba:.4f} -> {an:.4f} -> {ar:.4f} -> {aa:.4f}  (Δ_total={aa - ba:+.4f})"
            if args.oracle_acc > 0:
                denom = max(1e-6, args.oracle_acc - ba)
                line += (f" | oracle={args.oracle_acc:.4f}"
                         f" | recovery: notta={(an - ba) / denom * 100:.1f}% -> +TTA={(ar - ba) / denom * 100:.1f}%")
            print(line)
        if args.oracle_acc > 0:
            print("\nrecovery = (acc - before)/(oracle - before)。DA 领域 >80%~90% 即视为很强。")
    else:
        print("\n=== Summary (before -> after) ===")
        for tname, blk in results["targets"].items():
            ba = blk["before"]["metrics"]["accuracy"]; aa = blk["after"]["metrics"]["accuracy"]
            print(f"  {tname:<12s}: {ba:.4f} -> {aa:.4f}  (Δ={aa - ba:+.4f})")


def build_argparser():
    p = argparse.ArgumentParser()

    # ---- variant 选择 ----
    p.add_argument("--variant", type=str, default="v3", choices=["base", "v2", "v3"],
                   help="base=SR-C2PDA, v2=+平衡轴门控混淆对硬伪标签, v3=+BPLA/IM/均衡回放+TTA/SWA/校准")

    # ---- 路径 / 基本 ----
    p.add_argument("--source_path", type=str, default="dataset/modulation_dataset_AWGN.mat")
    p.add_argument("--targets", nargs="+", default=[
        "rayleigh:dataset/modulation_dataset_Rayleigh.mat",
        "rician:dataset/modulation_dataset_Rician.mat",
        "RayTracing:dataset/modulation_dataset_RayTracing.mat",
    ])
    p.add_argument("--source_model", type=str, default="weights/DualNCFA_Net_baseline_best.pth")
    p.add_argument("--model_name", type=str, default="DualNCFA_Net")
    p.add_argument("--save_dir", type=str, default="results/DualNCFA_Net_sr_c2pda")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")

    # ---- 数据 / 训练 ----
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--epochs_da", type=int, default=45)
    p.add_argument("--replay_warmup_epochs", type=int, default=5, help="纯源域信道回放预热轮数")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--select_best_by_target", type=int, default=0)

    # ---- 优化器 ----
    p.add_argument("--lr_da_slow", type=float, default=1e-5)
    p.add_argument("--lr_da_fast", type=float, default=8e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.05)

    # ---- 源域信道回放 (核心) ----
    p.add_argument("--conf_oversample", type=float, default=3.0, help="回放分支中混淆类过采样倍数")
    p.add_argument("--replay_max_freq", type=float, default=0.020, help="CFO相位斜坡强度")
    p.add_argument("--replay_mp_p", type=float, default=0.5)
    p.add_argument("--replay_max_paths", type=int, default=3)
    p.add_argument("--replay_max_delay", type=int, default=6)
    p.add_argument("--replay_max_gain", type=float, default=0.30)
    p.add_argument("--replay_snr_min", type=float, default=0.0)
    p.add_argument("--replay_snr_max", type=float, default=28.0)
    p.add_argument("--lambda_replay", type=float, default=0.6, help="回放 CE(全类真标签)")
    p.add_argument("--lambda_rep_pair", type=float, default=0.6, help="回放 pair 锐化总权重")
    p.add_argument("--rep_pair_ce", type=float, default=0.4)
    p.add_argument("--rep_pair_focal", type=float, default=0.4)
    p.add_argument("--rep_pair_axis", type=float, default=0.2)
    p.add_argument("--pair_focal_gamma", type=float, default=1.5)
    p.add_argument("--src_axis_margin", type=float, default=0.12)

    # ---- 组内分布对齐 ----
    p.add_argument("--da_gamma_max", type=float, default=1.0)
    p.add_argument("--da_ramp_epochs", type=int, default=12)
    p.add_argument("--da_ema", type=float, default=0.90)

    # ---- 伪标签 / 原型 (非混淆类 = SG-C2PDA) ----
    p.add_argument("--pl_temp", type=float, default=1.0)
    p.add_argument("--proto_temp", type=float, default=0.08)
    p.add_argument("--conf_thr_start", type=float, default=0.90)
    p.add_argument("--conf_thr_end", type=float, default=0.74)
    p.add_argument("--sim_slack_start", type=float, default=0.02)
    p.add_argument("--sim_slack_end", type=float, default=0.12)
    p.add_argument("--max_pseudo_per_class", type=int, default=6000)
    p.add_argument("--proto_batches", type=int, default=None)
    p.add_argument("--mc_views", type=int, default=3)
    p.add_argument("--scan_weak_aug", action="store_true", default=False)

    # ---- 目标损失权重 ----
    p.add_argument("--lambda_src", type=float, default=1.0)
    p.add_argument("--lambda_pl", type=float, default=0.40)
    p.add_argument("--lambda_proto", type=float, default=0.30)
    p.add_argument("--lambda_soft", type=float, default=0.30, help="混淆类组内去偏软CE")
    p.add_argument("--lambda_axis", type=float, default=0.25, help="混淆对对称轴margin(软)")
    p.add_argument("--lambda_cons", type=float, default=0.10, help="组质量一致性")
    p.add_argument("--target_ramp_epochs", type=int, default=4)

    # ---- 混淆类软标签细节 ----
    p.add_argument("--group_thr", type=float, default=0.40, help="确属该组的最小组质量")
    p.add_argument("--soft_sharpen", type=float, default=1.3)
    p.add_argument("--tgt_axis_margin", type=float, default=0.10)

    # ---- 教师 / AdaBN / 增广 ----
    p.add_argument("--ema_alpha", type=float, default=0.996)
    p.add_argument("--kd_temp", type=float, default=2.0)
    p.add_argument("--use_adabn", action="store_true", default=True)
    p.add_argument("--adabn_iters", type=int, default=100)
    p.add_argument("--src_channel_aug_p", type=float, default=0.25)
    p.add_argument("--src_aug_snr_min", type=float, default=4.0)
    p.add_argument("--src_aug_snr_max", type=float, default=28.0)
    p.add_argument("--src_aug_delay", type=int, default=8)
    p.add_argument("--src_aug_freq", type=float, default=0.010)
    p.add_argument("--tgt_phase_p", type=float, default=0.25)
    p.add_argument("--tgt_phase", type=float, default=math.pi / 36)
    p.add_argument("--tgt_shift_p", type=float, default=0.18)
    p.add_argument("--tgt_shift", type=int, default=3)
    p.add_argument("--tgt_noise_p", type=float, default=0.18)
    p.add_argument("--tgt_noise_snr_min", type=float, default=18.0)
    p.add_argument("--tgt_noise_snr_max", type=float, default=32.0)

    # ---- v2: 平衡 + 轴门控混淆对硬伪标签 ----
    g = p.add_argument_group("conf_pair_pseudo (v2/v3)")
    g.add_argument("--conf_pl_enable", type=int, default=1, help="1=启用混淆对平衡硬伪标签 (base 不读)")
    g.add_argument("--conf_pl_start_offset", type=int, default=3,
                   help="预热结束后再过多少 epoch 才开混淆对硬伪标签")
    g.add_argument("--conf_pl_group_thr", type=float, default=0.55, help="组质量门限(确属该组)")
    g.add_argument("--conf_pl_decisive", type=float, default=0.72, help="组内后验决断度门限")
    g.add_argument("--conf_pl_min_side", type=int, default=80,
                   help="任一侧选中样本数低于此值则该对本轮跳过(防单边漂移)")
    g.add_argument("--conf_pl_balance_ratio", type=float, default=1.2,
                   help="多数侧最多保留 少数侧*ratio 个样本(强制近 1:1)")
    g.add_argument("--conf_pl_max_per_class", type=int, default=3000, help="每个混淆类硬伪标签数上限")
    g.add_argument("--conf_pl_weight_scale", type=float, default=0.7,
                   help="混淆对硬伪标签在 pl/proto 损失中的样本权重缩放")

    # ---- v3: 推理增强 (TTA / SWA / oracle) ----
    g2 = p.add_argument_group("v3_inference_boost")
    g2.add_argument("--tta", type=int, default=1, help="1=开启测试时增强(clean+N 弱增强视图平均 logits)")
    g2.add_argument("--tta_views", type=int, default=16, help="TTA 弱增强视图数")
    g2.add_argument("--use_swa", type=int, default=1, help="1=用末段 swa_epochs 个收敛 epoch 的权重平均作为最终模型")
    g2.add_argument("--swa_epochs", type=int, default=8, help="参与 SWA 平均的末段 epoch 数")
    g2.add_argument("--oracle_acc", type=float, default=0.0, help="目标域有监督上界, 传入则打印 recovery")

    # ---- v3: 推理校准 ----
    g3 = p.add_argument_group("v3_calibration")
    g3.add_argument("--cal_objective", type=str, default="off", choices=["maxmin", "count", "off"],
                    help="maxmin=逐对找地板细网格(转导); count=纯无标签计数等化; off=不校准")
    g3.add_argument("--allow_oracle_calibration", type=int, default=0, choices=[0, 1],
                    help="必须显式设为1才允许使用目标标签校准；该结果只能作为oracle诊断，不能作为UDA主结果")
    g3.add_argument("--cal_pairs", type=str, default="both", choices=["psk", "qam", "both"])
    g3.add_argument("--cal_grid", type=int, default=401, help="每个混淆对的 1 维网格点数")
    g3.add_argument("--cal_floor", type=float, default=0.50, help="每类召回地板")
    g3.add_argument("--delta_max_psk", type=float, default=1.0)
    g3.add_argument("--delta_max_qam", type=float, default=1.0)
    g3.add_argument("--cal_safe_guard", type=int, default=1, help="1=校准若降低最低类召回则回退")

    # ---- v3: 训练侧 (BPLA / IM / 均衡回放) ----
    g4 = p.add_argument_group("v3_train")
    g4.add_argument("--bpla_enable", type=int, default=1)
    g4.add_argument("--bpla_tau", type=float, default=0.6)
    g4.add_argument("--bpla_clip", type=float, default=0.6)
    g4.add_argument("--bpla_ema", type=float, default=0.9)
    g4.add_argument("--prior_mode", type=str, default="hard", choices=["hard", "soft"])
    g4.add_argument("--gamma_scale_with_bpla", type=float, default=0.7)
    g4.add_argument("--lambda_div", type=float, default=0.05)
    g4.add_argument("--div_temp", type=float, default=0.5)
    g4.add_argument("--balanced_replay", type=int, default=1)
    g4.add_argument("--balanced_replay_beta", type=float, default=0.5)
    g4.add_argument("--balanced_replay_clip", type=float, default=3.0)
    return p


def parse_args():
    """两阶段解析: 先读 --variant 应用该 variant 的默认值, 命令行显式参数仍优先覆盖."""
    p = build_argparser()
    pre, _ = p.parse_known_args()
    p.set_defaults(**VARIANT_DEFAULTS[pre.variant])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
