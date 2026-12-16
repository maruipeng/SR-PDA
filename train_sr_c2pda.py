# train_sr_c2pda.py
# ---------------------------------------------------------------------------
# SR-C2PDA: Source-Replay Conservative Class-conditional Prototype DA
# (DAB-C2PDA 的修正版)
# ---------------------------------------------------------------------------
# 上一版 DAB-C2PDA 的三个致命问题(已用日志定位):
#   A. union_proto_attraction 掩码 group>1e-3 几乎恒真, 把无关类(GFSK/CPFSK/PAM4..)
#      硬拽进 16QAM 流形 -> 16QAM 变"吸收黑洞", 整体精度反降.
#   B. 全局分布对齐 + 全局 balance_kl 把 16QAM 边缘顶到 0.178(≈2x 均匀), 整组相对
#      其他类被放大 -> 进一步制造吸收效应.
#   C. 冻结编码器(只开 0.076M) 无法分开"被 CFO 相位斜坡抹到 8PSK 区"的 QPSK ->
#      QPSK 边缘 0.063->0.061 纹丝不动.
#
# 物理诊断: 瑞利目标域主导失真是 CFO 相位斜坡(1.18ppm@902MHz -> 帧内~245°旋转),
#   QAM 靠幅度环(CFO 不变)能救; PSK 靠相位(被 CFO 破坏)救不动. 必须让编码器学会
#   "CFO 不变的相位计数".
#
# 本版四点修正:
#   1) 源域信道回放分支(核心): 过采样混淆类源样本, 施加 强CFO相位斜坡+全相位旋转+
#      轻多径+噪声, 用真标签 CE+pair_focal+轴margin 训练 -> 编码器学到 CFO 鲁棒的
#      QPSK/8PSK & 16QAM/64QAM 判别. 真标签, 绝不污染任何类. 先纯回放预热若干 epoch.
#   2) 分布对齐改为"组内": 只在 {1,2}/{3,4} 组内部重平衡, 保持组对外总质量不变,
#      杜绝"16QAM 黑洞".
#   3) 删除 union 吸引 / 全局 balance_kl / 全局 IM. 混淆类目标信号只留: 组内去偏软标签
#      + 对称轴margin(仅作用于确属该组的样本).
#   4) 解冻编码器(慢lr), 由源回放锚定; 非混淆类处理 = 原版 SG-C2PDA, 一字不改.
#
# 训练/筛选全程不使用目标 SNR 或目标标签(SNR 仅用于画图). 输出与 train_sgc2pda 一致.
#
# 运行:
#   python train_sr_c2pda.py \
#     --source_path dataset/modulation_dataset_AWGN.mat \
#     --targets rayleigh:dataset/modulation_dataset_Rayleigh.mat \
#               rician:dataset/modulation_dataset_Rician.mat \
#               RayTracing:dataset/modulation_dataset_RayTracing.mat \
#     --source_model weights/DualNCFA_Net_baseline_best.pth \
#     --sig_size 128 --epochs_da 25 --batch_size 256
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

# 类序: 0=BPSK 1=QPSK 2=8PSK 3=16QAM 4=64QAM 5=PAM4 6=GFSK 7=CPFSK 8=B-FM 9=DSB-AM 10=SSB-AM
CONFUSION_PAIRS = ((1, 2), (3, 4))
CONFUSION_GROUPS = ([1, 2], [3, 4])
CONFUSION_CLASSES = sorted({c for p in CONFUSION_PAIRS for c in p})   # {1,2,3,4}


# ============================================================================
# 模型 / 加载 / 可训练范围
# ============================================================================
def build_model(args, device):
    create = None
    for imp in (
        # lambda: __import__("models.DualNCFA.DualNCFA_Net", fromlist=["create_DualNCFA_Net"]).create_DualNCFA_Net,
        # lambda: __import__("DualNCFA_Net", fromlist=["create_DualNCFA_Net"]).create_DualNCFA_Net,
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
# 源域信道回放增广 (核心): 模拟目标域主导失真 = 强 CFO 相位斜坡 + 全相位旋转 + 轻多径
# ============================================================================
def channel_replay_aug(iq, args):
    out = iq
    # 1) 全局随机相位旋转(信道相位任意)
    out = sg.rotate_phase(out, max_phase=math.pi)
    # 2) 强频偏(CFO 相位斜坡) —— 目标域主导失真, 必须覆盖到帧内大角度旋转
    out = sg.freq_offset(out, max_norm_freq=args.replay_max_freq)
    # 3) 轻多径(目标 ISI 实际较弱, 不要过强以免抹平星座)
    if random.random() < args.replay_mp_p:
        out = sg.multipath_roll(out, max_paths=args.replay_max_paths,
                                max_delay=args.replay_max_delay, max_gain=args.replay_max_gain)
    # 4) 随机时移
    if random.random() < 0.5:
        out = torch.roll(out, shifts=random.randint(-8, 8), dims=-1)
    # 5) 噪声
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
# Pair / group 损失 (均只作用于混淆对, 不影响其他类)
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
        mask = group >= group_thr                                   # 关键: 严格门限, 不再 1e-3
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
# 目标扫描 + 组内分布对齐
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
# 非混淆类硬伪标签选择 (= 原版 SG-C2PDA, 置信度课程, 无 SNR)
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


# ============================================================================
# 单目标域 SR-C2PDA 适应
# ============================================================================
def build_replay_loader(source_train_set, args):
    """混淆类过采样的源 loader, 供信道回放分支使用."""
    base = source_train_set.dataset.labels[torch.as_tensor(source_train_set.indices)].numpy()
    w = np.where(np.isin(base, list(CONFUSION_CLASSES)), args.conf_oversample, 1.0).astype(np.float64)
    sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=len(base), replacement=True)
    return DataLoader(source_train_set, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.num_workers, pin_memory=True, drop_last=True)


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

    within_marg = [torch.full((len(g),), 1.0 / len(g)) for g in CONFUSION_GROUPS]   # 组内边缘 EMA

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
            # 教师扫描 + 组内分布对齐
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
            x_t, idx_t=x_t.to(device), idx_t.to(device)

            optimizer.zero_grad()

            # (1) 源域保持分支(温和增广, 防遗忘非混淆类)
            x_s_in = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_in = sg.strong_channel_aug(x_s, snr_range=(args.src_aug_snr_min, args.src_aug_snr_max),
                                               max_delay=args.src_aug_delay, max_freq=args.src_aug_freq)
            logits_s, feat_s = student(x_s_in, apply_rotation=True, return_all=True)
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = loss_src + student.center_loss_fn(feat_s, y_s) * getattr(student, "lambda_c", 0.0) \
                           + student.sep_loss_fn(student.center_loss_fn.centers) * getattr(student, "lambda_s", 0.0)

            # (2) 源域信道回放分支(核心): 混淆类过采样 + 强CFO相位斜坡, 真标签
            logits_r, feat_r = student(channel_replay_aug(x_r, args), apply_rotation=True, return_all=True)
            loss_replay = ce_smooth(logits_r, y_r)
            loss_rep_pair = (args.rep_pair_ce * pair_binary_ce(logits_r, y_r)
                             + args.rep_pair_focal * pair_focal(logits_r, y_r, gamma=args.pair_focal_gamma)
                             + args.rep_pair_axis * pair_axis_margin_hard(feat_r, y_r, prototypes, margin=args.src_axis_margin))

            loss = args.lambda_src * loss_src + args.lambda_replay * loss_replay + args.lambda_rep_pair * loss_rep_pair

            # (3) 目标分支(预热后才开)
            if not warmup:
                q_b = q_all_dev[idx_t]
                with torch.no_grad():
                    logits_tw = teacher(sg.weak_aug(x_t), apply_rotation=False)
                logits_t, feat_t = student(mild_target_aug(x_t, args), apply_rotation=False, return_all=True)

                # 非混淆类硬伪标签 (= SG-C2PDA)
                y_p = pseudo_y_all[idx_t]; w_p = pseudo_w_all[idx_t]; valid = y_p >= 0
                if valid.any():
                    loss_pl = sg.weighted_ce(logits_t[valid], y_p[valid], w_p[valid])
                    loss_proto = sg.prototype_ce_loss(feat_t[valid], y_p[valid], w_p[valid], prototypes, tau=args.proto_temp)
                else:
                    loss_pl = logits_t.new_tensor(0.0); loss_proto = logits_t.new_tensor(0.0)

                # 混淆类: 组内去偏软标签 + 对称轴margin(严格门限) + 组质量一致性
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

        # 无标签 checkpoint 评分 (预热阶段用 replay/source 准确率)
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
# 主程序
# ============================================================================
def split_source(source_dataset, seed=42):
    labels = source_dataset.labels.numpy()
    sss = sg.StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, temp_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_rel, test_rel = next(sg.StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                             .split(np.zeros(len(temp_idx)), labels[temp_idx]))
    return (Subset(source_dataset, train_idx),
            Subset(source_dataset, temp_idx[val_rel]),
            Subset(source_dataset, temp_idx[test_rel]))


def main(args):
    sg.setup_plot_style()
    sg.set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("=" * 80)
    print("SR-C2PDA: Source-Replay Conservative Prototype DA")
    print(f"Device={device}  Source={args.source_path}  Model={args.source_model}")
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

    results = {
        "exp_id": f"{args.model_name}_sr_c2pda",
        "method": "SR-C2PDA",
        "description": ("Source-replay (CFO-robust) confusion-pair sharpening + group-internal distribution "
                        "alignment, fixing QPSK/16QAM collapse without harming other classes. "
                        "No target SNR/label used in training."),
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

    for target_name, target_path in sg.parse_targets(args.targets):
        target_dataset = sg.ChannelMatDataset(target_path)
        results["targets"][target_name] = sr_train_one_target(
            model, source_train_set, target_dataset, target_name, args, device, args.save_dir)

    json_path = os.path.join(args.save_dir, f"{args.model_name}_sr_c2pda.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n[Done] {json_path}")
    print("\n=== Summary (before -> after) ===")
    for tname, blk in results["targets"].items():
        ba = blk["before"]["metrics"]["accuracy"]; aa = blk["after"]["metrics"]["accuracy"]
        print(f"  {tname:<12s}: {ba:.4f} -> {aa:.4f}  (Δ={aa - ba:+.4f})")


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
    p.add_argument("--save_dir", type=str, default="results/DualNCFA_Net_sr_c2pda")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")

    # 数据 / 训练
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--epochs_da", type=int, default=28)
    p.add_argument("--replay_warmup_epochs", type=int, default=3, help="纯源域信道回放预热轮数")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--select_best_by_target", type=int, default=0)

    # 优化器 (解冻编码器, 慢/快双lr)
    p.add_argument("--lr_da_slow", type=float, default=1e-5)
    p.add_argument("--lr_da_fast", type=float, default=8e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.05)

    # 源域信道回放 (核心)
    p.add_argument("--conf_oversample", type=float, default=3.0, help="回放分支中混淆类过采样倍数")
    p.add_argument("--replay_max_freq", type=float, default=0.020, help="CFO相位斜坡强度(覆盖目标帧内大角度旋转)")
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

    # 组内分布对齐
    p.add_argument("--da_gamma_max", type=float, default=1.0)
    p.add_argument("--da_ramp_epochs", type=int, default=8)
    p.add_argument("--da_ema", type=float, default=0.90)

    # 伪标签 / 原型 (非混淆类 = SG-C2PDA)
    p.add_argument("--pl_temp", type=float, default=1.0)
    p.add_argument("--proto_temp", type=float, default=0.08)
    p.add_argument("--conf_thr_start", type=float, default=0.90)
    p.add_argument("--conf_thr_end", type=float, default=0.74)
    p.add_argument("--sim_slack_start", type=float, default=0.02)
    p.add_argument("--sim_slack_end", type=float, default=0.12)
    p.add_argument("--max_pseudo_per_class", type=int, default=6000)
    p.add_argument("--proto_batches", type=int, default=None)
    p.add_argument("--mc_views", type=int, default=1)
    p.add_argument("--scan_weak_aug", action="store_true", default=False)

    # 目标损失权重 (删除了 union / 全局 balance / 全局 IM)
    p.add_argument("--lambda_src", type=float, default=1.0)
    p.add_argument("--lambda_pl", type=float, default=0.40)
    p.add_argument("--lambda_proto", type=float, default=0.30)
    p.add_argument("--lambda_soft", type=float, default=0.30, help="混淆类组内去偏软CE")
    p.add_argument("--lambda_axis", type=float, default=0.25, help="混淆对对称轴margin(软)")
    p.add_argument("--lambda_cons", type=float, default=0.10, help="组质量一致性")
    p.add_argument("--target_ramp_epochs", type=int, default=4)

    # 混淆类软标签细节 (严格门限!)
    p.add_argument("--group_thr", type=float, default=0.40, help="确属该组的最小组质量(避免拖入无关类)")
    p.add_argument("--soft_sharpen", type=float, default=1.3)
    p.add_argument("--tgt_axis_margin", type=float, default=0.10)

    # 教师 / AdaBN / 源温和增广 / 目标温和增广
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
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
