# da_baselines.py  (v2, 修正版)
# ---------------------------------------------------------------------------
# 第 5 章对比域适应方法 (全部在同一 DualNCFA-Net 主干上实现, 保证公平比较).
#
# 相对上一版的关键修正:
#   * PMSPDMC: 类内-类间对齐改为"归一化特征质心"的有界形式 (旧版欧氏 -inter 无界,
#     导致特征坍塌 -> 28% < source). 并补齐 PMSPDMC 本质的渐进伪标签自训练
#     (置信度掩码), 使其成为有竞争力的多模态基线.
#   * AFLNet: 自训练分支加入置信度掩码 (原版噪声伪标签拖累), 权重上调.
#   * SHOT:  冻结"整个分类头族"(head/psk_pair_head/qam_pair_head/proj_head).
#   * CORAL/MCC: 由 run_compare 提供更合理的对齐权重.
#
# 公平性协议: 所有方法均替换为本文共享特征提取器 g_theta 与分类器 f_phi.
# 训练/筛选全程不使用目标标签 (Supervised 上界除外).
# ---------------------------------------------------------------------------
from __future__ import annotations

import copy
import math
from itertools import cycle

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import cd_utils as U


def _loaders(src_train, tgt_dataset, args):
    src = DataLoader(src_train, batch_size=args.batch_size, shuffle=True,
                     num_workers=args.num_workers, pin_memory=True, drop_last=True)
    tgt = DataLoader(tgt_dataset, batch_size=args.batch_size, shuffle=True,
                     num_workers=args.num_workers, pin_memory=True, drop_last=True)
    return src, tgt


def _optim(params, args):
    return optim.AdamW(params, lr=args.lr_da, weight_decay=1e-4)


def _clone(source_model, device):
    return copy.deepcopy(source_model).to(device)


def _ramp(ep, total):
    return 2.0 / (1.0 + math.exp(-10.0 * ep / max(1, total))) - 1.0


# ===========================================================================
# 0) Source-only
# ===========================================================================
def adapt_source_only(source_model, src_train, tgt_dataset, args, device):
    return _clone(source_model, device)


# ===========================================================================
# 1) DAN (多核 MMD)
# ===========================================================================
def adapt_dan(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    src, tgt = _loaders(src_train, tgt_dataset, args)
    opt = _optim(model.parameters(), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    for ep in range(1, args.epochs_da + 1):
        model.train(); it = cycle(src); lam = args.mmd_lambda * _ramp(ep, args.epochs_da)
        for x_t, _, _ in tqdm(tgt, desc=f"DAN e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            opt.zero_grad()
            logit_s, feat_s = model(x_s, apply_rotation=True, return_all=True)
            _, feat_t = model(x_t, return_all=True)
            loss = ce(logit_s, y_s) + lam * U.mmd_rbf(feat_s, feat_t)
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 2) Deep CORAL
# ===========================================================================
def adapt_coral(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    src, tgt = _loaders(src_train, tgt_dataset, args)
    opt = _optim(model.parameters(), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    for ep in range(1, args.epochs_da + 1):
        model.train(); it = cycle(src); lam = args.coral_lambda * _ramp(ep, args.epochs_da)
        for x_t, _, _ in tqdm(tgt, desc=f"CORAL e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            opt.zero_grad()
            logit_s, feat_s = model(x_s, apply_rotation=True, return_all=True)
            _, feat_t = model(x_t, return_all=True)
            loss = ce(logit_s, y_s) + lam * U.coral_loss(feat_s, feat_t)
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 3) DANN
# ===========================================================================
def adapt_dann(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    feat_dim = model(torch.randn(2, 2, args.sig_size, device=device), return_features=True).size(1)
    disc = U.DomainDiscriminator(feat_dim).to(device)
    src, tgt = _loaders(src_train, tgt_dataset, args)
    opt = _optim(list(model.parameters()) + list(disc.parameters()), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    total = args.epochs_da * len(tgt); step = 0
    for ep in range(1, args.epochs_da + 1):
        model.train(); disc.train(); it = cycle(src)
        for x_t, _, _ in tqdm(tgt, desc=f"DANN e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            alpha = U.dann_alpha(step, total); step += 1
            opt.zero_grad()
            logit_s, feat_s = model(x_s, apply_rotation=True, return_all=True)
            _, feat_t = model(x_t, return_all=True)
            d_s = disc(U.grad_reverse(feat_s, alpha)); d_t = disc(U.grad_reverse(feat_t, alpha))
            dom = F.binary_cross_entropy_with_logits(
                torch.cat([d_s, d_t], 0),
                torch.cat([torch.ones_like(d_s), torch.zeros_like(d_t)], 0))
            loss = ce(logit_s, y_s) + args.dann_lambda * dom
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 4) CDAN (+E)
# ===========================================================================
def adapt_cdan(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    feat_dim = model(torch.randn(2, 2, args.sig_size, device=device), return_features=True).size(1)
    disc = U.DomainDiscriminator(feat_dim * U.NUM_CLASSES).to(device)
    src, tgt = _loaders(src_train, tgt_dataset, args)
    opt = _optim(list(model.parameters()) + list(disc.parameters()), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    total = args.epochs_da * len(tgt); step = 0

    def multilinear(feat, prob):
        return torch.bmm(prob.unsqueeze(2), feat.unsqueeze(1)).view(feat.size(0), -1)

    for ep in range(1, args.epochs_da + 1):
        model.train(); disc.train(); it = cycle(src)
        for x_t, _, _ in tqdm(tgt, desc=f"CDAN e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            alpha = U.dann_alpha(step, total); step += 1
            opt.zero_grad()
            logit_s, feat_s = model(x_s, apply_rotation=True, return_all=True)
            logit_t, feat_t = model(x_t, return_all=True)
            p_s = F.softmax(logit_s, 1).detach(); p_t = F.softmax(logit_t, 1).detach()
            d_s = disc(U.grad_reverse(multilinear(feat_s, p_s), alpha))
            d_t = disc(U.grad_reverse(multilinear(feat_t, p_t), alpha))
            w_s = (1 + torch.exp(-U.entropy(p_s))).detach().unsqueeze(1)
            w_t = (1 + torch.exp(-U.entropy(p_t))).detach().unsqueeze(1)
            dom = (F.binary_cross_entropy_with_logits(d_s, torch.ones_like(d_s), reduction='none') * w_s).mean() \
                + (F.binary_cross_entropy_with_logits(d_t, torch.zeros_like(d_t), reduction='none') * w_t).mean()
            loss = ce(logit_s, y_s) + args.cdan_lambda * dom
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 5) MCC
# ===========================================================================
def adapt_mcc(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    src, tgt = _loaders(src_train, tgt_dataset, args)
    opt = _optim(model.parameters(), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    for ep in range(1, args.epochs_da + 1):
        model.train(); it = cycle(src); lam = args.mcc_lambda * _ramp(ep, args.epochs_da)
        for x_t, _, _ in tqdm(tgt, desc=f"MCC e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            opt.zero_grad()
            logit_s = model(x_s, apply_rotation=True)
            logit_t = model(x_t)
            loss = ce(logit_s, y_s) + lam * U.mcc_loss(logit_t, args.mcc_temp)
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 6) SHOT
# ===========================================================================
@torch.no_grad()
def _shot_pseudo_labels(model, dataset, device, args):
    model.eval()
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False)
    feats, probs = [], []
    for x, _, _ in loader:
        x = x.to(device)
        logit, feat = model(x, return_all=True)
        feats.append(F.normalize(feat, dim=1).cpu()); probs.append(F.softmax(logit, 1).cpu())
    feats = torch.cat(feats); probs = torch.cat(probs); K = probs.size(1)
    cent = (probs.t() @ feats) / probs.sum(0, keepdim=True).t().clamp(min=1e-8)
    for _ in range(2):
        cent = F.normalize(cent, dim=1)
        pl = (feats @ cent.t()).argmax(1)
        onehot = F.one_hot(pl, K).float()
        cent = (onehot.t() @ feats) / onehot.sum(0, keepdim=True).t().clamp(min=1e-8)
    return pl.to(device)


def adapt_shot(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    for name, p in model.named_parameters():
        if "head" in name.lower():             # 冻结整个分类头族 (含 pair/proj head)
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optim(params, args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    tgt = DataLoader(U.IndexedTargetDataset(tgt_dataset), batch_size=args.batch_size,
                     shuffle=True, num_workers=args.num_workers, drop_last=True)
    for ep in range(1, args.epochs_da + 1):
        pl_all = _shot_pseudo_labels(model, tgt_dataset, device, args)
        model.train()
        for x_t, idx_t, _, _ in tqdm(tgt, desc=f"SHOT e{ep}", leave=False):
            x_t, idx_t = x_t.to(device), idx_t.to(device)
            opt.zero_grad()
            logit_t = model(x_t)
            p = F.softmax(logit_t, 1)
            p_bar = p.mean(0)
            loss = (U.entropy(p).mean() + (p_bar * torch.log(p_bar + U.EPS)).sum()
                    + args.shot_beta * F.cross_entropy(logit_t, pl_all[idx_t]))
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 7) PMSPDMC (CWMMD 有界复现 + 渐进伪标签自训练)
# ===========================================================================
def _cc_align(feat_s, y_s, feat_t, yhat_t, num_classes):
    """归一化特征质心的类内/类间距离 (有界 [0,4], 防坍缩)."""
    fs = F.normalize(feat_s, dim=1); ft = F.normalize(feat_t, dim=1)
    mus, mut = {}, {}
    for c in range(num_classes):
        ms = y_s == c; mt = yhat_t == c
        if ms.any():
            mus[c] = fs[ms].mean(0)
        if mt.any():
            mut[c] = ft[mt].mean(0)
    shared = [c for c in range(num_classes) if c in mus and c in mut]
    if not shared:
        z = feat_s.new_tensor(0.0)
        return z, z
    intra = torch.stack([(mus[c] - mut[c]).pow(2).sum() for c in shared]).mean()
    inter_terms = [(mus[c] - mut[c2]).pow(2).sum()
                   for c in shared for c2 in shared if c != c2]
    inter = torch.stack(inter_terms).mean() if inter_terms else feat_s.new_tensor(0.0)
    return intra, inter


def adapt_pmspdmc(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    src, _ = _loaders(src_train, tgt_dataset, args)
    tgt = DataLoader(U.IndexedTargetDataset(tgt_dataset), batch_size=args.batch_size,
                     shuffle=True, num_workers=args.num_workers, drop_last=True)
    opt = _optim(model.parameters(), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    for ep in range(1, args.epochs_da + 1):
        model.train(); it = cycle(src); lam = args.pmspdmc_lambda * _ramp(ep, args.epochs_da)
        for x_t, _, _, _ in tqdm(tgt, desc=f"PMSPDMC e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            opt.zero_grad()
            logit_s, feat_s = model(x_s, apply_rotation=True, return_all=True)
            logit_t, feat_t = model(x_t, return_all=True)
            loss_cls = ce(logit_s, y_s)

            yhat = F.softmax(logit_t, 1).detach().argmax(1)
            intra, inter = _cc_align(feat_s, y_s, feat_t, yhat, U.NUM_CLASSES)
            l_align = U.mmd_rbf(feat_s, feat_t) + args.pmspdmc_delta * (intra - inter)

            with torch.no_grad():
                p_w = F.softmax(model(U.weak_aug(x_t)), 1)
                conf, pl = p_w.max(1); mask = (conf >= args.pmspdmc_pl_thr).float()
            logit_ts = model(U.strong_aug(x_t))
            l_pl = (F.cross_entropy(logit_ts, pl, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)
            l_con = F.mse_loss(F.softmax(logit_ts, 1), p_w.detach())

            loss = loss_cls + lam * (l_align + args.pmspdmc_con * l_con) + args.pmspdmc_pl_beta * l_pl
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


# ===========================================================================
# 8) AFLNet
# ===========================================================================
def adapt_aflnet(source_model, src_train, tgt_dataset, args, device):
    student = _clone(source_model, device)
    teacher = _clone(source_model, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    feat_dim = student(torch.randn(2, 2, args.sig_size, device=device), return_features=True).size(1)
    disc = U.DomainDiscriminator(feat_dim).to(device)
    src, _ = _loaders(src_train, tgt_dataset, args)
    tgt = DataLoader(tgt_dataset, batch_size=args.batch_size, shuffle=True,
                     num_workers=args.num_workers, drop_last=True)
    opt = _optim(list(student.parameters()) + list(disc.parameters()), args)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_da)
    ce = U.LabelSmoothingCE(0.05)
    total = args.epochs_da * len(tgt); step = 0; tau = 0.5

    def proj(feat):
        return F.normalize(student.proj_head(feat), dim=1)

    for ep in range(1, args.epochs_da + 1):
        student.train(); disc.train(); it = cycle(src)
        for x_t, _, _ in tqdm(tgt, desc=f"AFLNet e{ep}", leave=False):
            x_s, y_s, _ = next(it)
            x_s, y_s, x_t = x_s.to(device), y_s.to(device), x_t.to(device)
            alpha = U.dann_alpha(step, total); step += 1
            opt.zero_grad()

            logit_s, feat_s = student(x_s, apply_rotation=True, return_all=True)
            loss_src = ce(logit_s, y_s)

            x_ta = U.strong_aug(x_t)
            logit_t, feat_t = student(x_t, return_all=True)
            logit_ta, feat_ta = student(x_ta, return_all=True)

            z1, z2 = proj(feat_t), proj(feat_ta)
            B = z1.size(0)
            l_cont = F.cross_entropy((z1 @ z2.t()) / tau, torch.arange(B, device=device))

            p_ta = F.softmax(logit_ta, 1); p_bar = p_ta.mean(0)
            l_im = U.entropy(p_ta).mean() + (p_bar * torch.log(p_bar + U.EPS)).sum()

            d_s = disc(U.grad_reverse(feat_s, alpha)); d_t = disc(U.grad_reverse(feat_t, alpha))
            l_adv = F.binary_cross_entropy_with_logits(
                torch.cat([d_s, d_t], 0),
                torch.cat([torch.ones_like(d_s), torch.zeros_like(d_t)], 0))

            with torch.no_grad():
                p_te = F.softmax(teacher(x_t), 1); conf, pl = p_te.max(1)
                mask = (conf >= args.afl_st_thr).float()
            l_st = (F.cross_entropy(logit_ta, pl, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)

            loss = (loss_src + args.afl_cont * l_cont + args.afl_im * l_im
                    + args.afl_adv * l_adv + args.afl_st * l_st)
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step()
                U.ema_update(student, teacher, alpha=0.996)
        sch.step()
    return teacher


# ===========================================================================
# 9) Supervised (上界)
# ===========================================================================
def adapt_supervised(source_model, src_train, tgt_dataset, args, device):
    model = _clone(source_model, device)
    loader = DataLoader(tgt_dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    opt = optim.AdamW(model.parameters(), lr=args.lr_sup, weight_decay=1e-4)
    sch = CosineAnnealingLR(opt, T_max=args.epochs_sup)
    ce = U.LabelSmoothingCE(0.05)
    for ep in range(1, args.epochs_sup + 1):
        model.train()
        for x, y, _ in tqdm(loader, desc=f"Supervised e{ep}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logit, feat = model(x, apply_rotation=True, return_all=True)
            loss = ce(logit, y)
            if hasattr(model, "center_loss_fn"):
                loss = loss + model.center_loss_fn(feat, y) * getattr(model, "lambda_c", 0.0)
            if torch.isfinite(loss):
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
    return model


METHOD_FN = {
    "source_only": adapt_source_only, "dan": adapt_dan, "coral": adapt_coral,
    "dann": adapt_dann, "cdan": adapt_cdan, "mcc": adapt_mcc, "shot": adapt_shot,
    "pmspdmc": adapt_pmspdmc, "aflnet": adapt_aflnet, "supervised": adapt_supervised,
}

METHOD_DISPLAY = {
    "source_only": "Source-only", "dan": "DAN", "coral": "Deep CORAL", "dann": "DANN",
    "cdan": "CDAN", "mcc": "MCC", "shot": "SHOT", "pmspdmc": "PMSPDMC",
    "aflnet": "AFLNet", "supervised": "Supervised", "sr_pda": "SR-PDA",
}
