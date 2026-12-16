# baseline_dualncfa.py
# ---------------------------------------------------------------
# Source-only training & cross-channel evaluation (域适应前).
#
# 流程:
#   1) 用 modulation_dataset_AWGN.mat 作为源域训练 DualNCFA_Net;
#   2) 在源域 test split 上评估 (作为上界参考);
#   3) 直接迁移 (不做域适应) 到 Rayleigh / Rician / RayTracing 三个目标域,
#      记录 SNR-Acc 曲线、混淆矩阵、宏 F1, 作为 "before DA" baseline;
#   4) 全部图片采用 viz_metrics 风格 (Times New Roman / 600 dpi / PDF+PNG);
#   5) 全部 JSON 字段对齐 train_ablation.py.
# ---------------------------------------------------------------
import argparse
import copy
import json
import os
import random
import sys

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

from viz_metrics import (
    setup_plot_style,
    measure_inference_time,
    plot_snr_curve,
    plot_confusion,
    plot_tsne_per_snr,
    plot_tsne_all,
    plot_train_curves,
)

sys.path.append('./models')

# ============================================================================
# 全局配置
# ============================================================================
MODULATION_TYPES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4",
                    "GFSK", "CPFSK", "WBFM", "AM-DSB", "AM-SSB"]

# MODULATION_TYPES = ["OOK","4ASK","BPSK","QPSK","8PSK","16QAM","64QAM","16APSK","32APSK","GFSK","CPFSK"]

NUM_CLASSES = len(MODULATION_TYPES)
SNR_FULL = list(range(-20, 19, 2))   # -20, -18, ..., 18


# ============================================================================
# .mat 数据集
# ============================================================================
class ChannelMatDataset(Dataset):
    """通用 .mat 调制数据集加载器 (兼容 baseline.py 写法)."""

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

            # 归一化到 (N, 2, L)
            if IQ.ndim == 3:
                if IQ.shape[0] == 128 and IQ.shape[1] == 2:
                    IQ = np.transpose(IQ, (2, 1, 0))
                elif IQ.shape[1] == 128 and IQ.shape[2] == 2:
                    IQ = np.transpose(IQ, (0, 2, 1))
                elif IQ.shape[1] == 2 and IQ.shape[2] == 128:
                    pass
                else:
                    pass

            if labels.ndim == 2:
                labels = labels.flatten()
            if snr.ndim == 2:
                snr = snr.flatten()

            IQ = np.asarray(IQ, dtype=np.float32)
            if normalize:
                # 逐样本功率归一化
                pow_ = (IQ ** 2).mean(axis=(1, 2), keepdims=True).clip(min=1e-8)
                IQ = IQ / np.sqrt(pow_)

            self.IQ = torch.from_numpy(IQ)
            self.labels = torch.tensor(np.asarray(labels).squeeze(),
                                       dtype=torch.long)
            self.snr = torch.tensor(np.asarray(snr).squeeze(),
                                    dtype=torch.float32)

            assert len(self.IQ) == len(self.labels) == len(self.snr), \
                f"Length mismatch: IQ={len(self.IQ)}, labels={len(self.labels)}, snr={len(self.snr)}"

        print(f"[Mat] {os.path.basename(mat_path)}: "
              f"N={len(self.labels)}, shape={tuple(self.IQ.shape)}, "
              f"snr_range=[{int(self.snr.min())}, {int(self.snr.max())}], "
              f"classes={int(self.labels.max()) + 1}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.IQ[idx], self.labels[idx], self.snr[idx]


# ============================================================================
# 损失/工具
# ============================================================================
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        log_probs = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (n - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=1))


def snr_aware_noise_pair(iq, snr_range=(-10.0, 10.0)):
    B = iq.size(0)
    sig_pow = iq.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    snr_db = torch.empty(B, 1, 1, device=iq.device).uniform_(*snr_range)
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_pow = sig_pow / snr_lin
    return iq + torch.randn_like(iq) * noise_pow.sqrt()


# ============================================================================
# 训练 / 验证
# ============================================================================
def train_one_epoch(model, loader, optimizer, criterion_ce, supcon_loss_fn,
                    device, epoch, total_epochs=80,
                    lambda_sup_max=0.5, lambda_rec_max=0.1,
                    warmup_ncfa=10, ramp_ncfa=20):
    """同 train_ablation.py 的 NCFA 训练 (默认全部启用)."""
    model.train()
    if epoch <= warmup_ncfa:
        w_sup, w_rec = 0.0, 0.0
        noise_range = (-5.0, 10.0)
    elif epoch <= warmup_ncfa + ramp_ncfa:
        r = (epoch - warmup_ncfa) / float(ramp_ncfa)
        w_sup = lambda_sup_max * r
        w_rec = lambda_rec_max * r
        noise_range = (-10.0, 10.0)
    else:
        w_sup, w_rec = lambda_sup_max, lambda_rec_max
        noise_range = (-15.0, 10.0)

    total_loss = total_ce = total_center = total_sep = total_sup = total_rec = 0
    correct = total = 0

    for x, y, _ in tqdm(loader, desc=f'Train [w_sup={w_sup:.2f} w_rec={w_rec:.2f}]',
                        leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if w_sup > 0 or w_rec > 0:
            # NCFA 双视图 (clean + noisy)
            if 15 < epoch < total_epochs - 5 and np.random.rand() < 0.3:
                lam = np.random.beta(0.1, 0.1)
                idx_mix = torch.randperm(x.size(0), device=device)
                x_mix = lam * x + (1 - lam) * x[idx_mix]
                y_a, y_b = y, y[idx_mix]
            else:
                x_mix, y_a, y_b, lam = x, y, None, 1.0

            x_noisy = snr_aware_noise_pair(x_mix, snr_range=noise_range)
            x_cat = torch.cat([x_mix, x_noisy], dim=0)
            y_cat = torch.cat([y_a, y_a], dim=0)

            logits, feat, proj, feat_rec = model(x_cat, apply_rotation=True,
                                                 return_contrast=True)

            if lam < 1.0:
                y_b_cat = torch.cat([y_b, y_b], dim=0)
                loss_ce = lam * criterion_ce(logits, y_cat) + \
                          (1 - lam) * criterion_ce(logits, y_b_cat)
            else:
                loss_ce = criterion_ce(logits, y_cat)

            loss_center = model.center_loss_fn(feat, y_cat) * model.lambda_c
            loss_sep = model.sep_loss_fn(model.center_loss_fn.centers) * model.lambda_s
            loss_sup = supcon_loss_fn(proj, y_cat)

            N = x_mix.size(0)
            feat_clean = feat[:N].detach()
            feat_noisy_rec = feat_rec[N:]
            loss_rec = F.mse_loss(feat_noisy_rec, feat_clean)

            loss = loss_ce + loss_center + loss_sep + w_sup * loss_sup + w_rec * loss_rec
            pred = logits[:x_mix.size(0)].argmax(dim=1)
            correct += (pred == y_a).sum().item()
            bs = x.size(0)
            total += bs
        else:
            logits, feat = model(x, apply_rotation=True, return_all=True)
            loss_ce = criterion_ce(logits, y)
            loss_center = model.center_loss_fn(feat, y) * model.lambda_c
            loss_sep = model.sep_loss_fn(model.center_loss_fn.centers) * model.lambda_s
            loss_sup = torch.tensor(0.0, device=device)
            loss_rec = torch.tensor(0.0, device=device)
            loss = loss_ce + loss_center + loss_sep
            pred = logits.argmax(dim=1)
            bs = x.size(0)
            correct += (pred == y).sum().item()
            total += bs

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss   += loss.item()        * bs
        total_ce     += loss_ce.item()     * bs
        total_center += loss_center.item() * bs
        total_sep    += loss_sep.item()    * bs
        total_sup    += loss_sup.item()    * bs
        total_rec    += loss_rec.item()    * bs

    return (total_loss / total, correct / total,
            total_ce / total, total_center / total, total_sep / total,
            total_sup / total, total_rec / total)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x, apply_rotation=False)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


# ============================================================================
# 评估 (按 SNR 分组 + 总体指标)
# ============================================================================
@torch.no_grad()
def evaluate_full(model, dataset, device, batch_size=256):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_preds, all_labels, all_snr = [], [], []
    all_features = []

    for x, y, snr in loader:
        x = x.to(device)
        feat = model(x, apply_rotation=False, return_features=True)
        logits = model(x, apply_rotation=False)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_labels.append(y.numpy())
        all_snr.append(snr.numpy())
        all_features.append(feat.cpu().numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    snrs   = np.concatenate(all_snr)
    features = np.concatenate(all_features, axis=0)

    snr_vals = sorted(np.unique(snrs).tolist())
    acc_vals = [
        float((preds[snrs == s] == labels[snrs == s]).mean())
        if (snrs == s).sum() > 0 else 0.0
        for s in snr_vals
    ]
    return snr_vals, acc_vals, preds, labels, snrs, features


def compute_metrics(preds, labels):
    p, r, f, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0)
    acc = (preds == labels).mean()
    return acc, p, r, f


def compute_complexity(model, sig_size, device):
    n_params = sum(p.numel() for p in model.parameters())
    flops = 0
    try:
        from thop import profile
        model.eval()
        dummy = torch.randn(1, 2, sig_size).to(device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
    except Exception as e:
        print(f"[WARN] FLOPs (thop) failed: {e}")
    return n_params, flops


# ============================================================================
# 工具函数
# ============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_acc_list_full(snr_vals, acc_vals, snr_full=SNR_FULL):
    d = dict(zip(snr_vals, acc_vals))
    return [d.get(s, 0.0) for s in snr_full]


def avg_in_range(snr_vals, acc_vals, lo, hi):
    vs = [a for s, a in zip(snr_vals, acc_vals) if lo <= s <= hi]
    return float(np.mean(vs)) if len(vs) > 0 else 0.0


def evaluate_and_save(model, dataset, device, save_dir, name_prefix, tag, args):
    """评估 + 出图 (SNR 曲线 + 混淆矩阵 + t-SNE 特征分布), 返回标准化的指标 dict.

    t-SNE 直接使用 evaluate_full 返回的真实模型特征 (model(x, return_features=True)),
    与 train.py 中 evaluate_with_features + plot_tsne_* 的做法完全一致。
    每次调用对应一个域 (source / rayleigh / rician / RayTracing), 因此源域和各目标域
    的 t-SNE 分布都会分别绘制并保存。
    """
    snr_vals, acc_vals, preds, labels, snrs, features = evaluate_full(
        model, dataset, device, batch_size=args.batch_size)
    acc, prec, rec, f1 = compute_metrics(preds, labels)
    snr_full_acc = build_acc_list_full(snr_vals, acc_vals)
    low_snr  = avg_in_range(snr_vals, acc_vals, -20, 0)
    high_snr = avg_in_range(snr_vals, acc_vals,   0, 18)

    plot_snr_curve(snr_vals, acc_vals,
                   f'{name_prefix} {tag} Accuracy vs SNR',
                   f'{save_dir}/{name_prefix}_{tag}_snr.png')
    plot_confusion(labels, preds,
                   f'{name_prefix} {tag} Confusion Matrix',
                   f'{save_dir}/{name_prefix}_{tag}_cm.png',
                   class_names=MODULATION_TYPES)

    # -------- t-SNE 特征分布 (真实模型特征, 风格同 train.py) --------
    if getattr(args, 'tsne', True):
        tsne_dir = os.path.join(save_dir, 'tsne')
        os.makedirs(tsne_dir, exist_ok=True)
        # 1) 各 SNR 分别做 t-SNE
        try:
            plot_tsne_per_snr(
                features, labels, snrs,
                class_names=MODULATION_TYPES,
                save_path_prefix=f'{tsne_dir}/{name_prefix}_{tag}_tsne',
                snr_levels=args.tsne_snr_levels,
                max_samples=args.tsne_max_samples,
            )
        except Exception as e:
            print(f'  [WARN] t-SNE per-SNR ({tag}) failed: {e}')
        # 2) 全量混合 SNR 的 t-SNE (域分布总览, 论文常用)
        try:
            plot_tsne_all(
                features, labels,
                class_names=MODULATION_TYPES,
                save_path=f'{tsne_dir}/{name_prefix}_{tag}_tsne_all.png',
                max_samples=args.tsne_all_max_samples,
                title=f'{name_prefix} {tag} t-SNE (All SNR)',
            )
        except Exception as e:
            print(f'  [WARN] t-SNE all ({tag}) failed: {e}')

    print(f'  [{tag}] Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  '
          f'Low={low_snr:.4f}  High={high_snr:.4f}')

    return {
        "snr_full":    SNR_FULL,
        "snr":         snr_full_acc,
        "metrics": {
            "accuracy":  float(acc),
            "precision": float(prec),
            "recall":    float(rec),
            "f1":        float(f1),
            "low_snr":   float(low_snr),
            "high_snr":  float(high_snr),
        }
    }


# ============================================================================
# 主程序
# ============================================================================
def main(args):
    setup_plot_style()
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 70)
    print(f'  Source-only baseline: {args.model_name}')
    print(f'  Device     : {device}')
    print(f'  Source     : {args.source_path}')
    print(f'  Sig size   : {args.sig_size}')
    print('=' * 70)

    save_dir = f'results/{args.model_name}_baseline'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs('weights', exist_ok=True)

    # -------- 1. 数据集 --------
    source_dataset = ChannelMatDataset(args.source_path)
    labels = source_dataset.labels.numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=args.seed)
    train_idx, temp_idx = next(sss.split(np.zeros(len(labels)), labels))
    val_rel, test_rel = next(StratifiedShuffleSplit(
        n_splits=1, test_size=0.5, random_state=args.seed
    ).split(np.zeros(len(temp_idx)), labels[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_set = Subset(source_dataset, train_idx)
    val_set   = Subset(source_dataset, val_idx)
    test_set  = Subset(source_dataset, test_idx)
    print(f'  train/val/test = {len(train_set)}/{len(val_set)}/{len(test_set)}')

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    # -------- 2. 模型 --------
    try:
        from models.DualNCFA.DualNCFA_Net_triexpert_syncqam_v3plus_features import create_DualNCFA_Net
    except ImportError:
        from DualNCFA_Net_triexpert_syncqam_v3plus_features import create_DualNCFA_Net

    model = create_DualNCFA_Net(num_classes=NUM_CLASSES,
                                 signal_length=args.sig_size).to(device)
    n_params_total = sum(p.numel() for p in model.parameters())
    print(f'  Model params: {n_params_total:,}')

    # SupCon (从 DualNCFA_Net 内部导入)
    try:
        from models.DualNCFA.DualNCFA_Net_triexpert_syncqam_v3plus_features import SupConLoss
    except ImportError:
        from DualNCFA_Net_triexpert_syncqam_v3plus_features import SupConLoss

    # -------- 3. 训练 --------
    # criterion_ce = LabelSmoothingCrossEntropy(smoothing=0.05)
    # supcon_loss_fn = SupConLoss(temperature=0.1)
    # optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # scheduler_warmup = LinearLR(optimizer, start_factor=0.1,
    #                             total_iters=args.warmup_epochs)
    # scheduler_cosine = CosineAnnealingLR(optimizer,
    #                                      T_max=args.epochs - args.warmup_epochs)
    # scheduler = optim.lr_scheduler.SequentialLR(
    #     optimizer, [scheduler_warmup, scheduler_cosine],
    #     milestones=[args.warmup_epochs])
    #
    # train_losses, val_losses, val_accs = [], [], []
    # best_val_acc = 0.0
    # best_state = copy.deepcopy(model.state_dict())
    save_model_path = args.save_model or f'weights/{args.model_name}_baseline_best.pth'

    # for epoch in range(1, args.epochs + 1):
    #     out = train_one_epoch(
    #         model, train_loader, optimizer, criterion_ce, supcon_loss_fn,
    #         device, epoch, total_epochs=args.epochs,
    #         lambda_sup_max=0.5, lambda_rec_max=0.1,
    #         warmup_ncfa=args.warmup_ncfa, ramp_ncfa=args.ramp_ncfa)
    #     train_loss, train_acc, train_ce, train_center, train_sep, train_sup, train_rec = out
    #
    #     if not np.isfinite(train_loss) or train_acc < 0.15:
    #         print(f'  [CRITICAL] Epoch {epoch} diverged, rolling back')
    #         model.load_state_dict(best_state)
    #         optimizer = optim.AdamW(model.parameters(),
    #                                 lr=args.lr * 0.5, weight_decay=1e-4)
    #         continue
    #
    #     val_loss, val_acc = validate(model, val_loader, criterion_ce, device)
    #     train_losses.append(train_loss)
    #     val_losses.append(val_loss)
    #     val_accs.append(val_acc)
    #     print(f'Epoch {epoch:3d}: TrLoss {train_loss:.4f} '
    #           f'(CE:{train_ce:.4f} Cen:{train_center:.4f} Sep:{train_sep:.4f} '
    #           f'Sup:{train_sup:.4f} Rec:{train_rec:.4f}) '
    #           f'TrAcc {train_acc:.4f} | VaLoss {val_loss:.4f} VaAcc {val_acc:.4f}')
    #
    #     if val_acc > best_val_acc:
    #         best_val_acc = val_acc
    #         best_state = copy.deepcopy(model.state_dict())
    #         torch.save(model.state_dict(), save_model_path)
    #         print(f'  -> Best model saved ({save_model_path}), val_acc={val_acc:.4f}')
    #     scheduler.step()
    #
    # plot_train_curves(train_losses, val_losses, val_accs,
    #                   name_prefix=f'{args.model_name}_baseline',
    #                   results_dir=save_dir)

    # -------- 4. 加载最佳模型 --------
    model.load_state_dict(torch.load(save_model_path, map_location=device))

    # -------- 5. 复杂度 / 推理时间 --------
    n_params, flops = compute_complexity(model, args.sig_size, device)
    inf = measure_inference_time(model, args.sig_size, device,
                                 batch_size=128, n_warmup=20, n_runs=80)
    print(f'  Params: {n_params/1e6:.4f} M | FLOPs: {flops/1e6:.2f} M')
    print(f'  PerSample(b=128): {inf["per_sample_ms"]:.4f} ms | '
          f'Latency(b=1): {inf["latency_1f_ms"]:.4f} ms | '
          f'Throughput: {inf["throughput_fps"]:.1f} fps')

    # -------- 6. 评估: 源域 + 三个目标域 (无 DA) --------
    name_prefix = f'{args.model_name}_baseline'
    print('\n=== Evaluating on source AWGN test set ===')
    src_block = evaluate_and_save(model, test_set, device, save_dir,
                                  name_prefix, 'source', args)

    target_blocks = {}
    target_paths = {
        'rayleigh':   args.rayleigh_path,
        'rician':     args.rician_path,
        'RayTracing': args.RayTracing_path,
    }
    for tname, tpath in target_paths.items():
        if not tpath or not os.path.exists(tpath):
            print(f'  [Skip] target {tname}: path missing')
            continue
        print(f'\n=== Evaluating on target [{tname}] (NO DA) ===')
        tds = ChannelMatDataset(tpath)
        # 全集评估 (域适应文献通常用全集做 transductive 评估)
        if 0 < args.target_sample_ratio < 1.0:
            n = len(tds)
            sel = np.random.RandomState(args.seed).choice(
                n, int(n * args.target_sample_ratio), replace=False)
            tds_eval = Subset(tds, sel)
        else:
            tds_eval = tds
        target_blocks[tname] = evaluate_and_save(
            model, tds_eval, device, save_dir, name_prefix, tname, args)

    # -------- 7. 保存 JSON (字段对齐 train_ablation.py) --------
    result_dict = {
        "exp_id":        f'{args.model_name}_baseline',
        "dataset":       "ChannelMat (source=AWGN)",
        "model_name":    args.model_name,
        "ablation": {
            "modalities":  ["iq", "ap"],
            "fusion_type": "cmgf",
            "use_ni":     True,
            "use_sc":     True,
            "use_rfd":    True,
            "use_center": True,
            "use_sep":    True,
            "use_supcon": True,
            "use_recon":  True,
        },
        "signal_length":  args.sig_size,
        "num_classes":    NUM_CLASSES,
        "complexity": {
            "Parameters(M)":  float(n_params / 1e6),
            "FLOPs(M)":       float(flops / 1e6),
            "per_sample_ms":  float(inf["per_sample_ms"]),
            "latency_1f_ms":  float(inf["latency_1f_ms"]),
            "throughput_fps": float(inf["throughput_fps"]),
        },
        "source": src_block,
    }
    for tname, blk in target_blocks.items():
        result_dict[tname] = blk

    json_path = f'{save_dir}/{name_prefix}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=4, ensure_ascii=False)
    print(f'\n=== Summary ===')
    print(f'  Source Acc            : {src_block["metrics"]["accuracy"]:.4f}')
    for tname, blk in target_blocks.items():
        print(f'  Target {tname:<10s} Acc : {blk["metrics"]["accuracy"]:.4f} '
              f'(low={blk["metrics"]["low_snr"]:.4f}, '
              f'high={blk["metrics"]["high_snr"]:.4f})')
    print(f'\nResults saved to {json_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name',     type=str, default='DualNCFA_Net')
    parser.add_argument('--source_path',    type=str,
                        default='dataset/modulation_dataset_AWGN.mat')
    parser.add_argument('--rayleigh_path',  type=str,
                        default='dataset/modulation_dataset_Rayleigh.mat')
    parser.add_argument('--rician_path',    type=str,
                        default='dataset/modulation_dataset_Rician.mat')
    parser.add_argument('--RayTracing_path', type=str,
                        default='dataset/modulation_dataset_RayTracing.mat')
    parser.add_argument('--batch_size',     type=int, default=128)
    parser.add_argument('--num_workers',    type=int, default=4)
    parser.add_argument('--lr',             type=float, default=1e-3)
    parser.add_argument('--epochs',         type=int, default=20)
    parser.add_argument('--warmup_epochs',  type=int, default=10)
    parser.add_argument('--warmup_ncfa',    type=int, default=10)
    parser.add_argument('--ramp_ncfa',      type=int, default=20)
    parser.add_argument('--sig_size',       type=int, default=128,
                        help='Input signal length (1024 for new mat datasets)')
    parser.add_argument('--save_model',     type=str, default=None)
    parser.add_argument('--target_sample_ratio', type=float, default=1.0,
                        help='Fraction of target data for eval (1.0=full)')
    parser.add_argument('--seed',           type=int, default=42)
    # ---- t-SNE 特征分布可视化 (源域 + 各目标域) ----
    parser.add_argument('--tsne', dest='tsne', action='store_true', default=True,
                        help='评估后绘制 t-SNE 特征分布图 (默认开启)')
    parser.add_argument('--no-tsne', dest='tsne', action='store_false',
                        help='关闭 t-SNE 绘制')
    parser.add_argument('--tsne_max_samples',     type=int, default=2000,
                        help='每个 SNR t-SNE 的最大样本数')
    parser.add_argument('--tsne_all_max_samples', type=int, default=3000,
                        help='全量混合 SNR t-SNE 的最大样本数')
    parser.add_argument('--tsne_snr_levels',      type=int, nargs='+',
                        default=[-10, -4, 0, 6, 10],
                        help='做逐 SNR t-SNE 的 SNR 列表')
    args = parser.parse_args()

    if args.save_model is None:
        args.save_model = f'weights/{args.model_name}_baseline_best.pth'
    main(args)
