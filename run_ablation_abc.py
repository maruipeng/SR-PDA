#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five-configuration ablation study for SR-PDA.

Configurations
--------------
A0: Source Only (w/o DA)
A1: w/ A   - Source Anchoring and Channel-Replay Bridging
A2: w/ A+B - Classifier-Prototype Joint Pseudo-Labeling
A3: w/ A+B+C - Full SR-PDA with Confusion-Pair Structure Preservation
A4: w/ A+B+C+LF-TTA - inference-only label-free test-time augmentation

Loss organization
-----------------
L_A = lambda_src * L_src
    + lambda_replay * L_rep
    + lambda_rep_pair * L_rep-pair

L_AB = L_A + ramp * lambda_pl * L_pl

L_ABC = L_AB + ramp * (
      lambda_proto * L_pro
    + lambda_group * L_grp
    + lambda_axis * L_axis
    + lambda_cons * L_con
)

Scientific protocol
-------------------
* A1/A2/A3 are independently initialized from the same source checkpoint.
* Target labels and target SNR are never used for training, pseudo-labeling,
  checkpoint selection, or TTA.
* A4 reuses the A3 checkpoint. It is test-time augmentation (multi-view
  logit averaging), not parameter-updating test-time adaptation.
* Target labels are accessed only after inference to calculate metrics.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_sgc2pda as sg
import train_sr_c2pda_merged as sr

try:
    from viz_metrics import setup_plot_style
except Exception:
    setup_plot_style = lambda *args, **kwargs: None


CLASS_NAMES = list(sg.MODULATION_TYPES)
NUM_CLASSES = int(sg.NUM_CLASSES)
CONFUSION_PAIRS = tuple(sr.CONFUSION_PAIRS)
TARGET_ORDER = ["rayleigh", "rician", "RayTracing"]


@dataclass(frozen=True)
class AblationConfig:
    key: str
    code: str
    paper_name: str
    use_a: bool
    use_b: bool
    use_c: bool
    use_tta: bool = False


CONFIGS: Tuple[AblationConfig, ...] = (
    AblationConfig("source_only", "A0", "Source Only (w/o DA)", False, False, False),
    AblationConfig("module_a", "A1", "w/ A", True, False, False),
    AblationConfig("module_ab", "A2", "w/ A+B", True, True, False),
    AblationConfig("module_abc", "A3", "w/ A+B+C (Full SR-PDA)", True, True, True),
    AblationConfig("module_abc_tta", "A4", "w/ A+B+C+LF-TTA", True, True, True, True),
)
CONFIG_BY_KEY = {config.key: config for config in CONFIGS}


class LabelFreeTTAModel(nn.Module):
    """Clean/weak-view logit averaging without parameter updates or labels."""
    def __init__(self, base: nn.Module, views: int = 8, include_clean: bool = True):
        super().__init__()
        self.base = base
        self.views = max(0, int(views))
        self.include_clean = bool(include_clean)

    def forward(self, x: torch.Tensor, **kwargs):
        if kwargs.get("return_features", False) or kwargs.get("return_all", False) \
                or kwargs.get("return_contrast", False):
            return self.base(x, **kwargs)

        outputs: List[torch.Tensor] = []
        if self.include_clean or self.views == 0:
            outputs.append(self.base(x, apply_rotation=False))
        for _ in range(self.views):
            outputs.append(self.base(sg.weak_aug(x), apply_rotation=False))
        return torch.stack(outputs, dim=0).mean(dim=0)


def parse_targets(items: Sequence[str]) -> List[Tuple[str, str]]:
    targets: List[Tuple[str, str]] = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"Target must be name:path, got: {item}")
        name, path = item.split(":", 1)
        targets.append((name, path))
    return targets


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def next_or_restart(iterator, loader):
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)
    return batch, iterator


def pair_metrics_from_cm(
    cm_count: np.ndarray,
    pair: Tuple[int, int],
    prefix: str,
) -> Dict[str, float]:
    """
    Pair accuracy = balanced recall of the two classes.

    This is more reliable than pooled pair accuracy when one class collapses
    into the other.
    """
    a, b = pair
    row_sum = cm_count.sum(axis=1).astype(np.float64)
    recall_a = float(cm_count[a, a] / row_sum[a]) if row_sum[a] > 0 else 0.0
    recall_b = float(cm_count[b, b] / row_sum[b]) if row_sum[b] > 0 else 0.0
    ab_error = float(cm_count[a, b] / row_sum[a]) if row_sum[a] > 0 else 0.0
    ba_error = float(cm_count[b, a] / row_sum[b]) if row_sum[b] > 0 else 0.0
    return {
        f"{prefix}_pair_acc": 0.5 * (recall_a + recall_b),
        f"{prefix}_pair_min_recall": min(recall_a, recall_b),
        f"{prefix}_pair_recall_gap": abs(recall_a - recall_b),
        f"{prefix}_internal_confusion": 0.5 * (ab_error + ba_error),
    }


@torch.no_grad()
def evaluate_export(
    model: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Dict[str, object]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    logits_all, labels_all, snrs_all = [], [], []
    for x, y, snr in tqdm(loader, desc="evaluation", leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x, apply_rotation=False)
        logits_all.append(logits.detach().cpu())
        labels_all.append(y.detach().cpu())
        snrs_all.append(snr.detach().cpu())

    logits = torch.cat(logits_all).numpy().astype(np.float32)
    labels = torch.cat(labels_all).numpy().astype(np.int64)
    snrs = torch.cat(snrs_all).numpy().astype(np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float32)
    preds = logits.argmax(axis=1).astype(np.int64)
    confidence = probs.max(axis=1).astype(np.float32)
    entropy = (-(probs * np.log(probs + 1e-12)).sum(axis=1)).astype(np.float32)

    precision, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    cm_count = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    row_sum = cm_count.sum(axis=1).astype(np.float64)
    per_class_recall = np.divide(
        np.diag(cm_count),
        row_sum,
        out=np.zeros(NUM_CLASSES, dtype=np.float64),
        where=row_sum > 0,
    )

    summary: Dict[str, float] = {
        "accuracy": float((preds == labels).mean()),
        "macro_precision": float(precision),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "min_class_recall": float(per_class_recall.min()),
        "mean_confidence": float(confidence.mean()),
        "mean_entropy": float(entropy.mean()),
    }
    summary.update(pair_metrics_from_cm(cm_count, CONFUSION_PAIRS[0], "psk"))
    summary.update(pair_metrics_from_cm(cm_count, CONFUSION_PAIRS[1], "qam"))

    bands = {
        "deep_snr_acc": snrs <= -12,
        "low_snr_acc": (snrs >= -10) & (snrs <= -2),
        "mid_snr_acc": (snrs >= 0) & (snrs <= 8),
        "high_snr_acc": snrs >= 10,
    }
    for metric_name, mask in bands.items():
        summary[metric_name] = (
            float((preds[mask] == labels[mask]).mean()) if mask.any() else float("nan")
        )

    per_class_rows = [
        {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "recall": float(per_class_recall[class_id]),
            "support": int(row_sum[class_id]),
        }
        for class_id in range(NUM_CLASSES)
    ]
    per_snr_rows = []
    for snr_value in sorted(np.unique(snrs).tolist()):
        mask = snrs == snr_value
        per_snr_rows.append({
            "snr_db": float(snr_value),
            "accuracy": float((preds[mask] == labels[mask]).mean()),
            "support": int(mask.sum()),
        })

    return {
        "summary": summary,
        "per_class": per_class_rows,
        "per_snr": per_snr_rows,
        "arrays": {
            "preds": preds,
            "labels": labels,
            "snrs": snrs,
            "logits": logits,
            "probs": probs,
            "confidence": confidence,
            "entropy": entropy,
            "cm_count": cm_count.astype(np.int64),
        },
    }


def save_evaluation(
    result: Dict[str, object],
    config: AblationConfig,
    target: str,
    seed: int,
    output_dir: Path,
    checkpoint_path: Optional[str] = None,
):
    npz_dir = output_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    npz_path = npz_dir / f"{config.key}_{target}_seed{seed}.npz"
    np.savez_compressed(npz_path, **result["arrays"])

    run_row = {
        "config_key": config.key,
        "config_code": config.code,
        "config_name": config.paper_name,
        "target": target,
        "seed": seed,
        "checkpoint_path": checkpoint_path or "",
        "npz_path": str(npz_path),
        **result["summary"],
    }
    class_rows = [
        {
            "config_key": config.key,
            "config_code": config.code,
            "config_name": config.paper_name,
            "target": target,
            "seed": seed,
            **row,
        }
        for row in result["per_class"]
    ]
    snr_rows = [
        {
            "config_key": config.key,
            "config_code": config.code,
            "config_name": config.paper_name,
            "target": target,
            "seed": seed,
            **row,
        }
        for row in result["per_snr"]
    ]
    return run_row, class_rows, snr_rows


def unsupervised_checkpoint_score(
    config: AblationConfig,
    meters: Dict[str, float],
    pseudo_info: Dict[str, object],
) -> float:
    if not config.use_b:
        return (
            0.50 * meters.get("source_accuracy", 0.0)
            + 0.50 * meters.get("replay_accuracy", 0.0)
        )

    counts = np.asarray(pseudo_info.get("per_class", [0] * NUM_CLASSES), dtype=np.float64)
    if counts.sum() > 0:
        distribution = counts / counts.sum()
        class_balance = float(
            -(distribution * np.log(distribution + 1e-12)).sum() / math.log(NUM_CLASSES)
        )
    else:
        class_balance = 0.0

    return (
        float(pseudo_info.get("mean_confidence", 0.0))
        + 0.30 * float(pseudo_info.get("coverage", 0.0))
        + 0.30 * class_balance
        + 0.45 * float(pseudo_info.get("pair_balance", 0.0))
        + 0.10 * meters.get("source_accuracy", 0.0)
        + 0.15 * meters.get("replay_accuracy", 0.0)
    )


def scan_and_select_pseudo_labels(
    teacher: nn.Module,
    target_dataset,
    prototypes: torch.Tensor,
    sim_thresholds: torch.Tensor,
    within_marg: List[torch.Tensor],
    epoch: int,
    args,
    device: torch.device,
) -> Dict[str, object]:
    scan = sr.target_scan(teacher, target_dataset, prototypes, args, device)
    current_marg = sr.compute_within_marg(scan["joint"])
    within_marg[:] = [
        args.debias_ema * old + (1.0 - args.debias_ema) * new
        for old, new in zip(within_marg, current_marg)
    ]

    target_epoch = max(1, epoch - args.replay_warmup_epochs)
    target_total = max(1, args.epochs_da - args.replay_warmup_epochs)
    progress = min(1.0, (target_epoch - 1) / max(1, args.debias_ramp_epochs - 1))
    gamma = args.debias_gamma_max * progress

    q = sr.group_internal_debias(scan["joint"], within_marg, gamma)
    pair_balance = sr.pair_balance_score(q)

    selected_nonconf, nonconf_info = sr.select_nonconf_pseudo(
        q,
        scan["prob_clf"],
        scan["prob_proto"],
        scan["sim_own"],
        sim_thresholds,
        target_epoch,
        target_total,
        args,
    )

    selected_pair = None
    pair_counts = [0] * NUM_CLASSES
    if target_epoch >= args.conf_pl_start_offset:
        selected_pair, pair_counts = sr.select_conf_pair_pseudo(
            q, scan["prob_clf"], scan["prob_proto"], args
        )

    merged = sr.merge_selected(
        selected_nonconf,
        selected_pair,
        weight_scale_cf=args.conf_pl_weight_scale,
    )
    pseudo_y, pseudo_w = sr.build_pseudo_arrays(merged, len(target_dataset), device)

    merged_counts = (
        np.asarray(nonconf_info["per_class"], dtype=np.int64)
        + np.asarray(pair_counts, dtype=np.int64)
    )
    selected_count = int(merged_counts.sum())
    mean_confidence = (
        float(np.asarray(merged[2], dtype=np.float32).mean())
        if merged is not None and len(merged[0]) > 0
        else 0.0
    )

    info = {
        "selected": selected_count,
        "coverage": float(selected_count / max(1, len(target_dataset))),
        "per_class": merged_counts.tolist(),
        "mean_confidence": mean_confidence,
        "pair_balance": float(pair_balance),
        "gamma": float(gamma),
        "within_marginals": [m.tolist() for m in within_marg],
    }
    return {
        "q_device": q.to(device),
        "pseudo_y": pseudo_y,
        "pseudo_w": pseudo_w,
        "info": info,
    }


def train_ablation_configuration(
    config: AblationConfig,
    source_model: nn.Module,
    source_train_set,
    target_dataset,
    target_name: str,
    prototypes: torch.Tensor,
    sim_thresholds: torch.Tensor,
    args,
    device: torch.device,
    checkpoint_dir: Path,
    seed: int,
):
    if not config.use_a or config.use_tta:
        raise ValueError(f"Configuration {config.key} is not trainable.")

    print("\n" + "=" * 90)
    print(f"[{config.code}] {config.paper_name} | target={target_name} | seed={seed}")
    print("=" * 90)

    student = copy.deepcopy(source_model).to(device)
    teacher = copy.deepcopy(source_model).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    if args.use_adabn:
        sg.adabn_warmup(student, target_dataset, device, args)
        teacher.load_state_dict(student.state_dict())

    optimizer = sr.build_optimizer(student, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs_da))

    source_loader = DataLoader(
        source_train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    replay_loader = sr.build_replay_loader(source_train_set, args)
    target_loader = DataLoader(
        sg.IndexedTargetDataset(target_dataset),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    if len(source_loader) == 0 or len(replay_loader) == 0 or len(target_loader) == 0:
        raise RuntimeError("A loader is empty. Reduce batch size or check the datasets.")

    ce_smooth = sg.LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
    within_marg = [
        torch.full((len(group),), 1.0 / len(group))
        for group in sr.CONFUSION_GROUPS
    ]

    pseudo_cache: Optional[Dict[str, object]] = None
    best_score = -float("inf")
    best_state = copy.deepcopy(teacher.state_dict())
    history: List[Dict[str, object]] = []
    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch > 0 else len(target_loader)

    for epoch in range(1, args.epochs_da + 1):
        source_iterator = iter(source_loader)
        replay_iterator = iter(replay_loader)
        target_iterator = iter(target_loader)

        warmup = config.use_b and epoch <= args.replay_warmup_epochs
        target_active = config.use_b and not warmup
        refresh = (
            target_active
            and (
                pseudo_cache is None
                or (epoch - args.replay_warmup_epochs - 1) % args.pl_update_interval == 0
            )
        )
        if refresh:
            pseudo_cache = scan_and_select_pseudo_labels(
                teacher=teacher,
                target_dataset=target_dataset,
                prototypes=prototypes,
                sim_thresholds=sim_thresholds,
                within_marg=within_marg,
                epoch=epoch,
                args=args,
                device=device,
            )
            info = pseudo_cache["info"]
            print(
                f"[Pseudo] epoch={epoch:03d} selected={info['selected']} "
                f"coverage={info['coverage']:.4f} mean_conf={info['mean_confidence']:.4f} "
                f"pair_balance={info['pair_balance']:.4f} gamma={info['gamma']:.3f}"
            )
            print(f"         per_class={info['per_class']}")

        meters = {
            "source_loss": 0.0,
            "replay_loss": 0.0,
            "replay_pair_loss": 0.0,
            "pseudo_loss": 0.0,
            "prototype_loss": 0.0,
            "group_loss": 0.0,
            "axis_loss": 0.0,
            "consistency_loss": 0.0,
            "source_accuracy": 0.0,
            "replay_accuracy": 0.0,
            "sample_count": 0.0,
        }
        student.train()
        teacher.eval()
        ramp = (
            0.0
            if not target_active
            else min(
                1.0,
                (epoch - args.replay_warmup_epochs) / max(1, args.target_ramp_epochs),
            )
        )

        for _ in tqdm(
            range(steps_per_epoch),
            desc=f"{config.code} {target_name} seed{seed} e{epoch}",
            leave=False,
        ):
            (x_s, y_s, _), source_iterator = next_or_restart(
                source_iterator, source_loader
            )
            (x_r, y_r, _), replay_iterator = next_or_restart(
                replay_iterator, replay_loader
            )
            x_s = x_s.to(device, non_blocking=True)
            y_s = y_s.to(device, non_blocking=True)
            x_r = x_r.to(device, non_blocking=True)
            y_r = y_r.to(device, non_blocking=True)

            if config.use_b:
                target_batch, target_iterator = next_or_restart(
                    target_iterator, target_loader
                )
                x_t, idx_t, _unused_snr, _unused_label = target_batch
                x_t = x_t.to(device, non_blocking=True)
                idx_t = idx_t.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Module A: source anchoring.
            x_s_input = x_s
            if random.random() < args.src_channel_aug_p:
                x_s_input = sg.strong_channel_aug(
                    x_s,
                    snr_range=(args.src_aug_snr_min, args.src_aug_snr_max),
                    max_delay=args.src_aug_delay,
                    max_freq=args.src_aug_freq,
                )
            logits_s, feat_s = student(
                x_s_input, apply_rotation=True, return_all=True
            )
            loss_src = ce_smooth(logits_s, y_s)
            if hasattr(student, "center_loss_fn") and hasattr(student, "sep_loss_fn"):
                loss_src = (
                    loss_src
                    + student.center_loss_fn(feat_s, y_s)
                    * getattr(student, "lambda_c", 0.0)
                    + student.sep_loss_fn(student.center_loss_fn.centers)
                    * getattr(student, "lambda_s", 0.0)
                )

            # Module A: channel-replay bridge.
            logits_r, feat_r = student(
                sr.channel_replay_aug(x_r, args),
                apply_rotation=True,
                return_all=True,
            )
            loss_replay = ce_smooth(logits_r, y_r)
            loss_rep_pair = (
                args.rep_pair_ce * sr.pair_binary_ce(logits_r, y_r)
                + args.rep_pair_focal
                * sr.pair_focal(logits_r, y_r, gamma=args.pair_focal_gamma)
                + args.rep_pair_axis
                * sr.pair_axis_margin_hard(
                    feat_r, y_r, prototypes, margin=args.src_axis_margin
                )
            )
            total_loss = (
                args.lambda_src * loss_src
                + args.lambda_replay * loss_replay
                + args.lambda_rep_pair * loss_rep_pair
            )

            loss_pl = logits_s.new_tensor(0.0)
            loss_proto = logits_s.new_tensor(0.0)
            loss_group = logits_s.new_tensor(0.0)
            loss_axis = logits_s.new_tensor(0.0)
            loss_cons = logits_s.new_tensor(0.0)

            if target_active:
                if pseudo_cache is None:
                    raise RuntimeError("Pseudo-label cache was not initialized.")
                q_batch = pseudo_cache["q_device"][idx_t]
                pseudo_y = pseudo_cache["pseudo_y"][idx_t]
                pseudo_w = pseudo_cache["pseudo_w"][idx_t]

                with torch.no_grad():
                    logits_teacher = teacher(
                        sg.weak_aug(x_t), apply_rotation=False
                    )
                logits_t, feat_t = student(
                    sr.mild_target_aug(x_t, args),
                    apply_rotation=False,
                    return_all=True,
                )
                valid = pseudo_y >= 0

                # Module B.
                if valid.any():
                    loss_pl = sg.weighted_ce(
                        logits_t[valid], pseudo_y[valid], pseudo_w[valid]
                    )
                total_loss = total_loss + ramp * args.lambda_pl * loss_pl

                # Module C.
                if config.use_c:
                    if valid.any():
                        loss_proto = sg.prototype_ce_loss(
                            feat_t[valid],
                            pseudo_y[valid],
                            pseudo_w[valid],
                            prototypes,
                            tau=args.proto_temp,
                        )
                    loss_group = sr.group_soft_ce(
                        logits_t,
                        q_batch,
                        group_thr=args.group_thr,
                        sharpen=args.soft_sharpen,
                    )
                    loss_axis = sr.pair_axis_margin_soft(
                        feat_t,
                        q_batch,
                        prototypes,
                        margin=args.tgt_axis_margin,
                        group_thr=args.group_thr,
                    )
                    loss_cons = sr.group_mass_consistency(
                        logits_t, logits_teacher, T=args.kd_temp
                    )
                    total_loss = total_loss + ramp * (
                        args.lambda_proto * loss_proto
                        + args.lambda_group * loss_group
                        + args.lambda_axis * loss_axis
                        + args.lambda_cons * loss_cons
                    )

            if not torch.isfinite(total_loss):
                continue
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                student.parameters(), args.grad_clip
            )
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            sg.ema_update(student, teacher, alpha=args.ema_alpha)

            batch_n = int(x_s.size(0))
            meters["sample_count"] += batch_n
            meters["source_loss"] += float(loss_src.detach()) * batch_n
            meters["replay_loss"] += float(loss_replay.detach()) * batch_n
            meters["replay_pair_loss"] += float(loss_rep_pair.detach()) * batch_n
            meters["pseudo_loss"] += float(loss_pl.detach()) * batch_n
            meters["prototype_loss"] += float(loss_proto.detach()) * batch_n
            meters["group_loss"] += float(loss_group.detach()) * batch_n
            meters["axis_loss"] += float(loss_axis.detach()) * batch_n
            meters["consistency_loss"] += float(loss_cons.detach()) * batch_n
            meters["source_accuracy"] += float(
                (logits_s.argmax(1) == y_s).float().mean().detach()
            ) * batch_n
            meters["replay_accuracy"] += float(
                (logits_r.argmax(1) == y_r).float().mean().detach()
            ) * batch_n

        scheduler.step()
        denominator = max(1.0, meters["sample_count"])
        for key in list(meters):
            if key != "sample_count":
                meters[key] /= denominator

        pseudo_info = (
            pseudo_cache["info"]
            if pseudo_cache is not None
            else {
                "selected": 0,
                "coverage": 0.0,
                "per_class": [0] * NUM_CLASSES,
                "mean_confidence": 0.0,
                "pair_balance": 0.0,
            }
        )
        score = unsupervised_checkpoint_score(config, meters, pseudo_info)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(teacher.state_dict())

        history.append({
            "epoch": epoch,
            "warmup": bool(warmup),
            "ramp": float(ramp),
            "losses": meters,
            "pseudo": pseudo_info,
            "unsupervised_score": float(score),
        })
        print(
            f"[Epoch {epoch:03d}] src_acc={meters['source_accuracy']:.4f} "
            f"rep_acc={meters['replay_accuracy']:.4f} "
            f"Lpl={meters['pseudo_loss']:.4f} "
            f"Lpro={meters['prototype_loss']:.4f} "
            f"Lgrp={meters['group_loss']:.4f} "
            f"Laxis={meters['axis_loss']:.4f} "
            f"Lcon={meters['consistency_loss']:.4f} "
            f"score={score:.4f}"
        )

    teacher.load_state_dict(best_state, strict=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{config.key}_{target_name}_seed{seed}.pth"
    torch.save(teacher.state_dict(), checkpoint_path)

    metadata = {
        "configuration": asdict(config),
        "target": target_name,
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "strict_label_free": True,
    }
    checkpoint_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return teacher, metadata, str(checkpoint_path)


def build_summary_tables(runs: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = [
        "accuracy",
        "macro_f1",
        "min_class_recall",
        "psk_pair_acc",
        "qam_pair_acc",
        "psk_pair_recall_gap",
        "qam_pair_recall_gap",
        "deep_snr_acc",
        "low_snr_acc",
        "mid_snr_acc",
        "high_snr_acc",
    ]
    summary = (
        runs.groupby(
            ["config_key", "config_code", "config_name", "target"],
            as_index=False,
            sort=False,
            observed=True,
        )[metric_columns]
        .agg(["mean", "std", "count"])
    )
    summary.columns = [
        "_".join([str(value) for value in column if str(value)])
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "ablation_target_summary.csv", index=False)

    transitions = [
        ("source_only", "module_a"),
        ("module_a", "module_ab"),
        ("module_ab", "module_abc"),
        ("module_abc", "module_abc_tta"),
    ]
    delta_rows = []
    for previous, current in transitions:
        for target in TARGET_ORDER:
            for metric in [
                "accuracy",
                "macro_f1",
                "min_class_recall",
                "psk_pair_acc",
                "qam_pair_acc",
            ]:
                left = runs[
                    (runs["config_key"].astype(str) == previous)
                    & (runs["target"] == target)
                ][["seed", metric]]
                right = runs[
                    (runs["config_key"].astype(str) == current)
                    & (runs["target"] == target)
                ][["seed", metric]]
                merged = left.merge(
                    right, on="seed", suffixes=("_previous", "_current")
                )
                if merged.empty:
                    continue
                delta = merged[f"{metric}_current"] - merged[f"{metric}_previous"]
                delta_rows.append({
                    "previous_config": previous,
                    "current_config": current,
                    "target": target,
                    "metric": metric,
                    "delta_mean": float(delta.mean()),
                    "delta_std": (
                        float(delta.std(ddof=1)) if len(delta) > 1 else float("nan")
                    ),
                    "positive_runs": int((delta > 0).sum()),
                    "nonnegative_runs": int((delta >= 0).sum()),
                    "num_runs": int(len(delta)),
                })
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(output_dir / "ablation_stage_deltas.csv", index=False)

    monotonicity = deltas[deltas["metric"] == "accuracy"].copy()
    monotonicity["mean_is_nonnegative"] = monotonicity["delta_mean"] >= 0
    monotonicity.to_csv(
        output_dir / "ablation_monotonicity_check.csv", index=False
    )
    negative = monotonicity[monotonicity["delta_mean"] < 0]
    if len(negative):
        print("\n[IMPORTANT] Non-monotonic mean accuracy was observed:")
        print(
            negative[
                ["previous_config", "current_config", "target", "delta_mean"]
            ].to_string(index=False)
        )
        print(
            "Do not force monotonicity with target labels. Retune the relevant "
            "module using source validation or a label-free target criterion."
        )
    else:
        print("\n[Check] Mean accuracy is non-decreasing for all transitions.")


def main(args) -> None:
    setup_plot_style()
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print("=" * 90)
    print("SR-PDA A/B/C Ablation")
    print(f"Device: {device}")
    print(f"Seeds: {args.seeds}")
    print(f"Epochs per trainable configuration: {args.epochs_da}")
    print("=" * 90)

    source_dataset = sg.ChannelMatDataset(args.source_path)
    targets = parse_targets(args.targets)

    run_rows: List[Dict[str, object]] = []
    class_rows: List[Dict[str, object]] = []
    snr_rows: List[Dict[str, object]] = []
    result_index: Dict[str, object] = {
        "protocol": {
            "configurations": [asdict(config) for config in CONFIGS],
            "loss_definition": {
                "A": "L_src + L_rep + L_rep-pair",
                "A+B": "L_A + L_pl",
                "A+B+C": "L_AB + L_pro + L_grp + L_axis + L_con",
                "A+B+C+LF-TTA": "Inference-only clean/weak-view logit averaging",
            },
            "target_labels_used_in_training": False,
            "target_snr_used_in_training": False,
            "target_label_checkpoint_selection": False,
        },
        "runs": [],
    }

    for seed in args.seeds:
        set_seed(seed)
        source_train_set, _, _ = sr.split_source(source_dataset, seed)
        source_model = sr.build_model(args, device)
        sr.load_state_flexible(args.source_model, source_model, device)
        source_model.eval()

        prototype_loader = DataLoader(
            source_train_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        prototypes, sim_thresholds = sg.compute_source_prototypes(
            source_model,
            prototype_loader,
            NUM_CLASSES,
            device,
            max_batches=args.proto_batches,
        )

        for target_name, target_path in targets:
            target_dataset = sg.ChannelMatDataset(target_path)
            print(f"\n### Target={target_name}, Seed={seed} ###")

            set_seed(seed + 1000)
            source_result = evaluate_export(
                source_model,
                target_dataset,
                device,
                args.eval_batch_size,
                args.num_workers,
            )
            row, per_class, per_snr = save_evaluation(
                source_result,
                CONFIG_BY_KEY["source_only"],
                target_name,
                seed,
                output_dir,
                checkpoint_path=args.source_model,
            )
            run_rows.append(row)
            class_rows.extend(per_class)
            snr_rows.extend(per_snr)
            result_index["runs"].append(row)

            trained_models: Dict[str, nn.Module] = {}
            checkpoint_by_config: Dict[str, str] = {}
            for config_key in ["module_a", "module_ab", "module_abc"]:
                config = CONFIG_BY_KEY[config_key]
                set_seed(seed)
                model, metadata, checkpoint_path = train_ablation_configuration(
                    config=config,
                    source_model=source_model,
                    source_train_set=source_train_set,
                    target_dataset=target_dataset,
                    target_name=target_name,
                    prototypes=prototypes,
                    sim_thresholds=sim_thresholds,
                    args=args,
                    device=device,
                    checkpoint_dir=checkpoint_dir,
                    seed=seed,
                )
                trained_models[config_key] = model
                checkpoint_by_config[config_key] = checkpoint_path

                set_seed(seed + 2000)
                result = evaluate_export(
                    model,
                    target_dataset,
                    device,
                    args.eval_batch_size,
                    args.num_workers,
                )
                row, per_class, per_snr = save_evaluation(
                    result,
                    config,
                    target_name,
                    seed,
                    output_dir,
                    checkpoint_path=checkpoint_path,
                )
                run_rows.append(row)
                class_rows.extend(per_class)
                snr_rows.extend(per_snr)
                result_index["runs"].append(row)

            tta_config = CONFIG_BY_KEY["module_abc_tta"]
            tta_model = LabelFreeTTAModel(
                trained_models["module_abc"],
                views=args.tta_views,
                include_clean=True,
            ).to(device)
            set_seed(seed + args.tta_seed_offset)
            tta_result = evaluate_export(
                tta_model,
                target_dataset,
                device,
                args.eval_batch_size,
                args.num_workers,
            )
            row, per_class, per_snr = save_evaluation(
                tta_result,
                tta_config,
                target_name,
                seed,
                output_dir,
                checkpoint_path=checkpoint_by_config["module_abc"],
            )
            run_rows.append(row)
            class_rows.extend(per_class)
            snr_rows.extend(per_snr)
            result_index["runs"].append(row)

            del target_dataset, trained_models, tta_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del source_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    runs_df = pd.DataFrame(run_rows)
    class_df = pd.DataFrame(class_rows)
    snr_df = pd.DataFrame(snr_rows)
    order = [config.key for config in CONFIGS]
    for frame in [runs_df, class_df, snr_df]:
        frame["config_key"] = pd.Categorical(
            frame["config_key"], categories=order, ordered=True
        )

    runs_df.sort_values(["target", "seed", "config_key"]).to_csv(
        output_dir / "ablation_runs_long.csv", index=False
    )
    class_df.sort_values(
        ["target", "seed", "config_key", "class_id"]
    ).to_csv(output_dir / "ablation_per_class_recall.csv", index=False)
    snr_df.sort_values(
        ["target", "seed", "config_key", "snr_db"]
    ).to_csv(output_dir / "ablation_per_snr_accuracy.csv", index=False)
    build_summary_tables(runs_df, output_dir)

    result_index["arguments"] = vars(args)
    (output_dir / "ablation_results.json").write_text(
        json.dumps(result_index, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    if args.make_plots:
        plot_script = SCRIPT_DIR / "plot_ablation_abc.py"
        command = [
            sys.executable,
            str(plot_script),
            "--input_dir",
            str(output_dir),
            "--output_dir",
            str(output_dir / "paper_outputs"),
        ]
        print("\n[Plot]", " ".join(command))
        subprocess.run(command, check=True)

    print(f"\n[Done] Results saved to: {output_dir.resolve()}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--source_path", type=str, default="dataset/modulation_dataset_AWGN.mat")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=[
            "rayleigh:dataset/modulation_dataset_Rayleigh.mat",
            "rician:dataset/modulation_dataset_Rician.mat",
            "RayTracing:dataset/modulation_dataset_RayTracing.mat",
        ],
    )
    parser.add_argument("--source_model", type=str, default="weights/DualNCFA_Net_baseline_best.pth")
    parser.add_argument("--output_dir", type=str, default="results/ablation_abc")
    parser.add_argument("--model_name", type=str, default="DualNCFA_Net")
    parser.add_argument("--sig_size", type=int, default=128)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--make_plots", type=int, choices=[0, 1], default=1)

    # Budget: only A1, A2, and A3 require training.
    parser.add_argument("--epochs_da", type=int, default=45)
    parser.add_argument("--replay_warmup_epochs", type=int, default=5)
    parser.add_argument("--target_ramp_epochs", type=int, default=5)
    parser.add_argument("--pl_update_interval", type=int, default=2)
    parser.add_argument("--steps_per_epoch", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)

    # Optimizer.
    parser.add_argument("--lr_da_slow", type=float, default=1e-5)
    parser.add_argument("--lr_da_fast", type=float, default=8e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--ema_alpha", type=float, default=0.996)

    # Module A.
    parser.add_argument("--lambda_src", type=float, default=1.0)
    parser.add_argument("--lambda_replay", type=float, default=0.6)
    parser.add_argument("--lambda_rep_pair", type=float, default=0.6)
    parser.add_argument("--conf_oversample", type=float, default=3.0)
    parser.add_argument("--replay_max_freq", type=float, default=0.007)
    parser.add_argument("--replay_mp_p", type=float, default=0.40)
    parser.add_argument("--replay_max_paths", type=int, default=3)
    parser.add_argument("--replay_max_delay", type=int, default=4)
    parser.add_argument("--replay_max_gain", type=float, default=0.20)
    parser.add_argument("--replay_snr_min", type=float, default=0.0)
    parser.add_argument("--replay_snr_max", type=float, default=28.0)
    parser.add_argument("--rep_pair_ce", type=float, default=0.4)
    parser.add_argument("--rep_pair_focal", type=float, default=0.4)
    parser.add_argument("--rep_pair_axis", type=float, default=0.2)
    parser.add_argument("--pair_focal_gamma", type=float, default=1.5)
    parser.add_argument("--src_axis_margin", type=float, default=0.12)
    parser.add_argument("--src_channel_aug_p", type=float, default=0.25)
    parser.add_argument("--src_aug_snr_min", type=float, default=4.0)
    parser.add_argument("--src_aug_snr_max", type=float, default=28.0)
    parser.add_argument("--src_aug_delay", type=int, default=8)
    parser.add_argument("--src_aug_freq", type=float, default=0.010)

    # Module B.
    parser.add_argument("--lambda_pl", type=float, default=0.40)
    parser.add_argument("--pl_temp", type=float, default=1.0)
    parser.add_argument("--proto_temp", type=float, default=0.08)
    parser.add_argument("--conf_thr_start", type=float, default=0.90)
    parser.add_argument("--conf_thr_end", type=float, default=0.74)
    parser.add_argument("--sim_slack_start", type=float, default=0.02)
    parser.add_argument("--sim_slack_end", type=float, default=0.12)
    parser.add_argument("--max_pseudo_per_class", type=int, default=6000)
    parser.add_argument("--proto_batches", type=int, default=None)
    parser.add_argument("--mc_views", type=int, default=3)
    parser.add_argument("--scan_weak_aug", action="store_true", default=False)
    parser.add_argument("--debias_gamma_max", type=float, default=1.0)
    parser.add_argument("--debias_ramp_epochs", type=int, default=12)
    parser.add_argument("--debias_ema", type=float, default=0.90)
    parser.add_argument("--conf_pl_start_offset", type=int, default=3)
    parser.add_argument("--conf_pl_group_thr", type=float, default=0.55)
    parser.add_argument("--conf_pl_decisive", type=float, default=0.72)
    parser.add_argument("--conf_pl_min_side", type=int, default=80)
    parser.add_argument("--conf_pl_balance_ratio", type=float, default=1.2)
    parser.add_argument("--conf_pl_max_per_class", type=int, default=3000)
    parser.add_argument("--conf_pl_weight_scale", type=float, default=0.7)

    # Module C.
    parser.add_argument("--lambda_proto", type=float, default=0.30)
    parser.add_argument("--lambda_group", type=float, default=0.20)
    parser.add_argument("--lambda_axis", type=float, default=0.18)
    parser.add_argument("--lambda_cons", type=float, default=0.08)
    parser.add_argument("--group_thr", type=float, default=0.45)
    parser.add_argument("--soft_sharpen", type=float, default=1.20)
    parser.add_argument("--tgt_axis_margin", type=float, default=0.08)
    parser.add_argument("--kd_temp", type=float, default=2.0)

    # Mild target augmentation.
    parser.add_argument("--tgt_phase_p", type=float, default=0.25)
    parser.add_argument("--tgt_phase", type=float, default=math.pi / 36)
    parser.add_argument("--tgt_shift_p", type=float, default=0.18)
    parser.add_argument("--tgt_shift", type=int, default=3)
    parser.add_argument("--tgt_noise_p", type=float, default=0.18)
    parser.add_argument("--tgt_noise_snr_min", type=float, default=18.0)
    parser.add_argument("--tgt_noise_snr_max", type=float, default=32.0)

    # AdaBN is off because it is not an A/B/C module.
    parser.add_argument("--use_adabn", type=int, choices=[0, 1], default=0)
    parser.add_argument("--adabn_iters", type=int, default=100)

    # A4.
    parser.add_argument("--tta_views", type=int, default=8)
    parser.add_argument("--tta_seed_offset", type=int, default=9000)
    return parser


if __name__ == "__main__":
    main(build_argparser().parse_args())
