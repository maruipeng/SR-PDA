# run_ablation.py  (v3, cumulative and target-wise ablation)
# ---------------------------------------------------------------------------
# Section 5.6. Replaces the ambiguous factorial M1/M2/M3 table with a
# cumulative, paper-aligned protocol:
#   A0 Source-only
#   A1 + Source replay bridge
#   A2 + Classifier-prototype joint posterior pseudo labels
#   A3 + Within-group posterior debiasing
#   A4 + Prototype-axis margin and balanced hard pair pseudo labels
#   A5 + Within-group soft CE and group-mass consistency
#   A6 Full training (BPLA/diversity/balanced replay/SWA)
#   A7 Full + label-free TTA (inference-only, reuses A6 checkpoint)
#
# Results are NEVER altered to force monotonicity. The script reports paired
# per-seed deltas and flags non-incremental modules for honest interpretation.
# Each target domain is reported separately; no cross-target average is used.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

import cd_utils as U
from run_compare import (
    TTAModel,
    build_result_block,
    evaluate_model,
    parse_bands,
    save_npz,
)
from viz_metrics import _save_fig, setup_plot_style


@dataclass(frozen=True)
class Stage:
    key: str
    display: str
    modules: str
    overrides: Dict[str, object] = field(default_factory=dict)
    train: bool = True
    checkpoint_stage: Optional[str] = None
    eval_tta_views: int = 0


# All target-side modules and inference enhancements OFF. Source replay remains
# enabled only when lambda_replay/lambda_rep_pair are set by A1 and later.
BASE_OFF = {
    "lambda_replay": 0.0,
    "lambda_rep_pair": 0.0,
    "lambda_pl": 0.0,
    "lambda_proto": 0.0,
    "da_gamma_max": 0.0,
    "lambda_soft": 0.0,
    "lambda_axis": 0.0,
    "lambda_cons": 0.0,
    "conf_pl_enable": 0,
    "bpla_enable": 0,
    "lambda_div": 0.0,
    "balanced_replay": 0,
    "tta": 0,
    "use_swa": 0,
    "cal_objective": "off",
    "select_best_by_target": 0,
}

# Cumulative settings. Each stage adds one concept rather than recombining
# highly interacting modules. Values are fixed before evaluation; no target
# labels are used to select them.
CUMULATIVE = {
    "replay": {
        "lambda_replay": 0.75,
        "lambda_rep_pair": 0.50,
        "rep_pair_ce": 0.45,
        "rep_pair_focal": 0.35,
        "rep_pair_axis": 0.20,
    },
    "joint": {
        "lambda_pl": 0.45,
        "lambda_proto": 0.35,
    },
    "debias": {
        "da_gamma_max": 0.85,
        "da_ramp_epochs": 12,
    },
    "axis": {
        "lambda_axis": 0.28,
        "conf_pl_enable": 1,
        "conf_pl_group_thr": 0.55,
        "conf_pl_decisive": 0.72,
        "conf_pl_balance_ratio": 1.20,
    },
    "soft_cons": {
        "lambda_soft": 0.32,
        "lambda_cons": 0.12,
    },
    "full": {
        "bpla_enable": 1,
        "lambda_div": 0.05,
        "balanced_replay": 1,
        "use_swa": 1,
    },
}


def merged_overrides(*names: str) -> Dict[str, object]:
    result = dict(BASE_OFF)
    for name in names:
        result.update(CUMULATIVE[name])
    return result


STAGES = [
    Stage("source_only", "A0 Source-only", "None", train=False),
    Stage("replay", "A1 + Replay bridge", "Replay", merged_overrides("replay")),
    Stage("joint", "A2 + Joint posterior", "Replay + Joint-PL", merged_overrides("replay", "joint")),
    Stage("debias", "A3 + Within-group debias", "A2 + Debias", merged_overrides("replay", "joint", "debias")),
    Stage("axis", "A4 + Prototype-axis protection", "A3 + Axis/Pair-PL", merged_overrides("replay", "joint", "debias", "axis")),
    Stage("soft_cons", "A5 + Soft CE/consistency", "A4 + SoftCE/Cons", merged_overrides("replay", "joint", "debias", "axis", "soft_cons")),
    Stage("full", "A6 Full SR-PDA training", "A5 + BPLA/Div/Balance/SWA", merged_overrides("replay", "joint", "debias", "axis", "soft_cons", "full")),
    Stage(
        "full_tta", "A7 Full + label-free TTA", "A6 + TTA",
        train=False, checkpoint_stage="full", eval_tta_views=16,
    ),
]


def parse_targets(items: Sequence[str]) -> List[Tuple[str, str]]:
    out = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid target: {item!r}; expected NAME:PATH")
        out.append(tuple(item.split(":", 1)))
    return out


def stage_dir(args, stage_key: str, seed: int) -> str:
    return os.path.join(args.out_root, "checkpoints", stage_key, f"seed_{seed}")


def expected_weight(args, stage_key: str, seed: int, target: str) -> str:
    root = stage_dir(args, stage_key, seed)
    stem = f"{args.model_name}_sr_c2pda_v3_{target}"
    raw = os.path.join(root, stem + "_raw.pth")
    legacy = os.path.join(root, stem + ".pth")
    return raw if os.path.exists(raw) else legacy


def build_cmd(args, stage: Stage, seed: int) -> List[str]:
    if not stage.train:
        raise ValueError(f"Stage {stage.key} has no training command")
    save_dir = stage_dir(args, stage.key, seed)
    cmd = [
        sys.executable, args.script,
        "--variant", "v3",
        "--source_path", args.source_path,
        "--source_model", args.source_model,
        "--model_name", args.model_name,
        "--sig_size", str(args.sig_size),
        "--epochs_da", str(args.epochs_da),
        "--replay_warmup_epochs", str(args.replay_warmup_epochs),
        "--batch_size", str(args.batch_size),
        "--eval_batch_size", str(args.eval_batch_size),
        "--num_workers", str(args.num_workers),
        "--seed", str(seed),
        "--save_dir", save_dir,
        "--targets", *args.targets,
    ]
    if args.cpu:
        cmd.append("--cpu")
    for key, value in stage.overrides.items():
        cmd.extend([f"--{key}", str(value)])
    return cmd


def stage_complete(args, stage: Stage, seed: int, targets: Sequence[Tuple[str, str]]) -> bool:
    if not stage.train:
        return True
    return all(os.path.exists(expected_weight(args, stage.key, seed, name)) for name, _ in targets)


def train_stages(args, targets: Sequence[Tuple[str, str]]) -> None:
    for stage in STAGES:
        if not stage.train:
            continue
        for seed in args.seeds:
            if args.resume and stage_complete(args, stage, seed, targets):
                print(f"[Resume] Skip completed stage={stage.key}, seed={seed}")
                continue
            cmd = build_cmd(args, stage, seed)
            print("\n" + "=" * 88)
            print(f"[Ablation] {stage.display} | seed={seed}")
            print(" ".join(cmd))
            print("=" * 88)
            if not args.dry_run:
                os.makedirs(stage_dir(args, stage.key, seed), exist_ok=True)
                subprocess.run(cmd, check=True)


def load_model_for_stage(args, stage: Stage, seed: int, target: str, device: torch.device):
    model = U.build_model(args.sig_size, device)
    if stage.key == "source_only":
        U.load_state_flexible(args.source_model, model, device)
        return model
    checkpoint_key = stage.checkpoint_stage or stage.key
    weight = expected_weight(args, checkpoint_key, seed, target)
    if not os.path.exists(weight):
        raise FileNotFoundError(f"Missing ablation checkpoint: {weight}")
    U.load_state_flexible(weight, model, device)
    if stage.eval_tta_views > 0:
        model = TTAModel(model, args.tta_views).to(device)
    return model


def evaluate_all(args, targets: Sequence[Tuple[str, str]]) -> List[Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    bands = parse_bands(args.snr_bands)
    rows: List[Dict] = []
    eval_npz = os.path.join(args.out_root, "eval_npz")
    os.makedirs(eval_npz, exist_ok=True)

    datasets = {name: U.ChannelMatDataset(path) for name, path in targets}
    for stage_index, stage in enumerate(STAGES):
        if stage.key == "full_tta" and not args.include_inference_stage:
            continue
        for seed in args.seeds:
            for target, _ in targets:
                U.set_seed(seed)
                model = load_model_for_stage(args, stage, seed, target, device)
                preds, labels, snrs, features = evaluate_model(
                    model, datasets[target], device,
                    args.eval_batch_size, args.num_workers,
                    collect_features=bool(args.save_features),
                )
                block = build_result_block(preds, labels, snrs, bands)
                path = os.path.join(eval_npz, f"{stage.key}_seed{seed}_{target}.npz")
                save_npz(path, preds, labels, snrs, features)
                rows.append({
                    "stage_index": stage_index,
                    "stage": stage.key,
                    "stage_display": stage.display,
                    "modules": stage.modules,
                    "seed": seed,
                    "target": target,
                    "block": block,
                    "npz": path,
                })
                m = block["metrics"]
                print(
                    f"[Eval] {stage.key:<12} seed={seed} target={target:<11} "
                    f"Acc={m['accuracy']:.4f} F1={m['f1_macro']:.4f} "
                    f"Pair={m['pair_recall']:.4f} Min={m['min_class_recall']:.4f}"
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def _write_csv(path: str, fields: Sequence[str], rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(args, targets: Sequence[Tuple[str, str]], runs: Sequence[Dict]) -> Dict:
    target_names = [x[0] for x in targets]
    run_rows, class_rows, snr_rows, band_rows = [], [], [], []
    for item in runs:
        common = {
            "stage_index": item["stage_index"],
            "stage": item["stage"],
            "stage_display": item["stage_display"],
            "modules": item["modules"],
            "seed": item["seed"],
            "target": item["target"],
        }
        block = item["block"]
        run_rows.append({**common, **block["metrics"]})
        for cls in block["per_class"]:
            class_rows.append({**common, **cls})
        for snr in block["snr_metrics"]:
            snr_rows.append({**common, **snr})
        for band, metrics in block["band_metrics"].items():
            band_rows.append({**common, "band": band, **metrics})

    metric_names = [
        "accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
        "f1_macro", "kappa", "min_class_recall", "std_class_recall",
        "pair_recall", "psk_pair_recall", "qam_pair_recall",
    ]
    summary_rows = []
    for stage in STAGES:
        if stage.key == "full_tta" and not args.include_inference_stage:
            continue
        for target in target_names:
            subset = [r for r in run_rows if r["stage"] == stage.key and r["target"] == target]
            for metric in metric_names:
                vals = [float(r[metric]) for r in subset]
                if vals:
                    mean, std = mean_std(vals)
                    summary_rows.append({
                        "stage_index": STAGES.index(stage), "stage": stage.key,
                        "stage_display": stage.display, "modules": stage.modules,
                        "target": target, "metric": metric,
                        "mean": mean, "std": std, "n_seeds": len(vals),
                    })

    # Paired incremental effects relative to the immediately preceding stage.
    included_stages = [s for s in STAGES if s.key != "full_tta" or args.include_inference_stage]
    delta_rows = []
    for prev, curr in zip(included_stages[:-1], included_stages[1:]):
        for target in target_names:
            for metric in metric_names:
                paired = []
                for seed in args.seeds:
                    a = next((r for r in run_rows if r["stage"] == prev.key and r["target"] == target and r["seed"] == seed), None)
                    b = next((r for r in run_rows if r["stage"] == curr.key and r["target"] == target and r["seed"] == seed), None)
                    if a is not None and b is not None:
                        paired.append(float(b[metric]) - float(a[metric]))
                if not paired:
                    continue
                mean, std = mean_std(paired)
                ci95 = 1.96 * std / math.sqrt(len(paired)) if len(paired) > 1 else float("nan")
                supported = ""
                if len(paired) > 1:
                    supported = bool(mean > 0 and mean - ci95 > 0)
                delta_rows.append({
                    "previous_stage": prev.key,
                    "stage": curr.key,
                    "target": target,
                    "metric": metric,
                    "delta_mean": mean,
                    "delta_std": std,
                    "ci95_half_width": ci95,
                    "positive_all_seeds": bool(all(x > 0 for x in paired)),
                    "increment_supported_95ci": supported,
                    "n_pairs": len(paired),
                })

    # Paper Table 5-4: target domains are separate; no average column.
    table_rows = []
    for stage in included_stages:
        row = {"stage": stage.display, "modules": stage.modules}
        for target in target_names:
            vals = [r["accuracy"] for r in run_rows if r["stage"] == stage.key and r["target"] == target]
            if vals:
                mean, std = mean_std(vals)
                row[f"{target}_accuracy_mean_percent"] = 100.0 * mean
                row[f"{target}_accuracy_std_percent"] = 100.0 * std
        table_rows.append(row)

    focus_rows = []
    focus_metrics = ["pair_recall", "psk_pair_recall", "qam_pair_recall", "min_class_recall", "f1_macro"]
    for stage in included_stages:
        for target in target_names:
            row = {"stage": stage.display, "modules": stage.modules, "target": target}
            for metric in focus_metrics:
                vals = [r[metric] for r in run_rows if r["stage"] == stage.key and r["target"] == target]
                if vals:
                    mean, std = mean_std(vals)
                    row[f"{metric}_mean_percent"] = 100.0 * mean
                    row[f"{metric}_std_percent"] = 100.0 * std
            focus_rows.append(row)

    root = args.out_root
    _write_csv(os.path.join(root, "ablation_runs_long.csv"),
               ["stage_index", "stage", "stage_display", "modules", "seed", "target", *metric_names], run_rows)
    _write_csv(os.path.join(root, "ablation_target_summary.csv"),
               ["stage_index", "stage", "stage_display", "modules", "target", "metric", "mean", "std", "n_seeds"], summary_rows)
    _write_csv(os.path.join(root, "ablation_stage_deltas.csv"),
               ["previous_stage", "stage", "target", "metric", "delta_mean", "delta_std", "ci95_half_width",
                "positive_all_seeds", "increment_supported_95ci", "n_pairs"], delta_rows)
    _write_csv(os.path.join(root, "ablation_per_class_recall.csv"),
               ["stage_index", "stage", "stage_display", "modules", "seed", "target",
                "class_id", "class_name", "precision", "recall", "f1", "support"], class_rows)
    _write_csv(os.path.join(root, "ablation_per_snr_accuracy.csv"),
               ["stage_index", "stage", "stage_display", "modules", "seed", "target", "snr_db", "n",
                "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"], snr_rows)
    _write_csv(os.path.join(root, "ablation_band_metrics.csv"),
               ["stage_index", "stage", "stage_display", "modules", "seed", "target", "band", "snr_min", "snr_max", "n",
                "accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"], band_rows)
    _write_csv(os.path.join(root, "table_5_4_ablation_by_target.csv"),
               ["stage", "modules", *[f"{t}_accuracy_mean_percent" for t in target_names],
                *[f"{t}_accuracy_std_percent" for t in target_names]], table_rows)
    _write_csv(os.path.join(root, "ablation_psk_qam_focus.csv"),
               ["stage", "modules", "target", *[f"{m}_{stat}_percent" for m in focus_metrics for stat in ("mean", "std")]], focus_rows)

    output = {
        "protocol": {
            "description": "Cumulative, target-wise, repeated-seed ablation; no cross-target average.",
            "seeds": args.seeds,
            "targets": target_names,
            "calibration": "off",
        },
        "stages": [
            {"key": s.key, "display": s.display, "modules": s.modules, "overrides": s.overrides,
             "checkpoint_stage": s.checkpoint_stage, "eval_tta_views": s.eval_tta_views}
            for s in included_stages
        ],
        "runs": runs,
        "summary": summary_rows,
        "deltas": delta_rows,
    }
    with open(os.path.join(root, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=True)
    return {"run_rows": run_rows, "summary": summary_rows, "deltas": delta_rows}


def plot_progression(args, targets, aggregate_data) -> None:
    setup_plot_style()
    rows = aggregate_data["run_rows"]
    included = [s for s in STAGES if s.key != "full_tta" or args.include_inference_stage]
    x = np.arange(len(included))
    plot_dir = os.path.join(args.out_root, "figs")
    os.makedirs(plot_dir, exist_ok=True)
    metrics = [
        ("accuracy", "Accuracy (%)"),
        ("f1_macro", "Macro F1 (%)"),
        ("pair_recall", "Confusion-pair Recall (%)"),
        ("psk_pair_recall", "PSK-pair Recall (%)"),
        ("qam_pair_recall", "QAM-pair Recall (%)"),
        ("min_class_recall", "Minimum Class Recall (%)"),
    ]
    for target, _ in targets:
        for metric, ylabel in metrics:
            means, stds = [], []
            for stage in included:
                vals = [100.0 * r[metric] for r in rows if r["target"] == target and r["stage"] == stage.key]
                mean, std = mean_std(vals)
                means.append(mean)
                stds.append(std)
            fig, ax = plt.subplots(figsize=(9.0, 4.8))
            ax.errorbar(x, means, yerr=stds, marker="o", capsize=3)
            ax.set_xticks(x)
            ax.set_xticklabels([s.key for s in included], rotation=28, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Cumulative Ablation Stage")
            ax.set_title(f"SR-PDA Ablation on {target}: {ylabel.replace(' (%)', '')}")
            ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
            fig.tight_layout()
            path = os.path.join(plot_dir, f"ablation_{target}_{metric}.png")
            _save_fig(fig, path)
            print(f"[Saved] {path} (+ .pdf)")


def print_increment_warnings(aggregate_data) -> None:
    print("\nIncrement check (accuracy):")
    rows = [x for x in aggregate_data["deltas"] if x["metric"] == "accuracy"]
    for row in rows:
        delta = 100.0 * row["delta_mean"]
        flag = "OK" if delta > 0 else "NON-INCREMENTAL"
        print(f"  {row['previous_stage']} -> {row['stage']} | {row['target']:<11} | {delta:+.2f} pp | {flag}")
    bad = [r for r in rows if r["delta_mean"] <= 0]
    if bad:
        print(
            "\n[Important] Non-incremental accuracy does not automatically mean the module is useless. "
            "Inspect ablation_stage_deltas.csv together with PSK/QAM recall, minimum-class recall, "
            "per-SNR accuracy, and repeated-seed confidence intervals. If a module is consistently "
            "non-positive on all targets and structural metrics, it is a candidate for removal or gating."
        )


def main(args) -> None:
    os.makedirs(args.out_root, exist_ok=True)
    targets = parse_targets(args.targets)
    if not args.aggregate_only:
        train_stages(args, targets)
    if args.dry_run and not args.aggregate_only:
        return
    runs = evaluate_all(args, targets)
    aggregate_data = aggregate(args, targets, runs)
    plot_progression(args, targets, aggregate_data)
    print_increment_warnings(aggregate_data)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--script", default="train_sr_c2pda_merged.py")
    p.add_argument("--source_path", default="dataset/modulation_dataset_AWGN.mat")
    p.add_argument("--source_model", default="weights/DualNCFA_Net_baseline_best.pth")
    p.add_argument("--model_name", default="DualNCFA_Net")
    p.add_argument("--targets", nargs="+", default=[
        "rayleigh:dataset/modulation_dataset_Rayleigh.mat",
        "rician:dataset/modulation_dataset_Rician.mat",
        "RayTracing:dataset/modulation_dataset_RayTracing.mat",
    ])
    p.add_argument("--out_root", default="results/ablation_v3")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--epochs_da", type=int, default=30)
    p.add_argument("--replay_warmup_epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--snr_bands", nargs="*", default=["low:-20:-6", "mid:-4:4", "high:6:18"])
    p.add_argument("--include_inference_stage", type=int, choices=[0, 1], default=1)
    p.add_argument("--tta_views", type=int, default=16)
    p.add_argument("--save_features", type=int, choices=[0, 1], default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_false", dest="resume")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--aggregate_only", action="store_true")
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
