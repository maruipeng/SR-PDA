# run_compare.py  (v3, Chapter 5 complete evaluator)
# ---------------------------------------------------------------------------
# Sections 5.3--5.5 and 5.7 data producer.
# All methods use the same backbone and evaluation protocol. For every
# method/target pair this script saves:
#   1) JSON metrics;
#   2) target NPZ (predictions, labels, SNRs, features);
#   3) method-specific source NPZ under the adapted model, for A-distance;
#   4) long/wide CSV tables used by the paper.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

import cd_utils as U
import da_baselines as B

ALL_METHODS = [
    "source_only", "dan", "coral", "dann", "cdan", "mcc", "shot",
    "pmspdmc", "aflnet", "sr_pda", "supervised",
]
DEFAULT_BANDS = [
    ("low", -20.0, -6.0),
    ("mid", -4.0, 4.0),
    ("high", 6.0, 18.0),
]


@dataclass(frozen=True)
class TargetSpec:
    name: str
    path: str


def parse_targets(items: Sequence[str]) -> List[TargetSpec]:
    targets: List[TargetSpec] = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid target specification: {item!r}; expected NAME:PATH")
        name, path = item.split(":", 1)
        if not name or not path:
            raise ValueError(f"Invalid target specification: {item!r}")
        targets.append(TargetSpec(name=name, path=path))
    return targets


def parse_bands(items: Sequence[str]) -> List[Tuple[str, float, float]]:
    if not items:
        return list(DEFAULT_BANDS)
    out = []
    for item in items:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid band {item!r}; expected NAME:LOW:HIGH")
        name, lo, hi = parts
        lo_f, hi_f = float(lo), float(hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid band {item!r}: LOW must be <= HIGH")
        out.append((name, lo_f, hi_f))
    return out


def _forward_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    try:
        return model(x, apply_rotation=False)
    except TypeError:
        return model(x)


def _forward_logits_features(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    attempts = (
        {"apply_rotation": False, "return_all": True},
        {"return_all": True},
    )
    for kw in attempts:
        try:
            out = model(x, **kw)
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                return out[0], out[1]
        except (TypeError, ValueError):
            pass
    logits = _forward_logits(model, x)
    try:
        feats = model(x, return_features=True)
    except TypeError as exc:
        raise RuntimeError(
            "The backbone must support return_all=True or return_features=True "
            "to save features for Section 5.7."
        ) from exc
    return logits, feats


class TTAModel(nn.Module):
    """Label-free weak-view logit averaging while preserving clean features."""

    def __init__(self, base: nn.Module, views: int):
        super().__init__()
        self.base = base
        self.views = max(0, int(views))
        try:
            import train_sgc2pda as sg
        except ImportError as exc:
            raise ImportError("TTA requires train_sgc2pda.py in the project directory.") from exc
        self._weak_aug = sg.weak_aug

    def _average_logits(self, x: torch.Tensor, clean_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        acc = clean_logits if clean_logits is not None else _forward_logits(self.base, x)
        n = 1
        for _ in range(self.views):
            acc = acc + _forward_logits(self.base, self._weak_aug(x))
            n += 1
        return acc / n

    def forward(self, x: torch.Tensor, **kwargs):
        if kwargs.get("return_features", False):
            return self.base(x, **kwargs)
        if kwargs.get("return_all", False):
            clean_logits, feats = _forward_logits_features(self.base, x)
            return self._average_logits(x, clean_logits), feats
        if kwargs.get("return_contrast", False):
            return self.base(x, **kwargs)
        return self._average_logits(x)


class BiasShiftModel(nn.Module):
    """Apply an externally saved class-logit bias when it was not baked into weights."""

    def __init__(self, base: nn.Module, delta: np.ndarray):
        super().__init__()
        self.base = base
        self.register_buffer("delta", torch.as_tensor(delta, dtype=torch.float32).view(1, -1))

    def forward(self, x: torch.Tensor, **kwargs):
        out = self.base(x, **kwargs)
        delta = self.delta.to(x.device)
        if kwargs.get("return_features", False):
            return out
        if kwargs.get("return_all", False):
            logits, feats = out[0], out[1]
            return logits - delta, feats
        if kwargs.get("return_contrast", False):
            logits, *rest = out
            return (logits - delta, *rest)
        return out - delta


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    collect_features: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    pred_all, label_all, snr_all, feat_all = [], [], [], []
    for batch in loader:
        if len(batch) < 3:
            raise ValueError("Dataset batches must contain (IQ, label, SNR).")
        x, y, snr = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        if collect_features:
            logits, feats = _forward_logits_features(model, x)
            feat_all.append(feats.detach().cpu().numpy())
        else:
            logits = _forward_logits(model, x)
        pred_all.append(logits.argmax(dim=1).detach().cpu().numpy())
        label_all.append(y.detach().cpu().numpy())
        snr_all.append(snr.detach().cpu().numpy())
    preds = np.concatenate(pred_all).astype(np.int64, copy=False)
    labels = np.concatenate(label_all).astype(np.int64, copy=False)
    snrs = np.concatenate(snr_all).astype(np.float32, copy=False)
    features = np.concatenate(feat_all).astype(np.float32, copy=False) if feat_all else None
    return preds, labels, snrs, features


def save_npz(path: str, preds, labels, snrs, features=None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "preds": np.asarray(preds, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int64),
        "snrs": np.asarray(snrs, dtype=np.float32),
    }
    if features is not None:
        payload["features"] = np.asarray(features, dtype=np.float32)
    np.savez_compressed(path, **payload)


def _metric_dict(labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    if labels.size == 0:
        return {
            "accuracy": float("nan"), "balanced_accuracy": float("nan"),
            "precision_macro": float("nan"), "recall_macro": float("nan"),
            "f1_macro": float("nan"), "kappa": float("nan"),
        }
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "kappa": float(cohen_kappa_score(labels, preds)),
    }


def build_result_block(
    preds: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    bands: Sequence[Tuple[str, float, float]],
) -> Dict:
    class_ids = list(range(U.NUM_CLASSES))
    p_cls, r_cls, f_cls, support = precision_recall_fscore_support(
        labels, preds, labels=class_ids, average=None, zero_division=0
    )
    cm_count = confusion_matrix(labels, preds, labels=class_ids)
    cm_norm = confusion_matrix(labels, preds, labels=class_ids, normalize="true")
    cm_norm = np.nan_to_num(cm_norm, nan=0.0)

    overall = _metric_dict(labels, preds)
    overall.update({
        "min_class_recall": float(np.min(r_cls)),
        "std_class_recall": float(np.std(r_cls)),
        "pair_recall": float(np.mean([r_cls[c] for pair in U.CONFUSION_PAIRS for c in pair])),
        "psk_pair_recall": float(np.mean([r_cls[1], r_cls[2]])),
        "qam_pair_recall": float(np.mean([r_cls[3], r_cls[4]])),
    })

    pair_metrics = {}
    for a, b in U.CONFUSION_PAIRS:
        denom_a = max(1, int(cm_count[a].sum()))
        denom_b = max(1, int(cm_count[b].sum()))
        key = f"{U.MODULATION_TYPES[a]}_vs_{U.MODULATION_TYPES[b]}"
        pair_metrics[key] = {
            "mean_recall": float((r_cls[a] + r_cls[b]) / 2.0),
            "a_to_b": float(cm_count[a, b] / denom_a),
            "b_to_a": float(cm_count[b, a] / denom_b),
            "bidirectional_confusion": float((cm_count[a, b] + cm_count[b, a]) / (denom_a + denom_b)),
        }

    snr_rows = []
    for s in sorted(np.unique(snrs).tolist()):
        mask = np.isclose(snrs, s)
        md = _metric_dict(labels[mask], preds[mask])
        snr_rows.append({"snr_db": float(s), "n": int(mask.sum()), **md})

    band_metrics = {}
    for name, lo, hi in bands:
        mask = (snrs >= lo) & (snrs <= hi)
        md = _metric_dict(labels[mask], preds[mask])
        band_metrics[name] = {"snr_min": lo, "snr_max": hi, "n": int(mask.sum()), **md}

    per_class = []
    for i, name in enumerate(U.MODULATION_TYPES):
        per_class.append({
            "class_id": i,
            "class_name": name,
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f_cls[i]),
            "support": int(support[i]),
        })

    return {
        "metrics": overall,
        "per_class": per_class,
        "per_class_recall": [float(v) for v in r_cls],
        "pair_metrics": pair_metrics,
        "snr_metrics": snr_rows,
        "snr_full": [row["snr_db"] for row in snr_rows],
        "snr": [row["accuracy"] for row in snr_rows],
        "band_metrics": band_metrics,
        "confusion_count": cm_count.tolist(),
        "confusion_normalized": cm_norm.tolist(),
        "n_samples": int(labels.size),
    }


def _load_srpda_json(args) -> Optional[Dict]:
    candidates = []
    if args.srpda_json:
        candidates.append(args.srpda_json)
    candidates.append(os.path.join(args.srpda_dir, f"{args.model_name}_{args.srpda_suffix}.json"))
    for path in candidates:
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def run_srpda(target_name: str, args, device: torch.device) -> nn.Module:
    stem = f"{args.model_name}_{args.srpda_suffix}_{target_name}"
    mode = args.srpda_eval_mode
    wants_raw = mode.startswith("raw")
    wants_tta = mode.endswith("tta") and not mode.endswith("notta")
    preferred = os.path.join(args.srpda_dir, stem + ("_raw.pth" if wants_raw else "_final.pth"))
    legacy = os.path.join(args.srpda_dir, stem + ".pth")
    weight_path = preferred if os.path.exists(preferred) else legacy
    if not os.path.exists(weight_path):
        raise FileNotFoundError(
            f"SR-PDA weight not found. Tried {preferred!r} and {legacy!r}."
        )
    if weight_path == legacy and wants_raw:
        warnings.warn(
            "Raw SR-PDA checkpoint is missing; the legacy checkpoint may contain label-based "
            "calibration. Re-run the patched train_sr_c2pda_merged.py for a strict UDA result.",
            stacklevel=2,
        )

    model = U.build_model(args.sig_size, device)
    U.load_state_flexible(weight_path, model, device)

    if not wants_raw:
        meta = _load_srpda_json(args)
        target_meta = (meta or {}).get("targets", {}).get(target_name, {})
        bias_baked = bool(target_meta.get("bias_baked", False))
        bias_path = os.path.join(args.srpda_dir, stem + "_cal_bias.npy")
        if (not bias_baked) and os.path.exists(bias_path):
            model = BiasShiftModel(model, np.load(bias_path)).to(device)
    if wants_tta and args.srpda_tta_views > 0:
        model = TTAModel(model, args.srpda_tta_views).to(device)
    return model


def eval_and_save(model, dataset, device, args, path: Optional[str]) -> Tuple[Dict, Optional[np.ndarray]]:
    preds, labels, snrs, feats = evaluate_model(
        model, dataset, device, args.eval_batch_size, args.num_workers,
        collect_features=bool(args.save_features),
    )
    if path:
        save_npz(path, preds, labels, snrs, feats)
    return build_result_block(preds, labels, snrs, args._bands), feats


def _write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(args, targets: Sequence[TargetSpec]) -> None:
    data = {}
    for method in ALL_METHODS:
        path = os.path.join(args.out_dir, f"{method}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data[method] = json.load(f)
    if not data:
        return

    tnames = [t.name for t in targets]
    overall_rows, metric_rows, class_rows, snr_rows = [], [], [], []
    for method in ALL_METHODS:
        if method not in data:
            continue
        display = data[method].get("display", B.METHOD_DISPLAY.get(method, method))
        paper_row = {"method": display}
        acc_values = []
        for target in tnames:
            block = data[method].get("targets", {}).get(target)
            if not block:
                continue
            metrics = block["metrics"]
            paper_row[target] = 100.0 * metrics["accuracy"]
            acc_values.append(metrics["accuracy"])
            base_row = {"method": method, "display": display, "target": target}
            metric_rows.append({**base_row, **metrics})
            for item in block.get("per_class", []):
                class_rows.append({**base_row, **item})
            for item in block.get("snr_metrics", []):
                snr_rows.append({**base_row, **item})
        if len(acc_values) == len(tnames):
            paper_row["average"] = 100.0 * float(np.mean(acc_values))
        overall_rows.append(paper_row)

    # Recovery is retained only in the paper-oriented overall table.
    row_map = {r["method"]: r for r in overall_rows}
    lower = row_map.get(B.METHOD_DISPLAY["source_only"])
    upper = row_map.get(B.METHOD_DISPLAY["supervised"])
    for row in overall_rows:
        row["recovery_percent"] = ""
        if lower and upper and "average" in row:
            denom = upper["average"] - lower["average"]
            if abs(denom) > 1e-12:
                row["recovery_percent"] = 100.0 * (row["average"] - lower["average"]) / denom

    _write_csv(
        os.path.join(args.out_dir, "table_5_2_overall.csv"),
        ["method", *tnames, "average", "recovery_percent"], overall_rows,
    )
    metric_fields = [
        "method", "display", "target", "accuracy", "balanced_accuracy",
        "precision_macro", "recall_macro", "f1_macro", "kappa",
        "min_class_recall", "std_class_recall", "pair_recall",
        "psk_pair_recall", "qam_pair_recall",
    ]
    _write_csv(os.path.join(args.out_dir, "overall_metrics_long.csv"), metric_fields, metric_rows)
    _write_csv(
        os.path.join(args.out_dir, "per_class_metrics_long.csv"),
        ["method", "display", "target", "class_id", "class_name", "precision", "recall", "f1", "support"],
        class_rows,
    )
    _write_csv(
        os.path.join(args.out_dir, "per_snr_metrics_long.csv"),
        ["method", "display", "target", "snr_db", "n", "accuracy", "balanced_accuracy",
         "precision_macro", "recall_macro", "f1_macro", "kappa"],
        snr_rows,
    )

    print("\nTable 5-2 Cross-domain accuracy (%)")
    header = f"{'Method':<16}" + "".join(f"{t:>13}" for t in tnames) + f"{'Average':>13}{'Recovery':>12}"
    print(header)
    for row in overall_rows:
        vals = "".join(f"{row.get(t, float('nan')):>13.2f}" for t in tnames)
        avg = row.get("average", float("nan"))
        rec = row.get("recovery_percent", "")
        rec_s = f"{rec:.1f}" if isinstance(rec, (float, int)) else ""
        print(f"{row['method']:<16}{vals}{avg:>13.2f}{rec_s:>12}")


def main(args) -> None:
    args._bands = parse_bands(args.snr_bands)
    unknown = [m for m in args.methods if m not in ALL_METHODS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Available: {ALL_METHODS}")

    U.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    targets = parse_targets(args.targets)
    npz_dir = os.path.join(args.out_dir, "npz")
    source_npz_dir = os.path.join(npz_dir, "source_by_method")
    os.makedirs(source_npz_dir, exist_ok=True)

    source_dataset = U.ChannelMatDataset(args.source_path)
    src_train, _, src_test = U.split_source(source_dataset, args.seed)
    source_model = U.build_model(args.sig_size, device)
    U.load_state_flexible(args.source_model, source_model, device)

    # A fixed source-model reference is kept as a fallback for older plotting code.
    src_preds, src_labels, src_snrs, src_feats = evaluate_model(
        source_model, src_test, device, args.eval_batch_size, args.num_workers, True
    )
    source_ref_path = os.path.join(npz_dir, "source_features.npz")
    save_npz(source_ref_path, src_preds, src_labels, src_snrs, src_feats)
    source_test_block = build_result_block(src_preds, src_labels, src_snrs, args._bands)
    print(f"[source_test] Acc={source_test_block['metrics']['accuracy']:.4f}")

    for method in args.methods:
        print("\n" + "#" * 78)
        print(f"# METHOD = {B.METHOD_DISPLAY.get(method, method)}")
        print("#" * 78)
        per_target = {}
        for target in targets:
            # Same random seed for every method on the same protocol.
            U.set_seed(args.seed)
            tgt_dataset = U.ChannelMatDataset(target.path)
            print(f"\n--- {method} on target [{target.name}] ---")
            if method == "sr_pda":
                model = run_srpda(target.name, args, device)
            else:
                model = B.METHOD_FN[method](source_model, src_train, tgt_dataset, args, device)

            target_npz = os.path.join(npz_dir, f"{method}_{target.name}.npz")
            block, _ = eval_and_save(model, tgt_dataset, device, args, target_npz)
            per_target[target.name] = block

            # A-distance should use the source representation of this adapted model,
            # not only the original source model representation.
            src_method_npz = os.path.join(source_npz_dir, f"source_{method}_{target.name}.npz")
            eval_and_save(model, src_test, device, args, src_method_npz)

            m = block["metrics"]
            print(
                f"Acc={m['accuracy']:.4f}  Macro-F1={m['f1_macro']:.4f}  "
                f"PairRec={m['pair_recall']:.4f}  MinRec={m['min_class_recall']:.4f}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        output = {
            "method": method,
            "display": B.METHOD_DISPLAY.get(method, method),
            "model_name": args.model_name,
            "source_path": args.source_path,
            "source_model": args.source_model,
            "seed": args.seed,
            "class_names": list(U.MODULATION_TYPES),
            "confusion_pairs": [list(x) for x in U.CONFUSION_PAIRS],
            "snr_bands": [{"name": n, "min": lo, "max": hi} for n, lo, hi in args._bands],
            "srpda_eval_mode": args.srpda_eval_mode if method == "sr_pda" else None,
            "source_test": source_test_block,
            "targets": per_target,
            "args": vars(args) | {"_bands": None},
        }
        json_path = os.path.join(args.out_dir, f"{method}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"[Saved] {json_path}")

    manifest = {
        "methods": args.methods,
        "targets": [{"name": t.name, "path": t.path} for t in targets],
        "npz_dir": npz_dir,
        "source_reference_npz": source_ref_path,
        "strict_uda_note": (
            "Use srpda_eval_mode=raw_tta or raw_notta for label-free SR-PDA. "
            "final_* modes may include oracle calibration and must be reported separately."
        ),
    }
    with open(os.path.join(args.out_dir, "comparison_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    summarize(args, targets)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source_path", default="dataset/modulation_dataset_AWGN.mat")
    p.add_argument("--source_model", default="weights/DualNCFA_Net_baseline_best.pth")
    p.add_argument("--model_name", default="DualNCFA_Net")
    p.add_argument("--targets", nargs="+", default=[
        "rayleigh:dataset/modulation_dataset_Rayleigh.mat",
        "rician:dataset/modulation_dataset_Rician.mat",
        "RayTracing:dataset/modulation_dataset_RayTracing.mat",
    ])
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--out_dir", default="results/cross_domain")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save_features", type=int, choices=[0, 1], default=1)
    p.add_argument("--snr_bands", nargs="*", default=["low:-20:-6", "mid:-4:4", "high:6:18"])

    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs_da", type=int, default=30)
    p.add_argument("--epochs_sup", type=int, default=5)
    p.add_argument("--lr_da", type=float, default=1e-4)
    p.add_argument("--lr_sup", type=float, default=5e-4)

    p.add_argument("--mmd_lambda", type=float, default=1.0)
    p.add_argument("--coral_lambda", type=float, default=8.0)
    p.add_argument("--dann_lambda", type=float, default=1.0)
    p.add_argument("--cdan_lambda", type=float, default=1.0)
    p.add_argument("--mcc_lambda", type=float, default=2.0)
    p.add_argument("--mcc_temp", type=float, default=2.5)
    p.add_argument("--shot_beta", type=float, default=0.5)
    p.add_argument("--pmspdmc_lambda", type=float, default=1.0)
    p.add_argument("--pmspdmc_delta", type=float, default=0.3)
    p.add_argument("--pmspdmc_con", type=float, default=1.0)
    p.add_argument("--pmspdmc_pl_beta", type=float, default=0.3)
    p.add_argument("--pmspdmc_pl_thr", type=float, default=0.9)
    p.add_argument("--afl_cont", type=float, default=1.0)
    p.add_argument("--afl_im", type=float, default=0.5)
    p.add_argument("--afl_adv", type=float, default=1.0)
    p.add_argument("--afl_st", type=float, default=1.0)
    p.add_argument("--afl_st_thr", type=float, default=0.9)

    p.add_argument("--srpda_dir", default="results/DualNCFA_Net_sr_c2pda_v3")
    p.add_argument("--srpda_suffix", default="sr_c2pda_v3")
    p.add_argument("--srpda_json", default="")
    p.add_argument(
        "--srpda_eval_mode",
        choices=["raw_notta", "raw_tta", "final_notta", "final_tta"],
        default="raw_tta",
        help="raw_* is the strict label-free UDA result; final_* may include oracle calibration.",
    )
    p.add_argument("--srpda_tta_views", type=int, default=16)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
