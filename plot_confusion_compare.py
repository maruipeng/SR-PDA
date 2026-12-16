# plot_confusion_compare.py  (v3, one figure per method/target/SNR band)
# ---------------------------------------------------------------------------
# Section 5.5. No red boxes and no multi-panel canvases.
# Every available comparison method is processed independently. The plotting
# style is delegated to viz_metrics.plot_confusion for consistency.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

import cd_utils as U
import da_baselines as B
from viz_metrics import plot_confusion, setup_plot_style

ALL_METHODS = [
    "source_only", "dan", "coral", "dann", "cdan", "mcc", "shot",
    "pmspdmc", "aflnet", "sr_pda", "supervised",
]
DEFAULT_BANDS = ["all", "low:-20:-6", "mid:-4:4", "high:6:18"]


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.+-]+", "_", text).strip("_")


def parse_band(spec: str) -> Tuple[str, Optional[float], Optional[float]]:
    if spec.lower() == "all":
        return "all", None, None
    parts = spec.split(":")
    if len(parts) == 2:  # e.g. -10dB:-10
        name, value = parts
        v = float(value)
        return name, v, v
    if len(parts) == 3:
        name, lo, hi = parts
        lo_f, hi_f = float(lo), float(hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid band {spec!r}")
        return name, lo_f, hi_f
    raise ValueError(f"Invalid band {spec!r}; use all, NAME:SNR, or NAME:LOW:HIGH")


def band_mask(snrs: np.ndarray, lo: Optional[float], hi: Optional[float]) -> np.ndarray:
    if lo is None:
        return np.ones(len(snrs), dtype=bool)
    if lo == hi:
        return np.isclose(snrs, lo)
    return (snrs >= lo) & (snrs <= hi)


def load_npz(npz_dir: str, method: str, target: str):
    path = os.path.join(npz_dir, f"{method}_{target}.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as data:
        return (
            np.asarray(data["preds"], dtype=np.int64),
            np.asarray(data["labels"], dtype=np.int64),
            np.asarray(data["snrs"], dtype=np.float32),
        )


def _write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metrics_for_subset(labels: np.ndarray, preds: np.ndarray):
    ids = list(range(U.NUM_CLASSES))
    p, r, f1, support = precision_recall_fscore_support(
        labels, preds, labels=ids, average=None, zero_division=0
    )
    cm_count = confusion_matrix(labels, preds, labels=ids)
    cm_norm = confusion_matrix(labels, preds, labels=ids, normalize="true")
    cm_norm = np.nan_to_num(cm_norm, nan=0.0)
    macro_f1 = float(np.mean(f1))
    summary = {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": macro_f1,
        "min_class_recall": float(np.min(r)),
        "pair_recall": float(np.mean([r[c] for pair in U.CONFUSION_PAIRS for c in pair])),
        "psk_pair_recall": float(np.mean([r[1], r[2]])),
        "qam_pair_recall": float(np.mean([r[3], r[4]])),
    }
    pair_confusions = {}
    for a, b in U.CONFUSION_PAIRS:
        denom = max(1, int(cm_count[a].sum() + cm_count[b].sum()))
        pair_confusions[f"{U.MODULATION_TYPES[a]}_{U.MODULATION_TYPES[b]}_confusion"] = float(
            (cm_count[a, b] + cm_count[b, a]) / denom
        )
    summary.update(pair_confusions)
    return p, r, f1, support, cm_count, cm_norm, summary


def main(args) -> None:
    setup_plot_style()
    bands = [parse_band(x) for x in args.bands]
    fig_root = os.path.join(args.out_dir, "confusion")
    os.makedirs(fig_root, exist_ok=True)

    summary_rows: List[Dict] = []
    class_rows: List[Dict] = []
    matrix_rows: List[Dict] = []

    for target in args.targets:
        for method in args.methods:
            loaded = load_npz(args.npz_dir, method, target)
            if loaded is None:
                print(f"[WARN] Missing NPZ: {method}_{target}.npz")
                continue
            preds, labels, snrs = loaded
            display = B.METHOD_DISPLAY.get(method, method)
            for band_name, lo, hi in bands:
                mask = band_mask(snrs, lo, hi)
                if int(mask.sum()) == 0:
                    print(f"[WARN] No samples: {method}/{target}/{band_name}")
                    continue
                y, p = labels[mask], preds[mask]
                title = f"{display} on {target} ({band_name})"
                target_dir = os.path.join(fig_root, safe_name(target))
                out = os.path.join(
                    target_dir,
                    f"cm_{safe_name(method)}_{safe_name(target)}_{safe_name(band_name)}.png",
                )
                # One independent figure; plot_confusion also writes a same-name PDF.
                plot_confusion(y, p, title, out, class_names=U.MODULATION_TYPES, normalize="true")
                print(f"[Saved] {out} (+ .pdf)")

                pr, rc, f1, support, cm_count, cm_norm, summary = metrics_for_subset(y, p)
                common = {
                    "method": method,
                    "display": display,
                    "target": target,
                    "band": band_name,
                    "snr_min": "" if lo is None else lo,
                    "snr_max": "" if hi is None else hi,
                    "n": int(mask.sum()),
                }
                summary_rows.append({**common, **summary})
                for cid, cname in enumerate(U.MODULATION_TYPES):
                    class_rows.append({
                        **common,
                        "class_id": cid,
                        "class_name": cname,
                        "precision": float(pr[cid]),
                        "recall": float(rc[cid]),
                        "f1": float(f1[cid]),
                        "support": int(support[cid]),
                    })
                    for pred_id, pred_name in enumerate(U.MODULATION_TYPES):
                        matrix_rows.append({
                            **common,
                            "true_id": cid,
                            "true_class": cname,
                            "pred_id": pred_id,
                            "pred_class": pred_name,
                            "count": int(cm_count[cid, pred_id]),
                            "normalized": float(cm_norm[cid, pred_id]),
                        })

    _write_csv(
        os.path.join(args.out_dir, "confusion_summary_metrics.csv"),
        [
            "method", "display", "target", "band", "snr_min", "snr_max", "n",
            "accuracy", "balanced_accuracy", "macro_f1", "min_class_recall",
            "pair_recall", "psk_pair_recall", "qam_pair_recall",
            "QPSK_8PSK_confusion", "16QAM_64QAM_confusion",
        ],
        summary_rows,
    )
    _write_csv(
        os.path.join(args.out_dir, "per_class_metrics_by_band.csv"),
        [
            "method", "display", "target", "band", "snr_min", "snr_max", "n",
            "class_id", "class_name", "precision", "recall", "f1", "support",
        ],
        class_rows,
    )
    _write_csv(
        os.path.join(args.out_dir, "confusion_matrix_long.csv"),
        [
            "method", "display", "target", "band", "snr_min", "snr_max", "n",
            "true_id", "true_class", "pred_id", "pred_class", "count", "normalized",
        ],
        matrix_rows,
    )

    # Paper-friendly per-target wide recall tables for the all-SNR condition.
    for target in args.targets:
        rows = [r for r in class_rows if r["target"] == target and r["band"] == "all"]
        if not rows:
            continue
        by_key = {(r["method"], r["class_name"]): r["recall"] for r in rows}
        path = os.path.join(args.out_dir, f"table_5_3_recall_{safe_name(target)}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            available = [m for m in args.methods if any(k[0] == m for k in by_key)]
            writer.writerow(["Class", *[B.METHOD_DISPLAY.get(m, m) for m in available]])
            for cname in U.MODULATION_TYPES:
                writer.writerow([cname, *[100.0 * by_key.get((m, cname), float("nan")) for m in available]])
        print(f"[Saved] {path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--npz_dir", default="results/cross_domain/npz")
    p.add_argument("--out_dir", default="results/cross_domain/figs")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--targets", nargs="+", default=["rayleigh", "rician", "RayTracing"])
    p.add_argument(
        "--bands", nargs="+", default=DEFAULT_BANDS,
        help="all, NAME:SNR, or NAME:LOW:HIGH; every band is saved as an independent figure.",
    )
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
