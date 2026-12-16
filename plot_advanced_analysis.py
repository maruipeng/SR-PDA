# plot_advanced_analysis.py
# -----------------------------------------------------------------------------
# Advanced scientific visualizations for Chapter 5 of cross-domain AMC.
#
# The script consumes the NPZ files produced by the patched run_compare.py and
# creates one independent PNG/PDF file for every figure (no subplot grids):
#
#   A. Class-SNR performance landscape
#   B. Adaptation-gain / negative-transfer landscape versus Source-only
#   C. Class-conditional prototype transport field (source -> target)
#   D. Prototype-topology distortion matrix
#   E. Confusion-pair signed-margin ridgeline
#   F. Confidence risk-coverage curve and quantitative calibration metrics
#
# All numerical data behind the figures are saved as CSV. Target labels are used
# only for post-hoc evaluation/visualization and are never used during UDA training.
# -----------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import gaussian_kde, spearmanr
except Exception:  # pragma: no cover - fallback for minimal environments
    gaussian_kde = None
    spearmanr = None

try:
    import cd_utils as U
    CLASS_NAMES = list(U.MODULATION_TYPES)
    CONFUSION_PAIRS = list(getattr(U, "CONFUSION_PAIRS", ((1, 2), (3, 4))))
except Exception:
    CLASS_NAMES = [
        "BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4",
        "GFSK", "CPFSK", "B-FM", "DSB-AM", "SSB-AM",
    ]
    CONFUSION_PAIRS = [(1, 2), (3, 4)]

try:
    import da_baselines as B
    METHOD_DISPLAY = dict(B.METHOD_DISPLAY)
except Exception:
    METHOD_DISPLAY = {
        "source_only": "Source-only", "dan": "DAN", "coral": "Deep CORAL",
        "dann": "DANN", "cdan": "CDAN", "mcc": "MCC", "shot": "SHOT",
        "pmspdmc": "PMSPDMC", "aflnet": "AFLNet", "sr_pda": "SR-PDA",
        "supervised": "Supervised",
    }

try:
    from viz_metrics import _save_fig, setup_plot_style
except Exception:
    def setup_plot_style(font_family="Times New Roman", base_size=13):
        plt.rcParams.update({
            "font.family": "serif", "font.size": base_size,
            "axes.titlesize": base_size + 1, "axes.labelsize": base_size + 1,
            "xtick.labelsize": base_size - 1, "ytick.labelsize": base_size - 1,
            "legend.fontsize": base_size - 2, "axes.linewidth": 1.2,
            "lines.linewidth": 1.8, "savefig.dpi": 600,
            "axes.unicode_minus": False,
        })

    def _save_fig(fig, save_path, also_pdf=True):
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=600, bbox_inches="tight", pad_inches=0.04)
        if also_pdf:
            fig.savefig(os.path.splitext(save_path)[0] + ".pdf",
                        bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


ALL_METHODS = [
    "source_only", "dan", "coral", "dann", "cdan", "mcc", "shot",
    "pmspdmc", "aflnet", "sr_pda", "supervised",
]
ALL_PLOTS = ["performance", "gain", "transport", "topology", "margin", "risk"]


@dataclass
class NPZData:
    path: str
    preds: np.ndarray
    labels: np.ndarray
    snrs: np.ndarray
    features: Optional[np.ndarray] = None
    logits: Optional[np.ndarray] = None
    probs: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    entropy: Optional[np.ndarray] = None


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.+-]+", "_", str(text)).strip("_")


def display_name(method: str) -> str:
    return METHOD_DISPLAY.get(method, method)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def entropy_np(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return (-np.sum(p * np.log(p), axis=1)).astype(np.float32)


def load_npz(path: str, require_features: bool = False) -> Optional[NPZData]:
    if not path or not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as d:
        required = ["preds", "labels", "snrs"]
        missing = [k for k in required if k not in d]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        preds = np.asarray(d["preds"], dtype=np.int64).reshape(-1)
        labels = np.asarray(d["labels"], dtype=np.int64).reshape(-1)
        snrs = np.asarray(d["snrs"], dtype=np.float32).reshape(-1)
        features = np.asarray(d["features"], dtype=np.float32) if "features" in d else None
        logits = np.asarray(d["logits"], dtype=np.float32) if "logits" in d else None
        probs = np.asarray(d["probs"], dtype=np.float32) if "probs" in d else None
        confidence = np.asarray(d["confidence"], dtype=np.float32).reshape(-1) \
            if "confidence" in d else None
        entropy = np.asarray(d["entropy"], dtype=np.float32).reshape(-1) \
            if "entropy" in d else None

    n = len(labels)
    if len(preds) != n or len(snrs) != n:
        raise ValueError(f"Misaligned arrays in {path}")
    if features is not None:
        features = features.reshape(n, -1)
    if logits is not None:
        logits = logits.reshape(n, -1)
    if probs is None and logits is not None:
        probs = softmax_np(logits)
    if probs is not None:
        probs = probs.reshape(n, -1)
        if confidence is None:
            confidence = probs.max(axis=1).astype(np.float32)
        if entropy is None:
            entropy = entropy_np(probs)
    if require_features and features is None:
        raise KeyError(
            f"{path} has no features. Re-run run_compare.py with --save_features 1."
        )
    return NPZData(path, preds, labels, snrs, features, logits, probs, confidence, entropy)


def target_npz_path(npz_dir: str, method: str, target: str) -> str:
    return os.path.join(npz_dir, f"{method}_{target}.npz")


def source_npz_path(npz_dir: str, method: str, target: str, fallback: str = "") -> str:
    candidates = [
        os.path.join(npz_dir, "source_by_method", f"source_{method}_{target}.npz"),
        fallback,
        os.path.join(npz_dir, "source_features.npz"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


def write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[Mapping]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_matrix_csv(path: str, matrix: np.ndarray, row_names: Sequence[str], col_names: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([""] + list(col_names))
        for name, row in zip(row_names, matrix):
            writer.writerow([name] + ["" if not np.isfinite(v) else float(v) for v in row])


def class_snr_matrix(data: NPZData) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    snr_values = np.asarray(sorted(np.unique(data.snrs).tolist()), dtype=np.float32)
    n_cls = len(CLASS_NAMES)
    acc = np.full((n_cls, len(snr_values)), np.nan, dtype=np.float64)
    count = np.zeros_like(acc, dtype=np.int64)
    for ci in range(n_cls):
        for si, snr in enumerate(snr_values):
            mask = (data.labels == ci) & np.isclose(data.snrs, snr)
            count[ci, si] = int(mask.sum())
            if mask.any():
                acc[ci, si] = float(np.mean(data.preds[mask] == data.labels[mask]))
    return snr_values, acc, count


def _heatmap_axes(ax, matrix: np.ndarray, snrs: np.ndarray, title: str,
                  cmap: str, vmin: float, vmax: float, colorbar_label: str,
                  center: Optional[float] = None) -> None:
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax) if center is not None else None
    im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap,
                   vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
    ax.set_xticks(range(len(snrs)))
    ax.set_xticklabels([f"{int(x):d}" if float(x).is_integer() else f"{x:g}" for x in snrs],
                       rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Modulation Type")
    ax.set_title(title)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label(colorbar_label)


def plot_performance_landscape(method: str, target: str, data: NPZData,
                               out_root: str, annotate: bool) -> List[Dict]:
    snrs, acc, count = class_snr_matrix(data)
    out_dir = ensure_dir(os.path.join(out_root, "performance_landscape", safe_name(target)))
    stem = f"performance_{safe_name(method)}_{safe_name(target)}"
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    _heatmap_axes(
        ax, acc, snrs,
        f"Class-SNR Performance Landscape: {display_name(method)} on {target}",
        cmap="Blues", vmin=0.0, vmax=1.0, colorbar_label="Accuracy",
    )
    if annotate:
        for i in range(acc.shape[0]):
            for j in range(acc.shape[1]):
                if np.isfinite(acc[i, j]):
                    ax.text(j, i, f"{100 * acc[i, j]:.0f}", ha="center", va="center",
                            fontsize=5.8, color="white" if acc[i, j] > 0.58 else "black")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)

    rows = []
    for ci, cls in enumerate(CLASS_NAMES):
        for si, snr in enumerate(snrs):
            rows.append({
                "method": method, "display": display_name(method), "target": target,
                "class_id": ci, "class_name": cls, "snr_db": float(snr),
                "accuracy": float(acc[ci, si]) if np.isfinite(acc[ci, si]) else "",
                "support": int(count[ci, si]),
            })
    write_csv(
        os.path.join(out_dir, stem + ".csv"),
        ["method", "display", "target", "class_id", "class_name", "snr_db", "accuracy", "support"],
        rows,
    )
    print(f"[Saved] {fig_path} (+ .pdf/.csv)")
    return rows


def _reindex_matrix(matrix: np.ndarray, src_snrs: np.ndarray, dst_snrs: np.ndarray) -> np.ndarray:
    out = np.full((matrix.shape[0], len(dst_snrs)), np.nan, dtype=np.float64)
    for j, value in enumerate(dst_snrs):
        hit = np.flatnonzero(np.isclose(src_snrs, value))
        if len(hit):
            out[:, j] = matrix[:, int(hit[0])]
    return out


def plot_gain_landscape(method: str, target: str, data: NPZData, reference: NPZData,
                        reference_method: str, out_root: str, annotate: bool) -> Dict:
    snr_m, acc_m, count_m = class_snr_matrix(data)
    snr_r, acc_r, _ = class_snr_matrix(reference)
    all_snrs = np.asarray(sorted(set(snr_m.tolist()) | set(snr_r.tolist())), dtype=np.float32)
    acc_m = _reindex_matrix(acc_m, snr_m, all_snrs)
    acc_r = _reindex_matrix(acc_r, snr_r, all_snrs)
    gain_pp = 100.0 * (acc_m - acc_r)
    finite = np.isfinite(gain_pp)
    max_abs = float(np.nanmax(np.abs(gain_pp))) if finite.any() else 1.0
    bound = max(5.0, math.ceil(max_abs / 5.0) * 5.0)

    out_dir = ensure_dir(os.path.join(out_root, "adaptation_gain_landscape", safe_name(target)))
    stem = f"gain_{safe_name(method)}_vs_{safe_name(reference_method)}_{safe_name(target)}"
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    _heatmap_axes(
        ax, gain_pp, all_snrs,
        f"Adaptation-Gain Landscape: {display_name(method)} vs {display_name(reference_method)} on {target}",
        cmap="RdBu_r", vmin=-bound, vmax=bound,
        colorbar_label="Accuracy Gain (percentage points)", center=0.0,
    )
    if annotate:
        for i in range(gain_pp.shape[0]):
            for j in range(gain_pp.shape[1]):
                if np.isfinite(gain_pp[i, j]):
                    ax.text(j, i, f"{gain_pp[i, j]:+.0f}", ha="center", va="center",
                            fontsize=5.8, color="white" if abs(gain_pp[i, j]) > 0.55 * bound else "black")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)

    rows = []
    for ci, cls in enumerate(CLASS_NAMES):
        for si, snr in enumerate(all_snrs):
            rows.append({
                "method": method, "display": display_name(method), "reference_method": reference_method,
                "target": target, "class_id": ci, "class_name": cls, "snr_db": float(snr),
                "gain_pp": float(gain_pp[ci, si]) if np.isfinite(gain_pp[ci, si]) else "",
                "method_accuracy": float(acc_m[ci, si]) if np.isfinite(acc_m[ci, si]) else "",
                "reference_accuracy": float(acc_r[ci, si]) if np.isfinite(acc_r[ci, si]) else "",
                "support": int(count_m[ci, np.flatnonzero(np.isclose(snr_m, snr))[0]])
                if np.any(np.isclose(snr_m, snr)) else 0,
            })
    write_csv(
        os.path.join(out_dir, stem + ".csv"),
        ["method", "display", "reference_method", "target", "class_id", "class_name",
         "snr_db", "gain_pp", "method_accuracy", "reference_accuracy", "support"],
        rows,
    )
    negative_ratio = float(np.mean(gain_pp[finite] < 0.0)) if finite.any() else float("nan")
    summary = {
        "plot": "gain", "method": method, "display": display_name(method), "target": target,
        "reference_method": reference_method,
        "mean_gain_pp": float(np.nanmean(gain_pp)) if finite.any() else float("nan"),
        "median_gain_pp": float(np.nanmedian(gain_pp)) if finite.any() else float("nan"),
        "negative_transfer_cell_ratio": negative_ratio,
        "best_cell_gain_pp": float(np.nanmax(gain_pp)) if finite.any() else float("nan"),
        "worst_cell_gain_pp": float(np.nanmin(gain_pp)) if finite.any() else float("nan"),
        "figure": fig_path,
    }
    print(f"[Saved] {fig_path} (+ .pdf/.csv)")
    return summary


def stratified_sample_indices(labels: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    n = len(labels)
    if n <= max_samples:
        return np.arange(n, dtype=np.int64)
    rng = np.random.RandomState(seed)
    classes = np.unique(labels)
    quota = max(1, max_samples // max(1, len(classes)))
    chosen: List[int] = []
    remaining: List[int] = []
    for cls in classes:
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        chosen.extend(idx[:quota].tolist())
        remaining.extend(idx[quota:].tolist())
    if len(chosen) < max_samples and remaining:
        rem = np.asarray(remaining, dtype=np.int64)
        rng.shuffle(rem)
        chosen.extend(rem[:max_samples - len(chosen)].tolist())
    chosen = chosen[:max_samples]
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=np.int64)


def class_centroids(features: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_cls = len(CLASS_NAMES)
    centroids = np.full((n_cls, features.shape[1]), np.nan, dtype=np.float64)
    counts = np.zeros(n_cls, dtype=np.int64)
    for cls in range(n_cls):
        mask = labels == cls
        counts[cls] = int(mask.sum())
        if mask.any():
            centroids[cls] = np.mean(features[mask], axis=0)
    return centroids, counts


def l2_normalize(x: np.ndarray, axis: int = 1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(matrix, k=1)
    values = matrix[idx]
    return values[np.isfinite(values)]


def topology_metrics(source_centroids: np.ndarray, target_centroids: np.ndarray) -> Dict[str, float]:
    valid = np.all(np.isfinite(source_centroids), axis=1) & np.all(np.isfinite(target_centroids), axis=1)
    if valid.sum() < 3:
        return {
            "topology_spearman": float("nan"), "topology_pearson": float("nan"),
            "topology_mean_abs_distortion": float("nan"),
            "mean_centroid_cosine_distance": float("nan"),
        }
    s = l2_normalize(source_centroids[valid])
    t = l2_normalize(target_centroids[valid])
    sim_s, sim_t = s @ s.T, t @ t.T
    vs, vt = upper_triangle_values(sim_s), upper_triangle_values(sim_t)
    pearson = float(np.corrcoef(vs, vt)[0, 1]) if len(vs) > 1 else float("nan")
    if spearmanr is not None and len(vs) > 1:
        sp = float(spearmanr(vs, vt).statistic)
    else:
        sp = float("nan")
    own_shift = 1.0 - np.sum(s * t, axis=1)
    return {
        "topology_spearman": sp,
        "topology_pearson": pearson,
        "topology_mean_abs_distortion": float(np.mean(np.abs(sim_t - sim_s))),
        "mean_centroid_cosine_distance": float(np.mean(own_shift)),
    }


def plot_prototype_transport(method: str, target: str, source: NPZData, target_data: NPZData,
                             out_root: str, max_samples: int, seed: int) -> Dict:
    if source.features is None or target_data.features is None:
        raise KeyError("Prototype transport requires features in source and target NPZ files.")
    s_idx = stratified_sample_indices(source.labels, max_samples, seed)
    t_idx = stratified_sample_indices(target_data.labels, max_samples, seed + 1)
    sf, sl = source.features[s_idx], source.labels[s_idx]
    tf, tl = target_data.features[t_idx], target_data.labels[t_idx]

    pooled = np.concatenate([sf, tf], axis=0)
    scaler = StandardScaler().fit(pooled)
    pooled_z = scaler.transform(pooled)
    pca = PCA(n_components=2, random_state=seed).fit(pooled_z)
    sf_2 = pca.transform(scaler.transform(sf))
    tf_2 = pca.transform(scaler.transform(tf))
    cs_2, ns = class_centroids(sf_2, sl)
    ct_2, nt = class_centroids(tf_2, tl)

    # Quantitative topology is computed before 2-D projection.
    cs_raw, _ = class_centroids(scaler.transform(sf), sl)
    ct_raw, _ = class_centroids(scaler.transform(tf), tl)
    topo = topology_metrics(cs_raw, ct_raw)

    out_dir = ensure_dir(os.path.join(out_root, "prototype_transport", safe_name(target)))
    stem = f"prototype_transport_{safe_name(method)}_{safe_name(target)}"
    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    cmap = plt.get_cmap("tab20", len(CLASS_NAMES))
    rows = []
    shifts = []
    for cls, name in enumerate(CLASS_NAMES):
        if not (np.all(np.isfinite(cs_2[cls])) and np.all(np.isfinite(ct_2[cls]))):
            continue
        color = cmap(cls)
        dx, dy = ct_2[cls] - cs_2[cls]
        shift = float(np.hypot(dx, dy))
        shifts.append(shift)
        ax.annotate(
            "", xy=ct_2[cls], xytext=cs_2[cls],
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.55, alpha=0.82,
                            shrinkA=5, shrinkB=5),
        )
        ax.scatter(cs_2[cls, 0], cs_2[cls, 1], marker="s", s=64,
                   facecolors="white", edgecolors=[color], linewidths=1.55, zorder=3)
        ax.scatter(ct_2[cls, 0], ct_2[cls, 1], marker="o", s=64,
                   color=[color], edgecolors="white", linewidths=0.7, zorder=4)
        center_2d = np.nanmean(ct_2, axis=0)
        radial = ct_2[cls] - center_2d
        radial_norm = max(float(np.linalg.norm(radial)), 1e-12)
        offset = 5.0 * radial / radial_norm
        ax.annotate(
            name, xy=ct_2[cls], xytext=(float(offset[0]), float(offset[1])),
            textcoords="offset points", fontsize=8.2, va="center",
            ha="left" if offset[0] >= 0 else "right",
        )
        rows.append({
            "method": method, "display": display_name(method), "target": target,
            "class_id": cls, "class_name": name,
            "source_pc1": float(cs_2[cls, 0]), "source_pc2": float(cs_2[cls, 1]),
            "target_pc1": float(ct_2[cls, 0]), "target_pc2": float(ct_2[cls, 1]),
            "projected_shift": shift, "source_count": int(ns[cls]), "target_count": int(nt[cls]),
        })
    ax.axhline(0.0, color="0.88", lw=0.7, zorder=0)
    ax.axvline(0.0, color="0.88", lw=0.7, zorder=0)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel(f"PCA Dimension 1 ({100 * pca.explained_variance_ratio_[0]:.1f}% variance)")
    ax.set_ylabel(f"PCA Dimension 2 ({100 * pca.explained_variance_ratio_[1]:.1f}% variance)")
    ax.set_title(f"Class-Conditional Prototype Transport: {display_name(method)} on {target}")
    legend = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor="0.25", markersize=7, label="Source prototype"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.35",
               markeredgecolor="white", markersize=7, label="Target prototype"),
        Line2D([0], [0], color="0.35", marker=">", markersize=5,
               label="Domain-induced transport"),
    ]
    ax.legend(handles=legend, loc="best", frameon=True, framealpha=0.92, edgecolor="0.8")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)
    write_csv(
        os.path.join(out_dir, stem + ".csv"),
        ["method", "display", "target", "class_id", "class_name", "source_pc1", "source_pc2",
         "target_pc1", "target_pc2", "projected_shift", "source_count", "target_count"],
        rows,
    )
    result = {
        "plot": "transport", "method": method, "display": display_name(method), "target": target,
        "mean_projected_shift": float(np.mean(shifts)) if shifts else float("nan"),
        "max_projected_shift": float(np.max(shifts)) if shifts else float("nan"),
        "pca_explained_variance_2d": float(np.sum(pca.explained_variance_ratio_)),
        **topo,
        "figure": fig_path,
    }
    print(f"[Saved] {fig_path} (+ .pdf/.csv)")
    return result


def plot_topology_distortion(method: str, target: str, source: NPZData, target_data: NPZData,
                             out_root: str) -> Dict:
    if source.features is None or target_data.features is None:
        raise KeyError("Topology distortion requires features in source and target NPZ files.")
    scaler = StandardScaler().fit(np.concatenate([source.features, target_data.features], axis=0))
    sf = scaler.transform(source.features)
    tf = scaler.transform(target_data.features)
    cs, _ = class_centroids(sf, source.labels)
    ct, _ = class_centroids(tf, target_data.labels)
    valid = np.all(np.isfinite(cs), axis=1) & np.all(np.isfinite(ct), axis=1)
    cs_n, ct_n = np.full_like(cs, np.nan), np.full_like(ct, np.nan)
    cs_n[valid] = l2_normalize(cs[valid])
    ct_n[valid] = l2_normalize(ct[valid])
    sim_s = cs_n @ cs_n.T
    sim_t = ct_n @ ct_n.T
    delta = sim_t - sim_s
    finite = np.isfinite(delta)
    max_abs = float(np.nanmax(np.abs(delta))) if finite.any() else 1.0
    bound = max(0.05, math.ceil(max_abs / 0.05) * 0.05)

    out_dir = ensure_dir(os.path.join(out_root, "prototype_topology", safe_name(target)))
    stem = f"topology_delta_{safe_name(method)}_{safe_name(target)}"
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    im = ax.imshow(delta, cmap="RdBu_r", norm=norm, interpolation="nearest")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=90)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Modulation Type")
    ax.set_ylabel("Modulation Type")
    ax.set_title(f"Prototype-Topology Distortion: {display_name(method)} on {target}")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$\Delta$ Cosine Similarity (Target - Source)")
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)
    write_matrix_csv(os.path.join(out_dir, stem + ".csv"), delta, CLASS_NAMES, CLASS_NAMES)
    write_matrix_csv(os.path.join(out_dir, stem + "_source_similarity.csv"), sim_s, CLASS_NAMES, CLASS_NAMES)
    write_matrix_csv(os.path.join(out_dir, stem + "_target_similarity.csv"), sim_t, CLASS_NAMES, CLASS_NAMES)

    metrics = topology_metrics(cs, ct)
    for a, b in CONFUSION_PAIRS:
        metrics[f"distortion_{safe_name(CLASS_NAMES[a])}_{safe_name(CLASS_NAMES[b])}"] = \
            float(abs(delta[a, b])) if np.isfinite(delta[a, b]) else float("nan")
    result = {
        "plot": "topology", "method": method, "display": display_name(method), "target": target,
        **metrics, "figure": fig_path,
    }
    print(f"[Saved] {fig_path} (+ .pdf/three CSV matrices)")
    return result


def _pair_coordinate(source: NPZData, target: NPZData, a: int, b: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if source.features is None or target.features is None:
        raise KeyError("Margin analysis requires features.")
    # Normalize feature vectors to make the axis measure comparable across methods.
    sf = l2_normalize(source.features.astype(np.float64))
    tf = l2_normalize(target.features.astype(np.float64))
    if not np.any(source.labels == a) or not np.any(source.labels == b):
        raise ValueError(f"Source NPZ lacks classes {a}/{b}")
    pa = l2_normalize(np.mean(sf[source.labels == a], axis=0, keepdims=True))[0]
    pb = l2_normalize(np.mean(sf[source.labels == b], axis=0, keepdims=True))[0]
    axis = pb - pa
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    midpoint = 0.5 * (pa + pb)
    src_pair = (source.labels == a) | (source.labels == b)
    tgt_pair = (target.labels == a) | (target.labels == b)
    src_coord = (sf[src_pair] - midpoint) @ axis
    scale = float(np.std(src_coord))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    coord = ((tf[tgt_pair] - midpoint) @ axis) / scale
    labels = target.labels[tgt_pair]
    preds = target.preds[tgt_pair]
    return coord.astype(np.float64), labels, preds


def _kde_density(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 3 or np.std(values) < 1e-8:
        hist, edges = np.histogram(values, bins=min(20, max(5, len(values))), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return np.interp(grid, centers, hist, left=0.0, right=0.0)
    if gaussian_kde is not None:
        try:
            return gaussian_kde(values)(grid)
        except Exception:
            pass
    hist, edges = np.histogram(values, bins=35, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return np.interp(grid, centers, hist, left=0.0, right=0.0)


def margin_metrics(coord: np.ndarray, labels: np.ndarray, preds: np.ndarray,
                   a: int, b: int, grid: np.ndarray) -> Dict[str, float]:
    xa, xb = coord[labels == a], coord[labels == b]
    if len(xa) == 0 or len(xb) == 0:
        return {k: float("nan") for k in [
            "mean_a", "mean_b", "d_prime", "overlap_coefficient",
            "wrong_side_rate", "pair_accuracy",
        ]}
    mu_a, mu_b = float(np.mean(xa)), float(np.mean(xb))
    va, vb = float(np.var(xa)), float(np.var(xb))
    dprime = abs(mu_b - mu_a) / max(math.sqrt(0.5 * (va + vb)), 1e-12)
    da, db = _kde_density(xa, grid), _kde_density(xb, grid)
    overlap = float(np.trapezoid(np.minimum(da, db), grid))
    wrong_side = 0.5 * (float(np.mean(xa > 0.0)) + float(np.mean(xb < 0.0)))
    pair_acc = float(np.mean(preds == labels))
    return {
        "mean_a": mu_a, "mean_b": mu_b, "std_a": float(np.std(xa)), "std_b": float(np.std(xb)),
        "d_prime": float(dprime), "overlap_coefficient": overlap,
        "wrong_side_rate": wrong_side, "pair_accuracy": pair_acc,
        "n_a": int(len(xa)), "n_b": int(len(xb)),
    }


def plot_margin_ridgeline(target: str, methods: Sequence[str], npz_dir: str,
                          source_fallback: str, out_root: str, pair: Tuple[int, int]) -> List[Dict]:
    a, b = pair
    records = []
    all_values = []
    for method in methods:
        target_data = load_npz(target_npz_path(npz_dir, method, target), require_features=True)
        source_path = source_npz_path(npz_dir, method, target, source_fallback)
        source = load_npz(source_path, require_features=True)
        if target_data is None or source is None:
            continue
        try:
            coord, labels, preds = _pair_coordinate(source, target_data, a, b)
        except (ValueError, KeyError) as exc:
            warnings.warn(f"Skip margin {method}/{target}/{a}-{b}: {exc}")
            continue
        xa, xb = coord[labels == a], coord[labels == b]
        if len(xa) < 3 or len(xb) < 3:
            continue
        records.append((method, coord, labels, preds))
        all_values.extend(coord[np.isfinite(coord)].tolist())
    if not records:
        return []

    qlo, qhi = np.quantile(all_values, [0.005, 0.995])
    pad = max(0.5, 0.08 * (qhi - qlo))
    grid = np.linspace(float(qlo - pad), float(qhi + pad), 500)
    color_a = plt.get_cmap("tab20", len(CLASS_NAMES))(a)
    color_b = plt.get_cmap("tab20", len(CLASS_NAMES))(b)

    out_dir = ensure_dir(os.path.join(out_root, "confusion_pair_margin", safe_name(target)))
    pair_name = f"{safe_name(CLASS_NAMES[a])}_vs_{safe_name(CLASS_NAMES[b])}"
    stem = f"margin_ridgeline_{safe_name(target)}_{pair_name}"
    fig_h = max(4.6, 0.68 * len(records) + 1.8)
    fig, ax = plt.subplots(figsize=(9.0, fig_h))
    rows = []
    for row_idx, (method, coord, labels, preds) in enumerate(records):
        baseline = float(len(records) - 1 - row_idx)
        xa, xb = coord[labels == a], coord[labels == b]
        da, db = _kde_density(xa, grid), _kde_density(xb, grid)
        max_density = max(float(np.max(da)), float(np.max(db)), 1e-12)
        da, db = 0.36 * da / max_density, 0.36 * db / max_density
        ax.fill_between(grid, baseline, baseline + da, color=color_a, alpha=0.48, linewidth=0)
        ax.plot(grid, baseline + da, color=color_a, lw=1.3)
        ax.fill_between(grid, baseline, baseline - db, color=color_b, alpha=0.48, linewidth=0)
        ax.plot(grid, baseline - db, color=color_b, lw=1.3)
        ax.hlines(baseline, grid[0], grid[-1], color="0.82", lw=0.65, zorder=0)
        metrics = margin_metrics(coord, labels, preds, a, b, grid)
        rows.append({
            "method": method, "display": display_name(method), "target": target,
            "class_a": CLASS_NAMES[a], "class_b": CLASS_NAMES[b], **metrics,
        })
        ax.text(grid[-1], baseline + 0.05, f"d'={metrics['d_prime']:.2f}",
                ha="right", va="bottom", fontsize=8.2)
    ax.axvline(0.0, color="0.2", lw=1.1, linestyle="--", label="Source-prototype midpoint")
    ax.set_yticks(range(len(records)))
    ax.set_yticklabels([display_name(m) for m, *_ in records][::-1])
    ax.set_ylim(-0.65, len(records) - 0.35)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel("Normalized Signed Coordinate on the Source Prototype Axis")
    ax.set_ylabel("Domain Adaptation Method")
    ax.set_title(f"Confusion-Pair Margin Landscape on {target}: {CLASS_NAMES[a]} vs {CLASS_NAMES[b]}")
    legend = [
        Line2D([0], [0], color=color_a, lw=5, alpha=0.65, label=CLASS_NAMES[a]),
        Line2D([0], [0], color=color_b, lw=5, alpha=0.65, label=CLASS_NAMES[b]),
        Line2D([0], [0], color="0.2", lw=1.2, linestyle="--", label="Decision midpoint"),
    ]
    ax.legend(handles=legend, loc="upper left", ncol=3, frameon=True, framealpha=0.92, edgecolor="0.8")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)
    write_csv(
        os.path.join(out_dir, stem + ".csv"),
        ["method", "display", "target", "class_a", "class_b", "mean_a", "mean_b", "std_a", "std_b",
         "d_prime", "overlap_coefficient", "wrong_side_rate", "pair_accuracy", "n_a", "n_b"],
        rows,
    )
    for row in rows:
        row.update({"plot": "margin", "figure": fig_path})
    print(f"[Saved] {fig_path} (+ .pdf/.csv)")
    return rows


def calibration_metrics(data: NPZData, n_bins: int = 15) -> Dict[str, float]:
    if data.confidence is None:
        return {
            "aurc": float("nan"), "ece": float("nan"), "mce": float("nan"),
            "nll": float("nan"), "brier": float("nan"), "mean_confidence": float("nan"),
        }
    conf = np.asarray(data.confidence, dtype=np.float64)
    correct = (data.preds == data.labels).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_correct = np.cumsum(correct[order])
    coverage = np.arange(1, len(conf) + 1, dtype=np.float64) / max(len(conf), 1)
    risk = 1.0 - cum_correct / np.arange(1, len(conf) + 1, dtype=np.float64)
    aurc = float(np.trapezoid(risk, coverage))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & ((conf < hi) if i < n_bins - 1 else (conf <= hi))
        if not mask.any():
            continue
        gap = abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
        ece += float(mask.mean()) * gap
        mce = max(mce, gap)

    nll, brier = float("nan"), float("nan")
    if data.probs is not None and data.probs.shape[1] > int(np.max(data.labels)):
        p = np.clip(data.probs.astype(np.float64), 1e-12, 1.0)
        nll = float(-np.mean(np.log(p[np.arange(len(p)), data.labels])))
        one_hot = np.zeros_like(p)
        one_hot[np.arange(len(p)), data.labels] = 1.0
        brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    return {
        "aurc": aurc, "ece": float(ece), "mce": float(mce), "nll": nll,
        "brier": brier, "mean_confidence": float(np.mean(conf)),
    }


def risk_coverage_curve(data: NPZData, points: int = 250) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if data.confidence is None:
        raise KeyError("Risk-coverage analysis needs confidence/probs/logits in NPZ.")
    conf = np.asarray(data.confidence, dtype=np.float64)
    correct = (data.preds == data.labels).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_correct = np.cumsum(correct[order])
    n = len(conf)
    indices = np.unique(np.linspace(1, n, min(points, n), dtype=np.int64))
    coverage = indices / max(n, 1)
    risk = 1.0 - cum_correct[indices - 1] / indices
    threshold = conf[order[indices - 1]]
    return coverage, risk, threshold


def plot_risk_coverage(target: str, methods: Sequence[str], npz_dir: str,
                       out_root: str, highlight: str) -> List[Dict]:
    curves = []
    for method in methods:
        data = load_npz(target_npz_path(npz_dir, method, target))
        if data is None or data.confidence is None:
            continue
        coverage, risk, threshold = risk_coverage_curve(data)
        metrics = calibration_metrics(data)
        curves.append((method, coverage, risk, threshold, metrics))
    if not curves:
        warnings.warn(
            f"No confidence arrays for {target}. Re-run the patched run_compare.py to save logits/probs."
        )
        return []

    out_dir = ensure_dir(os.path.join(out_root, "risk_coverage"))
    stem = f"risk_coverage_{safe_name(target)}"
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cmap = plt.get_cmap("tab20", max(len(curves), 3))
    curve_rows, metric_rows = [], []
    for i, (method, coverage, risk, threshold, metrics) in enumerate(curves):
        is_highlight = method == highlight
        ax.plot(
            coverage, risk, label=f"{display_name(method)} (AURC={metrics['aurc']:.3f})",
            color=cmap(i), lw=2.8 if is_highlight else 1.45,
            alpha=1.0 if is_highlight else 0.82,
            linestyle="--" if method == "source_only" else "-",
        )
        metric_rows.append({
            "plot": "risk", "method": method, "display": display_name(method),
            "target": target, **metrics,
        })
        for c, r, th in zip(coverage, risk, threshold):
            curve_rows.append({
                "method": method, "display": display_name(method), "target": target,
                "coverage": float(c), "selective_risk": float(r),
                "confidence_threshold": float(th),
            })
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk")
    ax.set_title(f"Confidence-Aware Risk-Coverage Analysis on {target}")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", ncol=2 if len(curves) > 7 else 1,
              frameon=True, framealpha=0.92, edgecolor="0.8", fontsize=8.2)
    fig.tight_layout()
    fig_path = os.path.join(out_dir, stem + ".png")
    _save_fig(fig, fig_path)
    write_csv(
        os.path.join(out_dir, stem + "_curves.csv"),
        ["method", "display", "target", "coverage", "selective_risk", "confidence_threshold"],
        curve_rows,
    )
    write_csv(
        os.path.join(out_dir, stem + "_metrics.csv"),
        ["plot", "method", "display", "target", "aurc", "ece", "mce", "nll", "brier", "mean_confidence"],
        metric_rows,
    )
    for row in metric_rows:
        row["figure"] = fig_path
    print(f"[Saved] {fig_path} (+ .pdf/two CSV files)")
    return metric_rows


def write_summary(path: str, rows: Sequence[Mapping]) -> None:
    if not rows:
        return
    preferred = [
        "plot", "method", "display", "target", "reference_method", "class_a", "class_b",
        "mean_gain_pp", "median_gain_pp", "negative_transfer_cell_ratio",
        "best_cell_gain_pp", "worst_cell_gain_pp", "mean_projected_shift",
        "max_projected_shift", "pca_explained_variance_2d", "topology_spearman",
        "topology_pearson", "topology_mean_abs_distortion", "mean_centroid_cosine_distance",
        "d_prime", "overlap_coefficient", "wrong_side_rate", "pair_accuracy",
        "aurc", "ece", "mce", "nll", "brier", "mean_confidence", "figure",
    ]
    extras = sorted({k for row in rows for k in row.keys()} - set(preferred))
    write_csv(path, preferred + extras, rows)


def main(args) -> None:
    setup_plot_style(base_size=args.base_font_size)
    requested = list(dict.fromkeys(args.plots))
    unknown = [p for p in requested if p not in ALL_PLOTS]
    if unknown:
        raise ValueError(f"Unknown plots {unknown}; available: {ALL_PLOTS}")
    ensure_dir(args.out_dir)
    summary_rows: List[Dict] = []

    for target in args.targets:
        target_cache: Dict[str, NPZData] = {}
        for method in args.methods:
            data = load_npz(
                target_npz_path(args.npz_dir, method, target),
                require_features=("transport" in requested or "topology" in requested or "margin" in requested),
            )
            if data is not None:
                target_cache[method] = data
            else:
                print(f"[WARN] Missing target NPZ: {method}_{target}.npz")

        reference = target_cache.get(args.reference_method)
        for method, data in target_cache.items():
            if "performance" in requested:
                plot_performance_landscape(method, target, data, args.out_dir, bool(args.annotate_heatmap))
            if "gain" in requested and method != args.reference_method:
                if reference is None:
                    warnings.warn(f"Reference method {args.reference_method} missing for {target}")
                else:
                    summary_rows.append(plot_gain_landscape(
                        method, target, data, reference, args.reference_method,
                        args.out_dir, bool(args.annotate_heatmap),
                    ))
            if "transport" in requested or "topology" in requested:
                source_path = source_npz_path(args.npz_dir, method, target, args.source_npz)
                source = load_npz(source_path, require_features=True) if source_path else None
                if source is None:
                    print(f"[WARN] Missing source features for {method}/{target}")
                else:
                    if "transport" in requested:
                        summary_rows.append(plot_prototype_transport(
                            method, target, source, data, args.out_dir,
                            args.max_transport_samples, args.seed,
                        ))
                    if "topology" in requested:
                        summary_rows.append(plot_topology_distortion(
                            method, target, source, data, args.out_dir,
                        ))

        if "margin" in requested:
            for pair in CONFUSION_PAIRS:
                summary_rows.extend(plot_margin_ridgeline(
                    target, args.methods, args.npz_dir, args.source_npz,
                    args.out_dir, tuple(pair),
                ))
        if "risk" in requested:
            summary_rows.extend(plot_risk_coverage(
                target, args.methods, args.npz_dir, args.out_dir, args.highlight,
            ))

    write_summary(os.path.join(args.out_dir, "advanced_metrics_summary.csv"), summary_rows)
    print(f"[Saved] {os.path.join(args.out_dir, 'advanced_metrics_summary.csv')}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Generate advanced Chapter-5 scientific figures from cross-domain NPZ files.",
    )
    p.add_argument("--npz_dir", default="results/cross_domain/npz")
    p.add_argument("--out_dir", default="results/cross_domain/advanced_figs")
    p.add_argument("--targets", nargs="+", default=["rayleigh", "rician", "RayTracing"])
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--plots", nargs="+", default=ALL_PLOTS, choices=ALL_PLOTS)
    p.add_argument("--reference_method", default="source_only")
    p.add_argument("--highlight", default="sr_pda")
    p.add_argument("--source_npz", default="", help="Fallback source NPZ for legacy results.")
    p.add_argument("--max_transport_samples", type=int, default=12000)
    p.add_argument("--annotate_heatmap", type=int, choices=[0, 1], default=0)
    p.add_argument("--base_font_size", type=int, default=13)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
