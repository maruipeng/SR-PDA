# plot_tsne_compare.py  (v3, one figure per method/target/SNR band)
# ---------------------------------------------------------------------------
# Section 5.7. Generates two independent figures for every method:
#   1) target features colored by modulation class;
#   2) source-vs-target domain distribution (when source features exist).
# No subplot grids are used. Quantitative separability/alignment metrics and
# sampled t-SNE coordinates are saved as CSV.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import cd_utils as U
import da_baselines as B
from viz_metrics import _save_fig, setup_plot_style

ALL_METHODS = [
    "source_only", "dan", "coral", "dann", "cdan", "mcc", "shot",
    "pmspdmc", "aflnet", "sr_pda", "supervised",
]
DEFAULT_BANDS = ["all", "-10dB:-10", "0dB:0", "10dB:10"]


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.+-]+", "_", text).strip("_")


def stable_seed(*parts: str, base: int = 42) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "little") + base) % (2**31 - 1)


def parse_band(spec: str) -> Tuple[str, Optional[float], Optional[float]]:
    if spec.lower() == "all":
        return "all", None, None
    parts = spec.split(":")
    if len(parts) == 2:
        name, value = parts
        v = float(value)
        return name, v, v
    if len(parts) == 3:
        name, lo, hi = parts
        lo_f, hi_f = float(lo), float(hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid band: {spec}")
        return name, lo_f, hi_f
    raise ValueError(f"Invalid band {spec!r}; use all, NAME:SNR, or NAME:LOW:HIGH")


def band_mask(snrs: np.ndarray, lo: Optional[float], hi: Optional[float]) -> np.ndarray:
    if lo is None:
        return np.ones(len(snrs), dtype=bool)
    if lo == hi:
        return np.isclose(snrs, lo)
    return (snrs >= lo) & (snrs <= hi)


def load_target_npz(npz_dir: str, method: str, target: str):
    path = os.path.join(npz_dir, f"{method}_{target}.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as data:
        if "features" not in data:
            raise KeyError(f"{path} has no 'features'. Re-run run_compare.py with --save_features 1.")
        return {
            "labels": np.asarray(data["labels"], dtype=np.int64),
            "snrs": np.asarray(data["snrs"], dtype=np.float32),
            "features": np.asarray(data["features"], dtype=np.float32),
        }


def load_source_npz(npz_dir: str, method: str, target: str, fallback: str = ""):
    candidates = [
        os.path.join(npz_dir, "source_by_method", f"source_{method}_{target}.npz"),
        fallback,
        os.path.join(npz_dir, "source_features.npz"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            with np.load(path) as data:
                if "features" not in data:
                    continue
                return {
                    "labels": np.asarray(data["labels"], dtype=np.int64),
                    "snrs": np.asarray(data["snrs"], dtype=np.float32),
                    "features": np.asarray(data["features"], dtype=np.float32),
                    "path": path,
                }
    return None


def stratified_indices(labels: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    n = len(labels)
    if n <= max_samples:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    classes = np.unique(labels)
    per_class = max(1, max_samples // max(1, len(classes)))
    selected = []
    leftovers = []
    for cls in classes:
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        selected.extend(idx[:per_class].tolist())
        leftovers.extend(idx[per_class:].tolist())
    if len(selected) < max_samples and leftovers:
        leftovers = np.asarray(leftovers)
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_samples - len(selected)].tolist())
    selected = np.asarray(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected)
    return selected


def preprocess_features(features: np.ndarray, pca_dim: int, seed: int) -> np.ndarray:
    x = StandardScaler().fit_transform(features)
    max_dim = min(pca_dim, x.shape[1], max(1, x.shape[0] - 1))
    if x.shape[1] > max_dim:
        x = PCA(n_components=max_dim, random_state=seed).fit_transform(x)
    return np.asarray(x, dtype=np.float32)


def compute_tsne(features: np.ndarray, args, seed: int) -> np.ndarray:
    if len(features) < 10:
        raise ValueError("t-SNE needs at least 10 samples")
    perplexity = min(float(args.perplexity), max(5.0, (len(features) - 1) / 3.0))
    kwargs = dict(
        n_components=2, random_state=seed, init="pca",
        learning_rate="auto", perplexity=perplexity,
    )
    try:
        return TSNE(max_iter=args.n_iter, **kwargs).fit_transform(features)
    except TypeError:  # scikit-learn < 1.5
        return TSNE(n_iter=args.n_iter, **kwargs).fit_transform(features)


def class_geometry_metrics(features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    present = np.unique(labels)
    result = {
        "silhouette": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
        "inter_intra_ratio": float("nan"),
        "qpsk_8psk_separation": float("nan"),
        "16qam_64qam_separation": float("nan"),
    }
    if len(present) < 2 or len(features) <= len(present):
        return result
    try:
        result["silhouette"] = float(silhouette_score(features, labels))
        result["davies_bouldin"] = float(davies_bouldin_score(features, labels))
        result["calinski_harabasz"] = float(calinski_harabasz_score(features, labels))
    except ValueError:
        pass

    centroids, within = {}, []
    for cls in present:
        f = features[labels == cls]
        centroid = f.mean(axis=0)
        centroids[int(cls)] = centroid
        within.append(float(np.mean(np.sum((f - centroid) ** 2, axis=1))))
    inter = []
    keys = sorted(centroids)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            inter.append(float(np.sum((centroids[a] - centroids[b]) ** 2)))
    if inter and within:
        result["inter_intra_ratio"] = float(np.mean(inter) / max(np.mean(within), 1e-12))

    for a, b, key in [
        (1, 2, "qpsk_8psk_separation"),
        (3, 4, "16qam_64qam_separation"),
    ]:
        if a in centroids and b in centroids:
            fa, fb = features[labels == a], features[labels == b]
            wa = np.mean(np.sum((fa - centroids[a]) ** 2, axis=1))
            wb = np.mean(np.sum((fb - centroids[b]) ** 2, axis=1))
            dist = np.linalg.norm(centroids[a] - centroids[b])
            result[key] = float(dist / max(np.sqrt(0.5 * (wa + wb)), 1e-12))
    return result


def proxy_a_distance(source: np.ndarray, target: np.ndarray, seed: int, max_samples: int) -> float:
    rng = np.random.RandomState(seed)
    n = min(len(source), len(target), max_samples // 2)
    if n < 10:
        return float("nan")
    s_idx = rng.choice(len(source), n, replace=False)
    t_idx = rng.choice(len(target), n, replace=False)
    x = np.concatenate([source[s_idx], target[t_idx]], axis=0)
    y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LinearSVC(max_iter=10000, dual="auto"))
    try:
        acc = float(cross_val_score(clf, x, y, cv=cv, scoring="accuracy").mean())
    except Exception:
        clf = make_pipeline(StandardScaler(), LinearSVC(max_iter=10000))
        acc = float(cross_val_score(clf, x, y, cv=cv, scoring="accuracy").mean())
    error = 1.0 - acc
    return float(np.clip(2.0 * (1.0 - 2.0 * error), 0.0, 2.0))


def save_points_csv(path: str, emb: np.ndarray, labels: np.ndarray, snrs: np.ndarray, domain=None) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["tsne_x", "tsne_y", "class_id", "class_name", "snr_db"]
        if domain is not None:
            header.append("domain")
        writer.writerow(header)
        for i in range(len(emb)):
            row = [
                float(emb[i, 0]), float(emb[i, 1]), int(labels[i]),
                U.MODULATION_TYPES[int(labels[i])] if int(labels[i]) >= 0 else "",
                float(snrs[i]),
            ]
            if domain is not None:
                row.append(str(domain[i]))
            writer.writerow(row)


def plot_class_tsne(emb, labels, title, path):
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    cmap = plt.get_cmap("tab20", U.NUM_CLASSES)
    for cls in np.unique(labels):
        mask = labels == cls
        ax.scatter(
            emb[mask, 0], emb[mask, 1], s=13, alpha=0.76,
            color=cmap(int(cls)), label=U.MODULATION_TYPES[int(cls)], edgecolors="none",
        )
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    # ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=8, ncol=1, frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    _save_fig(fig, path)


def plot_domain_tsne(emb, domains, title, path):
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    markers = {"Source": "o", "Target": "^"}
    for domain in ["Source", "Target"]:
        mask = domains == domain
        ax.scatter(
            emb[mask, 0], emb[mask, 1], s=15, alpha=0.68,
            marker=markers[domain], label=domain, edgecolors="none",
        )
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    # ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    _save_fig(fig, path)


def _write_metrics(path: str, rows: Sequence[Dict]) -> None:
    fields = [
        "method", "display", "target", "band", "snr_min", "snr_max", "n_target",
        "n_source", "silhouette", "davies_bouldin", "calinski_harabasz",
        "inter_intra_ratio", "qpsk_8psk_separation", "16qam_64qam_separation",
        "proxy_a_distance", "source_npz",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(args) -> None:
    setup_plot_style()
    bands = [parse_band(x) for x in args.bands]
    class_root = os.path.join(args.out_dir, "tsne_class")
    domain_root = os.path.join(args.out_dir, "tsne_domain")
    os.makedirs(class_root, exist_ok=True)
    os.makedirs(domain_root, exist_ok=True)
    metric_rows: List[Dict] = []

    for target in args.targets:
        for method in args.methods:
            target_data = load_target_npz(args.npz_dir, method, target)
            if target_data is None:
                print(f"[WARN] Missing NPZ: {method}_{target}.npz")
                continue
            source_data = load_source_npz(args.npz_dir, method, target, args.source_npz)
            display = B.METHOD_DISPLAY.get(method, method)

            for band_name, lo, hi in bands:
                tmask = band_mask(target_data["snrs"], lo, hi)
                if int(tmask.sum()) < args.min_samples:
                    print(f"[WARN] Too few samples: {method}/{target}/{band_name}")
                    continue
                tf = target_data["features"][tmask]
                tl = target_data["labels"][tmask]
                ts = target_data["snrs"][tmask]

                seed = stable_seed(target, band_name, base=args.seed)
                tidx = stratified_indices(tl, args.max_samples, seed)
                tf_s, tl_s, ts_s = tf[tidx], tl[tidx], ts[tidx]
                tf_pre = preprocess_features(tf_s, args.pca_dim, seed)
                emb = compute_tsne(tf_pre, args, seed)

                target_dir = os.path.join(class_root, safe_name(target))
                os.makedirs(target_dir, exist_ok=True)
                stem = f"tsne_class_{safe_name(method)}_{safe_name(target)}_{safe_name(band_name)}"
                fig_path = os.path.join(target_dir, stem + ".png")
                plot_class_tsne(emb, tl_s, f"{display} on {target} ({band_name})", fig_path)
                points_path = os.path.join(target_dir, stem + "_points.csv")
                save_points_csv(points_path, emb, tl_s, ts_s)
                print(f"[Saved] {fig_path} (+ .pdf) and {points_path}")

                row = {
                    "method": method,
                    "display": display,
                    "target": target,
                    "band": band_name,
                    "snr_min": "" if lo is None else lo,
                    "snr_max": "" if hi is None else hi,
                    "n_target": len(tf_s),
                    "n_source": 0,
                    "proxy_a_distance": float("nan"),
                    "source_npz": "",
                    **class_geometry_metrics(tf_pre, tl_s),
                }

                if source_data is not None:
                    smask = band_mask(source_data["snrs"], lo, hi)
                    sf = source_data["features"][smask]
                    sl = source_data["labels"][smask]
                    ss = source_data["snrs"][smask]
                    if len(sf) >= args.min_samples:
                        sidx = stratified_indices(sl, min(args.max_samples, len(tf_s)), seed + 1)
                        sf_s, sl_s, ss_s = sf[sidx], sl[sidx], ss[sidx]
                        # A-distance is computed on original features with its own scaler.
                        row["proxy_a_distance"] = proxy_a_distance(
                            sf_s, tf_s, seed, args.a_distance_max_samples
                        )
                        row["n_source"] = len(sf_s)
                        row["source_npz"] = source_data["path"]

                        combined = np.concatenate([sf_s, tf_s], axis=0)
                        combined_pre = preprocess_features(combined, args.pca_dim, seed)
                        domain_emb = compute_tsne(combined_pre, args, seed)
                        domains = np.asarray(["Source"] * len(sf_s) + ["Target"] * len(tf_s))
                        labels_combined = np.concatenate([sl_s, tl_s])
                        snrs_combined = np.concatenate([ss_s, ts_s])

                        domain_dir = os.path.join(domain_root, safe_name(target))
                        os.makedirs(domain_dir, exist_ok=True)
                        dstem = f"tsne_domain_{safe_name(method)}_{safe_name(target)}_{safe_name(band_name)}"
                        dfig = os.path.join(domain_dir, dstem + ".png")
                        plot_domain_tsne(
                            domain_emb, domains,
                            f"Source vs. {target}: {display} ({band_name})", dfig,
                        )
                        dpoints = os.path.join(domain_dir, dstem + "_points.csv")
                        save_points_csv(dpoints, domain_emb, labels_combined, snrs_combined, domains)
                        print(f"[Saved] {dfig} (+ .pdf) and {dpoints}")
                metric_rows.append(row)

    metrics_path = os.path.join(args.out_dir, "feature_visualization_metrics.csv")
    _write_metrics(metrics_path, metric_rows)
    print(f"[Saved] {metrics_path}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--npz_dir", default="results/cross_domain/npz")
    p.add_argument("--out_dir", default="results/cross_domain/figs")
    p.add_argument("--methods", nargs="+", default=ALL_METHODS)
    p.add_argument("--targets", nargs="+", default=["rayleigh", "rician", "RayTracing"])
    p.add_argument("--bands", nargs="+", default=DEFAULT_BANDS)
    p.add_argument("--source_npz", default="", help="Fallback source NPZ for legacy results.")
    p.add_argument("--max_samples", type=int, default=2500)
    p.add_argument("--a_distance_max_samples", type=int, default=4000)
    p.add_argument("--min_samples", type=int, default=30)
    p.add_argument("--pca_dim", type=int, default=50)
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--n_iter", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
