# plot_snr_compare.py  (v3)
# ---------------------------------------------------------------------------
# Section 5.4. Draws one multi-method SNR-accuracy comparison figure for each
# target domain and saves exact per-SNR / SNR-band values as CSV.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import da_baselines as B
from viz_metrics import plot_snr_curve, plot_snr_curves_multi, setup_plot_style

PLOT_ORDER = [
    "source_only", "dan", "coral", "dann", "cdan", "mcc", "shot",
    "pmspdmc", "aflnet", "sr_pda", "supervised",
]


def load_all(in_dir: str, methods: List[str]) -> Dict[str, Dict]:
    data = {}
    for method in methods:
        path = os.path.join(in_dir, f"{method}.json")
        if not os.path.exists(path):
            print(f"[WARN] Missing {path}")
            continue
        with open(path, encoding="utf-8") as f:
            data[method] = json.load(f)
    if not data:
        raise FileNotFoundError(f"No method JSON files found under {in_dir}")
    return data


def main(args) -> None:
    setup_plot_style()
    os.makedirs(args.out_dir, exist_ok=True)
    data = load_all(args.in_dir, args.methods)
    snr_rows, band_rows = [], []

    for target in args.targets:
        curves = {}
        for method in args.methods:
            block = data.get(method, {}).get("targets", {}).get(target)
            if not block:
                continue
            display = data[method].get("display", B.METHOD_DISPLAY.get(method, method))
            snr_metrics = block.get("snr_metrics", [])
            x = [row["snr_db"] for row in snr_metrics]
            y = [row["accuracy"] for row in snr_metrics]
            if not x:
                x, y = block.get("snr_full", []), block.get("snr", [])
            curves[display] = (x, y)
            for row in snr_metrics:
                snr_rows.append({"method": method, "display": display, "target": target, **row})
            for band, metrics in block.get("band_metrics", {}).items():
                band_rows.append({"method": method, "display": display, "target": target, "band": band, **metrics})

            if args.save_individual:
                path = os.path.join(args.out_dir, f"snr_{method}_{target}.png")
                plot_snr_curve(x, y, f"{display}: AWGN to {target}", path, ylim=tuple(args.ylim))
                print(f"[Saved] {path} (+ .pdf)")

        if curves:
            path = os.path.join(args.out_dir, f"snr_compare_{target}.png")
            plot_snr_curves_multi(
                snr_vals_dict=curves,
                title=f"AWGN to {target}",
                save_path=path,
                ylim=tuple(args.ylim),
                highlight_key=args.highlight,
            )
            print(f"[Saved] {path} (+ .pdf)")

    with open(os.path.join(args.out_dir, "per_snr_accuracy.csv"), "w", newline="", encoding="utf-8-sig") as f:
        fields = ["method", "display", "target", "snr_db", "n", "accuracy", "balanced_accuracy",
                  "precision_macro", "recall_macro", "f1_macro", "kappa"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(snr_rows)
    with open(os.path.join(args.out_dir, "snr_band_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        fields = ["method", "display", "target", "band", "snr_min", "snr_max", "n", "accuracy",
                  "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "kappa"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(band_rows)
    print(f"[Saved] {os.path.join(args.out_dir, 'per_snr_accuracy.csv')}")
    print(f"[Saved] {os.path.join(args.out_dir, 'snr_band_metrics.csv')}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--in_dir", default="results/cross_domain")
    p.add_argument("--out_dir", default="results/cross_domain/figs")
    p.add_argument("--methods", nargs="+", default=PLOT_ORDER)
    p.add_argument("--targets", nargs="+", default=["rayleigh", "rician", "RayTracing"])
    p.add_argument("--highlight", default="SR-PDA")
    p.add_argument("--ylim", type=float, nargs=2, default=(0.0, 1.0))
    p.add_argument("--save_individual", type=int, choices=[0, 1], default=0)
    return p


if __name__ == "__main__":
    main(build_argparser().parse_args())
