#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper outputs for the five-configuration SR-PDA A/B/C ablation.

Every confusion matrix is independently saved and is drawn with
viz_metrics.plot_confusion().
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from viz_metrics import setup_plot_style, _save_fig, plot_confusion
import train_sgc2pda as sg


CONFIG_ORDER = ["source_only", "module_a", "module_ab", "module_abc", "module_abc_tta"]
CONFIG_CODE = {
    "source_only": "A0",
    "module_a": "A1",
    "module_ab": "A2",
    "module_abc": "A3",
    "module_abc_tta": "A4",
}
CONFIG_NAME = {
    "source_only": "Source Only (w/o DA)",
    "module_a": "w/ A",
    "module_ab": "w/ A+B",
    "module_abc": "w/ A+B+C (Full)",
    "module_abc_tta": "w/ A+B+C+LF-TTA",
}
TARGET_ORDER = ["rayleigh", "rician", "RayTracing"]
TARGET_NAME = {"rayleigh": "Rayleigh", "rician": "Rician", "RayTracing": "Ray Tracing"}
TARGET_COLORS = {"rayleigh": "#1f77b4", "rician": "#ff7f0e", "RayTracing": "#2ca02c"}
CLASS_NAMES = list(sg.MODULATION_TYPES)


def ordered_configs(runs: pd.DataFrame) -> List[str]:
    present = set(runs["config_key"].astype(str))
    return [config for config in CONFIG_ORDER if config in present]


def save_summary_bar(
    runs: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_stem: Path,
    ylim: Tuple[float, float],
) -> None:
    configs = ordered_configs(runs)
    stats = runs.groupby(["config_key", "target"])[metric].agg(["mean", "std"])
    x = np.arange(len(configs))
    width = 0.23

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for index, target in enumerate(TARGET_ORDER):
        means = [float(stats.loc[(config, target), "mean"]) for config in configs]
        stds = [float(stats.loc[(config, target), "std"]) for config in configs]
        ax.bar(
            x + (index - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            color=TARGET_COLORS[target],
            edgecolor="black",
            linewidth=0.6,
            label=TARGET_NAME[target],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_CODE[config] for config in configs])
    ax.set_xlabel("Ablation Configuration")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best", ncol=3, frameon=True, framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    _save_fig(fig, str(output_stem.with_suffix(".png")))


def aggregate_npz(
    npz_dir: Path,
    config: str,
    target: str,
) -> Tuple[np.ndarray, np.ndarray]:
    files = sorted(npz_dir.glob(f"{config}_{target}_seed*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No NPZ files for config={config}, target={target}"
        )
    labels, preds = [], []
    for path in files:
        data = np.load(path)
        labels.append(data["labels"])
        preds.append(data["preds"])
    return np.concatenate(labels), np.concatenate(preds)


def plot_all_confusions(
    runs: pd.DataFrame,
    input_dir: Path,
    figure_dir: Path,
) -> None:
    npz_dir = input_dir / "npz"
    for target in TARGET_ORDER:
        for config in ordered_configs(runs):
            try:
                labels, preds = aggregate_npz(npz_dir, config, target)
            except FileNotFoundError as exception:
                print(f"[WARN] {exception}")
                continue
            output_path = (
                figure_dir
                / "confusion"
                / target
                / f"cm_{config}_{target}.png"
            )
            plot_confusion(
                labels,
                preds,
                f"{CONFIG_NAME[config]} on {TARGET_NAME[target]}",
                str(output_path),
                class_names=CLASS_NAMES,
                normalize="true",
            )
            print(f"[Saved] {output_path} (+ PDF)")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=40, start=35, bottom=40, end=35) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for name, value in [
        ("top", top), ("start", start), ("bottom", bottom), ("end", end)
    ]:
        node = margins.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def style_table(table, font_size: float = 6.4) -> None:
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run._element.rPr.rFonts.set(
                        qn("w:eastAsia"), "Times New Roman"
                    )
                    run.font.size = Pt(font_size)


def format_value(mean: float, std: float) -> str:
    return (
        f"{100 * mean:.2f}"
        if np.isnan(std)
        else f"{100 * mean:.2f} ± {100 * std:.2f}"
    )


def calculate_table_data(runs: pd.DataFrame):
    configs = ordered_configs(runs)
    metrics = [
        "accuracy",
        "psk_pair_acc",
        "qam_pair_acc",
        "macro_f1",
        "min_class_recall",
    ]
    grouped = runs.groupby(["config_key", "target"])[metrics].agg(["mean", "std"])

    rows = []
    for config in configs:
        row: Dict[str, object] = {
            "Configuration": f"{CONFIG_CODE[config]}  {CONFIG_NAME[config]}"
        }
        for target in TARGET_ORDER:
            for metric in ["accuracy", "psk_pair_acc", "qam_pair_acc"]:
                row[f"{target}_{metric}_mean"] = grouped.loc[
                    (config, target), (metric, "mean")
                ]
                row[f"{target}_{metric}_std"] = grouped.loc[
                    (config, target), (metric, "std")
                ]

        subset = runs[runs["config_key"].astype(str) == config]
        for metric in ["accuracy", "macro_f1", "min_class_recall"]:
            per_seed = subset.groupby("seed")[metric].mean()
            row[f"avg_{metric}_mean"] = float(per_seed.mean())
            row[f"avg_{metric}_std"] = float(per_seed.std(ddof=1))
        rows.append(row)

    columns = []
    for target in TARGET_ORDER:
        columns.extend([
            (f"{target}_accuracy", f"{TARGET_NAME[target]} Acc."),
            (f"{target}_psk_pair_acc", f"{TARGET_NAME[target]} PSK"),
            (f"{target}_qam_pair_acc", f"{TARGET_NAME[target]} QAM"),
        ])
    columns.extend([
        ("avg_accuracy", "Avg. Acc."),
        ("avg_macro_f1", "Avg. F1"),
        ("avg_min_class_recall", "Avg. MinRec"),
    ])
    return pd.DataFrame(rows), columns, configs


def create_word_table(
    runs: pd.DataFrame,
    output_path: Path,
    csv_path: Path,
) -> None:
    data, columns, configs = calculate_table_data(runs)

    csv_rows = []
    for _, row in data.iterrows():
        output_row = {"Configuration": row["Configuration"]}
        for key, label in columns:
            output_row[label] = format_value(
                row[f"{key}_mean"], row[f"{key}_std"]
            )
        csv_rows.append(output_row)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = (
        section.page_height,
        section.page_width,
    )
    section.top_margin = Inches(0.42)
    section.bottom_margin = Inches(0.42)
    section.left_margin = Inches(0.32)
    section.right_margin = Inches(0.32)

    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(8)

    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_run = caption.add_run(
        "Table 5-4. Ablation results of the three principal SR-PDA modules "
        "on the target domains (%)."
    )
    caption_run.bold = True
    caption_run.font.name = "Times New Roman"
    caption_run.font.size = Pt(9.5)

    table = document.add_table(rows=2 + len(data), cols=13)
    table.autofit = False
    table.cell(0, 0).merge(table.cell(1, 0))
    table.cell(0, 0).text = "Configuration"

    column_index = 1
    for target in TARGET_ORDER:
        table.cell(0, column_index).merge(
            table.cell(0, column_index + 2)
        )
        table.cell(0, column_index).text = TARGET_NAME[target]
        table.cell(1, column_index).text = "Acc."
        table.cell(1, column_index + 1).text = "PSK"
        table.cell(1, column_index + 2).text = "QAM"
        column_index += 3

    table.cell(0, 10).merge(table.cell(0, 12))
    table.cell(0, 10).text = "Three-Domain Average"
    table.cell(1, 10).text = "Acc."
    table.cell(1, 11).text = "Macro-F1"
    table.cell(1, 12).text = "MinRec"

    for column in range(13):
        set_cell_shading(table.cell(0, column), "D9EAF7")
        set_cell_shading(table.cell(1, column), "D9EAF7")
    repeat_header(table.rows[0])
    repeat_header(table.rows[1])

    rankings: Dict[str, Tuple[int, int]] = {}
    for key, _ in columns:
        values = data[f"{key}_mean"].to_numpy(dtype=float)
        order = np.argsort(values)[::-1]
        rankings[key] = (int(order[0]), int(order[1]))

    for data_index, (_, row) in enumerate(data.iterrows()):
        word_row = data_index + 2
        config = configs[data_index]
        table.cell(word_row, 0).text = str(row["Configuration"])
        table.cell(word_row, 0).paragraphs[0].alignment = (
            WD_ALIGN_PARAGRAPH.LEFT
        )
        if config == "module_abc_tta":
            for column in range(13):
                set_cell_shading(table.cell(word_row, column), "F2F2F2")

        for column_index, (key, _) in enumerate(columns, start=1):
            cell = table.cell(word_row, column_index)
            cell.text = ""
            run = cell.paragraphs[0].add_run(
                format_value(row[f"{key}_mean"], row[f"{key}_std"])
            )
            best, second = rankings[key]
            if data_index == best:
                run.bold = True
            elif data_index == second:
                run.underline = True

    style_table(table)

    note = document.add_paragraph()
    note.paragraph_format.space_before = Pt(3)
    note.paragraph_format.space_after = Pt(0)
    note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    note_run = note.add_run(
        "Note: Values are mean ± standard deviation over independent runs. "
        "PSK is the balanced recall of QPSK/8PSK, and QAM is the balanced "
        "recall of 16QAM/64QAM. MinRec is the minimum recall over all classes. "
        "A: source anchoring and channel-replay bridging; B: classifier-prototype "
        "joint pseudo-labeling; C: confusion-pair structure-preserving alignment. "
        "LF-TTA is an inference-only label-free multi-view augmentation that "
        "reuses the full SR-PDA checkpoint. Bold and underlined entries denote "
        "the best and second-best results."
    )
    note_run.font.name = "Times New Roman"
    note_run.font.size = Pt(7.5)

    document.save(output_path)
    print(f"[Saved] {output_path}")
    print(f"[Saved] {csv_path}")


def main(args) -> None:
    setup_plot_style(base_size=13)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    runs_path = input_dir / "ablation_runs_long.csv"
    if not runs_path.exists():
        raise FileNotFoundError(runs_path)
    runs = pd.read_csv(runs_path)
    runs["config_key"] = runs["config_key"].astype(str)

    save_summary_bar(
        runs,
        "accuracy",
        "Accuracy",
        figure_dir / "ablation_accuracy_by_target",
        (args.accuracy_ymin, 1.0),
    )
    save_summary_bar(
        runs,
        "psk_pair_acc",
        "PSK-Pair Balanced Accuracy",
        figure_dir / "ablation_psk_pair_by_target",
        (args.pair_ymin, 1.0),
    )
    save_summary_bar(
        runs,
        "qam_pair_acc",
        "QAM-Pair Balanced Accuracy",
        figure_dir / "ablation_qam_pair_by_target",
        (args.pair_ymin, 1.0),
    )
    plot_all_confusions(runs, input_dir, figure_dir)
    create_word_table(
        runs,
        output_dir / "Table_5_4_ABC_Ablation.docx",
        output_dir / "table_5_4_abc_ablation.csv",
    )
    print(f"[Done] Paper outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--input_dir", type=str, default="results/ablation_abc")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/ablation_abc/paper_outputs",
    )
    parser.add_argument("--accuracy_ymin", type=float, default=0.30)
    parser.add_argument("--pair_ymin", type=float, default=0.20)
    main(parser.parse_args())
