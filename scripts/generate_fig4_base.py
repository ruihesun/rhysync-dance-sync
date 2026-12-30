#!/usr/bin/env python3
"""Redraw the selected Fig. 4 Candidate B using the recorded experiments."""
import csv
import json
from itertools import combinations
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np

# Reuse Candidate B's positioning, contrast measurement and vector export checks.
from generate_fig4_v4_candidates import axes_in, contrast_on_white, plt_font
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/candidates/fig4_v4_rev"
INK, GRAY, GRID = "#20252B", "#555D65", "#D7DEE6"
TEAL = ("#4E7685", "#7FA3A1", "#C3D8D6")
MAUVE = ("#956A6E", "#BFA6B6", "#E7DCE3")
SLATE = ("#436289", "#9EB1C9", "#E9EEF5")
APRICOT = ("#A5674B", "#E0BBAB", "#F2E4DC")
DASH = (0, (4, 2.5))
CHANCE_DASH = (0, (2.1, 2.1))
CHANCE = 0.5
PHASE_HIST = "Phase-coupling HistGB (ours)"
RAW = "Cross-correlation TCN"
HYBRID = "Hybrid Phase-TCN (ours)"
FUSION = "Score-level fusion (ours)"

WINDOW_MODELS = [
    ("histgb", PHASE_HIST, "Phase HistGB (ours)", TEAL, "o"),
    ("tcn", RAW, RAW, MAUVE, "^"),
]
TRANSFER_MODELS = {
    "Beat Align Score (zero-shot)": "BAS",
    "Visual-rhythm xcorr (zero-shot)": "Visual Rhythm",
    "Summary-only HistGB (22d)": "HistGB (Summary)",
    "Phase-only LR (162d)": "LR (Coupling)",
    "Phase-only HistGB (162d)": "RhySync-GB (Coupling)",
    "Phase-coupling HistGB (184d)": "RhySync-GB (ours)",
    "Raw 36x14 Cross-correlation TCN": "SyncNet-TCN (Native)",
    "Canonical 4x3 Cross-correlation TCN": "SyncNet-TCN (Shared)",
}
DIRECTIONS = {
    "aist_to_finedance": "AIST++ → FD",
    "finedance_to_aist": "FD → AIST++",
}
# Suite 1 keys are distinct from the frozen phase and transfer source keys.
ACCURACY_MODELS = {
    "Beat Align Score": ("BAS", "shallow"),
    "Visual rhythm correlation": ("Visual Rhythm", "shallow"),
    "Audio summary HistGB": ("HistGB (Audio)", "shallow"),
    "Stream summary HistGB": ("HistGB (Summary)", "shallow"),
    "Dual-branch TCN": ("TCN", "neural"),
    "Dual-branch GRU": ("GRU", "neural"),
    "Lightweight transformer": ("Transformer", "neural"),
    "Phase logistic regression": ("Phase-LR", "shallow"),
    "Phase HistGB (ours)": ("RhySync-GB (ours)", "shallow"),
    RAW: ("SyncNet-TCN", "neural"),
    HYBRID: ("RhySync-Feat (ours)", "hybrid"),
    FUSION: ("RhySync (ours)", "hybrid"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.9,
    "axes.labelsize": 8.0,
    "axes.labelpad": 3,
    "xtick.major.pad": 2,
    "ytick.major.pad": 3,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "grid.color": GRID,
    "grid.linewidth": 0.52,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
})


def load_sources():
    plan = json.loads((OUT / "STATISTICAL_FIGURE_PLAN.json").read_text())
    sources = {}
    for key, relative in plan["sources"].items():
        path = ROOT / "results" / relative
        if path.suffix == ".csv":
            with path.open(newline="") as stream:
                sources[key] = list(csv.DictReader(stream))
        else:
            sources[key] = json.loads(path.read_text())

    suite = sources["suite1"]
    assert len(suite["models_3fold"]) == 14
    assert suite["models_3fold"].keys() == suite["latency_cpu_1thread"].keys()
    assert len(sources["windows"]["finedance_window_length"]) == 5
    for direction in DIRECTIONS:
        available = {key for key, row in sources["transfer"][direction].items()
                     if isinstance(row, dict) and "metrics" in row}
        assert available == TRANSFER_MODELS.keys()
    return plan, sources


def panel_letter(fig, x, y, label):
    width, height = fig.get_size_inches()
    fig.text(x / width, y / height, f"({label})", fontsize=9.3,
             fontweight="bold", va="bottom")


def chance(ax, horizontal=True):
    line = ax.axhline if horizontal else ax.axvline
    line(CHANCE, color=GRAY, ls=CHANCE_DASH, lw=0.85, zorder=4)


def phase_panel(ax, rows):
    for _, method, _, color, marker in WINDOW_MODELS:
        valid = sorted((row for row in rows if row["method"] == method and row["status"] == "ok"),
                       key=lambda row: float(row["phi_center"]))
        x, y, lo, hi = np.array([
            [float(row[k]) for k in ("phi_center", "ens_auroc", "ens_ci95_lo", "ens_ci95_hi")]
            for row in valid
        ]).T
        assert np.array_equal(x, np.arange(0.25, 2.01, 0.25))
        assert np.all((lo <= y) & (y <= hi))
        ax.fill_between(x, lo, hi, color=color[2], alpha=0.68, lw=0)
        ax.plot(x, y, color=color[0], marker=marker, ms=3.8, lw=1.35,
                mfc="white" if method == RAW else color[0])
    chance(ax)
    ax.set(xlim=(0.18, 2.07), ylim=(0.45, 0.93), xticks=x,
           xticklabels=[f"{value:g}" for value in x], yticks=np.arange(0.5, 0.91, 0.1),
           xlabel="AIST++ phase shift φ (beats)", ylabel="Shift AUROC")
    ax.grid(axis="y")


def window_panel(ax, windows, bars):
    rows = sorted(windows.values(), key=lambda row: row["clip_len_sec"])
    seconds = [row["clip_len_sec"] for row in rows]
    x = np.arange(len(rows)) if bars else np.array(seconds)
    for offset, (key, _, _, color, marker) in zip((-0.18, 0.18), WINDOW_MODELS):
        five = [row[key]["five_fault_auroc"] for row in rows]
        full = [row["aliasing"][f"{key}_full_beat_auroc"] for row in rows]
        if bars:
            ax.bar(x + offset, five, width=0.34, facecolor=color[1], edgecolor=color[0], lw=0.75)
        else:
            ax.fill_between(x, five, full, color=color[2], alpha=0.50, lw=0)
            ax.plot(x, five, color=color[0], marker=marker, lw=1.35, ms=4)
        ax.plot(x + (offset if bars else 0), full, color=color[0],
                ls=DASH, lw=1.25, marker=marker, ms=3, mfc="white", zorder=5)
    chance(ax)
    ax.set(xlabel="FineDance window (s)", ylabel="AUROC", xticks=x,
           xticklabels=[f"{value:g}" for value in seconds])
    if bars:
        ax.set(ylim=(0, 0.85), yticks=[0, 0.25, 0.5, 0.75])
    else:
        ax.set(xlim=(2.4, 15.6), ylim=(0.45, 0.82), yticks=[0.5, 0.6, 0.7, 0.8])
    ax.grid(axis="y")


def transfer_panel(ax, transfer, horizontal):
    methods = list(TRANSFER_MODELS)
    scores = {method: [transfer[direction][method]["metrics"]["five_fault_auroc"]
                       for direction in DIRECTIONS] for method in methods}
    if horizontal:
        methods.sort(key=lambda method: np.mean(scores[method]), reverse=True)
    positions = np.arange(len(methods))
    for index, offset in enumerate((-0.205, 0.205)):
        values = np.array([scores[method][index] for method in methods])
        fills = [TEAL[2-index] if method.startswith("Phase-") else SLATE[2-index]
                 for method in methods]
        edges = [TEAL[0] if method.startswith("Phase-") else SLATE[0] for method in methods]
        coordinates = positions + offset
        if horizontal:
            ax.barh(coordinates, values - CHANCE, height=0.37, left=CHANCE,
                    color=fills, edgecolor=edges, lw=0.72, zorder=3)
        else:
            ax.bar(coordinates, values - CHANCE, width=0.37, bottom=CHANCE,
                   color=fills, edgecolor=edges, lw=0.72, zorder=3)
        winner = methods[np.argmax(values)]
        canonical = "Canonical 4x3 Cross-correlation TCN"
        for method in (winner, canonical):
            i = methods.index(method)
            val, position = values[i], coordinates[i]
            if horizontal:
                anchor, shift, rotation = (val, position), (3, 0), 0
            else:
                anchor, shift, rotation = (position, val), (0, 2), 90
            ax.annotate(f"{val:.3f}", anchor, xytext=shift, textcoords="offset points",
                        rotation=rotation, va="center" if horizontal else "bottom",
                        ha="left" if horizontal else "center", color=edges[i],
                        fontweight="bold" if method == winner else "normal")
    chance(ax, horizontal=not horizontal)
    ticks = [0.50, 0.55, 0.60, 0.65]
    labels = [TRANSFER_MODELS[method] for method in methods]
    if horizontal:
        ax.set(ylim=(len(methods) - 0.48, -0.52), xlim=(0.47, 0.72), xticks=ticks,
               yticks=positions, yticklabels=labels, xlabel="Zero-shot overall AUROC")
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    else:
        ax.set(xlim=(-0.57, len(methods) - 0.43), ylim=(0.47, 0.715), yticks=ticks,
               xticks=positions, ylabel="Zero-shot overall AUROC")
        ax.set_xticklabels(labels, rotation=90, ha="right", rotation_mode="anchor")
        ax.grid(axis="y")


def cost_rows(sources, extended):
    suite = sources["suite1"]
    for key, (label, family) in ACCURACY_MODELS.items():
        if not extended and family == "hybrid":
            continue
        model = suite["models_3fold"][key]
        scores = (model["overall_mean"], model["coupling_mean"])
        latency = suite["latency_cpu_1thread"][key]["total_cpu_ms_median"]
        assert len(model["folds"]) == 3 and all(0 <= score <= 1 for score in scores)
        assert 0 < latency <= 4.15, key
        yield label, scores, latency, family


def model_ticks(ax, rows):
    ax.set(yticks=np.arange(len(rows)), yticklabels=[row[0] for row in rows])
    ax.set_ylim(len(rows) - 0.47, -0.53)
    ax.tick_params(axis="y", length=0)


def accuracy_panel(ax, rows, stems):
    pos = np.arange(len(rows))
    scores = np.array([row[1] for row in rows])
    for index, (offset, color) in enumerate(zip((-0.19, 0.19), (SLATE, APRICOT))):
        y = pos + offset
        values = scores[:, index]
        if stems:
            ax.hlines(y, 0.4, values, color=color[0], lw=0.68)
            ax.plot(values, y, ls="none", marker="o" if index == 0 else "D", ms=2.9,
                    color=color[0], mfc=color[0] if index == 0 else "white")
        else:
            ax.barh(y, values, height=0.34, facecolor=color[1], edgecolor=color[0], lw=0.68)
    model_ticks(ax, rows)
    chance(ax, horizontal=False)
    if stems:
        ax.set(xlim=(0.4, 0.96), xticks=[0.5, 0.7, 0.9])
        ax.tick_params(axis="y", labelleft=False)
    else:
        ax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1],
               xticklabels=["0", ".25", ".50", ".75", "1"])
    ax.set_xlabel("AIST++ 3-fold AUROC")
    ax.grid(axis="x")


def latency_panel(ax, rows, pills):
    family_colors = {"shallow": TEAL, "neural": MAUVE, "hybrid": SLATE}
    for index, (name, _, latency, family) in enumerate(rows):
        if pills:
            ax.text(0.96, index, f"{latency:.2f}", ha="right", va="center", color=INK,
                    bbox={"boxstyle": "round,pad=0.13", "facecolor": "#EEF1F4",
                          "edgecolor": "none"})
        else:
            color = family_colors[family]
            ax.barh(index, latency, height=0.64, facecolor=color[1],
                    edgecolor=color[0], lw=0.7, zorder=3)
            if family == "hybrid":
                ax.annotate(f"{latency:.2f}", (latency, index), xytext=(-2.5, 0),
                            textcoords="offset points", ha="right", va="center")
    model_ticks(ax, rows)
    ax.tick_params(axis="y", labelleft=not pills)
    ax.set_xlabel("CPU ms" if pills else "CPU latency (ms)")
    if pills:
        ax.set(xlim=(0, 1), xticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.set(xlim=(0, 4.15), xticks=[0, 1, 2, 3, 4])
        ax.grid(axis="x")


def legends(fig, extended):
    method_handles = [
        Line2D([], [], lw=1.25, marker=marker, ms=3.6, color=color[0],
               label=label)
        for _, _, label, color, marker in WINDOW_MODELS
    ]
    method_handles += [
        Line2D([], [], lw=1.25, color=INK, ls=DASH, label="Full beat"),
        Line2D([], [], lw=0.85, color=GRAY, ls=CHANCE_DASH, label="Chance (0.50)"),
    ]
    comparison_handles = [
        Patch(facecolor=SLATE[2-index], edgecolor=SLATE[0], label=label)
        for index, label in enumerate(DIRECTIONS.values())
    ]
    for index, (label, color) in enumerate(zip(("Overall", "Coupling"), (SLATE, APRICOT))):
        if extended:
            handle = Line2D([], [], lw=0.8, marker="o" if index == 0 else "D",
                            ms=3, mfc=color[0] if index == 0 else "white",
                            color=color[0], label=label)
        else:
            handle = Patch(facecolor=color[1], edgecolor=color[0], label=label)
        comparison_handles.append(handle)
    if extended:
        comparison_handles.extend([
            Patch(facecolor=color[1], edgecolor=color[0], label=label)
            for label, color in (("Shallow CPU", TEAL), ("Neural CPU", MAUVE),
                                 ("Hybrid CPU", SLATE))
        ])
    for handles, y in ((method_handles, 0.275), (comparison_handles, 0.065)):
        fig.legend(handles=handles, loc="lower center",
                   bbox_to_anchor=(0.5, y / fig.get_figheight()), frameon=False,
                   ncol=len(handles), borderaxespad=0, handlelength=1.4,
                   columnspacing=1.1, handletextpad=0.43)


def render(sources, size, extended):
    fig = plt.figure(figsize=size)
    if extended:
        top, top_height, lower, lower_height = 4.21, 1.30, 1.00, 2.69
        transfer_ax = axes_in(fig, 1.36, lower, 1.72, lower_height)
        latency_ax = axes_in(fig, 4.61, lower, 0.92, lower_height)
        accuracy_ax = axes_in(fig, 5.68, lower, 1.12, lower_height)
        lower_label_x = 3.24
    else:
        top, top_height, lower, lower_height = 3.51, 1.08, 0.81, 2.20
        transfer_ax = axes_in(fig, 0.53, 1.66, 2.70, 1.35)
        accuracy_ax = axes_in(fig, 4.52, lower, 1.70, lower_height)
        latency_ax = axes_in(fig, 6.32, lower, 0.49, lower_height)
        lower_label_x = 3.36
    phase_ax = axes_in(fig, 0.48, top, 2.75, top_height)
    window_ax = axes_in(fig, 3.90, top, 2.92, top_height)
    phase_panel(phase_ax, sources["phase"])
    window_panel(window_ax, sources["windows"]["finedance_window_length"], bars=extended)
    transfer_panel(transfer_ax, sources["transfer"], horizontal=extended)
    rows = list(cost_rows(sources, extended))
    assert len(rows) == (12 if extended else 10)
    accuracy_panel(accuracy_ax, rows, stems=extended)
    latency_panel(latency_ax, rows, pills=not extended)
    panel_letter(fig, 0.12, top + top_height + 0.071, "a")
    panel_letter(fig, 3.49, top + top_height + 0.071, "b")
    panel_letter(fig, 0.16 if extended else 0.53, lower + lower_height + 0.078, "c")
    panel_letter(fig, lower_label_x, lower + lower_height + 0.078, "d")
    legends(fig, extended)
    if extended:
        for label in fig.findobj(Text):
            label.set_fontfamily("Arial Narrow")
    return fig


def save_candidate(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(obj.get_text(), obj.get_window_extent(renderer))
              for obj in fig.findobj(Text) if obj.get_visible() and obj.get_text().strip()]
    for label, box in labels:
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), label
    for (name, box), (other_name, other_box) in combinations(labels, 2):
        assert not box.overlaps(other_box), (name, other_name)
    edges = [color[0] for color in (TEAL, MAUVE, SLATE, APRICOT)] + [GRAY]
    min_contrast = min(map(contrast_on_white, edges))
    assert min_contrast >= 4.0
    for ax in fig.axes:
        assert all(not ax.spines[side].get_visible() for side in ("top", "right"))
        assert all(patch.get_hatch() is None for patch in ax.patches)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    with fitz.open(stem.with_suffix(".pdf")) as doc:
        page, = doc
        assert np.allclose([page.rect.width / 72, page.rect.height / 72], fig.get_size_inches())
        spans = [span for block in page.get_text("dict")["blocks"] if block["type"] == 0
                 for line in block["lines"] for span in line["spans"]]
        min_font = min(span["size"] for span in spans)
        assert min_font >= 7.5
        assert all(page.rect.contains(fitz.Rect(span["bbox"])) for span in spans)
        assert page.get_fonts() and all(font[2] == "Type0" for font in page.get_fonts())
        assert not page.get_images() and "\ufffd" not in page.get_text()
    with Image.open(stem.with_suffix(".png")) as image:
        assert np.allclose(image.info["dpi"], (300, 300), atol=0.01)
        assert np.allclose(image.size, fig.get_size_inches() * 300, atol=1)
    print(f"{stem.name}: minimum text {min_font:.1f} pt, minimum data-edge contrast {min_contrast:.2f}:1")


def contact_sheet(stems):
    panels = []
    for stem in stems:
        with Image.open(stem.with_suffix(".png")) as source:
            panels.append(source.convert("RGB"))
    margin, band = 42, 65
    width = sum(panel.width for panel in panels) + (len(panels) + 1) * margin
    height = max(panel.height for panel in panels) + 2 * margin + band
    sheet = Image.new("RGB", (width, height), "#EEF1F4")
    draw = ImageDraw.Draw(sheet)
    left = margin
    for stem, panel in zip(stems, panels):
        draw.text((left, margin), f"Candidate {stem.name.split('_')[-1]}",
                  font=plt_font(34), fill=INK)
        sheet.paste(panel, (left, margin + band))
        left += panel.width + margin
    sheet.save(OUT / "CONTACT_SHEET_fig4_rev.png", dpi=(300, 300))


def main():
    plan, sources = load_sources()
    stems = []
    for name, extended in (("candidate_B1", False), ("candidate_B2", True)):
        fig = render(sources, plan["placement_in"][name], extended)
        stem = OUT / name
        save_candidate(fig, stem)
        stems.append(stem)
        plt.close(fig)
    contact_sheet(stems)
    write_captions()


def write_captions():
    caption = ("Panels (a–c) show AIST++ beat-phase aliasing with 95% track-cluster confidence bands, "
               "FineDance window effects, and bidirectional zero-shot transfer. "
               "Panel (d) compares AIST++ three-fold mean overall and coupling AUROCs with median single-thread CPU latency per clip.")
    assert len(caption.split()) <= 40 and caption.count(".") == 2
    captions = dict.fromkeys(("candidate_B1", "candidate_B2"), caption)
    (OUT / "captions.json").write_text(json.dumps(captions, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
