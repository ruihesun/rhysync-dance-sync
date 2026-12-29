#!/usr/bin/env python3
"""Export Figure 4 Candidate B2 in the approved pastel palette."""
from itertools import combinations
from shutil import copyfile

import fitz
import numpy as np
from PIL import Image

from generate_fig4_v4_rev import (
    ROOT, write_captions, CHANCE, CHANCE_DASH, DASH, DIRECTIONS, GRAY, INK,
    PHASE_HIST, RAW, TRANSFER_MODELS, OUT, axes_in, chance, contrast_on_white,
    cost_rows, load_sources, model_ticks, panel_letter, plt,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

# Fills from VISUAL_PREFERENCES.json: pastel_lavender_sky_mint_peach_cream.
# Cream is reserved by the palette and has no assigned series in Figure 4.
MINT = ("#C3DDD6", "#2E6256")
LAVENDER = ("#A5A3C3", "#4D4A78")
SKY = ("#82B0BC", "#235262")
PEACH = ("#E3AE98", "#8F4D36")
WINDOW_MODELS = (
    ("histgb", PHASE_HIST, "RhySync-GB (ours)", MINT, "o"),
    ("tcn", RAW, "SyncNet-TCN", LAVENDER, "^"),
)
TRANSFER_COLORS = (LAVENDER, MINT)
FAMILIES = {"shallow": MINT, "neural": LAVENDER, "hybrid": SKY}
ACCURACY_STYLES = (
    ("Overall", "o", SKY[1], SKY[1]),
    ("Coupling", "D", "white", PEACH[1]),
)


def phase_panel(ax, rows):
    for _, method, _, (fill, edge), marker in WINDOW_MODELS:
        valid = sorted(
            (row for row in rows if row["method"] == method and row["status"] == "ok"),
            key=lambda row: float(row["phi_center"]),
        )
        x, y, lo, hi = np.array([
            [float(row[key]) for key in ("phi_center", "ens_auroc", "ens_ci95_lo", "ens_ci95_hi")]
            for row in valid
        ]).T
        assert np.array_equal(x, np.arange(0.25, 2.01, 0.25))
        assert np.all((lo <= y) & (y <= hi))
        ax.fill_between(x, lo, hi, color=fill, alpha=0.35, lw=0)
        ax.plot(x, y, color=edge, marker=marker, ms=3.8, lw=1.35,
                mfc="white" if method == RAW else edge)
    chance(ax)
    ax.set(xlim=(0.18, 2.07), ylim=(0.45, 0.93), xticks=x,
           xticklabels=[f"{value:g}" for value in x], yticks=np.arange(0.5, 0.91, 0.1),
           xlabel="AIST++ phase shift φ (beats)", ylabel="Shift AUROC")


def window_panel(ax, windows):
    rows = sorted(windows.values(), key=lambda row: row["clip_len_sec"])
    x = np.arange(len(rows))
    for offset, (key, _, _, (fill, edge), marker) in zip((-0.18, 0.18), WINDOW_MODELS):
        five = [row[key]["five_fault_auroc"] for row in rows]
        full = [row["aliasing"][f"{key}_full_beat_auroc"] for row in rows]
        ax.bar(x + offset, five, width=0.34, facecolor=fill, edgecolor=edge, lw=0.75)
        ax.plot(x + offset, full, color=edge, ls=DASH, lw=1.25,
                marker=marker, ms=3, mfc="white", zorder=5)
    chance(ax)
    ax.set(xlabel="FineDance window (s)", ylabel="AUROC", xticks=x,
           xticklabels=[f"{row['clip_len_sec']:g}" for row in rows],
           ylim=(0, 0.85), yticks=[0, 0.25, 0.5, 0.75])


def transfer_panel(ax, transfer):
    scores = {method: [transfer[direction][method]["metrics"]["five_fault_auroc"]
                       for direction in DIRECTIONS] for method in TRANSFER_MODELS}
    methods = sorted(scores, key=lambda method: np.mean(scores[method]), reverse=True)
    positions = np.arange(len(methods))
    canonical = "Canonical 4x3 Cross-correlation TCN"
    for index, (offset, (fill, edge)) in enumerate(zip((-0.205, 0.205), TRANSFER_COLORS)):
        values = np.array([scores[method][index] for method in methods])
        coordinates = positions + offset
        ax.barh(coordinates, values - CHANCE, height=0.37, left=CHANCE,
                color=fill, edgecolor=edge, lw=0.72, zorder=3)
        winner = methods[np.argmax(values)]
        for method in (winner, canonical):
            i = methods.index(method)
            ax.annotate(f"{values[i]:.3f}", (values[i], coordinates[i]),
                        xytext=(3, 1.8 if index == 0 else -1.8), textcoords="offset points", va="center",
                        color=edge, fontweight="bold" if method == winner else "normal")
    chance(ax, horizontal=False)
    ax.set(ylim=(len(methods) - 0.48, -0.52), xlim=(0.47, 0.72),
           xticks=[0.50, 0.55, 0.60, 0.65], yticks=positions,
           yticklabels=[TRANSFER_MODELS[method] for method in methods],
           xlabel="Zero-shot overall AUROC")
    ax.tick_params(axis="y", length=0)


def latency_panel(ax, rows):
    for index, (_, _, latency, family) in enumerate(rows):
        fill, edge = FAMILIES[family]
        ax.barh(index, latency, height=0.76, facecolor=fill, edgecolor=edge, lw=0.7, zorder=3)
        if family == "hybrid":
            ax.annotate(f"{latency:.2f}", (latency, index), xytext=(-2.5, 0),
                        textcoords="offset points", ha="right", va="center")
    model_ticks(ax, rows)
    ax.set(xlabel="CPU latency (ms)", xlim=(0, 4.15), xticks=[0, 1, 2, 3, 4])


def accuracy_panel(ax, rows):
    positions = np.arange(len(rows))
    scores = np.array([row[1] for row in rows])
    for index, (offset, (_, marker, fill, edge)) in enumerate(
        zip((-0.19, 0.19), ACCURACY_STYLES)
    ):
        y = positions + offset
        values = scores[:, index]
        ax.hlines(y, 0.4, values, color=edge, lw=0.68)
        ax.plot(values, y, ls="none", marker=marker, ms=2.9, color=edge, mfc=fill)
    model_ticks(ax, rows)
    chance(ax, horizontal=False)
    ax.set(xlim=(0.4, 0.96), xticks=[0.5, 0.7, 0.9], xlabel="AIST++ 3-fold AUROC")
    ax.tick_params(axis="y", labelleft=False)


def legends(fig):
    method_handles = [
        Line2D([], [], lw=1.25, marker=marker, ms=3.6, color=edge, label=label)
        for _, _, label, (_, edge), marker in WINDOW_MODELS
    ] + [
        Line2D([], [], lw=1.25, color=INK, ls=DASH, label="Full beat"),
        Line2D([], [], lw=0.85, color=GRAY, ls=CHANCE_DASH, label="Chance (0.50)"),
    ]
    comparison_handles = [
        Patch(facecolor=fill, edgecolor=edge, label=label)
        for label, (fill, edge) in zip(DIRECTIONS.values(), TRANSFER_COLORS)
    ] + [
        Line2D([], [], lw=0.8, marker=marker, ms=3, mfc=fill, color=edge, label=label)
        for label, marker, fill, edge in ACCURACY_STYLES
    ] + [
        Patch(facecolor=fill, edgecolor=edge, label=f"{family.title()} CPU")
        for family, (fill, edge) in FAMILIES.items()
    ]
    for handles, y in ((method_handles, 0.30), (comparison_handles, 0.04)):
        fig.legend(handles=handles, loc="lower center",
                   bbox_to_anchor=(0.5, y / fig.get_figheight()), frameon=False,
                   ncol=len(handles), borderaxespad=0, handlelength=1.05,
                   columnspacing=0.75, handletextpad=0.32)


def render(sources, size):
    # Reserve space for full model labels at the manuscript print scale.
    fig = plt.figure(figsize=size)
    top, top_height, lower, lower_height = 4.21, 1.30, 1.00, 2.69
    transfer_ax = axes_in(fig, 1.36, lower, 1.72, lower_height)
    latency_ax = axes_in(fig, 4.61, lower, 0.92, lower_height)
    accuracy_ax = axes_in(fig, 5.68, lower, 1.12, lower_height)
    phase_ax = axes_in(fig, 0.60, top, 2.63, top_height)
    window_ax = axes_in(fig, 4.02, top, 2.80, top_height)
    phase_panel(phase_ax, sources["phase"])
    window_panel(window_ax, sources["windows"]["finedance_window_length"])
    transfer_panel(transfer_ax, sources["transfer"])
    rows = list(cost_rows(sources, extended=True))
    assert len(rows) == 12
    accuracy_panel(accuracy_ax, rows)
    latency_panel(latency_ax, rows)
    panel_letter(fig, 0.12, top + top_height + 0.071, "a")
    panel_letter(fig, 3.49, top + top_height + 0.071, "b")
    panel_letter(fig, 0.16, lower + lower_height + 0.078, "c")
    panel_letter(fig, 3.24, lower + lower_height + 0.078, "d")
    for label in fig.texts:
        label.set_fontsize(12)
    legends(fig)
    return fig


def export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(obj.get_text(), obj.get_window_extent(renderer))
              for obj in fig.findobj(Text) if obj.get_visible() and obj.get_text().strip()]
    for label, box in labels:
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), label
    for (name, box), (other_name, other_box) in combinations(labels, 2):
        assert not box.overlaps(other_box), (name, other_name)
    for ax in fig.axes:
        assert all(not ax.spines[side].get_visible() for side in ("top", "right"))
        assert all(patch.get_hatch() is None for patch in ax.patches)
    assert all(contrast_on_white(edge) >= 4.5 for _, edge in (MINT, LAVENDER))

    pdf_path, png_path = stem.with_suffix(".pdf"), stem.with_suffix(".png")
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png_path, dpi=300)
    with fitz.open(pdf_path) as doc:
        page, = doc
        assert np.allclose([page.rect.width / 72, page.rect.height / 72], fig.get_size_inches())
        spans = [span for block in page.get_text("dict")["blocks"] if block["type"] == 0
                 for line in block["lines"] for span in line["spans"]]
        min_font = min(span["size"] for span in spans)
        # sn-jnl iicol uses a 160 mm text block. Check the smaller placement.
        printed = min_font * (0.78 * 160 / 25.4 * 72) / page.rect.width
        assert printed >= 7.5, printed
        for a, b in combinations(spans, 2):
            assert not fitz.Rect(a["bbox"]).intersects(fitz.Rect(b["bbox"])), (a, b)
        assert not any("PatternType" in doc.xref_get_keys(i) for i in range(1, doc.xref_length()))

        assert all(page.rect.contains(fitz.Rect(span["bbox"])) for span in spans)
        fonts = page.get_fonts()
        assert fonts and all(font[2] == "Type0" and doc.extract_font(font[0])[1] == "ttf"
                             for font in fonts)
        assert all(doc.extract_font(font[0])[3] for font in fonts)
        assert not page.get_images() and "\ufffd" not in page.get_text()
        # Check actual PDF strokes and text. Pastel face colors and white
        # marker interiors intentionally use contrasting outlines.
        strokes = [path["color"] for path in page.get_drawings() if path["type"] in ("s", "fs")]
        text_colors = [f"#{span['color']:06x}" for span in spans]
        min_contrast = min(map(contrast_on_white, strokes + text_colors))
        assert min_contrast >= 4.2, min_contrast
    with Image.open(png_path) as image:
        assert np.allclose(image.info["dpi"], (300, 300), atol=0.01)
        assert np.allclose(image.size, fig.get_size_inches() * 300, atol=1)
    print(f"{stem.name}: minimum printed text {printed:.2f} pt, "
          f"minimum stroke/text contrast {min_contrast:.2f}:1")


def main():
    plan, sources = load_sources()
    with plt.rc_context({"font.family": "Arial Narrow", "font.size": 10.8,
                         "axes.labelsize": 10.8, "xtick.labelsize": 10.8,
                         "ytick.labelsize": 10.8, "legend.fontsize": 10.8,
                         "axes.edgecolor": GRAY, "axes.grid": False, "pdf.fonttype": 42}):
        fig = render(sources, plan["placement_in"]["candidate_B2"])
        export(fig, OUT / "final_B2_pastel")
        plt.close(fig)
    write_captions()
    for suffix in (".pdf", ".png"):
        src = OUT / ("final_B2_pastel" + suffix)
        dst = ROOT / "submission/figures" / ("Fig4_aliasing_transfer_efficiency" + suffix)
        copyfile(src, dst)
        assert src.read_bytes() == dst.read_bytes()


if __name__ == "__main__":
    main()
