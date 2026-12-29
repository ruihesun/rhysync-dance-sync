#!/usr/bin/env python3
"""Export the selected A2 design for RhySync Figure 3."""
import json
import os
import shutil
import tempfile
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean, stdev

# Matplotlib needs a writable cache even when the home directory is read-only.
if "MPLCONFIGDIR" not in os.environ:
    cache = tempfile.TemporaryDirectory(prefix="fig3-mpl-")
    os.environ["MPLCONFIGDIR"] = cache.name
    for index in (Path.home() / ".matplotlib").glob("fontlist-*.json"):
        shutil.copyfile(index, Path(cache.name) / index.name)

import fitz
import generate_fig3_v4_rev as rev
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.ticker import FormatStrFormatter
from PIL import Image

OUT = rev.ROOT / "figures/candidates/fig3_v4"
SIZE = (8.6, 4.7)
W, H = (72 * x for x in SIZE)
FONT = 11.4
DPI = 600
METHOD_STYLES = {
    rev.AUDIO: ("HistGB (Audio)", "#F0F3F6", "#697582"),
    rev.SUMMARY: ("HistGB (Summary)", "#D7DEE6", "#4F5B67"),
    rev.DUAL: ("TCN", "#BAC3CE", "#35404B"),
    rev.TCN: ("SyncNet-TCN", "white", "#4D4A78"),
    rev.HIST: ("RhySync-GB (ours)", "white", "#2E6256"),
    rev.HYBRID: ("RhySync-Feat (ours)", "#235262", "#235262"),
    rev.FUSION: ("RhySync (ours)", "#235262", "#20252B"),
}
INK, GUIDE, GRID = "#20252B", "#697582", "#E2E7ED"


def three_fold_faults():
    source = rev.ROOT / "results/rhysync_experiments/suite1_full14_3fold.json"
    models = json.loads(source.read_text())["models_3fold"]
    groups = [{} for _ in rev.FAULTS]
    # Suite 1 uses historical result keys independently of the legend.
    source_keys = {rev.SUMMARY: "Stream summary HistGB", rev.HIST: "Phase HistGB (ours)"}
    for method in rev.FAULT_MODELS:
        model = models[source_keys.get(method, method)]
        folds = sorted(model["folds"], key=lambda row: row["fold"])
        assert [row["fold"] for row in folds] == [0, 1, 2]
        for group, fault in zip(groups, rev.FAULTS):
            points = tuple(row["ensemble"][f"auroc_{fault}"] for row in folds)
            center, sd = mean(points), stdev(points)
            key = "motion_noise" if fault == "motion_corruption" else fault
            assert isclose(center, model[f"{key}_mean"])
            assert isclose(sd, model[f"{key}_sd"])
            group[method] = rev.Bar(center, (center - sd, center + sd), points)
    return groups


def contrast_on_white(color):
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in to_rgb(color)
    ]
    luminance = sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    return 1.05 / (luminance + 0.05)



A, S, D, P, T, HYP, F = (rev.AUDIO, rev.SUMMARY, rev.DUAL, rev.HIST,
                          rev.TCN, rev.HYBRID, rev.FUSION)
SYMBOL = {A: ("o", ":"), S: ("s", "--"), D: ("D", "-."), P: ("^", "-"),
          T: ("v", "--"), HYP: ("o", "-"), F: ("s", "-")}
PROTOCOLS = ("Shared\nfixed", "Shared\nrandom", "Disjoint\nfixed",
             "Disjoint\nrandom", "Iso-tempo")
FAULTS = ("Audio\nshift", "Motion\nshift", "Wrong\nmusic", "Speed\nwarp", "Motion\nnoise")
STRESS = ("Clean", "Jitter", "Dropout", "Smoothing")


def style(m):
    _, fill, edge = METHOD_STYLES[m]
    marker, line = SYMBOL[m]
    return dict(color=edge, markerfacecolor=fill, markeredgecolor=edge,
                marker=marker, linestyle=line, markersize=6, markeredgewidth=1.1,
                linewidth=1.55)


def legend(fig):
    rows = []
    for methods in ((A, S, D, T), (P, HYP, F)):
        items = []
        for m in methods:
            sample = DrawingArea(25, 10)
            sample.add_artist(Line2D([1, 12.5, 24], [5]*3, markevery=[1], **style(m)))
            label = TextArea(METHOD_STYLES[m][0])
            items.append(HPacker(children=[sample, label], align="center", pad=0, sep=4))
        rows.append(HPacker(children=items, align="center", pad=0, sep=15))
    box = VPacker(children=rows, align="center", pad=0, sep=4)
    fig.add_artist(AnchoredOffsetbox(loc="lower center", child=box, frameon=False,
                   bbox_to_anchor=(.5, 4/H), bbox_transform=fig.transFigure,
                   pad=0, borderpad=0))


def panel(fig, letter, left, right, bottom, top, labels, ylabel=None, limits=None):
    ax = fig.add_axes([left/W, bottom/H, (right-left)/W, (top-bottom)/H])
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=4)
    for tick in ax.get_xticklabels():
        tick.set_linespacing(1.36)
    fig.text((4 if letter != "c" else 318)/W, (top+10)/H, f"({letter})",
             va="top", weight="bold", fontsize=13)
    if limits:
        ax.set_ylim(*limits)
        ax.set_yticks([.5, .65, .8, .95] if letter == "a" else [.5, .7, .9, 1.])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_ylabel(ylabel, va="center", linespacing=1.36)
        ax.yaxis.set_label_coords((-44 if letter == "a" else -43) / (right-left), .44)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.65)
        ax.axhline(.5, color=GUIDE, lw=1, ls=(0, (4, 3)), zorder=2.1)
    return ax


def callout(ax, x, point, m, dx, dy):
    leader = dict(arrowstyle="-", color=style(m)["color"], lw=.9,
                  shrinkA=0, shrinkB=4) if dy < -12 else None
    ax.annotate(f"{point.value:.2f}", (x, point.value), xytext=(dx, dy),
                textcoords="offset points", arrowprops=leader, ha="center", va="center",
                color=style(m)["color"], weight="bold", zorder=8)


def whisker(ax, x, point, m, cap):
    lo, hi = point.interval
    ax.errorbar(x, point.value, yerr=[[point.value-lo], [hi-point.value]],
                fmt="none", ecolor=style(m)["color"], capsize=cap,
                clip_on=False, capthick=1, elinewidth=1.15, zorder=3)


def audit(fig, groups):
    ax = panel(fig, "a", 63, 609, 223, 326, PROTOCOLS, "Wrong music\nAUROC", (.34, .975))
    ax.set_xlim(-.35, 4.35)
    # Separate near-ties horizontally only. Each curve terminates at its own CI.
    offsets = {A: -.035, S: .035, P: -.04, T: .04}
    iso_offsets = {A: -.04, S: .04, P: -.115, T: 0, HYP: .115}
    for m in (*rev.AUDIT_MODELS, HYP):
        x = [] if m == HYP else [j + offsets[m] for j in range(4)]
        x.append(4 + iso_offsets[m])
        y = [g[m].value for g in groups if m in g]
        ax.plot(x, y, **style(m), zorder=4)
        if groups[-1][m].interval:
            whisker(ax, x[-1], groups[-1][m], m, 3.4)
    callout(ax, offsets[A], groups[0][A], A, -19, 3)
    callout(ax, 3+offsets[A], groups[3][A], A, 0, -10)


def ranges(fig, faults):
    ax = panel(fig, "b", 59, 311, 72, 179, FAULTS, "Fault AUROC", (.36, 1.04))
    ax.set_xlim(-.5, 4.5)
    ax.tick_params(axis="x", pad=7)
    for j, group in enumerate(faults):
        for k, m in enumerate(rev.FAULT_MODELS):
            point = group[m]
            x = j + (k-2)*.193 - .035
            whisker(ax, x, point, m, 2)
            props = style(m)
            props.update(markersize=4.1 if m == D else 4.8, linestyle="none")
            ax.plot(x, point.value, **props, zorder=4)
            # A narrow strip beside each whisker keeps even tiny SDs visible.
            ax.scatter(x + np.array([.059, .095, .131]), point.observations,
                       clip_on=False, s=1.45**2, color=props["color"], linewidths=0, zorder=5)


def stress(fig, groups):
    ax = panel(fig, "c", 377, 613, 72, 179, STRESS, "Overall AUROC", (.45, 1.))
    x = np.array([0, 1, 2, 3.22])
    ax.set_xticks(x, STRESS)
    ax.set_xlim(-.52, 3.85)
    for m in rev.STRESS_MODELS:
        y = [g[m].value for g in groups]
        xx = x + {T: -.21, P: -.07, HYP: .07, F: .21}[m]
        ax.plot(xx, y, **style(m), zorder=4)
        if m in (T, HYP):
            dx, dy = (-10, -17) if m == T else (5, 15)
            callout(ax, xx[2], groups[2][m], m, dx, dy)


def verify(path):
    with Image.open(path.with_suffix(".png")) as im:
        assert im.size == tuple(round(v*DPI) for v in SIZE)
        assert all(abs(d - DPI) < .1 for d in im.info["dpi"])
        im.verify()
    with fitz.open(path) as doc:
        page = doc[0]
        assert len(doc) == 1 and not page.get_images()
        assert np.allclose([page.rect.width, page.rect.height], [W, H])
        fonts = page.get_fonts()
        assert fonts and all(doc.extract_font(f[0])[1] == "ttf" for f in fonts)
        spans = [s for b in page.get_text("dict")["blocks"] for l in b["lines"]
                 for s in l["spans"] if s["text"].strip()]
        placed = min(s["size"] for s in spans) * (.83*160/25.4)/SIZE[0]
        assert placed >= 6.8
        assert all(page.rect.contains(fitz.Rect(s["bbox"])) for s in spans)
        for a, b in combinations(spans, 2):
            assert not fitz.Rect(a["bbox"]).intersects(fitz.Rect(b["bbox"])), (a, b)
        print(f"{path.stem}: PNG and vector PDF, minimum placed type {placed:.2f} pt")


def main():
    plan = json.loads((rev.OUTPUT / "STATISTICAL_FIGURE_PLAN.json").read_text())
    assert plan["design_status"] == "DESIGN_READY"
    groups, iso, _, _, stress_data = rev.load_data(plan)
    faults = three_fold_faults()
    assert all(contrast_on_white(c) >= 4.5 for c in
               [INK, GUIDE, *(style(m)["color"] for m in SYMBOL)])
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": FONT,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GUIDE,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig = plt.figure(figsize=SIZE)
        try:
            audit(fig, [*groups, iso])
            ranges(fig, faults)
            stress(fig, stress_data)
            legend(fig)
            path = OUT / "final_A_restrained.pdf"
            fig.savefig(path, metadata={"CreationDate": None})
            fig.savefig(path.with_suffix(".png"), dpi=DPI)
            verify(path)
            submission = rev.ROOT / "submission/figures/Fig3_shortcut_fault_stress"
            submission.parent.mkdir(parents=True, exist_ok=True)
            for asset in (path, path.with_suffix(".png")):
                target = submission.with_suffix(asset.suffix)
                shutil.copyfile(asset, target)
                assert target.read_bytes() == asset.read_bytes()
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
