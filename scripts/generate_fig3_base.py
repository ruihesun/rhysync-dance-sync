"""Render and verify the two RhySync Figure 3 bar-chart candidates."""
import csv
import json
from dataclasses import dataclass
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.font_manager import findfont
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures/candidates/fig3_v4_rev"

AUDIO = "Audio-only summary HistGB"
SUMMARY = "Summary-only HistGB"
DUAL = "Dual-branch TCN"
HIST = "Phase-coupling HistGB (ours)"
TCN = "Cross-correlation TCN"
HYBRID = "Hybrid Phase-TCN (ours)"
FUSION = "Late-Fusion HistGB+TCN (ours)"
LR = "Phase-coupling LR"
MODELS = {
    AUDIO: ("Audio-only", "#D9E0E8", "#555D65"),
    SUMMARY: ("Summary-only", "#B4BFC9", "#475059"),
    DUAL: ("Dual TCN", "#D7C7D2", "#7B5C6E"),
    LR: ("Phase LR", "#BBD1C5", "#456454"),
    HIST: ("Phase HistGB", "#6C96A4", "#325561"),
    TCN: ("Xcorr TCN", "#B98489", "#7A464B"),
    HYBRID: ("Hybrid Phase-TCN", "#6886AC", "#314C6E"),
    FUSION: ("Late-Fusion", "#CC947B", "#8A4F36"),
}
AUDIT_MODELS = (AUDIO, SUMMARY, HIST, TCN)
CONTROL_MODELS = (AUDIO, SUMMARY, LR, HIST, TCN, HYBRID)
FAULT_MODELS = (SUMMARY, DUAL, HIST, TCN, HYBRID)
STRESS_MODELS = (HIST, TCN, HYBRID, FUSION)
CELLS = ((1, 1), (1, 0), (0, 1), (0, 0))
CELL_LABELS = ("Shared + Fixed\n(leak)", "Shared + Rand\n(leak)",
               "Disjoint + Fixed", "Disjoint + Rand\n(clean)")
FAULTS = ("audio_shift", "motion_shift", "wrong_music", "speed_warp", "motion_corruption")
FAULT_LABELS = ("Audio\nshift", "Motion\nshift", "Wrong\nmusic", "Speed\nwarp", "Motion\ncorr.")
STRESS = ("Clean motion", "Feature jitter", "Feature dropout", "Temporal smoothing")
STRESS_LABELS = ("Clean", "Jitter", "Dropout\n(8%)", "Smoothing")
CI_KEYS = {HIST: "histgb_vs_summary", TCN: "tcn_vs_summary", HYBRID: "hybrid_vs_summary"}
WM = "auroc_wrong_music"
INK, GRAY, GRID = "#20252B", "#555D65", "#D7DEE6"
WIDTH, DPI, FONT = 6.9, 300, 7.5

CAPTIONS = {
    "candidate_A": (
        "Dashed lines mark chance (0.50), and iso-tempo whiskers anchor paired 20-track "
        "95% difference intervals at Summary-only. Per-fault whiskers show seed SD "
        "or Hybrid three-fold SD with observed fold scores, and motion stress uses fold 0."
    ),
    "candidate_B": (
        "Dashed lines mark chance (0.50), and iso-tempo whiskers anchor paired 20-track "
        "95% difference intervals at Summary-only. Per-fault whiskers show seed SD "
        "or Hybrid three-fold SD with fold scores, while matched FAR and motion stress use fold 0."
    ),
}


@dataclass(frozen=True)
class Bar:
    value: float
    interval: tuple = ()
    observations: tuple = ()


def load_data(plan):
    def read_csv(source):
        with (ROOT / plan["sources"][source]).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def read_json(source):
        return json.loads((ROOT / plan["sources"][source]).read_text())

    audit_rows = read_csv("audit")
    fault_rows = read_csv("fault")
    suite = read_json("suite2")
    cv = read_json("cv")["aist_3fold_fair_cv"]
    audit_by_key = {(int(r["shared_tracks"]), int(r["fixed_starts"]), r["method"]): r
                    for r in audit_rows}
    assert len(audit_rows) == len(audit_by_key) == len(CELLS) * len(AUDIT_MODELS)
    audit = []
    for cell in CELLS:
        group = {}
        for method in AUDIT_MODELS:
            row = audit_by_key[(*cell, method)]
            # Pooled AUROC SD cannot describe wrong-music AUROC dispersion.
            value = float(row[f"{WM}_mean"])
            sd = row.get(f"{WM}_sd")
            group[method] = Bar(value, sd_interval(value, float(sd)) if sd else ())
        audit.append(group)

    indexed_faults = {row["method"]: row for row in fault_rows}
    assert len(fault_rows) == len(indexed_faults) == 12
    fault_metrics = {
        method: {fault: (float(row[f"auroc_{fault}_mean"]), float(row[f"auroc_{fault}_sd"]))
                 for fault in FAULTS}
        for method, row in indexed_faults.items()
    }
    assert all(0 <= value <= 1 and sd >= 0
               for row in fault_metrics.values() for value, sd in row.values())
    suite_key = {method: f"{method} (cosine)" if method == TCN else method
                 for method in (*CONTROL_MODELS, FUSION)}
    for method in STRESS_MODELS:
        folds = cv[suite_key[method]]["folds"]
        assert sorted(fold["fold"] for fold in folds) == [0, 1, 2]
        fold0 = next(fold["ensemble"] for fold in folds if fold["fold"] == 0)
        clean = suite["motion_stress_comparison"][STRESS[0]][method]
        assert isclose(fold0["five_fault_auroc"], clean["five_fault_auroc"])
        assert isclose(fold0[WM], suite["matched_far_aist_fold0"][suite_key[method]]["ensemble"][WM])

    hybrid_folds = sorted(cv[HYBRID]["folds"], key=lambda fold: fold["fold"])
    faults = []
    for fault in FAULTS:
        group = {}
        for method in FAULT_MODELS:
            if method == HYBRID:
                points = tuple(fold["ensemble"][f"auroc_{fault}"] for fold in hybrid_folds)
                center = mean(points)
                group[method] = Bar(center, sd_interval(center, stdev(points)), points)
            else:
                value, sd = fault_metrics[method][fault]
                group[method] = Bar(value, sd_interval(value, sd))
        faults.append(group)

    assert suite["iso_tempo_meta"]["test"]["nominal_bpm_diff_after"] == 0
    iso_row = suite["iso_tempo_test_only"]
    iso_trained_row = suite["iso_tempo_trained"]
    assert all(0 <= iso_trained_row[m][WM] <= 1 for m in (*AUDIT_MODELS, HYBRID))
    iso = {method: Bar(iso_row[method][WM]) for method in CONTROL_MODELS if method in iso_row}
    for method, key in CI_KEYS.items():
        paired = iso_row["paired_cis_wrong_music"][key]
        reference = iso[SUMMARY].value
        value = iso[method].value
        assert paired["n_clusters"] == 20
        assert isclose(paired["auroc_diff"], value - reference)
        assert isclose(paired["auroc_a"], value) and isclose(paired["auroc_b"], reference)
        iso[method] = Bar(value, tuple(reference + endpoint for endpoint in paired["auroc_ci95"]))

    far = {method: Bar(suite["matched_far_aist_fold0"][suite_key[method]]
                      ["matched_far"]["det_at_far10_coupling"]) for method in CONTROL_MODELS}
    stress = [{m: Bar(suite["motion_stress_comparison"][condition][m]["five_fault_auroc"])
               for m in STRESS_MODELS} for condition in STRESS]
    return audit, iso, far, faults, stress


def sd_interval(value, sd):
    return (value - sd, value + sd) if sd else ()


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FONT, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.55,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0,
        "ytick.major.size": 2.5, "ytick.major.width": 0.55, "xtick.major.pad": 4,
        "ytick.major.pad": 3, "grid.color": GRID, "grid.linewidth": 0.55,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.facecolor": "white",
    })
    for color in {INK, GRAY, *(edge for _, _, edge in MODELS.values())}:
        rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        luminance = sum(c * w for c, w in zip(rgb, (0.2126, 0.7152, 0.0722)))
        assert 1.05 / (luminance + 0.05) >= 4.0, color


def axes(fig, x, y, width, height, limits, ticks, ylabel=None, *, auroc=True):
    fig_h = fig.get_figheight()
    ax = fig.add_axes([x / WIDTH, y / fig_h, width / WIDTH, height / fig_h])
    ax.set(ylim=limits, yticks=ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=4)
    ax.grid(axis="y")
    if auroc:
        ax.axhline(0.50, color=GRAY, lw=0.8, ls=(0, (3, 2)), zorder=4)
    return ax


def panel_letter(ax, letter):
    ax.annotate(f"({letter})", (0, 1), xycoords="axes fraction", xytext=(0, 5),
                textcoords="offset points", ha="left", va="bottom", weight="bold", size=9)


def bars(ax, groups, methods, labels, *, callouts=None, slots=None, stride=None):
    bottom, top = ax.get_ylim()
    slots = slots or [tuple(m for m in methods if m in group) for group in groups]
    stride = stride or 0.82 / max(map(len, slots))
    ax.set(xlim=(-0.5, len(groups) - 0.5), xticks=range(len(groups)), xticklabels=labels)
    for label in ax.get_xticklabels():
        label.set_linespacing(1.06)
    for i, (group, order) in enumerate(zip(groups, slots)):
        for j, method in enumerate(order):
            x = i + stride * (j - (len(order) - 1) / 2)
            _, fill, edge = MODELS[method]
            if method not in group:
                ax.text(x, bottom + 0.018, "–", ha="center", va="bottom", color=GRAY)
                continue
            bar = group[method]
            value = bar.value
            assert bottom <= value <= min(top, 1)
            ax.bar(x, value - bottom, bottom=bottom, width=stride * 0.88,
                   color=fill, edgecolor=edge, linewidth=0.56, zorder=3)
            high = value
            if bar.interval:
                low, high = bar.interval
                assert bottom <= low <= value <= high <= top, (method, bar, bottom, top)
                ax.errorbar(x, value, yerr=[[value - low], [high - value]], fmt="none",
                            ecolor=edge, elinewidth=0.7, capsize=2.0, capthick=0.7, zorder=5)
            if bar.observations:
                assert all(bottom <= point <= top for point in bar.observations)
                jitter = np.linspace(-0.25, 0.25, len(bar.observations)) * stride
                ax.scatter(x + jitter, bar.observations, s=8, facecolor="white",
                           edgecolor=edge, linewidth=0.65, zorder=6)
            if callouts and (i, method) in callouts:
                dx = callouts[i, method]
                ax.annotate(f"{value:.2f}", (x, max(high, .50)), xytext=(dx, 4),
                            textcoords="offset points", ha="center", va="bottom", color=edge)


def audit_panel(ax, audit, iso=None, *, compact=False):
    labels = CELL_LABELS
    if compact:
        labels = ("Shared +\nFixed (leak)", "Shared +\nRand (leak)",
                  "Disjoint +\nFixed", "Disjoint +\nRand (clean)")
    groups = audit if iso is None else [*audit, iso]
    if iso is not None:
        labels = (*labels, "Iso-tempo\n(0 BPM nominal)")
    bars(ax, groups, (*AUDIT_MODELS, HYBRID), labels,
         callouts={(0, AUDIO): 0, (3, AUDIO): 0}, stride=0.155 if compact else 0.165)


def fault_panel(fig, x, y, w, h, faults, letter):
    ax = axes(fig, x, y, w, h, (0, 1.055), (0, .25, .50, .75, 1.0), "Per-fault AUROC")
    bars(ax, faults, FAULT_MODELS, FAULT_LABELS)
    panel_letter(ax, letter)


def stress_panel(fig, x, y, w, h, stress, letter):
    ax = axes(fig, x, y, w, h, (.4, 1.0), (.4, .5, .6, .7, .8, .9, 1), "Five-fault AUROC")
    bars(ax, stress, STRESS_MODELS, STRESS_LABELS, callouts={(2, TCN): -3, (2, HYBRID): 3})
    panel_letter(ax, letter)


def candidate_a(fig, audit, iso, far, faults, stress):
    ax = axes(fig, .60, 2.64, 6.20, 1.51, (.4, 1.0), (.4, .5, .6, .7, .8, .9, 1),
              "Wrong-music AUROC")
    audit_panel(ax, audit, iso)
    panel_letter(ax, "a")
    fault_panel(fig, .60, .69, 2.82, 1.42, faults, "b")
    stress_panel(fig, 4.02, .69, 2.78, 1.42, stress, "c")


def candidate_b(fig, audit, iso, far, faults, stress):
    ax = axes(fig, .60, 2.76, 2.82, 1.49, (.4, 1.0), (.4, .5, .6, .7, .8, .9, 1),
              "Wrong-music AUROC")
    audit_panel(ax, audit, compact=True)
    panel_letter(ax, "a")

    nom = axes(fig, 4.02, 2.76, 1.29, 1.49, (.4, 1.0), (.4, .5, .6, .7, .8, .9, 1))
    det = axes(fig, 5.65, 2.76, 1.15, 1.49, (0, .6), (0, .2, .4, .6), auroc=False)
    bars(nom, [iso], CONTROL_MODELS, ("Iso-tempo wrong-music\nAUROC (nominal 0 BPM)",),
         slots=[CONTROL_MODELS], stride=0.151)
    bars(det, [far], CONTROL_MODELS, ("Coupling detection\nat 10% test FAR",), stride=0.151)
    panel_letter(nom, "b")

    fault_panel(fig, .60, .69, 2.82, 1.50, faults, "c")
    stress_panel(fig, 4.02, .69, 2.78, 1.50, stress, "d")


def legend(fig, *, include_lr):
    methods = [m for m in MODELS if include_lr or m != LR]
    handles = [Patch(facecolor=MODELS[m][1], edgecolor=MODELS[m][2], linewidth=.65)
               for m in methods]
    key = fig.legend(handles, [MODELS[m][0] for m in methods], ncol=len(methods),
                     loc="lower center", bbox_to_anchor=(.5, .095 / fig.get_figheight()),
                     handlelength=1.02, handletextpad=.32, columnspacing=.67,
                     borderpad=0, borderaxespad=0)
    assert len(fig.legends) == 1 and not key.get_frame_on()
    return key


def verify(fig, key, pdf, png, expected_bars):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert len({round(t.get_window_extent(renderer).y0, 2) for t in key.get_texts()}) == 1
    assert key.get_window_extent(renderer).y1 < min(
        ax.get_tightbbox(renderer).y0 for ax in fig.axes
    )
    assert sum(len(ax.patches) for ax in fig.axes) == expected_bars
    assert all(not patch.get_hatch() for ax in fig.axes for patch in ax.patches)
    assert all(not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
               for ax in fig.axes)
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert len(doc) == 1 and not page.get_images()
        assert isclose(page.rect.width, WIDTH * 72, abs_tol=.01)
        assert isclose(page.rect.height, fig.get_figheight() * 72, abs_tol=.01)
        spans = [span for block in page.get_text("dict")["blocks"] if "lines" in block
                 for line in block["lines"] for span in line["spans"] if span["text"].strip()]
        assert min(span["size"] for span in spans) >= FONT - .001
        assert all(page.rect.contains(fitz.Rect(span["bbox"])) for span in spans)
        assert b"/PatternType" not in b"".join(doc.xref_object(x).encode()
                                               for x in range(1, doc.xref_length()))
        # Allow for sub-point rounding in PyMuPDF's text span bounds.
        overlaps = []
        for a, b in combinations(spans, 2):
            ra, rb = fitz.Rect(a["bbox"]), fitz.Rect(b["bbox"])
            overlap = ra & rb
            if overlap.width > .5 and overlap.height > .8:
                overlaps.append((a["text"], b["text"]))
        assert not overlaps, overlaps
        print(f"{pdf.name}: {expected_bars} vector bars, {min(s['size'] for s in spans):.2f} pt "
              f"minimum, {len(overlaps)} text overlaps, no off-page text, one legend row")
    with Image.open(png) as image:
        assert image.width == WIDTH * DPI and abs(image.height - fig.get_figheight() * DPI) <= 1
        assert all(abs(d - DPI) < .1 for d in image.info["dpi"])


def contact_sheet():
    images = [Image.open(OUTPUT / f"candidate_{letter}.png").convert("RGB") for letter in "AB"]
    margin, header, gap = 56, 92, 42
    sheet = Image.new("RGB", (sum(im.width for im in images) + 2 * margin + gap,
                              max(im.height for im in images) + header + margin), "#EEF1F4")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(findfont("DejaVu Sans:weight=bold"), 43)
    x = margin
    for letter, image in zip("AB", images):
        draw.text((x, 27), f"Candidate {letter}", fill=INK, font=font)
        sheet.paste(image, (x, header))
        x += image.width + gap
    sheet.save(OUTPUT / "CONTACT_SHEET_fig3_rev.png", dpi=(DPI, DPI))


def main():
    plan = json.loads((OUTPUT / "STATISTICAL_FIGURE_PLAN.json").read_text())
    assert plan["design_status"] == "DESIGN_READY" and plan["bar_eligibility"] == "ELIGIBLE"
    data = load_data(plan)
    style()
    for letter, draw in (("A", candidate_a), ("B", candidate_b)):
        name = f"candidate_{letter}"
        candidate = plan["candidates"][letter]
        fig = plt.figure(figsize=candidate["size_inches"], dpi=150)
        draw(fig, *data)
        key = legend(fig, include_lr=letter == "B")
        png, pdf = (OUTPUT / f"{name}.{extension}" for extension in ("png", "pdf"))
        fig.savefig(png, dpi=DPI)
        fig.savefig(pdf, metadata={"CreationDate": None})
        verify(fig, key, pdf, png, sum(candidate["bar_counts"]))
        plt.close(fig)
    contact_sheet()
    for caption in CAPTIONS.values():
        assert len(caption.split()) <= 40 and caption.count(". ") <= 1
    (OUTPUT / "captions.json").write_text(json.dumps(CAPTIONS, indent=2) + "\n")


if __name__ == "__main__":
    main()
