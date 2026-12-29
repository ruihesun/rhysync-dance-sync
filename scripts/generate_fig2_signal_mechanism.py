#!/usr/bin/env python3
"""Draw the three Figure 2 candidates from the frozen signal summaries."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/rhysync_experiments/fig2_signal_mechanism.json"
OUTPUT = ROOT / "figures/candidates/fig2_v4"
MOTION = "#20252B"
GRID = "#D7DEE6"
GUIDE = "#697582"
BAND = "#F0F3F6"
CONDITIONS = {
    "aligned": ("Aligned", "#235262", "-", "o"),
    "half_beat": ("Half-beat", "#4D4A78", (0, (4, 2)), "s"),
    "full_beat": ("Full-beat", "#8F4D36", (0, (1, 1.65)), "^"),
}
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.labelsize": 8.8,
    "axes.labelcolor": MOTION,
    "axes.edgecolor": GUIDE,
    "axes.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 3,
    "axes.unicode_minus": True,
    "xtick.color": MOTION,
    "ytick.color": MOTION,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "text.color": MOTION,
    "pdf.fonttype": 42,
    "path.simplify": False,
    "legend.frameon": False,
})


def validate_inputs(plan, data):
    """Check the coordinates, selected clip, and supplied interval arrays."""
    if ROOT / plan["source"] != SOURCE:
        raise ValueError("Figure plan must reference the expected source JSON.")
    clip = data["representative_clip"]
    if data["n_test_sequences"] != 468 or clip["seq_id"] != "gWA_sBM_cAll_d27_mWA4_ch09":
        raise ValueError("Unexpected test population or representative clip.")
    np.testing.assert_array_equal(data["lags_frames"], np.arange(-20, 21))
    np.testing.assert_allclose(data["freqs_hz"], np.arange(1, 14) * 0.4)
    np.testing.assert_allclose(clip["time_sec"], np.arange(150) / 30)
    if (clip["half_beat_frames"], clip["full_beat_frames"]) != (8, 15):
        raise ValueError("Unexpected representative clip shifts.")
    for condition in CONDITIONS:
        for key, size in ((f"onset_{condition}_bp_norm", 150), (f"xcorr_{condition}", 41),
                          ("neg_speed_bp_norm", 150)):
            values = np.asarray(clip[key])
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid representative waveform or correlation: {key}")
        for key, size in (("test_population_xcorr", 41), ("test_population_coherence_real", 13)):
            summary = data[key][condition]
            low, mean, high = (np.asarray(summary[field]) for field in ("ci95_lo", "mean", "ci95_hi"))
            if any(values.shape != (size,) or not np.isfinite(values).all()
                   for values in (low, mean, high)):
                raise ValueError(f"Invalid mean or bounds for {key}/{condition}.")
            if np.any(low > mean) or np.any(mean > high):
                raise ValueError(f"Inverted interval for {key}/{condition}.")


def axes_inches(fig, left, bottom, width, height):
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes((left / fw, bottom / fh, width / fw, height / fh))
    ax.set_axisbelow(True)
    return ax


def panel_letter(ax, letter, dx=-2, dy=5):
    ax.annotate(f"({letter})", (0, 1), xycoords="axes fraction",
                xytext=(dx, dy), textcoords="offset points",
                ha="left", va="bottom", fontsize=9.6, fontweight="bold")


def condition_label(clip, condition):
    frames = 0 if condition == "aligned" else clip[f"{condition}_frames"]
    return f"{CONDITIONS[condition][0]} ({frames:+d} fr)" if frames else "Aligned (0 fr)"


def legend(fig, clip):
    entries = [Line2D([], [], color=MOTION, linewidth=1.35, label="Motion −eₜ")]
    entries.extend(
        Line2D([], [], color=color, linestyle=style, linewidth=1.4,
               label=condition_label(clip, condition).replace(" (", " oₜ ("))
        for condition, (_, color, style, _) in CONDITIONS.items()
    )
    fig.legend(handles=entries, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncols=4, handlelength=2.3, handletextpad=0.5,
               columnspacing=1.55, borderaxespad=0)


def waveform(ax, clip, condition, interval, show_time_ticks):
    """Use the supplied waveform at native sample times and shared amplitude."""
    ylimit = 2.6
    t = np.asarray(clip["time_sec"])
    _, color, style, _ = CONDITIONS[condition]
    period = clip["beat_period_frames"] * np.median(np.diff(t))
    beat_grid = np.arange(t[0], interval[1], period)
    ax.vlines(beat_grid, -ylimit, ylimit, color=GRID, linewidth=0.55, zorder=0)
    ax.axhline(0, color=GRID, linewidth=0.55, zorder=0)
    ax.plot(t, clip["neg_speed_bp_norm"], color=MOTION, linewidth=1.05, zorder=2)
    ax.plot(t, clip[f"onset_{condition}_bp_norm"], color=color, linestyle=style,
            linewidth=1.27, zorder=3)
    ax.set(xlim=interval, ylim=(-ylimit, ylimit), yticks=[-2, 0, 2])
    ax.set_xticks([tick for tick in range(1, 5) if interval[0] <= tick <= interval[1]])
    ax.tick_params(axis="x", labelbottom=show_time_ticks, bottom=show_time_ticks)
    if not show_time_ticks:
        ax.spines["bottom"].set_visible(False)


def stack_waveforms(fig, data, interval, left, bottom, width, height, gap, callouts=False):
    clip = data["representative_clip"]
    lag_zero = data["lags_frames"].index(0)
    for index, (condition, (_, color, _, _)) in enumerate(CONDITIONS.items()):
        ax = axes_inches(fig, left, bottom + (2 - index) * (height + gap), width, height)
        waveform(ax, clip, condition, interval, show_time_ticks=index == 2)
        ax.annotate(condition_label(clip, condition), (0.08, 1), xycoords="axes fraction",
                    xytext=(0, 3), textcoords="offset points", va="bottom", color=color)
        if callouts:
            rho = clip[f"xcorr_{condition}"][lag_zero]
            annotation = f"ρ(0) = {rho:+.2f}".replace("-", "−")
            ax.annotate(annotation, (1, 1), xycoords="axes fraction", xytext=(0, 3),
                        textcoords="offset points", ha="right", va="bottom", color=color)
        if index == 0:
            panel_letter(ax, "a", dx=-22, dy=3)
        elif index == 1:
            ax.set_ylabel("Normalized amplitude")
        else:
            ax.set_xlabel("Clip time (s)")


def row_waveforms(fig, clip, interval):
    for index, (condition, (label, color, _, _)) in enumerate(CONDITIONS.items()):
        ax = axes_inches(fig, 0.58 + index * 1.40, 2.23, 1.25, 0.97)
        waveform(ax, clip, condition, interval, show_time_ticks=True)
        ax.annotate(label, (0.5, 1), xycoords="axes fraction",
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=color)
        if index == 0:
            ax.set_ylabel("Normalized amplitude")
            panel_letter(ax, "a")
        else:
            ax.tick_params(axis="y", labelleft=False, left=False)
        if index == 1:
            ax.set_xlabel("Clip time (s)")


def correlation_axes(ax, data, letter, *, clip_only=False, period_ticks=True):
    lags = np.asarray(data["lags_frames"])
    clip = data["representative_clip"]
    ax.axhline(0, color=GUIDE, linewidth=0.65)
    ax.axvline(0, color=GUIDE, linewidth=0.72, linestyle=(0, (4, 3)), zorder=2)
    ax.set(xlim=(-20, 20), xticks=[-20, -10, 0, 10, 20],
           xlabel="Lag τ (frames)", ylabel="Clip ρ(τ)" if clip_only else "Mean ρ(τ)")
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    if clip_only:
        ax.set(ylim=(-0.84, 0.84), yticks=[-0.6, 0, 0.6])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    else:
        ax.set(ylim=(-0.11, 0.132), yticks=[-0.10, -0.05, 0, 0.05, 0.10])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    if period_ticks:
        period = clip["full_beat_frames"]
        ax.vlines([-period, period], 0.945, 1, transform=ax.get_xaxis_transform(),
                  color=GUIDE, linewidth=0.85, zorder=2)
    # Paint all intervals before all center lines, preserving line contrast.
    if not clip_only:
        for condition, (_, color, _, _) in CONDITIONS.items():
            summary = data["test_population_xcorr"][condition]
            ax.fill_between(lags, summary["ci95_lo"], summary["ci95_hi"], color=color,
                            alpha=0.15, linewidth=0)
    for condition, (_, color, style, marker) in CONDITIONS.items():
        mean = (clip[f"xcorr_{condition}"] if clip_only
                else data["test_population_xcorr"][condition]["mean"])
        ax.plot(lags, mean, color=color, linestyle=style, linewidth=1.35, zorder=3)
        zero = np.flatnonzero(lags == 0)[0]
        ax.plot(0, mean[zero], marker=marker, markersize=3.7, color=color,
                markeredgewidth=0.45, markeredgecolor="white", linestyle="none", zorder=4)
    panel_letter(ax, letter)


def spectral_axes(ax, data, letter):
    f = np.asarray(data["freqs_hz"])
    ax.axvspan(0.8, 4.4, color=BAND, linewidth=0, zorder=0)
    ax.axhline(0, color=GUIDE, linewidth=0.65, zorder=2)
    ax.axvline(data["representative_clip"]["bpm"] / 60, color=GUIDE,
               linewidth=0.72, linestyle=(0, (4, 3)), zorder=2)
    ax.set(xlim=(0.4, 5.2), ylim=(-0.159, 0.175),
           xticks=[0.4, 2.0, 3.6, 5.2], yticks=[-0.10, 0, 0.10],
           xlabel="Frequency (Hz)", ylabel="Mean Re{C(f)}")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    for condition, (_, color, _, _) in CONDITIONS.items():
        summary = data["test_population_coherence_real"][condition]
        ax.fill_between(f, summary["ci95_lo"], summary["ci95_hi"], color=color,
                        alpha=0.15, linewidth=0)
    for condition, (_, color, style, marker) in CONDITIONS.items():
        mean = data["test_population_coherence_real"][condition]["mean"]
        ax.plot(f, mean, color=color, linestyle=style, linewidth=1.3,
                marker=marker, markersize=2.75, markeredgewidth=0, clip_on=False, zorder=3)
    panel_letter(ax, letter)


def make_candidate(candidate, plan, data):
    fig = plt.figure(figsize=(plan["width_in"], plan["height_in"][candidate]))
    interval = plan["windows_sec"][candidate]
    if candidate == "A":
        stack_waveforms(fig, data, interval, 0.52, 0.70, 1.68, 0.43, 0.15)
        correlation_axes(axes_inches(fig, 2.87, 0.70, 1.59, 1.59), data, "b")
        spectral_axes(axes_inches(fig, 5.20, 0.70, 1.51, 1.59), data, "c")
    elif candidate == "B":
        row_waveforms(fig, data["representative_clip"], interval)
        correlation_axes(axes_inches(fig, 5.21, 2.23, 1.50, 0.97), data, "b",
                         clip_only=True)
        correlation_axes(axes_inches(fig, 0.71, 0.70, 2.41, 1.00), data, "c")
        spectral_axes(axes_inches(fig, 4.08, 0.70, 2.63, 1.00), data, "d")
    else:
        stack_waveforms(fig, data, interval, 0.54, 0.70, 2.60, 0.63, 0.21, callouts=True)
        correlation_axes(axes_inches(fig, 4.07, 2.10, 2.64, 0.92), data, "b")
        spectral_axes(axes_inches(fig, 4.07, 0.70, 2.64, 0.88), data, "c")
    legend(fig, data["representative_clip"])
    return fig


def contact_sheet(paths):
    images = [Image.open(path).convert("RGB") for path in paths]
    margin = 76
    header = 90
    gap = 52
    width = images[0].width + 2 * margin
    height = 2 * margin + len(images) * header + (len(images) - 1) * gap
    height += sum(im.height for im in images)
    sheet = Image.new("RGB", (width, height), "#F0F3F6")
    label_font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", 40)
    draw = ImageDraw.Draw(sheet)
    y = margin
    for letter, image in zip("ABC", images):
        draw.text((margin + 5, y + 12), f"Candidate {letter}", font=label_font, fill=MOTION)
        sheet.paste(image, (margin, y + header))
        y += header + image.height + gap
    sheet.save(OUTPUT / "CONTACT_SHEET_fig2.png", dpi=(DPI, DPI))


def main():
    data = json.loads(SOURCE.read_text())
    plan = json.loads((OUTPUT / "STATISTICAL_FIGURE_PLAN.json").read_text())
    validate_inputs(plan, data)
    paths = []
    for candidate in "ABC":
        fig = make_candidate(candidate, plan, data)
        stem = OUTPUT / f"candidate_{candidate}"
        png = stem.with_suffix(".png")
        fig.savefig(png, dpi=DPI, facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
        paths.append(png)
    contact_sheet(paths)


if __name__ == "__main__":
    main()
