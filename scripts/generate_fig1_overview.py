#!/usr/bin/env python3
"""Draw the two vector revisions of the selected RhySync Figure 1 layout."""

import json
import math

from PIL import Image, ImageDraw, ImageFont

from generate_fig1_v4_candidates import (
    BODY, FRAME, GUTTER, HEADING, INK, INSET, MARGIN, PANEL_STROKES, ROOT, RULE, SLATE,
    WIDTH, Box, Figure, FEATURES, audit_strip, badge, card, circle,
    faults, feature_glyph, inside, line, lines, panel, path, rail, rect,
    split_bar, waveform,
)

OUTPUT = ROOT / "figures" / "candidates" / "fig1_v4_rev"
TEAL = "#4E7685"
MAUVE = "#95545A"
CREAM_BORDER = "#A5804E"
STEMS = ("candidate_B1", "candidate_B2")
CAPTIONS = {
    "candidate_B1": (
        "Dance–music clips, corpus splits and controlled faults feed phase-coupling descriptors "
        "and screening models. Prediction sketches illustrate aligned and shifted pairs above "
        "shortcut, aliasing, matched-FAR and transfer diagnostics."
    ),
    "candidate_B2": (
        "Dance–music inputs feed phase-coupling descriptors and screening models, with a dedicated "
        "verdict panel illustrating synchronization scores and timing offset. The lower tier shows "
        "shortcut, beat-phase, window-length, matched-FAR and cross-corpus diagnostics."
    ),
}

# Projected joints of one pose. The planted foot is the timing anchor.
POSE = {
    "neck": (-4, -68), "chest": (-2, -57), "pelvis": (5, -38),
    "left shoulder": (-15, -62), "left elbow": (-26, -76),
    "left wrist": (-24, -94), "left hand": (-20, -100),
    "right shoulder": (11, -62), "right elbow": (27, -51),
    "right wrist": (41, -62), "right hand": (46, -66),
    "left hip": (0, -36), "left knee": (-6, -17), "left ankle": (0, -3),
    "left foot": (0, 0), "right hip": (11, -38), "right knee": (32, -42),
    "right ankle": (25, -24), "right foot": (33, -24),
}
BONES = (
    ("left hand", "left wrist", "left elbow", "left shoulder", "neck",
     "right shoulder", "right elbow", "right wrist", "right hand"),
    ("neck", "chest", "pelvis"),
    ("left foot", "left ankle", "left knee", "left hip", "pelvis",
     "right hip", "right knee", "right ankle", "right foot"),
)


def dancer(fig, x, ground, scale, accent=TEAL):
    """Draw the same projected skeleton at each point on the beat timeline."""
    for chain in BONES:
        points = [POSE[joint] for joint in chain]
        coords = " L".join(f"{x + dx * scale:.2f},{ground + dy * scale:.2f}" for dx, dy in points)
        path(fig, "M" + coords, width=1.45)
    line(fig, x - 4 * scale, ground - 68 * scale, x - 5 * scale, ground - 73 * scale,
         color=INK, width=1.45)
    circle(fig, x - 7 * scale, ground - 82 * scale, 8.4 * scale, width=1.45)
    for joint, (dx, dy) in POSE.items():
        if joint.endswith(("hand", "foot")):
            continue
        circle(fig, x + dx * scale, ground + dy * scale, max(1.3, 2.05 * scale),
               fill=accent, stroke="#FFFFFF", width=0.55)


def eighth_notes(fig, x, y):
    """Two flat note heads with stems joined by a single eighth-note beam."""
    for dx, dy in ((0, 3), (13, 0)):
        fig.parts.append(
            f'<ellipse cx="{x + dx}" cy="{y + dy}" rx="3.65" ry="2.5" fill="{INK}" '
            f'transform="rotate(-20 {x + dx} {y + dy})"/>'
        )
        line(fig, x + dx + 3, y + dy, x + dx + 3, y + dy - 13, color=INK, width=1.4)
    path(fig, f"M{x+3},{y-10} l13,-3 v3 l-13,3 Z", color=INK, fill=INK, width=0.25)


def music(fig, x, y, width):
    """An illustrative waveform above its beat pulse track."""
    line(fig, x, y + 30, x + width, y + 30)
    points = []
    for i in range(121):
        t = i / 120
        envelope = 0.1 + sum(
            amplitude * math.exp(-((t - center) / spread) ** 2)
            for amplitude, center, spread in ((0.8, 0.17, 0.095), (0.95, 0.43, 0.075),
                                               (0.62, 0.66, 0.10), (0.80, 0.84, 0.06))
        )
        sample = (math.sin(2 * math.pi * 14 * t) + 0.22 * math.sin(2 * math.pi * 23 * t)) / 1.22
        points.append(f"{x + t * width:.2f},{y + 30 - 16 * envelope * sample:.2f}")
    path(fig, "M" + " L".join(points), color=INK, width=1.35)
    line(fig, x, y + 59, x + width, y + 59)
    for beat in (0.17, 0.39, 0.61, 0.83):
        tick = x + width * beat
        line(fig, tick, y + 59, tick, y + 47, color=TEAL, width=1.45)
    eighth_notes(fig, x + width * 0.56, y + 7)


def paired_scene(fig, box, *, dedicated):
    x, y = box.x, box.y
    divide = x + box.w * 0.52
    motion_x = (x + divide) / 2
    audio_x = (divide + box.right) / 2
    ground = box.bottom - 42
    lines(fig, x + 12, y + 20, "Paired clips", size=17, bold=True)
    lines(fig, box.right - 12, y + 20, "5 s · 30 fps", anchor="end")
    line(fig, divide, y + 36, divide, box.bottom - 10)
    line(fig, motion_x - 46, ground, motion_x + 46, ground, color=RULE, width=1.15)
    dancer(fig, motion_x - 6, ground, 0.90 if dedicated else 0.77)
    music(fig, divide + 17, ground - 63, box.right - divide - 34)
    for cx, title, symbol in ((motion_x, "3D dance skeleton", "M (150×36)"),
                              (audio_x, "Music audio", "A (150×14)")):
        lines(fig, cx, box.bottom - 26, title, size=15.4, bold=True, anchor="middle")
        lines(fig, cx, box.bottom - 8, symbol, anchor="middle")


def corpus_splits(fig, box, *, dedicated):
    x = box.x + 12
    w = box.w - 24
    y = box.y + (34 if dedicated else 27)
    lines(fig, x, y, "AIST++", size=17, bold=True)
    lines(fig, x + w, y, "Tracks · 3 folds", anchor="end")
    split_bar(fig, x, y + 6, w, (20, 20, 20), [x + w * i / 6 for i in (1, 3, 5)])
    lines(fig, x, y + 53, "FineDance", size=17, bold=True)
    lines(fig, x + w, y + 53, "Isolated sequences", anchor="end")
    split_bar(fig, x, y + 59, w, (140, 18, 45), [x + w * i / 203 for i in (70, 149, 180.5)])
    lines(fig, box.cx, box.bottom - 8, "AIST++ tempo-interleaved track-disjoint", anchor="middle")


def descriptor_card(fig, box, *, dedicated):
    x, y = box.x, box.y
    badge(fig, box, x + 9, y + 7, "signal")
    lines(fig, x + 53, y + 23, "Rhythm envelopes", size=17, bold=True)
    lines(fig, x + 53, y + 43, "Bandpass 0.8–4.5 Hz")
    if not dedicated:
        lines(fig, box.right - 10, y + 23, "184d", bold=True, anchor="end")
    for index, label in enumerate(("Speed eₜ", "Onset oₜ", "Beat pulse bₜ")):
        mid = y + 57 + 17 * index
        first = x + 113
        last = box.right - 12
        lines(fig, x + 11, mid + 4, label, size=15.4)
        line(fig, first, mid, last, mid)
        if index < 2:
            waveform(fig, first, mid - 7, last - first, 14, phase=0.65 + index, color=(SLATE, TEAL)[index])
        else:
            for tick in (0.13, 0.37, 0.61, 0.85):
                px = first + (last - first) * tick
                line(fig, px, mid, px, mid - 8, color=TEAL, width=1.45)
    x += 10
    y += 104
    w = box.right - 10 - x
    h = box.bottom - 8 - y
    split = x + w - 42
    rect(fig, x, y, w, h, radius=3)
    line(fig, split, y, split, y + h)
    for index, (name, dims, detail, icon) in enumerate(FEATURES):
        row = y + h * index / len(FEATURES)
        if index:
            line(fig, x, row, x + w, row)
        feature_glyph(fig, x + 3, row + 11, icon)
        lines(fig, x + 29, row + 14, name, size=15.4, bold=True)
        lines(fig, x + 29, row + 30, detail, size=15.4)
        lines(fig, (split + x + w) / 2, row + 22, dims, size=15.4, bold=True, anchor="middle")


def screening_models(fig, box):
    """The two screening paths feed feature fusion and score fusion."""
    inset = 8
    lane_gap = 20
    w = (box.w - 2 * inset - lane_gap) / 2
    left = box.x + inset
    right = left + w + lane_gap
    y_top = box.y + 15
    y_bottom = box.cy + 7
    h = y_bottom - y_top - 12
    model_nodes = (
        Box(left, y_top, w, h, "RhySync-GB"),
        Box(left, y_bottom, w, h, "SyncNet-TCN"),
        Box(right, y_top, w, h, "RhySync-Feat"),
        Box(right, y_bottom, w, h, "RhySync"),
    )
    labels = ("RhySync-GB", "SyncNet-TCN", "RhySync-Feat", "RhySync")
    for node, label in zip(model_nodes, labels):
        rect(fig, node.x, node.y, node.w, node.h, radius=5, stroke=FRAME, width=1.4)
        fig.chips.append(node)
        lines(fig, node.cx, node.y + 21, label, size=15.4, bold=True, anchor="middle")
    hist, tcn, hybrid, late = model_nodes
    badge(fig, box, hist.cx - 18, hist.y + 44, "tree")
    lines(fig, hist.cx, hist.bottom - 8, "184d", anchor="middle")
    px = tcn.x + 18
    py = tcn.y + 61
    w = tcn.w - 36
    line(fig, px, py + 5, px + w, py + 5)
    path(fig, f"M{px},{py+3} q{w*.16},8 {w*.30},2 t{w*.20},-13 t{w*.23},9 t{w*.27},0",
         color=TEAL, width=1.4)
    lines(fig, tcn.cx, tcn.bottom - 8, "Offset head", anchor="middle")
    lines(fig, hybrid.cx, hybrid.bottom - 27, "Descriptors and\nlag features", anchor="middle")
    lines(fig, late.cx, late.bottom - 27, "HistGB and\nTCN logits", anchor="middle")
    branch_x = (hist.right + hybrid.x) / 2
    fig.connector([(hist.right, hist.cy), (hybrid.x, hist.cy)])
    fig.connector([(tcn.right, tcn.cy), (late.x, tcn.cy)])
    fig.connector([(branch_x, hist.cy), (branch_x, tcn.cy)], head=False)
    return hist, tcn


def lag_arrow(fig, start, end, y):
    line(fig, start, y, end, y, color=MAUVE, width=1.35)
    path(fig, f"M{end-4},{y-3} L{end},{y} L{end-4},{y+3}", color=MAUVE, width=1.35)
    line(fig, start, y - 3, start, y + 3, color=TEAL, width=1.25)
    lines(fig, (start + end) / 2, y + 20, "τ̂", size=17, color=MAUVE, anchor="middle")


def prediction_row(fig, box, ground, *, shifted, dedicated):
    accent = MAUVE if shifted else TEAL
    beat = box.x + 42
    landing = beat + 36 if shifted else beat
    start, end = box.x + 12, box.x + 114
    line(fig, start, ground, end, ground, color=RULE, width=1.05)
    for tick in (start + 6, end - 7):
        line(fig, tick, ground - 5, tick, ground + 4)
    line(fig, beat, ground - 18, beat, ground + 6, color=TEAL, width=1.5)
    dancer(fig, landing, ground, 0.66 if dedicated else 0.58, accent)
    circle(fig, landing, ground, 2.4, fill=accent, stroke="#FFFFFF", width=0.6)
    if shifted:
        lag_arrow(fig, beat, landing, ground + 11)

    x = box.x + 123
    icon_y = ground - 43
    if shifted:
        path(fig, f"M{x},{icon_y-4} l8,8 m0,-8 l-8,8", color=accent, width=1.5)
    else:
        path(fig, f"M{x},{icon_y} l3,4 7,-8", color=accent, width=1.5)
    lines(fig, x + 15, icon_y + 5, "Desync" if shifted else "Aligned", size=17, bold=True)
    lines(fig, x, ground - 15, "p ≈ 0" if shifted else "p ≈ 1", size=17)
    w = box.right - x - 13
    rect(fig, x, ground - 5, w, 7, fill="#EEF2F3", stroke=RULE, radius=2, width=0.9)
    rect(fig, x + 1, ground - 4, (w - 2) * (0.08 if shifted else 0.95), 5,
         fill=accent, stroke=accent, radius=1.4, width=0)
    if shifted and dedicated:
        y = ground + 23
        path(fig, f"M{x},{y} v-12 h10 l-3,4 3,4 h-10", color=MAUVE, width=1.35)
        lines(fig, x + 15, y, "Fault flag", size=15.4, color=MAUVE)


def predictions(fig, box, *, dedicated):
    title = "Illustrative scores" if dedicated else "Sync Prediction"
    lines(fig, box.x + 12, box.y + 23, title, size=17, bold=True)
    if not dedicated:
        lines(fig, box.x + 12, box.y + 42, "Illustrative scores", size=15.4)
    line(fig, box.x + 12, box.cy + 10, box.right - 12, box.cy + 10)
    prediction_row(fig, box, box.cy - 7, shifted=False, dedicated=dedicated)
    prediction_row(fig, box, box.bottom - 39, shifted=True, dedicated=dedicated)


def top_tier(fig, full_width, *, dedicated):
    height = 212 if dedicated else 198
    group = panel(fig, "coral", MARGIN, MARGIN, full_width, height, wide=True)
    x, y, _, h = inside(group, 39, INSET)
    widths = (328, 312, 300) if dedicated else (286, 344, 310)
    paired = card(fig, group, "Paired dance–music scene", x, y, widths[0], h)
    data = card(fig, group, "Corpus splits", paired.right + GUTTER, y, widths[1], h)
    corruptions = card(fig, group, "Desynchronization faults", data.right + GUTTER, y, widths[2], h)
    paired_scene(fig, paired, dedicated=dedicated)
    corpus_splits(fig, data, dedicated=dedicated)
    faults(fig, corruptions, y + (24 if dedicated else 17), h - (37 if dedicated else 29),
           motion_label="Motion noise")
    return group


class VerdictFigure(Figure):
    def text(self, x, y, s, size=16.45, **kwargs):
        # Two drawing units per point, scaled by 0.7919 at 0.88 textwidth.
        super().text(x, y, s, max(size, 16.45), **kwargs)


def make_candidate(*, dedicated):
    fig = VerdictFigure(7.00, 5.05) if dedicated else Figure(7.00, 4.95)
    full_width = WIDTH - 2 * MARGIN
    top = top_tier(fig, full_width, dedicated=dedicated)
    y = top.bottom + GUTTER
    audit_y = fig.H - MARGIN - 172
    h = audit_y - GUTTER - y
    blue_w = 328 if dedicated else round(0.42 * (full_width - GUTTER))
    mint_w = 390 if dedicated else full_width - GUTTER - blue_w
    if dedicated:
        fig.style["ink"] = PANEL_STROKES["blue"]
        blue = fig.group("Explicit 184d Descriptors", MARGIN, y, blue_w, h,
                         role="blue", heading=False)
        fig.style["ink"] = INK
        lines(fig, blue.x + INSET, y + 26, blue.name, size=HEADING, bold=True)
    else:
        blue = panel(fig, "blue", MARGIN, y, blue_w, h, wide=True)
    mint = panel(fig, "mint", blue.right + GUTTER, y, mint_w, h, wide=True)
    desc = card(fig, blue, "Descriptor blocks", *inside(blue, 39, INSET))
    descriptor_card(fig, desc, dedicated=dedicated)
    x, cy, w, ch = inside(mint, 39, INSET)
    if dedicated:
        cream_x = mint.right + GUTTER
        cream_width = WIDTH - MARGIN - cream_x
        fig.style["ink"] = CREAM_BORDER
        cream = fig.group("Sync Screening Verdict", cream_x, y, cream_width, h,
                          role="cream", heading=False)
        fig.style["ink"] = INK
        lines(fig, cream.x + INSET, y + 26, cream.name, size=HEADING, bold=True)
        model = card(fig, mint, "Screening and hybrid models", x, cy, w, ch)
        scene = card(fig, cream, "Synchronization prediction", *inside(cream, 39, INSET))
    else:
        scene_w = 212
        model = card(fig, mint, "Screening and hybrid models", x, cy, w - scene_w - 18, ch)
        scene = card(fig, mint, "Synchronization prediction", model.right + 18, cy, scene_w, ch)
    hist, tcn = screening_models(fig, model)
    predictions(fig, scene, dedicated=dedicated)
    rail(fig, [(desc.right, hist.cy), (hist.x, hist.cy)])
    rail(fig, [(model.right, model.cy), (scene.x, scene.cy)])
    for g in (blue, mint):
        rail(fig, [(g.cx, top.bottom), (g.cx, g.y)])
    audit = panel(fig, "lavender", MARGIN, audit_y, full_width, 172, wide=True)
    audit_strip(fig, audit)
    rail(fig, [(scene.cx, mint.bottom), (scene.cx, audit.y)])
    return fig


def contact_sheet():
    width, pad, gap, header = 1600, 40, 48, 96
    previews = []
    for stem in STEMS:
        with Image.open(OUTPUT / f"{stem}.png") as image:
            size = (width, round(image.height * width / image.width))
            previews.append(image.resize(size, Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (2 * width + 2 * pad + gap, header + max(i.height for i in previews) + pad),
                       "#F4F6F8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    titles = ("B1 · Embedded prediction · 7.00 × 4.95 in", "B2 · Dedicated verdict · 7.00 × 5.05 in")
    for index, (title, image) in enumerate(zip(titles, previews)):
        x = pad + index * (width + gap)
        draw.text((x, 30), title, fill=INK, font=font)
        canvas.paste(image, (x, header))
    canvas.save(OUTPUT / "CONTACT_SHEET_fig1_rev.png")


def main():
    for stem, dedicated in zip(STEMS, (False, True)):
        fig = make_candidate(dedicated=dedicated)
        errors = fig.check()
        if errors:
            raise ValueError(f"{stem}:\n" + "\n".join(errors))
        fig.export(OUTPUT, stem, outline_unicode=False)
        print(f"{stem}: fig.check() == []")
    (OUTPUT / "captions.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    contact_sheet()


if __name__ == "__main__":
    main()
