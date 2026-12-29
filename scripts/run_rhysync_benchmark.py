#!/usr/bin/env python3
"""RhySync experiments on tempo-balanced AIST++ and split-isolated FineDance."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

# ---------------------------------------------------------------------------
# Constants & Canonical Glossary Names
# ---------------------------------------------------------------------------
SEEDS = [42, 43, 44]
CLIP_LEN = 150
PRIMARY_DELTA = 8
SWEEP_DELTAS = [4, 6, 8, 10, 12, 15, 18, 22, 26, 30]
CORRUPTION_KEYS = [
    "audio_shift",
    "motion_shift",
    "wrong_music",
    "speed_warp",
    "motion_corruption",
]
METHOD_ORDER = [
    "Beat Align Score",
    "Visual-rhythm xcorr",
    "Motion-only summary HistGB",
    "Audio-only summary HistGB",
    "Summary-only HistGB",
    "Phase-coupling LR",
    "Dual-branch TCN",
    "Dual-branch GRU",
    "Lightweight transformer",
    "Cross-correlation TCN",
    "Phase-coupling HistGB (ours)",
    "Phase-coupling HistGB ensemble (ours)",
]
OUR_METHOD = METHOD_ORDER[10]
OUR_ENSEMBLE = METHOD_ORDER[11]
NO_OFFSET_METHOD = "Cross-correlation TCN (no offset head)"
MULTI_SHIFT_METHOD = "Phase-coupling HistGB (multi-shift trained)"
SCALAR_ATTRS = {METHOD_ORDER[0]: "bas", METHOD_ORDER[1]: "vrx"}
NEURAL_METHODS = METHOD_ORDER[6:10]
SPLIT_NAMES = ("train", "val", "test")
AIST_FOLDS = (
    (("0", "5"), ("2", "3"), ("1", "4")),
    (("1", "4"), ("0", "5"), ("2", "3")),
    (("2", "3"), ("1", "4"), ("0", "5")),
)
COUPLING_KEYS = ("audio_shift", "motion_shift", "wrong_music")
SHIFT_KEYS = COUPLING_KEYS[:2]
INTEGRITY_KEYS = ("speed_warp", "motion_corruption")
AUC_TARGETS = {
    "auroc": CORRUPTION_KEYS,
    "coupling_auroc_pooled": COUPLING_KEYS,
    "shift_auroc_pooled": SHIFT_KEYS,
}
BOOT_COMPARATORS = (
    "Summary-only HistGB", "Audio-only summary HistGB", "Cross-correlation TCN",
    "Dual-branch TCN", "Beat Align Score",
)
N_BOOT = 1000

# COCO-17 joint indices
HEAD_IDX = [0, 1, 2, 3, 4]
ARMS_IDX = [5, 6, 7, 8, 9, 10]
LEGS_IDX = [11, 12, 13, 14, 15, 16]
FEET_IDX = [15, 16]
HANDS_IDX = [9, 10]
HIP_LEFT = 11
HIP_RIGHT = 12

# Precomputed 0.8-4.5 Hz Butterworth bandpass filter (fs = 30 Hz, Nyquist = 15 Hz)
_BP_B, _BP_A = butter(2, [0.8 / 15.0, 4.5 / 15.0], btype="band")
_HANN_75 = np.hanning(75).astype(np.float32)[None, :]
_SEG_STARTS = (0, 37, 75)

# Descriptor layout (184 dims total, identical across AIST++ and FineDance):
#   0..110   (110): Cross-correlation only (2 tempo-consistency ratios + 12 pairs * 9 stats)
#   110..134 (24):  Beat alignment only (3 pairs * 8 multi-sigma bidirectional BAS stats)
#   134..162 (28):  Cross-spectral only (4 pairs * 7 Welch 0.8-4.4 Hz coherence stats)
#   => 0..162 (162): Phase-coupling only
#   162..175 (13):  Motion-only summary (mean/SD/TV of e_t, a_mag, |hip_vy| + 4 scale-invariant roughness ratios)
#   175..184 (9):   Audio-only summary (mean/SD/TV of onset, beat/plp, flux)
#   => 162..184 (22): Summary-only
#   => 0..184 (184): Phase plus summary (ours)
IDX_XCORR = slice(0, 110)
IDX_BAS = slice(110, 134)
IDX_XSPEC = slice(134, 162)
IDX_PHASE = slice(0, 162)
IDX_SUM_M = slice(162, 175)
IDX_SUM_A = slice(175, 184)
IDX_SUM = slice(162, 184)
IDX_FULL = slice(0, 184)
N_FEATURES = 184


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_music_id(seq_id: str) -> str:
    m = re.search(r"_(m[A-Za-z0-9]+)_", seq_id)
    if not m:
        raise ValueError(f"Cannot parse music track from {seq_id}")
    return m.group(1)


# ---------------------------------------------------------------------------
# Physical Signal Precomputation
# ---------------------------------------------------------------------------
def load_aist_motion_36(pkl_path: Path) -> np.ndarray:
    """Load AIST++ keypoints3d (60->30 fps) and compute 36-ch physical kinematics.
    Channels:
      0..16:  per-joint 3D speed (17 COCO joints)
      17..33: per-joint 3D acceleration magnitude (17 COCO joints)
      34:     vertical hip velocity (hip_vy)
      35:     vertical hip acceleration (hip_ay)
    """
    with pkl_path.open("rb") as fh:
        obj = pickle.load(fh)
    arr = np.asarray(obj.get("keypoints3d_optim", obj.get("keypoints3d")), dtype=np.float32)[::2]
    hip = np.nanmean(arr[:, [HIP_LEFT, HIP_RIGHT], :], axis=1, keepdims=True)
    root = hip[:, 0, :].copy()
    centered = arr - hip
    shoulder = np.linalg.norm(arr[:, 5, :] - arr[:, 6, :], axis=1)
    hips = np.linalg.norm(arr[:, HIP_LEFT, :] - arr[:, HIP_RIGHT, :], axis=1)
    scale = float(np.nanmedian(np.concatenate([shoulder, hips])))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    centered = np.clip(np.nan_to_num(centered / scale, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)
    root = np.nan_to_num(root / scale, nan=0.0, posinf=0.0, neginf=0.0)

    vel = np.diff(centered, axis=0, prepend=centered[:1])
    acc = np.diff(vel, axis=0, prepend=vel[:1])
    joint_speed = np.linalg.norm(vel, axis=2)  # (T, 17)
    joint_accel = np.linalg.norm(acc, axis=2)  # (T, 17)

    hip_y = root[:, 1]
    hip_vy = np.diff(hip_y, prepend=hip_y[:1])[:, None]
    hip_ay = np.diff(hip_vy[:, 0], prepend=hip_vy[0, 0])[:, None]

    m36 = np.concatenate([joint_speed, joint_accel, hip_vy, hip_ay], axis=1)
    m36 = np.nan_to_num(m36, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(m36, -50.0, 50.0).astype(np.float32)


def load_finedance_motion_36(npy_path: Path) -> np.ndarray:
    """Load FineDance 315-dim motion (3 root xyz + 52x6D rotations) into 36-ch physical kinematics.
    Channels:
      0..15:  16 body-joint-group angular speeds (from 52x6D rotations)
      16:     3D root translation speed (root_xyz_spd)
      17..32: 16 body-joint-group angular accelerations
      33:     3D root translation acceleration magnitude
      34:     vertical root velocity (root_vy, axis 1)
      35:     vertical root acceleration (root_ay, axis 1)
    """
    arr = np.clip(np.nan_to_num(np.load(npy_path).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    T = len(arr)
    r_xyz = arr[:, :3]
    r_spd = np.linalg.norm(np.diff(r_xyz, axis=0, prepend=r_xyz[:1]), axis=1)[:, None]
    r_acc = np.abs(np.diff(r_spd[:, 0], prepend=r_spd[0, 0]))[:, None]
    r_vy = np.diff(arr[:, 1], prepend=arr[0, 1])[:, None]
    r_ay = np.diff(r_vy[:, 0], prepend=r_vy[0, 0])[:, None]

    rot = arr[:, 3:].reshape(T, 52, 6)
    vel = np.diff(rot, axis=0, prepend=rot[:1])
    acc = np.diff(vel, axis=0, prepend=vel[:1])
    j_spd = np.linalg.norm(vel, axis=2)  # (T, 52)
    j_acc = np.linalg.norm(acc, axis=2)  # (T, 52)
    edges = np.linspace(0, 52, 17, dtype=int)
    g_spd = np.stack([j_spd[:, edges[i] : edges[i + 1]].mean(axis=1) for i in range(16)], axis=1)
    g_acc = np.stack([j_acc[:, edges[i] : edges[i + 1]].mean(axis=1) for i in range(16)], axis=1)

    m36 = np.concatenate([g_spd, r_spd, g_acc, r_acc, r_vy, r_ay], axis=1)
    return np.clip(np.nan_to_num(m36, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0).astype(np.float32)


def load_finedance_audio_14(npy_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load FineDance 35-dim music_npy into continuous 14-ch audio (no raw binary shortcut!).
    Channels:
      0:     ch0 onset strength
      1:     Gaussian-smoothed (ch33 peak + ch34 beat)
      2:     ch1 MFCC-0 loudness
      3:     Gaussian-smoothed ch33 peak
      4:     Gaussian-smoothed ch34 beat
      5..13: ch2..10 MFCC 1..9
    Also returns spectral_flux (positive frame diff of channel-scaled MFCC+chroma ch1..32).
    """
    raw = np.nan_to_num(np.load(npy_path).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    onset = raw[:, 0]
    beat_smooth = gaussian_filter1d(raw[:, 33] + raw[:, 34], sigma=1.5).astype(np.float32)
    peak_smooth = gaussian_filter1d(raw[:, 33], sigma=1.5).astype(np.float32)
    beat_only_smooth = gaussian_filter1d(raw[:, 34], sigma=1.5).astype(np.float32)

    spec = raw[:, 1:33]
    sd = np.std(spec, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    spec_n = spec / sd
    flux = np.maximum(0.0, np.diff(spec_n, axis=0, prepend=spec_n[:1])).mean(axis=1).astype(np.float32)

    a14 = np.concatenate(
        [
            onset[:, None],
            beat_smooth[:, None],
            raw[:, 1:2],
            peak_smooth[:, None],
            beat_only_smooth[:, None],
            raw[:, 2:11],
        ],
        axis=1,
    ).astype(np.float32)
    return a14, flux


# ---------------------------------------------------------------------------
# Phase-Coupling & Stream-Integrity Feature Extraction (184 dims)
# ---------------------------------------------------------------------------
def _find_peaks_1d(x: np.ndarray, min_dist: int = 5, use_minima: bool = False) -> np.ndarray:
    sig = -x if use_minima else x
    n = len(sig)
    if n < 3:
        return np.array([0], dtype=np.int32)
    is_pk = (sig[1:-1] > sig[:-2]) & (sig[1:-1] >= sig[2:])
    cand = np.flatnonzero(is_pk) + 1
    if len(cand) == 0:
        return np.array([int(np.argmax(sig))], dtype=np.int32)
    thr = float(np.median(sig))
    strong = cand[sig[cand] >= thr]
    if len(strong) >= 2:
        cand = strong
    order = cand[np.argsort(sig[cand])[::-1]]
    kept: list[int] = []
    for idx in order:
        if all(abs(int(idx) - k) >= min_dist for k in kept):
            kept.append(int(idx))
    if not kept:
        kept = [int(order[0])]
    kept.sort()
    return np.asarray(kept, dtype=np.int32)


def _bas_pair(bk: np.ndarray, bm: np.ndarray, sigmas: tuple[float, ...] = (2.0, 3.0, 4.0)) -> list[float]:
    dmat = np.abs(bk[:, None] - bm[None, :]).astype(np.float32)
    d_k2m = dmat.min(axis=1)
    d_m2k = dmat.min(axis=0)
    d_k2m_sq = d_k2m ** 2
    d_m2k_sq = d_m2k ** 2
    out: list[float] = []
    for s in sigmas:
        denom = 2.0 * (s ** 2)
        out.append(float(np.mean(np.exp(-d_k2m_sq / denom))))
        out.append(float(np.mean(np.exp(-d_m2k_sq / denom))))
    out.append(float(np.mean(d_k2m)) / 15.0)
    out.append(float(np.mean(d_m2k)) / 15.0)
    return out


def _xcorr_profile(m: np.ndarray, a: np.ndarray, max_lag: int = 12) -> np.ndarray:
    L = len(m)
    w = L - 2 * max_lag
    m0 = m[max_lag : max_lag + w]
    mc = m0 - m0.mean()
    mn = float(np.linalg.norm(mc))
    if mn < 1e-8:
        return np.zeros(2 * max_lag + 1, dtype=np.float32)
    mu = mc / mn
    av = sliding_window_view(a, w)
    avc = av - av.mean(axis=1, keepdims=True)
    avn = np.linalg.norm(avc, axis=1)
    return np.where(avn > 1e-8, (avc @ mu) / np.where(avn > 1e-8, avn, 1.0), 0.0).astype(np.float32)


def _est_beat_period(sig_bp: np.ndarray) -> int:
    ac = _xcorr_profile(sig_bp, sig_bp, max_lag=26)
    return int(np.argmax(ac[26 + 10 : 26 + 27])) + 10


def _xc_9(m: np.ndarray, a: np.ndarray, hb: int) -> list[float]:
    r = _xcorr_profile(m, a, max_lag=12)
    c0 = float(r[12])
    c_hb = float(0.5 * (r[12 - hb] + r[12 + hb]))
    c_4 = float(0.5 * (r[12 - 4] + r[12 + 4]))
    c_8 = float(0.5 * (r[12 - 8] + r[12 + 8]))
    z0 = (c0 - float(np.mean(r))) / (float(np.std(r)) + 1e-6)

    # Cross-half phase consistency (pure phase-drift Speed-warp detector without tempo leak)
    r1 = _xcorr_profile(m[:85], a[:85], max_lag=10)
    r2 = _xcorr_profile(m[65:], a[65:], max_lag=10)
    if np.std(r1) > 1e-6 and np.std(r2) > 1e-6:
        h_corr = float(np.corrcoef(r1, r2)[0, 1])
    else:
        h_corr = 0.0
    h_agree = float(r1[10] * r2[10])
    h_diff = abs(float(r1[10] - r2[10]))
    return [c0, z0, c0 - c_hb, c0 - c_4, c0 - c_8, _near_minus_far(r), h_corr, h_agree, h_diff]


def _xspec_7(m: np.ndarray, a: np.ndarray) -> list[float]:
    ms = np.stack([m[s : s + 75] for s in _SEG_STARTS], axis=0)
    as_ = np.stack([a[s : s + 75] for s in _SEG_STARTS], axis=0)
    ms = (ms - ms.mean(axis=1, keepdims=True)) * _HANN_75
    as_ = (as_ - as_.mean(axis=1, keepdims=True)) * _HANN_75
    Xm = np.fft.rfft(ms, axis=1)[:, 2:12]
    Xa = np.fft.rfft(as_, axis=1)[:, 2:12]
    Sxy = np.mean(Xm * np.conj(Xa), axis=0)
    Sxx = np.mean(np.abs(Xm) ** 2, axis=0)
    Syy = np.mean(np.abs(Xa) ** 2, axis=0)
    C = Sxy / (np.sqrt(Sxx * Syy) + 1e-8)
    re = np.real(C)
    ab = np.abs(C)
    real_all = float(np.mean(re))
    abs_all = float(np.mean(ab))
    ratio_all = float(real_all / (abs_all + 1e-6))
    return [
        real_all,
        abs_all,
        ratio_all,
        float(np.mean(re[:4])),
        float(np.mean(ab[:4])),
        float(np.mean(re[4:])),
        float(np.max(re)),
    ]


def _sum3(x: np.ndarray) -> list[float]:
    return [float(np.mean(x)), float(np.std(x)), float(np.mean(np.abs(np.diff(x))))]


def extract_bas_only(m_raw: np.ndarray, a_raw: np.ndarray) -> float:
    e_t = m_raw[:, :17].mean(axis=1)
    bk = _find_peaks_1d(gaussian_filter1d(e_t, sigma=1.5), min_dist=5, use_minima=True)
    bm = _find_peaks_1d(a_raw[:, 1], min_dist=6)
    distances = np.abs(bk[:, None] - bm[None, :]).min(axis=0).astype(np.float32)
    return float(np.exp(-(distances ** 2) / (2.0 * 3.0 ** 2)).mean())


def _near_minus_far(profile: np.ndarray) -> float:
    near = float(np.max(np.abs(profile[10:15])))
    far = float(np.mean(np.abs(np.concatenate([profile[:4], profile[21:]]))))
    return near - far


def extract_vrx_only(m_raw: np.ndarray, a_raw: np.ndarray) -> float:
    raw = np.stack([m_raw[:, :17].mean(axis=1), a_raw[:, 0]]).astype(np.float64)
    speed, onset = filtfilt(_BP_B, _BP_A, raw, axis=1).astype(np.float32)
    return _near_minus_far(_xcorr_profile(speed, onset, max_lag=12))


def extract_motion_summary_only(m_raw: np.ndarray, dataset: str = "aist") -> np.ndarray:
    speed = m_raw[:, :17] if dataset == "aist" else m_raw[:, :16]
    accel = m_raw[:, 17:34] if dataset == "aist" else m_raw[:, 17:33]
    return _motion_summary(m_raw, speed.mean(axis=1), accel.mean(axis=1))


def _motion_summary(m_raw: np.ndarray, e_t: np.ndarray, a_mag: np.ndarray) -> np.ndarray:
    def roughness(x: np.ndarray) -> np.ndarray:
        diff = np.diff(x, axis=0)
        return np.std(np.diff(diff, axis=0), axis=0) / (np.std(diff, axis=0) + 1e-6)

    summary = _sum3(e_t) + _sum3(a_mag) + _sum3(np.abs(m_raw[:, 34]))
    summary += [
        float(roughness(e_t)),
        float(roughness(m_raw[:, :17]).mean()),
        float(roughness(m_raw[:, 17:34]).mean()),
        float(np.abs(np.diff(e_t)).mean() / (e_t.std() + 1e-6)),
    ]
    return np.nan_to_num(np.asarray(summary, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _audio_flux(features: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.diff(features, axis=0, prepend=features[:1])).mean(axis=1)


def extract_audio_summary_only(
    a_raw: np.ndarray, dataset: str = "aist", extra_flux: np.ndarray | None = None,
) -> np.ndarray:
    if extra_flux is None:
        extra_flux = _audio_flux(a_raw[:, 2:] if dataset == "aist" else a_raw[:, 5:])
    return _audio_summary(a_raw[:, 0], a_raw[:, 1], extra_flux)


def _audio_summary(onset: np.ndarray, beat: np.ndarray, flux: np.ndarray) -> np.ndarray:
    summary = np.asarray(_sum3(onset) + _sum3(beat) + _sum3(flux), dtype=np.float32)
    return np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)


def extract_summary_fast(
    m_raw: np.ndarray, a_raw: np.ndarray, dataset: str, extra_flux: np.ndarray | None = None,
) -> np.ndarray:
    return np.concatenate([
        extract_motion_summary_only(m_raw, dataset),
        extract_audio_summary_only(a_raw, dataset, extra_flux),
    ])


def extract_descriptor_single(
    m_raw: np.ndarray,
    a_raw: np.ndarray,
    dataset: str,
    extra_flux: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Return (184-dim descriptor vector, canonical BAS scalar, canonical VR-xcorr scalar)."""
    if dataset == "aist":
        e_t = np.mean(m_raw[:, :17], axis=1)
        e_legs = np.mean(m_raw[:, LEGS_IDX], axis=1)
        e_feet = np.mean(m_raw[:, FEET_IDX], axis=1)
        e_hands = np.mean(m_raw[:, HANDS_IDX], axis=1)
        a_mag = np.mean(m_raw[:, 17:34], axis=1)
        hip_vy = m_raw[:, 34]
        hip_ay = m_raw[:, 35]
        e_sm = gaussian_filter1d(e_t, sigma=1.5)
        k_dec = np.maximum(0.0, -np.gradient(e_sm))
        on = a_raw[:, 0]
        bt = a_raw[:, 1]
        mel = a_raw[:, 2:14]
        fl = np.maximum(0.0, np.diff(mel, axis=0, prepend=mel[:1])).mean(axis=1)
        bass = np.maximum(0.0, np.diff(mel[:, :4], axis=0, prepend=mel[:1, :4])).mean(axis=1)
        snare = np.maximum(0.0, np.diff(mel[:, 4:8], axis=0, prepend=mel[:1, 4:8])).mean(axis=1)

        # Single batched 0.8-4.5 Hz bandpass call across all 13 signals!
        raw_stack = np.stack([e_t, a_mag, hip_vy, hip_ay, e_feet, e_hands, k_dec, e_legs, on, bt, fl, bass, snare], axis=0).astype(np.float64)
        bp_stack = filtfilt(_BP_B, _BP_A, raw_stack, axis=1).astype(np.float32)
        e_bp, a_bp, hy_bp, ha_bp, ft_bp, hd_bp, dec_bp, lg_bp, on_bp, bt_bp, fl_bp, bs_bp, sn_bp = bp_stack

        xc_pairs = [
            (e_bp, on_bp),
            (e_bp, bt_bp),
            (a_bp, on_bp),
            (a_bp, fl_bp),
            (hy_bp, on_bp),
            (hy_bp, bt_bp),
            (ha_bp, on_bp),
            (ha_bp, bt_bp),
            (ft_bp, bs_bp),
            (hd_bp, sn_bp),
            (dec_bp, bt_bp),
            (lg_bp, bs_bp),
        ]
        xs_pairs = [(e_t, on), (hip_ay, on), (hip_ay, bt), (a_mag, fl)]
    else:
        e_t = np.mean(m_raw[:, :16], axis=1)
        r_spd = m_raw[:, 16]
        e_lower = np.mean(m_raw[:, 12:16], axis=1)
        a_mag = np.mean(m_raw[:, 17:33], axis=1)
        hip_vy = m_raw[:, 34]
        hip_ay = m_raw[:, 35]
        e_sm = gaussian_filter1d(e_t, sigma=1.5)
        k_dec = np.maximum(0.0, -np.gradient(e_sm))
        on = a_raw[:, 0]
        bt = a_raw[:, 1]
        b0 = a_raw[:, 4]
        fl = extra_flux if extra_flux is not None else np.maximum(0.0, np.diff(a_raw[:, 5:14], axis=0, prepend=a_raw[:1, 5:14])).mean(axis=1)

        raw_stack = np.stack([e_t, r_spd, a_mag, hip_vy, hip_ay, k_dec, e_lower, on, bt, fl, b0], axis=0).astype(np.float64)
        bp_stack = filtfilt(_BP_B, _BP_A, raw_stack, axis=1).astype(np.float32)
        e_bp, rs_bp, a_bp, hy_bp, ha_bp, dec_bp, lw_bp, on_bp, bt_bp, fl_bp, b0_bp = bp_stack

        xc_pairs = [
            (e_bp, on_bp),
            (e_bp, bt_bp),
            (rs_bp, on_bp),
            (rs_bp, bt_bp),
            (a_bp, on_bp),
            (a_bp, fl_bp),
            (hy_bp, on_bp),
            (hy_bp, bt_bp),
            (ha_bp, on_bp),
            (ha_bp, bt_bp),
            (dec_bp, bt_bp),
            (lw_bp, b0_bp),
        ]
        xs_pairs = [(e_t, on), (r_spd, on), (hip_ay, bt), (a_mag, fl)]

    # Tempo-adaptive half-beat lag
    p_aud = _est_beat_period(bt_bp)
    p_mot = _est_beat_period(ha_bp)
    hb = max(4, min(12, int(round(p_aud / 2.0))))

    # 1. Cross-correlation block (2 + 12*9 = 110)
    xc: list[float] = [float(p_mot) / float(p_aud), abs(p_mot - p_aud) / float(p_aud)]
    vrx_scalar = 0.0
    for idx_p, (ms, as_) in enumerate(xc_pairs):
        vals = _xc_9(ms, as_, hb)
        if idx_p == 0:
            # Canonical Davis & Agrawala (2018) Visual-rhythm xcorr: near-0 vs far abs peak on bandpass (e_t, onset)
            vrx_scalar = vals[5]
        xc.extend(vals)

    # 2. Multi-sigma bidirectional Beat Align Score (3*8 = 24)
    bk1 = _find_peaks_1d(e_sm, min_dist=5, use_minima=True)
    bk2 = _find_peaks_1d(-hip_ay, min_dist=5, use_minima=False)
    bm1 = _find_peaks_1d(bt, min_dist=6, use_minima=False)
    bm2 = _find_peaks_1d(on, min_dist=6, use_minima=False)
    b1 = _bas_pair(bk1, bm1)
    # Canonical Li et al. (2021) Beat Align Score (sigma=3.0 fr, music beats -> kinematic beats)
    bas_scalar = b1[3]
    bas_feats = b1 + _bas_pair(bk2, bm1) + _bas_pair(bk2, bm2)

    # 3. Cross-spectral coherence block (4*7 = 28)
    xs: list[float] = []
    for ms, as_ in xs_pairs:
        xs.extend(_xspec_7(ms, as_))

    sm_m = _motion_summary(m_raw, e_t, a_mag)
    sm_a = _audio_summary(on, bt, fl)
    vec = np.concatenate([np.asarray(xc + bas_feats + xs, dtype=np.float32), sm_m, sm_a])
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, float(bas_scalar), float(vrx_scalar)


def extract_descriptors_batch(
    M_raw: np.ndarray,
    A_raw: np.ndarray,
    dataset: str,
    flux_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(M_raw)
    X = np.empty((n, N_FEATURES), dtype=np.float32)
    bas = np.empty(n, dtype=np.float32)
    vrx = np.empty(n, dtype=np.float32)
    for i in range(n):
        f_i = flux_arr[i] if flux_arr is not None else None
        X[i], bas[i], vrx[i] = extract_descriptor_single(M_raw[i], A_raw[i], dataset, extra_flux=f_i)
    return X, bas, vrx


# ---------------------------------------------------------------------------
# Corruptions & Dataset Builders
# ---------------------------------------------------------------------------
def warp_audio_118(audio: np.ndarray, start: int, length: int = CLIP_LEN, factor: float = 1.18) -> np.ndarray:
    """True 1.18x tempo stretch: slice round(L*1.18)=177 real frames and resample to L=150."""
    L_src = int(round(length * factor))
    T = len(audio)
    if T < L_src:
        src = audio[max(0, T - L_src) : T]
        L_src = len(src)
    else:
        w0 = min(max(0, start), T - L_src)
        src = audio[w0 : w0 + L_src]
    grid = np.linspace(0.0, L_src - 1.0, length, dtype=np.float32)
    idx0 = np.floor(grid).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, L_src - 1)
    frac = (grid - idx0)[:, None]
    return ((1.0 - frac) * src[idx0] + frac * src[idx1]).astype(np.float32)


def warp_1d_118(sig: np.ndarray, start: int, length: int = CLIP_LEN, factor: float = 1.18) -> np.ndarray:
    L_src = int(round(length * factor))
    T = len(sig)
    if T < L_src:
        src = sig[max(0, T - L_src) : T]
        L_src = len(src)
    else:
        w0 = min(max(0, start), T - L_src)
        src = sig[w0 : w0 + L_src]
    grid = np.linspace(0.0, L_src - 1.0, length, dtype=np.float32)
    return np.interp(grid, np.arange(L_src, dtype=np.float32), src).astype(np.float32)


def corrupt_motion_clip(
    m_raw: np.ndarray,
    mu_m: np.ndarray,
    sd_m: np.ndarray,
    rng: np.random.Generator,
    nonneg_cols: int = 34,
) -> np.ndarray:
    out = m_raw[::-1].copy() if rng.random() < 0.5 else m_raw.copy()
    m_std = (out - mu_m) / sd_m
    m_std = m_std + rng.normal(0.0, 0.15, size=m_std.shape).astype(np.float32)
    out = m_std * sd_m + mu_m
    out[:, :nonneg_cols] = np.maximum(0.0, out[:, :nonneg_cols])
    return out.astype(np.float32)


def apply_motion_stress(
    M_raw: np.ndarray,
    mu_m: np.ndarray,
    sd_m: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    nonneg_cols: int = 34,
) -> np.ndarray:
    if mode == "Clean motion":
        return M_raw.copy()
    if mode == "Feature jitter":
        M_std = (M_raw - mu_m) / sd_m
        M_std = M_std + rng.normal(0.0, 0.035, size=M_std.shape).astype(np.float32)
        out = M_std * sd_m + mu_m
        out[:, :, :nonneg_cols] = np.maximum(0.0, out[:, :, :nonneg_cols])
        return out.astype(np.float32)
    if mode == "Feature dropout":
        mask = (rng.random(size=M_raw.shape) >= 0.08).astype(np.float32)
        return (M_raw * mask).astype(np.float32)
    if mode == "Temporal smoothing":
        pad = np.pad(M_raw, ((0, 0), (1, 1), (0, 0)), mode="edge")
        return ((pad[:, :-2, :] + pad[:, 1:-1, :] + pad[:, 2:, :]) / 3.0).astype(np.float32)
    raise ValueError(f"Unknown stress mode: {mode}")


@dataclass
class SplitData:
    M_raw: np.ndarray
    A_raw: np.ndarray
    flux: np.ndarray | None
    y: np.ndarray
    corr: np.ndarray
    seq_id: np.ndarray
    music_id: np.ndarray
    donor_music_id: np.ndarray
    offset: np.ndarray
    offset_valid: np.ndarray
    X: np.ndarray | None = None
    bas: np.ndarray | None = None
    vrx: np.ndarray | None = None
    M_std: np.ndarray | None = None
    A_std: np.ndarray | None = None


def build_aist_cache(root: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    key_dir = root / "data" / "raw" / "aistpp_annotations" / "keypoints3d"
    aud_dir = root / "experiments" / "austain_rebuild" / "features" / "aist_audio_30fps"
    audio_by_track = {p.stem: np.load(p).astype(np.float32) for p in sorted(aud_dir.glob("*.npy"))}
    motion_by_seq: dict[str, np.ndarray] = {}
    seq_ids: list[str] = []
    for p in sorted(key_dir.glob("*.pkl")):
        sid = p.stem
        tid = parse_music_id(sid)
        if tid not in audio_by_track:
            continue
        motion_by_seq[sid] = load_aist_motion_36(p)
        seq_ids.append(sid)
    return motion_by_seq, audio_by_track, seq_ids


def estimate_track_beat_period(audio_14: np.ndarray) -> tuple[float, float]:
    """Estimate the full-track beat period and BPM with a sub-frame peak."""
    sig = filtfilt(_BP_B, _BP_A, audio_14[:, 1].astype(np.float64))
    ac = []
    for lag in range(11, 27):
        left, right = sig[:-lag], sig[lag:]
        left, right = left - left.mean(), right - right.mean()
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        ac.append(float(np.dot(left, right) / norm) if norm > 0 else 0.0)
    i = int(np.argmax(ac[1:-1])) + 1
    left, center, right = ac[i - 1:i + 2]
    curvature = left - 2.0 * center + right
    adjustment = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    period = float(np.clip(i + 11 + adjustment, 11.5, 25.5))
    return period, float(1800.0 / period)


def fit_stream_stats(motions, audios) -> tuple[np.ndarray, ...]:
    stats = []
    for streams in (motions, audios):
        frames = np.concatenate(list(streams), axis=0)
        mean = frames.mean(axis=0, dtype=np.float32)
        std = frames.std(axis=0, dtype=np.float32)
        stats.extend((mean, np.where(std < 1e-6, 1.0, std)))
    return tuple(stats)


def prepare_split(
    split: SplitData, stats: tuple[np.ndarray, ...], dataset: str, *, neural: bool = True,
) -> SplitData:
    split.X, split.bas, split.vrx = extract_descriptors_batch(
        split.M_raw, split.A_raw, dataset, split.flux,
    )
    if neural:
        mu_m, sd_m, mu_a, sd_a = stats
        split.M_std = (split.M_raw - mu_m) / sd_m
        split.A_std = (split.A_raw - mu_a) / sd_a
    return split


def build_aist_clip_split(
    motion_by_seq: dict[str, np.ndarray],
    audio_by_track: dict[str, np.ndarray],
    seq_ids: list[str],
    stats: tuple[np.ndarray, ...],
    n_wins: int,
    seed: int,
    *,
    delta: int = PRIMARY_DELTA,
    multi_shift: bool = False,
    fixed_starts: bool = False,
    neural: bool = True,
) -> SplitData:
    start_rng, fault_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)
    ]
    tracks = sorted({parse_music_id(sid) for sid in seq_ids})
    paired_digits = {digit: pair for pair in AIST_FOLDS[0] for digit in pair}
    donors_by_track = {}
    for tid in tracks:
        same_genre = [donor for donor in tracks if donor != tid and donor[1:3] == tid[1:3]]
        paired = [donor for donor in same_genre if donor[-1] in paired_digits[tid[-1]]]
        donors_by_track[tid] = paired or same_genre
    assert all(donors_by_track.values()), "Every track needs its within-genre donor"
    n = len(seq_ids) * n_wins * (1 + len(CORRUPTION_KEYS))
    M = np.empty((n, CLIP_LEN, 36), dtype=np.float32)
    A = np.empty((n, CLIP_LEN, 14), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    corr = np.tile(np.array(["aligned_positive", *CORRUPTION_KEYS], dtype=object), n // 6)
    seq = np.empty(n, dtype=object)
    music = np.empty(n, dtype=object)
    donor_music = np.empty(n, dtype=object)
    offset = np.zeros(n, dtype=np.float32)
    offset_valid = np.isin(corr, SHIFT_KEYS).astype(np.float32)
    mu_m, sd_m = stats[:2]
    row = 0
    for sid in seq_ids:
        tid = parse_music_id(sid)
        mot, aud = motion_by_seq[sid], audio_by_track[tid]
        n_min = min(len(mot), len(aud))
        margin = max(32 if n_min >= CLIP_LEN + 64 else 31, delta)
        lo, hi = margin, n_min - CLIP_LEN - margin
        assert hi >= lo, f"Sequence too short: {sid} len={n_min}"
        if fixed_starts:
            starts = [int(round(x)) for x in np.linspace(lo, hi, n_wins)]
        else:
            starts = start_rng.integers(lo, hi + 1, size=n_wins)
        for st in starts:
            m0, a0 = mot[st:st + CLIP_LEN], aud[st:st + CLIP_LEN]
            sampled_shift = int(fault_rng.choice(SWEEP_DELTAS))
            d_cur = sampled_shift if multi_shift else delta
            sa, sm = fault_rng.choice([-1, 1], size=2) * d_cur
            ast, mst = st + sa, st + sm
            donor = str(fault_rng.choice(donors_by_track[tid]))
            donor_audio = audio_by_track[donor]
            d_lo = min(32, max(0, (len(donor_audio) - CLIP_LEN) // 4))
            d_hi = len(donor_audio) - CLIP_LEN - d_lo
            d_st = int(fault_rng.integers(d_lo, d_hi + 1))

            block = slice(row, row + 6)
            M[block] = [m0, m0, mot[mst:mst + CLIP_LEN], m0, m0,
                        corrupt_motion_clip(m0, mu_m, sd_m, fault_rng)]
            A[block] = [a0, aud[ast:ast + CLIP_LEN], a0, donor_audio[d_st:d_st + CLIP_LEN],
                        warp_audio_118(aud, st), a0]
            y[row] = 1
            seq[block], music[block], donor_music[block] = sid, tid, tid
            donor_music[row + 3] = donor
            offset[row + 1:row + 3] = (sa, -sm)
            row += 6

    split = SplitData(M, A, None, y, corr, seq, music, donor_music, offset, offset_valid)
    wrong = corr == "wrong_music"
    assert all(src[1:3] == dst[1:3] and src != dst
               for src, dst in zip(music[wrong], donor_music[wrong]))
    return prepare_split(split, stats, "aist", neural=neural)


def aist_train_stats(motion_by_seq, audio_by_track, train_ids) -> tuple[np.ndarray, ...]:
    tracks = sorted({parse_music_id(sid) for sid in train_ids})
    return fit_stream_stats((motion_by_seq[sid] for sid in train_ids),
                            (audio_by_track[tid] for tid in tracks))


def build_aist_splits_track_disjoint(
    motion_by_seq: dict[str, np.ndarray],
    audio_by_track: dict[str, np.ndarray],
    seq_ids: list[str],
    delta: int = PRIMARY_DELTA,
    multi_shift_train: bool = False,
    seed: int = 20260101,
    train_digits: tuple[str, ...] = ("0", "5"),
    val_digits: tuple[str, ...] = ("2", "3"),
    test_digits: tuple[str, ...] = ("1", "4"),
    n_wins_map: dict[str, int] | None = None,
    *,
    track_tempo: dict[str, tuple[float, float]] | None = None,
    neural: bool = True,
) -> tuple[dict[str, SplitData], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    digits = dict(zip(SPLIT_NAMES, (train_digits, val_digits, test_digits)))
    if n_wins_map is None:
        n_wins_map = {"train": 4, "val": 2, "test": 2}
    split_seqs = {
        sp: sorted(sid for sid in seq_ids if parse_music_id(sid)[-1] in pair)
        for sp, pair in digits.items()
    }
    split_tracks = {sp: {parse_music_id(sid) for sid in ids} for sp, ids in split_seqs.items()}
    assert all(len(tracks) == 20 for tracks in split_tracks.values()), split_tracks
    assert sum(map(len, split_seqs.values())) == len(seq_ids)
    meta = {
        f"track_overlap_{a}_{b}": len(split_tracks[a] & split_tracks[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    assert all(count == 0 for count in meta.values()), meta
    stats = aist_train_stats(motion_by_seq, audio_by_track, split_seqs["train"])
    if track_tempo is None:
        track_tempo = {tid: estimate_track_beat_period(audio_by_track[tid])
                       for tid in sorted(set.union(*split_tracks.values()))}
    meta["digits_by_split"] = {sp: list(pair) for sp, pair in digits.items()}
    meta["bpm_by_digit"] = {}
    meta["bpm_by_split"] = {}
    for digit in sorted(set(tid[-1] for tid in track_tempo)):
        bpm = [b for tid, (_, b) in track_tempo.items() if tid[-1] == digit]
        meta["bpm_by_digit"][digit] = {"mean": float(np.mean(bpm)), "median": float(np.median(bpm))}
    cross_split_donors = 0
    same_genre_checks = {}
    out_splits = {}
    for i, sp in enumerate(SPLIT_NAMES):
        data = build_aist_clip_split(
            motion_by_seq, audio_by_track, split_seqs[sp], stats, n_wins_map[sp], seed + i,
            delta=delta, multi_shift=multi_shift_train and sp == "train", neural=neural,
        )
        out_splits[sp] = data
        wrong = data.corr == "wrong_music"
        sources, donors = data.music_id[wrong], data.donor_music_id[wrong]
        cross_split_donors += int((~np.isin(donors, sorted(split_tracks[sp]))).sum())
        assert np.all(data.donor_music_id[~wrong] == data.music_id[~wrong])
        assert np.all(sources != donors)
        same_genre_checks[sp] = sum(src[1:3] == dst[1:3] for src, dst in zip(sources, donors)), len(donors)
        same, total = same_genre_checks[sp]
        assert same == total and total > 0
        meta[f"same_genre_wrong_music_{sp}_rate"] = float(same / total)
        meta[f"n_{sp}_tracks"] = len(split_tracks[sp])
        meta[f"n_{sp}_seqs"] = len(split_seqs[sp])
        meta[f"n_{sp}_clips"] = len(data.y)
        period, bpm = np.array([track_tempo[tid] for tid in sorted(split_tracks[sp])]).T
        meta["bpm_by_split"][sp] = {
            "mean": float(bpm.mean()), "median": float(np.median(bpm)),
            "min": float(bpm.min()), "max": float(bpm.max()),
            "mean_beat_period_frames": float(period.mean()),
        }
    assert cross_split_donors == 0
    meta["cross_split_donors"] = cross_split_donors
    return out_splits, *stats, meta


def build_finedance_splits(
    root: Path,
    delta: int = PRIMARY_DELTA,
    seed: int = 20260501,
) -> tuple[dict[str, SplitData], dict[str, Any]]:
    m_dir = root / "data" / "raw" / "FineDance" / "motion"
    a_dir = root / "data" / "raw" / "FineDance" / "music_npy"
    m_map = {p.stem: p for p in m_dir.glob("*.npy")}
    a_map = {p.stem: p for p in a_dir.glob("*.npy")}
    common = sorted(set(m_map) & set(a_map))
    assert len(common) == 203, f"Expected 203 FineDance pairs, got {len(common)}"

    rng_split = np.random.default_rng(2026)
    perm = list(rng_split.permutation(common))
    split_ids = {
        "train": sorted(perm[:140]),
        "val": sorted(perm[140:158]),
        "test": sorted(perm[158:203]),
    }
    assert len(set(split_ids["train"]) & set(split_ids["val"])) == 0
    assert len(set(split_ids["train"]) & set(split_ids["test"])) == 0
    assert len(set(split_ids["val"]) & set(split_ids["test"])) == 0

    mot_cache: dict[str, np.ndarray] = {}
    aud_cache: dict[str, np.ndarray] = {}
    flux_cache: dict[str, np.ndarray] = {}
    for sid in common:
        mot_cache[sid] = load_finedance_motion_36(m_map[sid])
        a14, fl = load_finedance_audio_14(a_map[sid])
        aud_cache[sid] = a14
        flux_cache[sid] = fl

    m_cat = np.concatenate([mot_cache[s] for s in split_ids["train"]], axis=0)
    mu_m = m_cat.mean(axis=0).astype(np.float32)
    sd_m = np.where(m_cat.std(axis=0) < 1e-6, 1.0, m_cat.std(axis=0)).astype(np.float32)

    a_cat = np.concatenate([aud_cache[s] for s in split_ids["train"]], axis=0)
    mu_a = a_cat.mean(axis=0).astype(np.float32)
    sd_a = np.where(a_cat.std(axis=0) < 1e-6, 1.0, a_cat.std(axis=0)).astype(np.float32)

    rng = np.random.default_rng(seed)
    n_wins_map = {"train": 8, "val": 4, "test": 4}
    cross_split_donors = 0
    out_splits: dict[str, SplitData] = {}

    for sp in ("train", "val", "test"):
        M_list, A_list, F_list, y_list, c_list, sid_list, mid_list, off_list, ov_list = [], [], [], [], [], [], [], [], []
        donor_list = []
        sp_set = set(split_ids[sp])
        n_wins = n_wins_map[sp]
        for sid in split_ids[sp]:
            mot = mot_cache[sid]
            aud = aud_cache[sid]
            flx = flux_cache[sid]
            n_min = min(len(mot), len(aud))
            margin = 32
            lo = margin
            hi = n_min - CLIP_LEN - margin
            assert hi >= lo, f"FineDance seq too short: {sid} len={n_min}"
            bins = np.linspace(lo, hi + 1, n_wins + 1, dtype=int)
            starts = [int(rng.integers(bins[i], max(bins[i] + 1, bins[i + 1]))) for i in range(n_wins)]
            donors = [d for d in split_ids[sp] if d != sid]

            for st in starts:
                m0 = mot[st : st + CLIP_LEN]
                a0 = aud[st : st + CLIP_LEN]
                f0 = flx[st : st + CLIP_LEN]

                M_list.append(m0); A_list.append(a0); F_list.append(f0)
                y_list.append(1); c_list.append("aligned_positive")
                sid_list.append(sid); mid_list.append(sid); off_list.append(0.0); ov_list.append(0.0)

                sgn_a = 1 if rng.random() < 0.5 else -1
                ast = st + sgn_a * delta
                M_list.append(m0); A_list.append(aud[ast : ast + CLIP_LEN]); F_list.append(flx[ast : ast + CLIP_LEN])
                y_list.append(0); c_list.append("audio_shift")
                sid_list.append(sid); mid_list.append(sid); off_list.append(float(sgn_a * delta)); ov_list.append(1.0)

                sgn_m = 1 if rng.random() < 0.5 else -1
                mst = st + sgn_m * delta
                M_list.append(mot[mst : mst + CLIP_LEN]); A_list.append(a0); F_list.append(f0)
                y_list.append(0); c_list.append("motion_shift")
                sid_list.append(sid); mid_list.append(sid); off_list.append(float(-sgn_m * delta)); ov_list.append(1.0)

                donor = str(rng.choice(donors))
                donor_list.extend([sid, sid, sid, donor, sid, sid])
                if donor not in sp_set:
                    cross_split_donors += 1
                ad = aud_cache[donor]
                fd = flux_cache[donor]
                d_lo = 32
                d_hi = max(d_lo, len(ad) - CLIP_LEN - 32)
                d_st = int(rng.integers(d_lo, d_hi + 1))
                M_list.append(m0); A_list.append(ad[d_st : d_st + CLIP_LEN]); F_list.append(fd[d_st : d_st + CLIP_LEN])
                y_list.append(0); c_list.append("wrong_music")
                sid_list.append(sid); mid_list.append(sid); off_list.append(0.0); ov_list.append(0.0)

                M_list.append(m0)
                A_list.append(warp_audio_118(aud, st, CLIP_LEN, 1.18))
                F_list.append(warp_1d_118(flx, st, CLIP_LEN, 1.18))
                y_list.append(0); c_list.append("speed_warp")
                sid_list.append(sid); mid_list.append(sid); off_list.append(0.0); ov_list.append(0.0)

                M_list.append(corrupt_motion_clip(m0, mu_m, sd_m, rng, nonneg_cols=34))
                A_list.append(a0); F_list.append(f0)
                y_list.append(0); c_list.append("motion_corruption")
                sid_list.append(sid); mid_list.append(sid); off_list.append(0.0); ov_list.append(0.0)

        M_arr = np.stack(M_list, axis=0).astype(np.float32)
        A_arr = np.stack(A_list, axis=0).astype(np.float32)
        F_arr = np.stack(F_list, axis=0).astype(np.float32)
        sd_obj = SplitData(
            M_raw=M_arr, A_raw=A_arr, flux=F_arr,
            y=np.asarray(y_list, dtype=np.int64),
            corr=np.asarray(c_list, dtype=object),
            seq_id=np.asarray(sid_list, dtype=object),
            music_id=np.asarray(mid_list, dtype=object),
            donor_music_id=np.asarray(donor_list, dtype=object),
            offset=np.asarray(off_list, dtype=np.float32),
            offset_valid=np.asarray(ov_list, dtype=np.float32),
        )
        sd_obj.M_std = ((M_arr - mu_m) / sd_m).astype(np.float32)
        sd_obj.A_std = ((A_arr - mu_a) / sd_a).astype(np.float32)
        sd_obj.X, sd_obj.bas, sd_obj.vrx = extract_descriptors_batch(M_arr, A_arr, "finedance", flux_arr=F_arr)
        out_splits[sp] = sd_obj

    assert cross_split_donors == 0
    for sp, split in out_splits.items():
        wrong = split.corr == "wrong_music"
        assert np.all(np.isin(split.donor_music_id[wrong], split_ids[sp]))
        assert np.all(split.donor_music_id[wrong] != split.music_id[wrong])
        assert np.all(split.donor_music_id[~wrong] == split.music_id[~wrong])
    meta = {
        "n_total_seqs": 203,
        "n_train_seqs": 140,
        "n_val_seqs": 18,
        "n_test_seqs": 45,
        "n_train_clips": int(len(out_splits["train"].y)),
        "n_val_clips": int(len(out_splits["val"].y)),
        "n_test_clips": int(len(out_splits["test"].y)),
        "cross_split_donors": int(cross_split_donors),
    }
    return out_splits, meta


# ---------------------------------------------------------------------------
# Compact Converged Neural Comparators
# ---------------------------------------------------------------------------
class ResTCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(x + h)


class TCNEncoder(nn.Module):
    def __init__(self, d_in: int, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(d_in, ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(ch),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            ResTCNBlock(ch, dilation=1, dropout=0.1),
            ResTCNBlock(ch, dilation=2, dropout=0.1),
            ResTCNBlock(ch, dilation=4, dropout=0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x.transpose(1, 2)))


class DualBranchTCN(nn.Module):
    def __init__(self, d_m: int = 36, d_a: int = 14, ch: int = 64):
        super().__init__()
        self.m_enc = TCNEncoder(d_m, ch)
        self.a_enc = TCNEncoder(d_a, ch)
        self.head = nn.Sequential(
            nn.Linear(8 * ch, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, None]:
        hm = self.m_enc(m)
        ha = self.a_enc(a)
        zm = torch.cat([hm.mean(dim=2), hm.amax(dim=2)], dim=1)
        za = torch.cat([ha.mean(dim=2), ha.amax(dim=2)], dim=1)
        f = torch.cat([zm, za, zm * za, torch.abs(zm - za)], dim=1)
        return self.head(f).squeeze(-1), None


class DualBranchGRU(nn.Module):
    def __init__(self, d_m: int = 36, d_a: int = 14, ch: int = 64):
        super().__init__()
        # Stride-2 temporal stem (15 Hz, Nyquist 7.5 Hz > 4.5 Hz beat band) for efficient recurrent encoding
        self.m_stem = nn.Sequential(nn.Conv1d(d_m, ch, kernel_size=3, stride=2, padding=1), nn.BatchNorm1d(ch), nn.GELU())
        self.a_stem = nn.Sequential(nn.Conv1d(d_a, ch, kernel_size=3, stride=2, padding=1), nn.BatchNorm1d(ch), nn.GELU())
        self.m_gru = nn.GRU(ch, ch, num_layers=2, batch_first=True, dropout=0.1)
        self.a_gru = nn.GRU(ch, ch, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(8 * ch, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, None]:
        hm_in = self.m_stem(m.transpose(1, 2)).transpose(1, 2)
        ha_in = self.a_stem(a.transpose(1, 2)).transpose(1, 2)
        hm, _ = self.m_gru(hm_in)
        ha, _ = self.a_gru(ha_in)
        zm = torch.cat([hm.mean(dim=1), hm.amax(dim=1)], dim=1)
        za = torch.cat([ha.mean(dim=1), ha.amax(dim=1)], dim=1)
        f = torch.cat([zm, za, zm * za, torch.abs(zm - za)], dim=1)
        return self.head(f).squeeze(-1), None


class LightweightTransformer(nn.Module):
    def __init__(self, d_m: int = 36, d_a: int = 14, ch: int = 64, max_len: int = 80):
        super().__init__()
        self.m_stem = nn.Sequential(nn.Conv1d(d_m, ch, kernel_size=3, stride=2, padding=1), nn.BatchNorm1d(ch), nn.GELU())
        self.a_stem = nn.Sequential(nn.Conv1d(d_a, ch, kernel_size=3, stride=2, padding=1), nn.BatchNorm1d(ch), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_len, ch) * 0.02)
        self.m_tr = nn.TransformerEncoderLayer(d_model=ch, nhead=4, dim_feedforward=128, dropout=0.1, activation="gelu", batch_first=True)
        self.a_tr = nn.TransformerEncoderLayer(d_model=ch, nhead=4, dim_feedforward=128, dropout=0.1, activation="gelu", batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(8 * ch, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, None]:
        hm = self.m_stem(m.transpose(1, 2)).transpose(1, 2)
        ha = self.a_stem(a.transpose(1, 2)).transpose(1, 2)
        T = hm.size(1)
        hm = self.m_tr(hm + self.pos[:, :T, :])
        ha = self.a_tr(ha + self.pos[:, :T, :])
        zm = torch.cat([hm.mean(dim=1), hm.amax(dim=1)], dim=1)
        za = torch.cat([ha.mean(dim=1), ha.amax(dim=1)], dim=1)
        f = torch.cat([zm, za, zm * za, torch.abs(zm - za)], dim=1)
        return self.head(f).squeeze(-1), None


class CrossCorrelationTCN(nn.Module):
    def __init__(
        self, d_m: int = 36, d_a: int = 14, ch: int = 64, max_lag: int = 12,
        use_offset_head: bool = True,
    ):
        super().__init__()
        self.max_lag = max_lag
        self.m_enc = TCNEncoder(d_m, ch)
        self.a_enc = TCNEncoder(d_a, ch)
        self.m_proj = nn.Conv1d(ch, ch, kernel_size=1)
        self.a_proj = nn.Conv1d(ch, ch, kernel_size=1)
        n_lags = 2 * max_lag + 1
        self.cls_head = nn.Sequential(
            nn.Linear(n_lags + 2 + 4 * ch, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )
        self.offset_head = nn.Sequential(
            nn.Linear(n_lags, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        ) if use_offset_head else None

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        hm = self.m_enc(m)
        ha = self.a_enc(a)
        um = F.normalize(self.m_proj(hm), dim=1, eps=1e-6)
        ua = F.normalize(self.a_proj(ha), dim=1, eps=1e-6)

        L = um.size(2)
        ml = self.max_lag
        w = L - 2 * ml
        um_mid = um[:, :, ml : ml + w]
        ua_unf = ua.unfold(2, w, 1)
        c_prof = torch.einsum("bcl,bckl->bk", um_mid, ua_unf) / float(w)

        sim0 = (um * ua).sum(dim=1)
        pooled = torch.cat(
            [
                c_prof,
                sim0.mean(dim=1, keepdim=True),
                sim0.std(dim=1, keepdim=True),
                hm.mean(dim=2),
                hm.std(dim=2),
                ha.mean(dim=2),
                ha.std(dim=2),
            ],
            dim=1,
        )
        logit = self.cls_head(pooled).squeeze(-1)
        off_pred = self.offset_head(c_prof).squeeze(-1) if self.offset_head is not None else None
        return logit, off_pred


def make_neural_model(name: str, d_m: int = 36, d_a: int = 14) -> nn.Module:
    if name == "Dual-branch TCN":
        return DualBranchTCN(d_m, d_a, ch=64)
    if name == "Dual-branch GRU":
        return DualBranchGRU(d_m, d_a, ch=64)
    if name == "Lightweight transformer":
        return LightweightTransformer(d_m, d_a, ch=64)
    if name in ("Cross-correlation TCN", NO_OFFSET_METHOD):
        return CrossCorrelationTCN(d_m, d_a, ch=64, max_lag=12, use_offset_head=name != NO_OFFSET_METHOD)
    raise ValueError(name)


def train_and_eval_neural(
    model_name: str,
    tr: SplitData,
    va: SplitData,
    te: SplitData,
    seed: int,
    device: torch.device,
    max_epochs: int = 60,
    patience: int = 8,
    batch_size: int = 128,
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    set_seed(seed)
    run_dev = torch.device("cpu") if (model_name == "Dual-branch GRU" and device.type == "mps") else device
    model = make_neural_model(model_name, tr.M_std.shape[2], tr.A_std.shape[2]).to(run_dev)
    # Align minibatch and dropout RNGs between the full and no-offset models.
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    pos_weight = torch.tensor([5.0], dtype=torch.float32, device=run_dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    m_tr = torch.from_numpy(tr.M_std).to(run_dev)
    a_tr = torch.from_numpy(tr.A_std).to(run_dev)
    y_tr = torch.from_numpy(tr.y.astype(np.float32)).to(run_dev)
    off_tr = torch.from_numpy((tr.offset / 15.0).astype(np.float32)).to(run_dev)
    ov_tr = torch.from_numpy(tr.offset_valid.astype(np.float32)).to(run_dev)

    n_tr = len(y_tr)
    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=run_dev)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            mb = m_tr[idx]
            ab = a_tr[idx]
            yb = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            logit, off_pred = model(mb, ab)
            loss = bce(logit, yb)
            if off_pred is not None:
                ob = off_tr[idx]
                ovb = ov_tr[idx]
                ov_sum = ovb.sum()
                if ov_sum > 0:
                    off_loss = (F.smooth_l1_loss(off_pred, ob, reduction="none") * ovb).sum() / (ov_sum + 1e-6)
                    loss = loss + 0.5 * off_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        va_prob, _ = predict_neural(model, va.M_std, va.A_std, run_dev, batch_size=256)
        va_auc = float(roc_auc_score(va.y, va_prob))
        if va_auc > best_val_auc + 1e-4:
            best_val_auc = va_auc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    train_sec = time.perf_counter() - started
    va_prob, _ = predict_neural(model, va.M_std, va.A_std, run_dev)
    te_prob, te_off = predict_neural(model, te.M_std, te.A_std, run_dev, batch_size=256)
    info = {
        "seed": seed,
        "best_epoch": best_epoch,
        "stopped_epoch": ep,
        "max_epochs": max_epochs,
        "patience": patience,
        "hit_epoch_cap": bool(ep == max_epochs and no_imp < patience),
        "best_val_auroc": best_val_auc,
        "train_sec": float(train_sec),
    }
    if te_off is not None and te.offset_valid.sum() > 0:
        mask = te.offset_valid > 0.5
        info["test_offset_mae_frames"] = float(np.mean(np.abs(te_off[mask] * 15.0 - te.offset[mask])))
        info["naive_zero_offset_mae_frames"] = float(np.mean(np.abs(te.offset[mask])))
    return model, va_prob, te_prob, info


@torch.no_grad()
def predict_neural(
    model: nn.Module,
    M_std: np.ndarray,
    A_std: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    n = len(M_std)
    probs = np.empty(n, dtype=np.float32)
    offs: list[np.ndarray] = []
    has_off = False
    for i in range(0, n, batch_size):
        mb = torch.from_numpy(M_std[i : i + batch_size]).to(device)
        ab = torch.from_numpy(A_std[i : i + batch_size]).to(device)
        logit, off = model(mb, ab)
        probs[i : i + batch_size] = torch.sigmoid(logit).cpu().numpy()
        if off is not None:
            has_off = True
            offs.append(off.cpu().numpy())
    return probs, (np.concatenate(offs, axis=0) if has_off else None)


# ---------------------------------------------------------------------------
# Shallow Models & Calibration
# ---------------------------------------------------------------------------
def balanced_subsample_indices(y: np.ndarray, corr: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    n_pos = len(pos_idx)
    per_corr = n_pos // len(CORRUPTION_KEYS)
    rem = n_pos - per_corr * len(CORRUPTION_KEYS)
    neg_parts = []
    for i, ck in enumerate(CORRUPTION_KEYS):
        c_idx = np.flatnonzero(corr == ck)
        take = per_corr + (1 if i < rem else 0)
        chosen = rng.choice(c_idx, size=min(take, len(c_idx)), replace=False)
        neg_parts.append(chosen)
    idx = np.concatenate([pos_idx] + neg_parts)
    rng.shuffle(idx)
    return idx


def fit_histgb(X_tr: np.ndarray, y_tr: np.ndarray, seed: int, class_weight: str | None = None) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=40,
        l2_regularization=10.0,
        max_features=0.45,
        class_weight=class_weight,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    return clf


def fit_lr(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler()
    Xs = sc.fit_transform(X_tr)
    clf = LogisticRegression(max_iter=1000, C=0.25, random_state=seed)
    clf.fit(Xs, y_tr)
    return sc, clf


def fit_1d_calibrator(score_val: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(class_weight="balanced", C=10.0, max_iter=500)
    clf.fit(score_val.reshape(-1, 1), y_val)
    return clf


def prior_odds_adjust(p: np.ndarray, pi_train: float = 0.5, pi_test: float = 1.0 / 6.0) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    r = (pi_test / (1.0 - pi_test)) / (pi_train / (1.0 - pi_train))
    return ((p_c * r) / (p_c * r + (1.0 - p_c))).astype(np.float64)


# ---------------------------------------------------------------------------
# Metrics, Reliability Bins & Paired Cluster Bootstrap
# ---------------------------------------------------------------------------
def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            gap = abs(acc - conf)
            ece += (cnt / n) * gap
        else:
            conf = 0.5 * (lo + hi)
            acc = 0.0
            gap = 0.0
        bins_out.append({
            "bin_index": i + 1,
            "bin_lower": lo,
            "bin_upper": hi,
            "count": cnt,
            "mean_pred": conf,
            "empirical_pos_rate": acc,
            "abs_gap": gap,
        })
    return float(ece), bins_out


def evaluate_predictions(
    y: np.ndarray, corr: np.ndarray, prob: np.ndarray,
    val_y: np.ndarray | None = None, val_prob: np.ndarray | None = None,
) -> dict[str, float]:
    p = np.asarray(prob, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    pos_mask = y == 1
    adjusted = prior_odds_adjust(p, 0.5, float(y.mean()))
    auroc = float(roc_auc_score(y, p))
    res = {
        "auroc": auroc,
        "five_fault_auroc": auroc,
        "bacc": float(balanced_accuracy_score(y, pred)),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": compute_ece(y, p)[0],
        "brier_prior_adj": float(np.mean((adjusted - y) ** 2)),
        "ece_prior_adj": compute_ece(y, adjusted)[0],
        "aligned_far": float(np.mean(pred[pos_mask] == 0)),
    }
    for ck in CORRUPTION_KEYS:
        fault = corr == ck
        keep = pos_mask | fault
        res[f"auroc_{ck}"] = float(roc_auc_score(y[keep], p[keep]))
        res[f"det_{ck}"] = float(np.mean(pred[fault] == 0))
    for name, faults in (("coupling", COUPLING_KEYS), ("shift", SHIFT_KEYS), ("integrity", INTEGRITY_KEYS)):
        res[f"{name}_auroc_macro"] = float(np.mean([res[f"auroc_{ck}"] for ck in faults]))
    for name in ("coupling_auroc_pooled", "shift_auroc_pooled"):
        keep = pos_mask | np.isin(corr, AUC_TARGETS[name])
        res[name] = float(roc_auc_score(y[keep], p[keep]))

    if val_y is not None and val_prob is not None:
        threshold = float(np.quantile(val_prob[val_y == 1], 0.10))
        pred_far10 = (p >= threshold).astype(np.int64)
        res.update(
            val_thresh_far10=threshold,
            test_far_at_val_far10=float(np.mean(pred_far10[pos_mask] == 0)),
            test_bacc_at_val_far10=float(balanced_accuracy_score(y, pred_far10)),
        )
        for ck in CORRUPTION_KEYS:
            res[f"test_det_{ck}_at_val_far10"] = float(np.mean(pred_far10[corr == ck] == 0))
        for name, faults in (("coupling", COUPLING_KEYS), ("shift", SHIFT_KEYS)):
            res[f"test_det_{name}_mean_at_val_far10"] = float(np.mean([
                res[f"test_det_{ck}_at_val_far10"] for ck in faults
            ]))
    return res


def mean_sd(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def aggregate_seed_metrics(seed_metrics: list[dict[str, float]]) -> dict[str, float]:
    out = {}
    for key in seed_metrics[0]:
        mean, sd = mean_sd([metrics[key] for metrics in seed_metrics])
        out.update({f"{key}_mean": mean, f"{key}_sd": sd})
    return out


def ci_summary(observed: float, draws: np.ndarray) -> dict[str, float]:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"obs_diff": float(observed), "boot_mean": float(draws.mean()),
            "ci95_lo": float(lo), "ci95_hi": float(hi)}


def cluster_counts(clusters: np.ndarray, seed: int, n_boot: int = N_BOOT):
    unique, inverse = np.unique(clusters, return_inverse=True)
    probs = np.full(len(unique), 1.0 / len(unique))
    counts = np.random.default_rng(seed).multinomial(len(unique), probs, size=n_boot)
    return inverse, counts


def bootstrap_auc(
    y: np.ndarray, p: np.ndarray, cluster_ids: np.ndarray, counts: np.ndarray,
) -> np.ndarray:
    """Evaluate fixed scores with cluster multiplicity weights and half credit for ties."""
    order = np.argsort(p, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    positives = y[order]
    negatives = 1 - positives
    ids = cluster_ids[order]
    aucs = np.empty(len(counts))
    for start in range(0, len(counts), 64):
        block = slice(start, start + 64)
        weights = counts[block, ids]
        pos = np.add.reduceat(weights * positives, boundaries, axis=1)
        neg = np.add.reduceat(weights * negatives, boundaries, axis=1)
        ranked = (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1)
        aucs[block] = ranked / (pos.sum(axis=1) * neg.sum(axis=1))
    return aucs


def paired_cluster_aucs(
    test: SplitData,
    clusters: np.ndarray,
    predictions: dict[str, list[np.ndarray]],
    reference: str,
    comparators: tuple[str, ...],
    seed: int,
) -> dict[str, Any]:
    cluster_ids, counts = cluster_counts(clusters, seed)
    result = {"n_boot": len(counts), "n_clusters": counts.shape[1], "reference_method": reference,
              "ensemble_vs_ensemble": {}, "single_vs_single": {}}
    names = (reference, *comparators)
    for metric, faults in AUC_TARGETS.items():
        keep = (test.y == 1) | np.isin(test.corr, faults)
        y, ids = test.y[keep], cluster_ids[keep]
        points, draws = {}, {}
        for name in names:
            seed_prob = np.stack(predictions[name])[:, keep]
            ens = seed_prob.mean(axis=0)
            points[name] = (
                roc_auc_score(y, ens),
                np.mean([roc_auc_score(y, p) for p in seed_prob]),
            )
            ens_draws = bootstrap_auc(y, ens, ids, counts)
            single_draws = ens_draws if len(seed_prob) == 1 else np.mean([
                bootstrap_auc(y, p, ids, counts) for p in seed_prob
            ], axis=0)
            draws[name] = ens_draws, single_draws
        for mode, comparison in enumerate(("ensemble_vs_ensemble", "single_vs_single")):
            result[comparison][metric] = {
                name: ci_summary(points[reference][mode] - points[name][mode],
                                 draws[reference][mode] - draws[name][mode])
                for name in comparators
            }
    return result


SHALLOW_FEATURES = {
    "Motion-only summary HistGB": IDX_SUM_M,
    "Audio-only summary HistGB": IDX_SUM_A,
    "Summary-only HistGB": IDX_SUM,
    "Phase-coupling LR": IDX_FULL,
    OUR_METHOD: IDX_FULL,
    MULTI_SHIFT_METHOD: IDX_FULL,
}


def fit_shallow_models(tr: SplitData, features, *, logistic: bool = False) -> list[Any]:
    models = []
    for seed in SEEDS:
        sub = balanced_subsample_indices(tr.y, tr.corr, seed)
        fit = fit_lr if logistic else fit_histgb
        models.append(fit(tr.X[sub][:, features], tr.y[sub], seed))
    return models


def predict_method(method: str, models: list[Any], data: SplitData, device: torch.device) -> list[np.ndarray]:
    if method in SCALAR_ATTRS:
        column = getattr(data, SCALAR_ATTRS[method]).reshape(-1, 1)
        return [models[0].predict_proba(column)[:, 1]]
    if method in NEURAL_METHODS or method == NO_OFFSET_METHOD:
        run_dev = torch.device("cpu") if method == "Dual-branch GRU" and device.type == "mps" else device
        predictions = []
        for model in models:
            model.to(run_dev)
            predictions.append(predict_neural(model, data.M_std, data.A_std, run_dev)[0])
            model.cpu()
        return predictions
    features = data.X[:, SHALLOW_FEATURES[method]]
    if method == "Phase-coupling LR":
        return [clf.predict_proba(scaler.transform(features))[:, 1] for scaler, clf in models]
    return [model.predict_proba(features)[:, 1] for model in models]


def fit_method(method: str, splits: dict[str, SplitData], device: torch.device):
    tr, va, te = (splits[sp] for sp in SPLIT_NAMES)
    info = []
    if method in NEURAL_METHODS or method == NO_OFFSET_METHOD:
        models, va_probs, te_probs = [], [], []
        for seed in SEEDS:
            model, va_p, te_p, details = train_and_eval_neural(method, tr, va, te, seed, device)
            models.append(model.cpu())
            va_probs.append(va_p)
            te_probs.append(te_p)
            info.append(details)
            log(f"  {method}, seed {seed}: best epoch {details['best_epoch']}, stopped {details['stopped_epoch']}")
        return models, va_probs, te_probs, info
    if method in SCALAR_ATTRS:
        models = [fit_1d_calibrator(getattr(va, SCALAR_ATTRS[method]), va.y)]
    else:
        models = fit_shallow_models(tr, SHALLOW_FEATURES[method], logistic=method == "Phase-coupling LR")
    return models, predict_method(method, models, va, device), predict_method(method, models, te, device), info


def summarize_method(
    va: SplitData, te: SplitData, va_probs: list[np.ndarray], te_probs: list[np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert len(va_probs) == len(te_probs) and len(te_probs) in (1, len(SEEDS))
    results = [
        evaluate_predictions(te.y, te.corr, p_te, val_y=va.y, val_prob=p_va)
        for p_va, p_te in zip(va_probs, te_probs)
    ]
    single = {
        **aggregate_seed_metrics(results),
        "n_seeds": len(results),
        "is_deterministic": len(results) == 1,
        "is_ensemble": False,
    }
    ens_metrics = evaluate_predictions(
        te.y, te.corr, np.mean(te_probs, axis=0), val_y=va.y, val_prob=np.mean(va_probs, axis=0),
    )
    ensemble = {**ens_metrics, "n_seeds": len(results),
                "is_deterministic": False, "is_ensemble": True}
    return single, ensemble


def run_12_method_suite(
    splits: dict[str, SplitData], device: torch.device, dataset_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    log(f"Running the 12-method suite on {dataset_label}")
    tr, va, te = (splits[sp] for sp in SPLIT_NAMES)
    models, val_probs, test_probs, methods, ensembles, neural_info = {}, {}, {}, {}, {}, {}
    for method in METHOD_ORDER[:-1]:
        models[method], val_probs[method], test_probs[method], info = fit_method(method, splits, device)
        methods[method], ensemble = summarize_method(va, te, val_probs[method], test_probs[method])
        if len(test_probs[method]) > 1:
            ensembles[method] = ensemble
        if info:
            neural_info[method] = info

    ens = ensembles[OUR_METHOD]
    methods[OUR_ENSEMBLE] = {**aggregate_seed_metrics([{
        k: v for k, v in ens.items() if k not in ("n_seeds", "is_deterministic", "is_ensemble")
    }]), "n_seeds": len(SEEDS), "is_deterministic": False, "is_ensemble": True}
    result = {"methods": methods, "methods_ensemble": ensembles, "neural_training": neural_info}
    offset_info = neural_info["Cross-correlation TCN"]
    for key in ("test_offset_mae_frames", "naive_zero_offset_mae_frames"):
        mean, sd = mean_sd([info[key] for info in offset_info])
        result[f"cross_correlation_tcn_{key}"] = {"mean": mean, "sd": sd}
    result["cross_correlation_tcn_offset_mae_frames"] = result.pop("cross_correlation_tcn_test_offset_mae_frames")

    cluster_specs = {"sequence": te.seq_id}
    if dataset_label == "AIST++":
        cluster_specs["track"] = te.music_id
        pair_ids = np.asarray([tid[1:3] for tid in te.music_id])
        assert len(np.unique(pair_ids)) == 10
        assert len(np.unique(te.music_id)) == 20
        for genre in np.unique(pair_ids):
            pair = np.unique(te.music_id[pair_ids == genre])
            assert {tid[-1] for tid in pair} == {"1", "4"}
        wrong = te.corr == "wrong_music"
        cross_cluster = sum(donor[1:3] != genre for donor, genre in zip(te.donor_music_id[wrong], pair_ids[wrong]))
        assert cross_cluster == 0
        assert np.all(np.isin(te.donor_music_id[wrong], te.music_id))
        result["cross_cluster_donors"] = cross_cluster
        cluster_specs["donor_pair"] = pair_ids
        weighted = [fit_histgb(tr.X, tr.y, seed, class_weight="balanced") for seed in SEEDS]
        weighted_val = predict_method(OUR_METHOD, weighted, va, device)
        weighted_test = predict_method(OUR_METHOD, weighted, te, device)
        weighted_single, weighted_ensemble = summarize_method(va, te, weighted_val, weighted_test)
        result["ensemble_control"] = {
            "single_balanced_1to1": methods[OUR_METHOD],
            "ensemble_3seed_balanced_1to1": ens,
            "single_full_negative_class_weighted": weighted_single,
            "ensemble_3seed_full_negative_class_weighted": weighted_ensemble,
        }

    for i, (name, clusters) in enumerate(cluster_specs.items()):
        result[f"bootstrap_{name}_clustered"] = paired_cluster_aucs(
            te, clusters, test_probs, OUR_METHOD, BOOT_COMPARATORS, seed=12345 + i,
        )
    return result, {"models": models, "val_probs": val_probs, "test_probs": test_probs}


CV_METRICS = ("auroc", "coupling_auroc_macro", "coupling_auroc_pooled",
              "shift_auroc_pooled", "bacc", "test_far_at_val_far10")


def run_aist_3fold_cv(motion, audio, seq_ids, tempo, e1_result, device) -> dict[str, Any]:
    methods = (OUR_METHOD, "Summary-only HistGB")
    folds = []
    for i, (train, val, test) in enumerate(AIST_FOLDS, start=1):
        log(f"AIST++ CV fold {i}")
        if i == 1:
            split_meta = e1_result["split_meta"]
            singles = {m: e1_result["methods"][m] for m in methods}
            ensembles = {m: e1_result["methods_ensemble"][m] for m in methods}
        else:
            splits, *_, split_meta = build_aist_splits_track_disjoint(
                motion, audio, seq_ids, train_digits=train, val_digits=val, test_digits=test,
                track_tempo=tempo, neural=False,
            )
            singles, ensembles = {}, {}
            for method in methods:
                _, va_p, te_p, _ = fit_method(method, splits, device)
                singles[method], ensembles[method] = summarize_method(splits["val"], splits["test"], va_p, te_p)
            del splits
        folds.append({"fold": i, "split_meta": split_meta, "methods": singles, "methods_ensemble": ensembles})
    across_folds = {}
    for method in methods:
        single = [{key: fold["methods"][method][f"{key}_mean"] for key in CV_METRICS} for fold in folds]
        ensemble = [{key: fold["methods_ensemble"][method][key] for key in CV_METRICS} for fold in folds]
        across_folds[method] = {"single": aggregate_seed_metrics(single), "ensemble": aggregate_seed_metrics(ensemble)}
    return {"folds": folds, "across_folds": across_folds}


def run_no_offset_ablation(splits, artifacts, device) -> dict[str, Any]:
    _, va_p, te_p, info = fit_method(NO_OFFSET_METHOD, splits, device)
    va, te = splits["val"], splits["test"]
    single, ensemble = summarize_method(va, te, va_p, te_p)
    full = "Cross-correlation TCN"
    paired = paired_cluster_aucs(
        te, te.music_id, {NO_OFFSET_METHOD: te_p, full: artifacts["test_probs"][full]},
        NO_OFFSET_METHOD, (full,), seed=12346,
    )
    return {"method": NO_OFFSET_METHOD, "single": single, "ensemble": ensemble,
            "neural_training": info, "bootstrap_track_clustered": paired}


# ---------------------------------------------------------------------------
# E3: Shortcut factorial and fixed-window aliasing
# ---------------------------------------------------------------------------
def allocate_track_counts(groups: dict[str, list[str]], fraction: float, total: int) -> dict[str, int]:
    """Apportion integer counts with deterministic largest-remainder rounding."""
    exact = {tid: len(ids) * fraction for tid, ids in groups.items()}
    count = {tid: int(value) for tid, value in exact.items()}
    remainder_order = sorted(exact, key=lambda tid: (-(exact[tid] - count[tid]), tid))
    extra = total - sum(count.values())
    assert 0 <= extra <= len(remainder_order)
    for tid in remainder_order[:extra]:
        count[tid] += 1
    return count


def shortcut_sequence_groups(seq_ids: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    groups = defaultdict(list)
    for sid in sorted(seq_ids):
        groups[parse_music_id(sid)].append(sid)
    group_14 = {t: ids for t, ids in groups.items() if t[-1] in ("1", "4")}
    group_05 = {t: ids for t, ids in groups.items() if t[-1] in ("0", "5")}
    n_14, n_05 = sum(map(len, group_14.values())), sum(map(len, group_05.values()))
    n_tr14 = round(n_14 * 0.50)
    half_14 = allocate_track_counts(group_14, 0.50, n_tr14)
    next_14 = allocate_track_counts(group_14, 0.15, round(n_14 * 0.15))
    half_05 = allocate_track_counts(group_05, 0.50, n_05 - n_tr14)
    next_05 = allocate_track_counts(group_05, 0.25, round(n_05 * 0.25))
    tr_14, va_14, te_14, tr_05, va_05 = [], [], [], [], []
    for tid, ids in group_14.items():
        half, next_count = half_14[tid], next_14[tid]
        assert next_count >= 3 and len(ids) - half - next_count >= 7
        tr_14.extend(ids[:half])
        va_14.extend(ids[half:half + next_count])
        te_14.extend(ids[half + next_count:])
    for tid, ids in group_05.items():
        half = half_05[tid]
        tr_05.extend(ids[:half])
        va_05.extend(ids[half:half + next_05[tid]])
    disjoint = {"train": sorted(sid for ids in group_05.values() for sid in ids),
                "val": sorted(sid for tid, ids in groups.items() if tid[-1] in ("2", "3") for sid in ids),
                "test": sorted(te_14)}
    shared = {"train": sorted(tr_14 + tr_05), "val": sorted(va_14 + va_05), "test": disjoint["test"]}
    assert len(disjoint["train"]) == len(shared["train"])
    return disjoint, shared


def run_shortcut_audit(motion, audio, seq_ids, e1_splits, e1_stats, artifacts, device):
    methods = ("Audio-only summary HistGB", "Summary-only HistGB", "Cross-correlation TCN", OUR_METHOD)
    disjoint, shared = shortcut_sequence_groups(seq_ids)
    shared_stats = aist_train_stats(motion, audio, shared["train"])
    rows = []
    for fixed in (0, 1):
        # Use common test construction and corruption noise across the two sharing arms.
        common_test = build_aist_clip_split(
            motion, audio, disjoint["test"], e1_stats, 4, 20260311, fixed_starts=bool(fixed),
        )
        for shares, sequences in enumerate((disjoint, shared)):
            cell = f"({shares},{fixed})"
            log(f"AIST++ shortcut audit cell {cell}")
            stats = shared_stats if shares else e1_stats
            tr_seq, va_seq, te_seq = (set(sequences[sp]) for sp in SPLIT_NAMES)
            track_overlap = len({parse_music_id(s) for s in tr_seq} & set(common_test.music_id))
            seq_overlap = len(tr_seq & te_seq)
            assert track_overlap == 20 * shares and seq_overlap == 0
            assert len(set(common_test.music_id)) == 20
            assert not (tr_seq & va_seq or va_seq & te_seq)
            if shares:
                # Change the test standardization to the fitted training statistics only.
                mu_m, sd_m, mu_a, sd_a = stats
                te = SplitData(
                    common_test.M_raw, common_test.A_raw, None, common_test.y, common_test.corr,
                    common_test.seq_id, common_test.music_id, common_test.donor_music_id,
                    common_test.offset, common_test.offset_valid, common_test.X, common_test.bas,
                    common_test.vrx, (common_test.M_raw - mu_m) / sd_m, (common_test.A_raw - mu_a) / sd_a,
                )
            else:
                te = common_test
            if (shares, fixed) == (0, 0):
                tr, va = e1_splits["train"], e1_splits["val"]
                assert set(tr.seq_id) == tr_seq and set(va.seq_id) == va_seq
            else:
                tr = build_aist_clip_split(
                    motion, audio, sequences["train"], stats, 4, 20260101, fixed_starts=bool(fixed),
                )
                va = build_aist_clip_split(
                    motion, audio, sequences["val"], stats, 4 if shares else 2, 20260102,
                    fixed_starts=bool(fixed),
                )
            assert len(tr.y) == len(e1_splits["train"].y)
            assert len(te.y) == 24 * len(disjoint["test"])

            for method in methods:
                if (shares, fixed) == (0, 0):
                    va_p = artifacts["val_probs"][method]
                    te_p = predict_method(method, artifacts["models"][method], te, device)
                else:
                    _, va_p, te_p, _ = fit_method(method, {"train": tr, "val": va, "test": te}, device)
                single, ens = summarize_method(va, te, va_p, te_p)
                track_label = "Shared tracks" if shares else "Track-disjoint"
                start_label = "Fixed window starts" if fixed else "Randomized starts"
                rows.append({
                    "cell_id": cell, "shared_tracks": shares, "fixed_starts": fixed,
                    "condition_label": f"{track_label} + {start_label}", "method": method,
                    "n_train_clips": len(tr.y), "n_test_clips": len(te.y),
                    "train_test_track_overlap": track_overlap, "train_test_seq_overlap": seq_overlap,
                    "auroc_mean": single["auroc_mean"], "auroc_sd": single["auroc_sd"],
                    "auroc_ens": ens["auroc"], "coupling_auroc_macro_mean": single["coupling_auroc_macro_mean"],
                    "coupling_auroc_pooled_ens": ens["coupling_auroc_pooled"],
                    "shift_auroc_pooled_ens": ens["shift_auroc_pooled"],
                    "bacc_mean": single["bacc_mean"], "aligned_far_mean": single["aligned_far_mean"],
                    **{f"auroc_{ck}_mean": single[f"auroc_{ck}_mean"] for ck in CORRUPTION_KEYS},
                })
            del tr, va, te
    assert len(rows) == 16
    return rows


def draw_sweep_windows(motion, audio, test_ids) -> list[tuple[str, str, int, int, int]]:
    rng = np.random.default_rng(20260310)
    windows = []
    for sid in sorted(test_ids):
        tid = parse_music_id(sid)
        n_min = min(len(motion[sid]), len(audio[tid]))
        lo, hi = 32, n_min - CLIP_LEN - 32
        assert hi >= lo, f"Sequence too short for the fixed sweep margin: {sid}"
        for st in rng.integers(lo, hi + 1, size=2):
            sa, sm = rng.choice([-1, 1], size=2)
            assert st - 30 >= 0 and st + 30 + CLIP_LEN <= n_min
            windows.append((sid, tid, int(st), int(sa), int(sm)))
    return windows


def sweep_clip_split(windows, motion, audio, stats, delta: int = 0) -> SplitData:
    seq, tracks, motion_clips, audio_clips = [], [], [], []
    kinds = ("aligned_positive",) if delta == 0 else SHIFT_KEYS
    for kind in kinds:
        for sid, tid, st, sa, sm in windows:
            mst = st + sm * delta if kind == "motion_shift" else st
            ast = st + sa * delta if kind == "audio_shift" else st
            motion_clips.append(motion[sid][mst:mst + CLIP_LEN])
            audio_clips.append(audio[tid][ast:ast + CLIP_LEN])
            seq.append(sid)
            tracks.append(tid)
    track_arr = np.asarray(tracks, dtype=object)
    split = SplitData(
        np.stack(motion_clips), np.stack(audio_clips), None,
        np.full(len(seq), int(delta == 0), dtype=np.int64), np.repeat(kinds, len(windows)),
        np.asarray(seq, dtype=object), track_arr, track_arr.copy(),
        np.zeros(len(seq), dtype=np.float32), np.zeros(len(seq), dtype=np.float32),
    )
    return prepare_split(split, stats, "aist")


def sweep_auc_stats(probabilities, y, tracks, seed) -> dict[str, float]:
    scores = np.asarray(probabilities)
    ens = scores.mean(axis=0)
    single_mean, single_sd = mean_sd([roc_auc_score(y, p) for p in scores])
    ids, counts = cluster_counts(tracks, seed)
    ci = np.percentile(bootstrap_auc(y, ens, ids, counts), [2.5, 97.5])
    return {
        "ens_auroc": float(roc_auc_score(y, ens)),
        "ens_ci95_lo": float(ci[0]), "ens_ci95_hi": float(ci[1]),
        "single_mean": single_mean, "single_sd": single_sd,
    }


def run_aliasing_sweep(motion, audio, e1_splits, stats, artifacts, tempo, device):
    models = dict(artifacts["models"])
    tr = build_aist_clip_split(
        motion, audio, sorted(set(e1_splits["train"].seq_id)), stats, 4, 20260101,
        multi_shift=True, neural=False,
    )
    models[MULTI_SHIFT_METHOD] = fit_shallow_models(tr, IDX_FULL)
    del tr
    methods = (OUR_METHOD, MULTI_SHIFT_METHOD, "Cross-correlation TCN", "Beat Align Score", "Summary-only HistGB")
    windows = draw_sweep_windows(motion, audio, set(e1_splits["test"].seq_id))
    positives = sweep_clip_split(windows, motion, audio, stats)
    track = positives.music_id
    periods = np.asarray([tempo[tid][0] for tid in track])
    n = len(windows)
    pos_probs = {method: np.stack(predict_method(method, models[method], positives, device))
                 for method in methods}
    del positives
    negative_probs = {method: [] for method in methods}
    rows = []
    y = np.r_[np.ones(n, dtype=int), np.zeros(2 * n, dtype=int)]
    tracks = np.tile(track, 3)
    for delta in SWEEP_DELTAS:
        log(f"AIST++ fixed-window sweep at {delta} frames")
        shifts = sweep_clip_split(windows, motion, audio, stats, delta)
        for method in methods:
            neg = np.stack(predict_method(method, models[method], shifts, device))
            negative_probs[method].append(neg)
            p = np.concatenate([pos_probs[method], neg], axis=1)
            stats_both = sweep_auc_stats(p, y, tracks, 30407)
            row = {
                "delta_frames": delta, "method": method, "n_seeds": len(p),
                **{f"combined_shift_{key}": value for key, value in stats_both.items()},
            }
            for j, kind in enumerate(SHIFT_KEYS):
                kind_probs = np.concatenate([pos_probs[method], neg[:, j * n:(j + 1) * n]], axis=1)
                row[f"{kind}_ens_auroc"] = float(roc_auc_score(y[:2 * n], kind_probs.mean(axis=0)))
                row[f"{kind}_single_mean"] = float(np.mean([roc_auc_score(y[:2 * n], pp) for pp in kind_probs]))
            rows.append(row)
        del shifts

    edges = np.array([0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875, 2.25])
    centers = np.arange(0.25, 2.01, 0.25)
    phi = np.concatenate([np.tile(delta / periods, 2) for delta in SWEEP_DELTAS])
    window_idx = np.tile(np.arange(n), 2 * len(SWEEP_DELTAS))
    neg_flat = {name: np.concatenate(parts, axis=1) for name, parts in negative_probs.items()}
    phase_rows = []
    for i, center in enumerate(centers):
        lower, upper = edges[i:i + 2]
        include = (phi >= lower) & ((phi <= upper) if i == len(centers) - 1 else (phi < upper))
        indexes = window_idx[include]
        unique_pos = np.unique(indexes)
        bin_y = np.r_[np.ones(len(unique_pos), dtype=int), np.zeros(len(indexes), dtype=int)]
        bin_tracks = np.concatenate([track[unique_pos], track[indexes]])
        for method in methods:
            row = {
                "method": method, "phi_center": float(center), "n_seeds": len(pos_probs[method]),
                "n_shifted_clips": len(indexes), "n_pos_clips": len(unique_pos),
                "n_tracks": len(np.unique(bin_tracks)), "status": "ok" if len(indexes) else "empty_bin",
            }
            if len(indexes):
                p = np.concatenate([pos_probs[method][:, unique_pos], neg_flat[method][:, include]], axis=1)
                row["phi_mean"] = float(phi[include].mean())
                row.update(sweep_auc_stats(p, bin_y, bin_tracks, 30417 + i))
            phase_rows.append(row)
    return rows, phase_rows


# ---------------------------------------------------------------------------
# E4: Descriptor blocks, calibration and motion robustness
# ---------------------------------------------------------------------------
ABLATION_FEATURES = {
    "Beat alignment only": IDX_BAS,
    "Summary-only": IDX_SUM,
    "Cross-spectral only": IDX_XSPEC,
    "Cross-correlation only": IDX_XCORR,
    "Phase-coupling only": IDX_PHASE,
    "Without cross-correlation": slice(110, N_FEATURES),
    "Without beat alignment": np.r_[0:110, 134:N_FEATURES],
    "Without cross-spectral": np.r_[0:134, 162:N_FEATURES],
    "Phase plus summary (ours)": IDX_FULL,
}


def run_descriptor_ablation(splits, artifacts) -> list[dict[str, Any]]:
    tr, va, te = (splits[sp] for sp in SPLIT_NAMES)
    rows = []
    for (name, features), n_features in zip(ABLATION_FEATURES.items(), (24, 22, 28, 110, 162, 74, 160, 156, 184)):
        log(f"AIST++ descriptor ablation: {name}")
        assert tr.X[:, features].shape[1] == n_features
        reused = {"Summary-only": "Summary-only HistGB", "Phase plus summary (ours)": OUR_METHOD}
        if name in reused:
            va_p = artifacts["val_probs"][reused[name]]
            te_p = artifacts["test_probs"][reused[name]]
        else:
            models = fit_shallow_models(tr, features)
            va_p = [model.predict_proba(va.X[:, features])[:, 1] for model in models]
            te_p = [model.predict_proba(te.X[:, features])[:, 1] for model in models]
        row = {"feature_group": name, "n_features": n_features}
        for label, data, prob in (("val", va, va_p), ("test", te, te_p)):
            singles = aggregate_seed_metrics([evaluate_predictions(data.y, data.corr, p) for p in prob])
            ensemble = evaluate_predictions(data.y, data.corr, np.mean(prob, axis=0))
            for key in ("auroc", "coupling_auroc_macro", "coupling_auroc_pooled", "shift_auroc_pooled",
                        "bacc", "brier", *(f"auroc_{ck}" for ck in CORRUPTION_KEYS)):
                row[f"{label}_{key}_mean"] = singles[f"{key}_mean"]
                row[f"{label}_{key}_sd"] = singles[f"{key}_sd"]
                row[f"{label}_{key}_ens"] = ensemble[key]
        rows.append(row)
    assert len(rows) == 9
    return rows


def calibration_bootstrap(
    y: np.ndarray, clusters: np.ndarray, probabilities: dict[str, np.ndarray], seed: int,
) -> dict[str, Any]:
    ids, counts = cluster_counts(clusters, seed)
    n_clusters = counts.shape[1]
    ece, brier = {}, {}
    for name, p in probabilities.items():
        residual = y - p
        squared = np.bincount(ids, weights=residual ** 2, minlength=n_clusters)
        by_cluster = np.bincount(ids, minlength=n_clusters)
        n_draw = counts @ by_cluster
        brier[name] = (float(np.mean(residual ** 2)), (counts @ squared) / n_draw)
        if name != "base_rate":
            edges = np.linspace(0.0, 1.0, 11)
            bin_id = np.searchsorted(edges[1:-1], p, side="right")
            grouped = np.bincount(10 * ids + bin_id, weights=residual, minlength=10 * n_clusters)
            grouped = grouped.reshape(n_clusters, 10)
            ece[name] = (
                compute_ece(y, p)[0],
                np.abs(counts @ grouped).sum(axis=1) / n_draw,
            )
    out = {"n_boot": len(counts), "n_clusters": n_clusters}
    comparisons = (("raw", "adj"), ("raw", "platt_adj"), ("adj", "platt_adj"),
                   ("base_rate", "adj"), ("base_rate", "platt_adj"))
    for first, second in comparisons:
        a, ad = brier[first]
        b, bd = brier[second]
        delta = {"brier": ci_summary(a - b, ad - bd)}
        if first in ece:
            a, ad = ece[first]
            b, bd = ece[second]
            delta["ece"] = ci_summary(a - b, ad - bd)
        out[f"{first}_vs_{second}"] = delta
    return out


def run_calibration(va, te, artifacts) -> dict[str, Any]:
    p_va = np.mean(artifacts["val_probs"][OUR_METHOD], axis=0)
    p_raw = np.mean(artifacts["test_probs"][OUR_METHOD], axis=0)
    pi_test = float(te.y.mean())

    def logit_column(p):
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    platt = LogisticRegression(class_weight="balanced", C=1e6, max_iter=500)
    platt.fit(logit_column(p_va), va.y)
    p_platt_bal = platt.predict_proba(logit_column(p_raw))[:, 1]
    p = {"raw": p_raw, "adj": prior_odds_adjust(p_raw, 0.5, pi_test),
         "platt_adj": prior_odds_adjust(p_platt_bal, 0.5, pi_test)}
    result = {
        "pi_test": pi_test, "pi_train_balanced": 0.5, "platt_slope_a": float(platt.coef_[0, 0]),
        "platt_intercept_b": float(platt.intercept_[0]), "base_rate_brier": float(pi_test * (1.0 - pi_test)),
    }
    reliability = {}
    for name, prediction in p.items():
        result[f"{name}_auroc"] = float(roc_auc_score(te.y, prediction))
        result[f"{name}_brier"] = float(np.mean((prediction - te.y) ** 2))
        result[f"{name}_ece"], reliability[name] = compute_ece(te.y, prediction)
    result["bins"] = []
    for i, raw in enumerate(reliability["raw"]):
        row = {k: raw[k] for k in ("bin_index", "bin_lower", "bin_upper")}
        for name, bins in reliability.items():
            for key in ("count", "mean_pred", "empirical_pos_rate", "abs_gap"):
                row[f"{name}_{key}"] = bins[i][key]
        result["bins"].append(row)
    probabilities = {**p, "base_rate": np.full(len(te.y), pi_test)}
    for i, (name, clusters) in enumerate((("sequence", te.seq_id), ("track", te.music_id))):
        result[f"bootstrap_{name}_clustered"] = calibration_bootstrap(te.y, clusters, probabilities, 23456 + i)
    return result


def smoothing_shift_audit(clean: np.ndarray, smoothed: np.ndarray) -> dict[str, float]:
    audit = {}
    for name, idx in (("e_t", 162), ("v_m", 164), ("a_mag", 165), ("hf_roughness", 171)):
        c, s = clean[:, idx], smoothed[:, idx]
        audit[f"clean_{name}_mean"] = float(c.mean())
        audit[f"smoothed_{name}_mean"] = float(s.mean())
        audit[f"clean_{name}_sd"] = float(c.std())
        audit[f"smoothed_{name}_sd"] = float(s.std())
        audit[f"{name}_rel_change_pct"] = float(100.0 * (s.mean() - c.mean()) / (c.mean() + 1e-8))
    return audit


def run_motion_stress(tr, te, artifacts, mu_m, sd_m):
    rng = np.random.default_rng(20260404)
    rows = []
    models = artifacts["models"][OUR_METHOD]

    def record(condition, probabilities):
        metrics = [evaluate_predictions(te.y, te.corr, p) for p in probabilities]
        ensemble = evaluate_predictions(te.y, te.corr, np.mean(probabilities, axis=0))
        rows.append({"condition": condition, **aggregate_seed_metrics(metrics),
                     **{f"{key}_ens": value for key, value in ensemble.items()}})

    record("Clean motion", artifacts["test_probs"][OUR_METHOD])
    for mode in ("Feature jitter", "Feature dropout", "Temporal smoothing"):
        modified = apply_motion_stress(te.M_raw, mu_m, sd_m, mode, rng, nonneg_cols=34)
        x_modified, _, _ = extract_descriptors_batch(modified, te.A_raw, "aist")
        record(mode, [model.predict_proba(x_modified)[:, 1] for model in models])
    x_test_smooth = x_modified
    audit = smoothing_shift_audit(te.X, x_test_smooth)
    del modified

    m_train_smooth = apply_motion_stress(tr.M_raw, mu_m, sd_m, "Temporal smoothing", rng)
    x_train_smooth, _, _ = extract_descriptors_batch(m_train_smooth, tr.A_raw, "aist")
    del m_train_smooth
    matched = []
    for seed in SEEDS:
        sub = balanced_subsample_indices(tr.y, tr.corr, seed)
        matched.append(fit_histgb(x_train_smooth[sub], tr.y[sub], seed))
    for name, features in (("smoothed test", x_test_smooth), ("clean test", te.X)):
        record(f"Smoothing-matched training ({name})", [model.predict_proba(features)[:, 1] for model in matched])
    return rows, audit


def run_e4(splits, artifacts, stats) -> dict[str, Any]:
    log("Running E4 descriptor ablation, calibration and motion stress")
    tr, va, te = (splits[sp] for sp in SPLIT_NAMES)
    ablation = run_descriptor_ablation(splits, artifacts)
    calibration = run_calibration(va, te, artifacts)
    motion_stress, audit = run_motion_stress(tr, te, artifacts, *stats[:2])
    return {"ablation": ablation, "calibration": calibration,
            "motion_stress": motion_stress, "smoothing_physical_shift": audit}


# ---------------------------------------------------------------------------
# E6: CPU latency measured from common raw input
# ---------------------------------------------------------------------------
def _serialized_size_mb(obj: Any) -> float:
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)) / 1_000_000.0


def _histgb_node_count(clf: HistGradientBoostingClassifier) -> int:
    return int(sum(len(tree.nodes) for stage in clf._predictors for tree in stage))


def _row(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(1, -1)


def run_e6(test, artifacts, stats) -> dict[str, Any]:
    log("Running E6 CPU latency on one raw clip per test track")
    rng = np.random.default_rng(20260601)
    tracks = np.unique(test.music_id)
    assert len(tracks) == 20 and {tid[-1] for tid in tracks} == {"1", "4"}
    kinds = ("aligned_positive", *CORRUPTION_KEYS)
    clip_indices = [
        int(rng.choice(np.flatnonzero((test.music_id == tid) & (test.corr == kinds[i % len(kinds)]))))
        for i, tid in enumerate(tracks)
    ]
    clips = [(test.M_raw[i], test.A_raw[i]) for i in clip_indices]
    for motion, audio in clips:
        assert motion.shape == (150, 36) and audio.shape == (150, 14)
        assert motion.dtype == audio.dtype == np.float32
        full, bas, vrx = extract_descriptor_single(motion, audio, "aist")
        assert abs(extract_bas_only(motion, audio) - bas) < 1e-5
        assert abs(extract_vrx_only(motion, audio) - vrx) < 1e-5
        assert np.max(np.abs(extract_motion_summary_only(motion) - full[IDX_SUM_M])) < 1e-5
        assert np.max(np.abs(extract_audio_summary_only(audio) - full[IDX_SUM_A])) < 1e-5
        assert np.max(np.abs(extract_summary_fast(motion, audio, "aist") - full[IDX_SUM])) < 1e-5

    def prep_neural(m, a):
        mu_m, sd_m, mu_a, sd_a = stats
        return torch.from_numpy(((m - mu_m) / sd_m)[None]), torch.from_numpy(((a - mu_a) / sd_a)[None])

    def prep_full(m, a):
        return _row(extract_descriptor_single(m, a, "aist")[0])

    prep_by_method = {
        "Beat Align Score": lambda m, a: _row(extract_bas_only(m, a)),
        "Visual-rhythm xcorr": lambda m, a: _row(extract_vrx_only(m, a)),
        "Motion-only summary HistGB": lambda m, a: _row(extract_motion_summary_only(m)),
        "Audio-only summary HistGB": lambda m, a: _row(extract_audio_summary_only(a)),
        "Summary-only HistGB": lambda m, a: _row(extract_summary_fast(m, a, "aist")),
        "Phase-coupling LR": prep_full, OUR_METHOD: prep_full, OUR_ENSEMBLE: prep_full,
        **{name: prep_neural for name in NEURAL_METHODS},
    }
    # Keep the breakdown clocks outside the direct end-to-end samples.
    def timing(prep, predict):
        for m, a in clips:
            predict(prep(m, a))
        total, prep_times, infer_times = [], [], []
        for _ in range(10):
            for m, a in clips:
                start = time.perf_counter_ns()
                predict(prep(m, a))
                total.append((time.perf_counter_ns() - start) / 1e6)
        prepared_clips = []
        for _ in range(10):
            for m, a in clips:
                start = time.perf_counter_ns()
                inputs = prep(m, a)
                prep_times.append((time.perf_counter_ns() - start) / 1e6)
                prepared_clips.append(inputs)
        for inputs in prepared_clips:
            start = time.perf_counter_ns()
            predict(inputs)
            infer_times.append((time.perf_counter_ns() - start) / 1e6)
        assert len(total) == 200
        return {
            "total_cpu_ms_median": float(np.median(total)),
            "total_cpu_ms_iqr": float(np.percentile(total, 75) - np.percentile(total, 25)),
            "feature_prep_ms_median": float(np.median(prep_times)),
            "model_infer_ms_median": float(np.median(infer_times)),
        }

    saved = artifacts["models"]
    rows = []
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            for name in METHOD_ORDER:
                unit = "weights"
                family = "shallow"
                obj = saved[OUR_METHOD] if name == OUR_ENSEMBLE else saved[name][0]
                if name in NEURAL_METHODS:
                    model = obj.cpu().eval()

                    @torch.no_grad()
                    def predict(inputs):
                        logits, _ = model(*inputs)
                        return torch.sigmoid(logits)

                    count = sum(param.numel() for param in model.parameters())
                    obj = model.state_dict()
                    family = "neural"
                elif name == "Phase-coupling LR":
                    scaler, clf = obj
                    predict = lambda x: clf.predict_proba(scaler.transform(x))[:, 1]
                    count = clf.coef_.size + clf.intercept_.size
                elif name in SCALAR_ATTRS:
                    predict = lambda x: obj.predict_proba(x)[:, 1]
                    count = obj.coef_.size + obj.intercept_.size
                elif name == OUR_ENSEMBLE:
                    predict = lambda x: np.mean([model.predict_proba(x)[:, 1] for model in obj], axis=0)
                    count = sum(_histgb_node_count(model) for model in obj)
                    unit = "tree_nodes"
                else:
                    predict = lambda x: obj.predict_proba(x)[:, 1]
                    count = _histgb_node_count(obj)
                    unit = "tree_nodes"
                rows.append({
                    "method": name, "family": family, **timing(prep_by_method[name], predict),
                    "size_mb": _serialized_size_mb(obj), "complexity_count": int(count),
                    "complexity_unit": unit,
                })
    finally:
        torch.set_num_threads(prev_threads)
    return {
        "cpu_threads": 1, "batch_size": 1, "n_clips": len(clips), "warmup_calls": len(clips),
        "timed_repeats_per_clip": 10, "timed_calls": 200,
        "clip_selection": [{"track_id": tid, "seq_id": test.seq_id[i], "corruption": test.corr[i], "test_index": i}
                           for tid, i in zip(tracks, clip_indices)],
        "methods": rows,
    }


# ---------------------------------------------------------------------------
# Output and orchestration
# ---------------------------------------------------------------------------
def assert_no_nan_or_null(obj: Any, path: str = "root") -> None:
    if obj is None:
        raise ValueError(f"Found None at {path}")
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
        raise ValueError(f"Found NaN or Inf at {path}: {obj}")
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert_no_nan_or_null(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            assert_no_nan_or_null(value, f"{path}[{i}]")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def canonical_method_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    ens_keys = [
        k for k in result["methods_ensemble"][OUR_METHOD]
        if k not in ("n_seeds", "is_deterministic", "is_ensemble")
    ]
    for name in METHOD_ORDER:
        row = {"method": name, **result["methods"][name]}
        ensemble = result["methods_ensemble"].get(OUR_METHOD if name == OUR_ENSEMBLE else name)
        if ensemble is not None:
            for key in ens_keys:
                row[f"{key}_ens"] = ensemble[key]
        else:
            # Deterministic 1-seed baseline: ensemble equals its single deterministic prediction
            for key in ens_keys:
                row[f"{key}_ens"] = result["methods"][name][f"{key}_mean"]
        rows.append(row)
    return rows


def main() -> None:
    root_default = Path(str(Path(__file__).resolve().parent.parent))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=root_default)
    ap.add_argument("--out-dir", type=Path, default=root_default / "results" / "rhysync_benchmark")
    args = ap.parse_args()
    root, out_dir = args.root.resolve(), args.out_dir.resolve()
    for parent in (out_dir, *out_dir.parents):
        if parent.name in ("rhysync_v2_benchmark", "baseline_submission") or parent.name.startswith("austain_"):
            ap.error(f"Protected output directory: {out_dir}")

    started = time.perf_counter()
    device = get_device()
    log(f"Starting RhySync on {device}; outputs at {out_dir}")
    motion, audio, seq_ids = build_aist_cache(root)
    track_tempo = {tid: estimate_track_beat_period(audio[tid]) for tid in sorted({parse_music_id(s) for s in seq_ids})}
    aist, mu_m, sd_m, mu_a, sd_a, aist_meta = build_aist_splits_track_disjoint(
        motion, audio, seq_ids, track_tempo=track_tempo,
    )
    stats = mu_m, sd_m, mu_a, sd_a
    e1, artifacts = run_12_method_suite(aist, device, "AIST++")
    e1["split_meta"] = aist_meta
    e1["three_fold_cv"] = run_aist_3fold_cv(motion, audio, seq_ids, track_tempo, e1, device)
    e1["cross_correlation_tcn_no_offset_ablation"] = run_no_offset_ablation(aist, artifacts, device)
    shortcut = run_shortcut_audit(motion, audio, seq_ids, aist, stats, artifacts, device)
    aliasing, phase = run_aliasing_sweep(motion, audio, aist, stats, artifacts, track_tempo, device)
    e3 = {"shortcut_2x2": shortcut, "phase_aliasing_sweep": aliasing, "phase_normalized_aliasing": phase}
    e4 = run_e4(aist, artifacts, stats)
    e6 = run_e6(aist["test"], artifacts, stats)
    del aist, artifacts, motion, audio

    log("Building the 140/18/45 split-isolated FineDance benchmark")
    fd_splits, fd_meta = build_finedance_splits(root)
    e5, _ = run_12_method_suite(fd_splits, device, "FineDance")
    e5["split_meta"] = fd_meta

    master = {
        "meta": {
            "seeds": SEEDS, "clip_len_frames": CLIP_LEN, "fps": 30,
            "primary_delta_frames": PRIMARY_DELTA, "sweep_deltas_frames": SWEEP_DELTAS,
            "n_descriptor_features": N_FEATURES, "device": str(device),
            "total_runtime_sec": float(time.perf_counter() - started),
        },
        "E1_aist_main": e1,
        "E2_aist_per_corruption": {"methods": e1["methods"], "methods_ensemble": e1["methods_ensemble"]},
        "E3_aliasing_and_shortcut": e3,
        "E4_ablation_calibration_stress": e4,
        "E5_finedance": e5,
        "E6_efficiency": e6,
    }
    assert_no_nan_or_null(master)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(master, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    aist_rows = canonical_method_rows(e1)
    main_columns = ("auroc", "five_fault_auroc", "coupling_auroc", "shift_auroc", "integrity_auroc",
                    "bacc", "brier", "ece", "aligned_far", "val_thresh", "test_far", "test_bacc", "test_det")
    csv_files = {
        "e1_aist_main.csv": [
            {k: v for k, v in row.items() if k in ("method", "n_seeds", "is_ensemble", "is_deterministic")
             or (k.startswith(main_columns) and not k.startswith(tuple(f"auroc_{ck}" for ck in CORRUPTION_KEYS)))}
            for row in aist_rows
        ],
        "e2_aist_per_corruption.csv": aist_rows,
        "e3_aliasing_sweep.csv": aliasing,
        "e3_phase_normalized_aliasing.csv": phase,
        "e3_shortcut_2x2.csv": shortcut,
        "e4_ablation.csv": e4["ablation"],
        "calibration_bins.csv": e4["calibration"]["bins"],
        "e4_motion_stress.csv": e4["motion_stress"],
        "e5_finedance.csv": canonical_method_rows(e5),
        "e6_efficiency.csv": e6["methods"],
    }
    for filename, rows in csv_files.items():
        write_csv(out_dir / filename, rows)
    log(f"Wrote {len(csv_files) + 1} benchmark outputs to {out_dir}")


if __name__ == "__main__":
    main()
