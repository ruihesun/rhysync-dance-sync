#!/usr/bin/env python3
"""RhySync comprehensive supplementary experiments (Suites 1-4 + Fig. 2 signal trace export).

Imports run_rhysync_benchmark directly so all splits, descriptors, neural baselines,
and paired track-clustered bootstrap helpers remain 100% consistent with v3/v3b.

Suites:
  1. Convergence & 3-fold fairness closure:
     - AIST++ 3-fold CV for Cross-correlation TCN & Hybrid Phase-TCN with uniform
       CosineAnnealingLR + patience=15, max_epochs=100 (eliminating fold-1 early-stop issue).
     - FineDance (140/18/45) neural convergence with max_epochs=150, patience=18, cosine LR
       (eliminating 60-epoch truncation on pooled models) + Hybrid Phase-TCN & Late-Fusion.
  2. Pure phase decoupling & Matched-FAR operating points:
     - Exact test-FAR-matched detection recall (@5% FAR, @10% FAR) and partial AUROC@0.10
       for all 12 baselines + Hybrid Phase-TCN + Late-Fusion on AIST++ fold 0 & FineDance.
     - Tempo-matched distinct-track Wrong-music swaps WITH 20-track paired cluster CIs.
     - Within-genre time-stretched ISO-TEMPO (0 BPM gap) Wrong-music control (both test-only
       and iso-tempo-trained) with 20-track paired cluster CIs.
  3. Window-length sensitivity & Hybrid fusion competitiveness:
     - Paired window-length sweep on AIST++ common 568 sequences (all 60 tracks, L=3s,5s,8s;
       plus L=5s vs 10s on common 209 sequences) AND FineDance all 203 sequences (L=3s,5s,8s,10s,15s),
       measuring 5-fault AUROC, coupling AUROC, and beat-phase aliasing (phi=0.5 vs phi=1.0).
     - Competitive Hybrid models (Hybrid Phase-TCN, Phase-MLP, Late-Fusion HistGB+TCN)
       evaluated on AIST++ (primary + 3-fold CV + motion stress) and FineDance, plus single-thread
       CPU latency & serialized size.
  4. Zero-shot cross-corpus generalization (AIST++ <-> FineDance):
     - Explicit 162-dim phase-coupling HistGB / LR & 184-dim HistGB vs canonical 4x3 physical
       Cross-correlation TCN (source-standardized and clip-standardized) vs raw 36x14 TCN
       vs training-free BAS & Visual-rhythm xcorr.
  5. Real AIST++ test-split signal trace export for Fig. 2 (aligned vs half-beat vs integer-beat).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import filtfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_rhysync_benchmark as v3  # noqa: E402

OUT_DIR = ROOT / "results" / "rhysync_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Matched-FAR & Partial AUROC Metrics
# ---------------------------------------------------------------------------
def compute_matched_far_metrics(
    y: np.ndarray, corr: np.ndarray, prob: np.ndarray
) -> dict[str, float]:
    """Compute exact test-FAR-matched detection recall (@5%, @10% FAR) and pAUROC@0.10."""
    p = np.asarray(prob, dtype=np.float64)
    pos_mask = y == 1
    out: dict[str, float] = {}
    subsets = {
        "all": np.ones(len(y), dtype=bool),
        "coupling": pos_mask | np.isin(corr, v3.COUPLING_KEYS),
        "shift": pos_mask | np.isin(corr, v3.SHIFT_KEYS),
        "wrong_music": pos_mask | (corr == "wrong_music"),
    }
    for name, mask in subsets.items():
        # Fault detection: positive = desync (1 - y), score = -p (lower sync prob = higher fault score)
        z = (1 - y[mask]).astype(np.int64)
        s = -p[mask]
        fpr, tpr, _ = roc_curve(z, s)
        det05 = float(np.interp(0.05, fpr, tpr))
        det10 = float(np.interp(0.10, fpr, tpr))
        # Standardized McClish pAUROC@0.10 in [0.5, 1.0]
        pauc_std = float(roc_auc_score(z, s, max_fpr=0.10))
        # Raw normalized area in [0, 1] over FPR in [0, 0.10]
        grid = np.linspace(0.0, 0.10, 201)
        pauc_raw = float(np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.10)
        out[f"det_at_far05_{name}"] = det05
        out[f"det_at_far10_{name}"] = det10
        out[f"pauroc10_std_{name}"] = pauc_std
        out[f"pauroc10_raw_{name}"] = pauc_raw
    return out


def paired_cluster_custom(
    test: v3.SplitData,
    clusters: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    subset_faults: tuple[str, ...],
    seed: int = 9401,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for AUROC and det@10%FAR difference (A - B)."""
    keep = (test.y == 1) | np.isin(test.corr, subset_faults)
    y = test.y[keep]
    pa = np.asarray(prob_a, dtype=np.float64)[keep]
    pb = np.asarray(prob_b, dtype=np.float64)[keep]
    cids = clusters[keep]
    uniq = np.unique(cids)
    by_c = {c: np.flatnonzero(cids == c) for c in uniq}

    def calc(yy, p1, p2):
        auc1 = float(roc_auc_score(yy, p1))
        auc2 = float(roc_auc_score(yy, p2))
        f1, t1, _ = roc_curve(1 - yy, -p1)
        f2, t2, _ = roc_curve(1 - yy, -p2)
        d1 = float(np.interp(0.10, f1, t1))
        d2 = float(np.interp(0.10, f2, t2))
        return auc1, auc2, auc1 - auc2, d1, d2, d1 - d2

    a1, a2, da_obs, d1, d2, dd_obs = calc(y, pa, pb)
    rng = np.random.default_rng(seed)
    da_draws = np.empty(n_boot, dtype=np.float64)
    dd_draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_c[c] for c in picked])
        _, _, da_draws[b], _, _, dd_draws[b] = calc(y[idx], pa[idx], pb[idx])
    return {
        "n_clusters": int(len(uniq)),
        "auroc_a": a1,
        "auroc_b": a2,
        "auroc_diff": da_obs,
        "auroc_ci95": [float(np.percentile(da_draws, 2.5)), float(np.percentile(da_draws, 97.5))],
        "det10_a": d1,
        "det10_b": d2,
        "det10_diff": dd_obs,
        "det10_ci95": [float(np.percentile(dd_draws, 2.5)), float(np.percentile(dd_draws, 97.5))],
    }


# ---------------------------------------------------------------------------
# New Architectures: Hybrid Phase-TCN, Phase-MLP, Canonical Cross-Corpus TCN
# ---------------------------------------------------------------------------
class HybridPhaseTCN(nn.Module):
    """Cross-correlation TCN fused with standardized explicit physical phase descriptors."""

    def __init__(
        self, d_m: int = 36, d_a: int = 14, d_x: int = 184, ch: int = 64, max_lag: int = 12
    ):
        super().__init__()
        self.max_lag = max_lag
        self.m_enc = v3.TCNEncoder(d_m, ch)
        self.a_enc = v3.TCNEncoder(d_a, ch)
        self.m_proj = nn.Conv1d(ch, ch, kernel_size=1)
        self.a_proj = nn.Conv1d(ch, ch, kernel_size=1)
        self.desc_branch = nn.Sequential(
            nn.Linear(d_x, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        n_lags = 2 * max_lag + 1
        self.cls_head = nn.Sequential(
            nn.Linear(n_lags + 2 + 4 * ch + 64, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )
        self.offset_head = nn.Sequential(
            nn.Linear(n_lags, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, m: torch.Tensor, a: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        z_desc = self.desc_branch(x)
        pooled = torch.cat(
            [
                c_prof,
                sim0.mean(dim=1, keepdim=True),
                sim0.std(dim=1, keepdim=True),
                hm.mean(dim=2),
                hm.std(dim=2),
                ha.mean(dim=2),
                ha.std(dim=2),
                z_desc,
            ],
            dim=1,
        )
        logit = self.cls_head(pooled).squeeze(-1)
        off_pred = self.offset_head(c_prof).squeeze(-1)
        return logit, off_pred


class PhaseMLP(nn.Module):
    """Compact MLP on explicit 184-dim phase-coupling descriptors."""

    def __init__(self, d_x: int = 184):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_x, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def extract_canonical_4x3(
    M_raw: np.ndarray, A_raw: np.ndarray, dataset: str, flux_arr: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Extract schema-aligned 4-ch motion [e_t, a_mag, hip_vy, hip_ay] & 3-ch audio [onset, beat, flux]."""
    if dataset == "aist":
        e_t = M_raw[:, :, :17].mean(axis=2)
        a_mag = M_raw[:, :, 17:34].mean(axis=2)
        mel = A_raw[:, :, 2:14]
        flux = np.maximum(0.0, np.diff(mel, axis=1, prepend=mel[:, :1, :])).mean(axis=2)
    else:
        e_t = M_raw[:, :, :16].mean(axis=2)
        a_mag = M_raw[:, :, 17:33].mean(axis=2)
        if flux_arr is not None:
            flux = flux_arr
        else:
            mf = A_raw[:, :, 5:14]
            flux = np.maximum(0.0, np.diff(mf, axis=1, prepend=mf[:, :1, :])).mean(axis=2)
    hip_vy = M_raw[:, :, 34]
    hip_ay = M_raw[:, :, 35]
    M4 = np.stack([e_t, a_mag, hip_vy, hip_ay], axis=2).astype(np.float32)
    A3 = np.stack([A_raw[:, :, 0], A_raw[:, :, 1], flux], axis=2).astype(np.float32)
    return M4, A3


def clip_zscore(arr: np.ndarray) -> np.ndarray:
    mu = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((arr - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------------------
# Unified Cosine-Annealed Trainer
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_hybrid(
    model: HybridPhaseTCN,
    M_std: np.ndarray,
    A_std: np.ndarray,
    X_std: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(M_std)
    probs = np.empty(n, dtype=np.float32)
    offs = np.empty(n, dtype=np.float32)
    for i in range(0, n, batch_size):
        mb = torch.from_numpy(M_std[i : i + batch_size]).to(device)
        ab = torch.from_numpy(A_std[i : i + batch_size]).to(device)
        xb = torch.from_numpy(X_std[i : i + batch_size]).to(device)
        logit, off = model(mb, ab, xb)
        probs[i : i + batch_size] = torch.sigmoid(logit).cpu().numpy()
        offs[i : i + batch_size] = off.cpu().numpy()
    return probs, offs


def train_neural_cosine(
    model_name: str,
    tr: v3.SplitData,
    va: v3.SplitData,
    te: v3.SplitData,
    seed: int,
    device: torch.device,
    *,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 128,
    max_epochs: int = 100,
    patience: int = 15,
    max_lag: int = 12,
    use_custom_arrays: tuple[np.ndarray, ...] | None = None,
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    """Train standard neural comparators or HybridPhaseTCN with CosineAnnealingLR."""
    started = time.perf_counter()
    v3.set_seed(seed)
    run_dev = torch.device("cpu") if (model_name == "Dual-branch GRU" and device.type == "mps") else device

    if use_custom_arrays is not None:
        M_tr_np, A_tr_np, M_va_np, A_va_np, M_te_np, A_te_np = use_custom_arrays
    else:
        M_tr_np, A_tr_np = tr.M_std, tr.A_std
        M_va_np, A_va_np = va.M_std, va.A_std
        M_te_np, A_te_np = te.M_std, te.A_std

    is_hybrid = model_name == "Hybrid Phase-TCN"
    scaler = None
    if is_hybrid:
        scaler = StandardScaler()
        X_tr_np = np.clip(scaler.fit_transform(tr.X), -10.0, 10.0).astype(np.float32)
        X_va_np = np.clip(scaler.transform(va.X), -10.0, 10.0).astype(np.float32)
        X_te_np = np.clip(scaler.transform(te.X), -10.0, 10.0).astype(np.float32)
        model: nn.Module = HybridPhaseTCN(M_tr_np.shape[2], A_tr_np.shape[2], X_tr_np.shape[1], ch=64, max_lag=max_lag).to(run_dev)
    elif model_name == "Cross-correlation TCN":
        model = v3.CrossCorrelationTCN(M_tr_np.shape[2], A_tr_np.shape[2], ch=64, max_lag=max_lag, use_offset_head=True).to(run_dev)
    else:
        model = v3.make_neural_model(model_name, M_tr_np.shape[2], A_tr_np.shape[2]).to(run_dev)

    v3.set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    pos_weight = torch.tensor([5.0], dtype=torch.float32, device=run_dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    m_tr = torch.from_numpy(M_tr_np).to(run_dev)
    a_tr = torch.from_numpy(A_tr_np).to(run_dev)
    x_tr = torch.from_numpy(X_tr_np).to(run_dev) if is_hybrid else None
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
            opt.zero_grad(set_to_none=True)
            if is_hybrid:
                logit, off_pred = model(m_tr[idx], a_tr[idx], x_tr[idx])
            else:
                logit, off_pred = model(m_tr[idx], a_tr[idx])
            loss = bce(logit, y_tr[idx])
            if off_pred is not None:
                ovb = ov_tr[idx]
                ov_sum = ovb.sum()
                if ov_sum > 0:
                    off_loss = (F.smooth_l1_loss(off_pred, off_tr[idx], reduction="none") * ovb).sum() / (ov_sum + 1e-6)
                    loss = loss + 0.5 * off_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if is_hybrid:
            p_va, _ = predict_hybrid(model, M_va_np, A_va_np, X_va_np, run_dev)
        else:
            p_va, _ = v3.predict_neural(model, M_va_np, A_va_np, run_dev)
        val_auc = float(roc_auc_score(va.y, p_va))
        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = ep
            best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(run_dev)
    if is_hybrid:
        p_va, _ = predict_hybrid(model, M_va_np, A_va_np, X_va_np, run_dev)
        p_te, te_off = predict_hybrid(model, M_te_np, A_te_np, X_te_np, run_dev)
        model._desc_scaler = scaler  # attach for downstream evaluation/timing
    else:
        p_va, _ = v3.predict_neural(model, M_va_np, A_va_np, run_dev)
        p_te, te_off = v3.predict_neural(model, M_te_np, A_te_np, run_dev)
    info = {
        "seed": seed,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(ep),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "hit_epoch_cap": bool(ep == max_epochs and no_imp < patience),
        "best_val_auroc": float(best_val_auc),
        "train_sec": float(time.perf_counter() - started),
    }
    if te_off is not None and te.offset_valid.sum() > 0:
        mask = te.offset_valid > 0.5
        info["test_offset_mae_frames"] = float(np.mean(np.abs(te_off[mask] * 15.0 - te.offset[mask])))
    return model.cpu(), p_va, p_te, info


def fit_phase_mlp(
    tr: v3.SplitData, va: v3.SplitData, te: v3.SplitData, seed: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    v3.set_seed(seed)
    sc = StandardScaler()
    X_tr = np.clip(sc.fit_transform(tr.X), -10.0, 10.0).astype(np.float32)
    X_va = np.clip(sc.transform(va.X), -10.0, 10.0).astype(np.float32)
    X_te = np.clip(sc.transform(te.X), -10.0, 10.0).astype(np.float32)
    model = PhaseMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))
    xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(tr.y.astype(np.float32)).to(device)
    xv = torch.from_numpy(X_va).to(device)
    xte = torch.from_numpy(X_te).to(device)
    best_auc, best_st, best_ep, no_imp = -1.0, None, 0, 0
    for ep in range(1, 81):
        model.train()
        perm = torch.randperm(len(yt), device=device)
        for i in range(0, len(yt), 128):
            idx = perm[i : i + 128]
            opt.zero_grad(set_to_none=True)
            loss = bce(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xv)).cpu().numpy()
        auc = float(roc_auc_score(va.y, pv))
        if auc > best_auc + 1e-4:
            best_auc, best_ep, no_imp = auc, ep, 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 12:
                break
    assert best_st is not None
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(xv)).cpu().numpy()
        pt = torch.sigmoid(model(xte)).cpu().numpy()
    return pv, pt, {"seed": seed, "best_epoch": best_ep, "best_val_auroc": best_auc}


def fit_late_fusion(
    va_y: np.ndarray, p_va_h: np.ndarray, p_va_t: np.ndarray, p_te_h: np.ndarray, p_te_t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Validation-fitted 2-logit stacking of Phase-coupling HistGB + Cross-correlation TCN."""
    def to_logit(p):
        pc = np.clip(p.astype(np.float64), 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc))

    Z_va = np.column_stack([to_logit(p_va_h), to_logit(p_va_t)])
    Z_te = np.column_stack([to_logit(p_te_h), to_logit(p_te_t)])
    meta = LogisticRegression(class_weight="balanced", C=1.0, max_iter=500)
    meta.fit(Z_va, va_y)
    return (
        meta.predict_proba(Z_va)[:, 1],
        meta.predict_proba(Z_te)[:, 1],
        {
            "w_histgb": float(meta.coef_[0, 0]),
            "w_tcn": float(meta.coef_[0, 1]),
            "intercept": float(meta.intercept_[0]),
        },
    )


# ---------------------------------------------------------------------------
# Iso-Tempo Within-Genre Wrong-Music Resampling (0 BPM Gap Control)
# ---------------------------------------------------------------------------
def stretch_clip_to_host_tempo(
    donor_audio: np.ndarray,
    p_donor: float,
    p_host: float,
    rng: np.random.Generator,
    clip_len: int = v3.CLIP_LEN,
) -> np.ndarray:
    """Time-stretch a continuous donor audio window so its beat period matches p_host."""
    # To match host beat period p_host, clip_len output frames = (clip_len / p_host) beats
    # = (clip_len / p_host) * p_donor source frames of the donor.
    L_src = int(round(clip_len * (p_donor / p_host)))
    L_src = max(60, min(len(donor_audio) - 1, L_src))
    lo = min(20, max(0, (len(donor_audio) - L_src) // 4))
    hi = max(lo, len(donor_audio) - L_src - lo)
    st = int(rng.integers(lo, hi + 1)) if hi > lo else 0
    src = donor_audio[st : st + L_src]
    grid = np.linspace(0.0, L_src - 1.0, clip_len, dtype=np.float32)
    i0 = np.floor(grid).astype(np.int32)
    i1 = np.minimum(i0 + 1, L_src - 1)
    frac = (grid - i0)[:, None]
    return ((1.0 - frac) * src[i0] + frac * src[i1]).astype(np.float32)


def make_iso_tempo_split(
    base: v3.SplitData,
    audio_by_track: dict[str, np.ndarray],
    tempo: dict[str, dict[str, float]],
    stats: tuple[np.ndarray, ...],
    seed: int,
) -> tuple[v3.SplitData, dict[str, Any]]:
    """Replace every wrong_music clip with a time-stretched copy of its SAME within-genre donor at 0 BPM gap."""
    mu_m, sd_m, mu_a, sd_a = stats
    M_raw = base.M_raw.copy()
    A_raw = base.A_raw.copy()
    rng = np.random.default_rng(seed)
    wm_idx = np.where(base.corr == "wrong_music")[0]
    bpm_diffs_before = []
    bpm_diffs_after_est = []
    for idx in wm_idx:
        host = str(base.music_id[idx])
        donor = str(base.donor_music_id[idx])
        p_h = tempo[host]["beat_period_frames"]
        p_d = tempo[donor]["beat_period_frames"]
        bpm_diffs_before.append(abs(tempo[host]["bpm"] - tempo[donor]["bpm"]))
        stretched = stretch_clip_to_host_tempo(audio_by_track[donor], p_d, p_h, rng)
        A_raw[idx] = stretched
        # Empirically verify stretched clip's beat period matches host
        bt_bp = filtfilt(v3._BP_B, v3._BP_A, stretched[:, 1].astype(np.float64)).astype(np.float32)
        p_est = float(v3._est_beat_period(bt_bp))
        bpm_diffs_after_est.append(abs(1800.0 / p_est - tempo[host]["bpm"]))

    X, bas, vrx = v3.extract_descriptors_batch(M_raw, A_raw, "aist")
    out = v3.SplitData(
        M_raw=M_raw,
        A_raw=A_raw,
        flux=None,
        y=base.y.copy(),
        corr=base.corr.copy(),
        seq_id=base.seq_id.copy(),
        music_id=base.music_id.copy(),
        donor_music_id=base.donor_music_id.copy(),
        offset=base.offset.copy(),
        offset_valid=base.offset_valid.copy(),
        X=X,
        bas=bas,
        vrx=vrx,
        M_std=((M_raw - mu_m) / sd_m).astype(np.float32),
        A_std=((A_raw - mu_a) / sd_a).astype(np.float32),
    )
    meta = {
        "n_wm_clips": int(len(wm_idx)),
        "mean_abs_bpm_diff_before": float(np.mean(bpm_diffs_before)),
        "nominal_bpm_diff_after": 0.0,
        "empirical_5s_est_bpm_diff_after": float(np.mean(bpm_diffs_after_est)),
        "same_genre_rate": 1.0,
    }
    return out, meta


# ---------------------------------------------------------------------------
# Variable Window-Length Descriptor Extraction (L in {90, 150, 240, 300, 450})
# ---------------------------------------------------------------------------
def _xc_9_varlen(m: np.ndarray, a: np.ndarray, hb: int, max_lag: int = 12) -> list[float]:
    L = len(m)
    r = v3._xcorr_profile(m, a, max_lag=max_lag)
    c0 = float(r[max_lag])
    c_hb = float(0.5 * (r[max_lag - hb] + r[max_lag + hb]))
    c_4 = float(0.5 * (r[max_lag - 4] + r[max_lag + 4]))
    c_8 = float(0.5 * (r[max_lag - 8] + r[max_lag + 8]))
    z0 = (c0 - float(np.mean(r))) / (float(np.std(r)) + 1e-6)
    near = float(np.max(np.abs(r[max_lag - 2 : max_lag + 3])))
    far = float(np.mean(np.abs(np.concatenate([r[:4], r[-4:]]))))
    nmf = near - far

    half = max(30, int(round(0.57 * L)))
    h_lag = min(10, (half - 10) // 2)
    r1 = v3._xcorr_profile(m[:half], a[:half], max_lag=h_lag)
    r2 = v3._xcorr_profile(m[L - half :], a[L - half :], max_lag=h_lag)
    h_corr = float(np.corrcoef(r1, r2)[0, 1]) if (np.std(r1) > 1e-6 and np.std(r2) > 1e-6) else 0.0
    h_agree = float(r1[h_lag] * r2[h_lag])
    h_diff = abs(float(r1[h_lag] - r2[h_lag]))
    return [c0, z0, c0 - c_hb, c0 - c_4, c0 - c_8, nmf, h_corr, h_agree, h_diff]


def _xspec_7_varlen(m: np.ndarray, a: np.ndarray) -> list[float]:
    L = len(m)
    seg = min(75, max(45, L // 2))
    starts = (0, (L - seg) // 2, L - seg)
    hann = np.hanning(seg).astype(np.float32)[None, :]
    ms = np.stack([m[s : s + seg] for s in starts], axis=0)
    as_ = np.stack([a[s : s + seg] for s in starts], axis=0)
    ms = (ms - ms.mean(axis=1, keepdims=True)) * hann
    as_ = (as_ - as_.mean(axis=1, keepdims=True)) * hann
    freqs = np.fft.rfftfreq(seg, d=1.0 / 30.0)
    band = (freqs >= 0.8) & (freqs <= 4.45)
    Xm = np.fft.rfft(ms, axis=1)[:, band]
    Xa = np.fft.rfft(as_, axis=1)[:, band]
    Sxy = np.mean(Xm * np.conj(Xa), axis=0)
    Sxx = np.mean(np.abs(Xm) ** 2, axis=0)
    Syy = np.mean(np.abs(Xa) ** 2, axis=0)
    C = Sxy / (np.sqrt(Sxx * Syy) + 1e-8)
    re = np.real(C)
    ab = np.abs(C)
    real_all = float(np.mean(re))
    abs_all = float(np.mean(ab))
    ratio_all = float(real_all / (abs_all + 1e-6))
    split_b = max(1, len(re) * 4 // 10)
    return [
        real_all, abs_all, ratio_all,
        float(np.mean(re[:split_b])), float(np.mean(ab[:split_b])),
        float(np.mean(re[split_b:])), float(np.max(re)),
    ]


def extract_descriptor_varlen(
    m_raw: np.ndarray, a_raw: np.ndarray, dataset: str, extra_flux: np.ndarray | None = None, max_lag: int = 12
) -> np.ndarray:
    if dataset == "aist":
        e_t = np.mean(m_raw[:, :17], axis=1)
        e_legs = np.mean(m_raw[:, v3.LEGS_IDX], axis=1)
        e_feet = np.mean(m_raw[:, v3.FEET_IDX], axis=1)
        e_hands = np.mean(m_raw[:, v3.HANDS_IDX], axis=1)
        a_mag = np.mean(m_raw[:, 17:34], axis=1)
        hip_vy, hip_ay = m_raw[:, 34], m_raw[:, 35]
        e_sm = gaussian_filter1d(e_t, sigma=1.5)
        k_dec = np.maximum(0.0, -np.gradient(e_sm))
        on, bt, mel = a_raw[:, 0], a_raw[:, 1], a_raw[:, 2:14]
        fl = np.maximum(0.0, np.diff(mel, axis=0, prepend=mel[:1])).mean(axis=1)
        bass = np.maximum(0.0, np.diff(mel[:, :4], axis=0, prepend=mel[:1, :4])).mean(axis=1)
        snare = np.maximum(0.0, np.diff(mel[:, 4:8], axis=0, prepend=mel[:1, 4:8])).mean(axis=1)
        raw_stack = np.stack([e_t, a_mag, hip_vy, hip_ay, e_feet, e_hands, k_dec, e_legs, on, bt, fl, bass, snare], axis=0).astype(np.float64)
        bp = filtfilt(v3._BP_B, v3._BP_A, raw_stack, axis=1).astype(np.float32)
        e_bp, a_bp, hy_bp, ha_bp, ft_bp, hd_bp, dec_bp, lg_bp, on_bp, bt_bp, fl_bp, bs_bp, sn_bp = bp
        xc_pairs = [
            (e_bp, on_bp), (e_bp, bt_bp), (a_bp, on_bp), (a_bp, fl_bp),
            (hy_bp, on_bp), (hy_bp, bt_bp), (ha_bp, on_bp), (ha_bp, bt_bp),
            (ft_bp, bs_bp), (hd_bp, sn_bp), (dec_bp, bt_bp), (lg_bp, bs_bp),
        ]
        xs_pairs = [(e_t, on), (hip_ay, on), (hip_ay, bt), (a_mag, fl)]
    else:
        e_t = np.mean(m_raw[:, :16], axis=1)
        r_spd = m_raw[:, 16]
        e_lower = np.mean(m_raw[:, 12:16], axis=1)
        a_mag = np.mean(m_raw[:, 17:33], axis=1)
        hip_vy, hip_ay = m_raw[:, 34], m_raw[:, 35]
        e_sm = gaussian_filter1d(e_t, sigma=1.5)
        k_dec = np.maximum(0.0, -np.gradient(e_sm))
        on, bt, b0 = a_raw[:, 0], a_raw[:, 1], a_raw[:, 4]
        fl = extra_flux if extra_flux is not None else np.maximum(0.0, np.diff(a_raw[:, 5:14], axis=0, prepend=a_raw[:1, 5:14])).mean(axis=1)
        raw_stack = np.stack([e_t, r_spd, a_mag, hip_vy, hip_ay, k_dec, e_lower, on, bt, fl, b0], axis=0).astype(np.float64)
        bp = filtfilt(v3._BP_B, v3._BP_A, raw_stack, axis=1).astype(np.float32)
        e_bp, rs_bp, a_bp, hy_bp, ha_bp, dec_bp, lw_bp, on_bp, bt_bp, fl_bp, b0_bp = bp
        xc_pairs = [
            (e_bp, on_bp), (e_bp, bt_bp), (rs_bp, on_bp), (rs_bp, bt_bp),
            (a_bp, on_bp), (a_bp, fl_bp), (hy_bp, on_bp), (hy_bp, bt_bp),
            (ha_bp, on_bp), (ha_bp, bt_bp), (dec_bp, bt_bp), (lw_bp, b0_bp),
        ]
        xs_pairs = [(e_t, on), (r_spd, on), (hip_ay, bt), (a_mag, fl)]

    p_aud = v3._est_beat_period(bt_bp)
    p_mot = v3._est_beat_period(ha_bp)
    hb = max(4, min(max_lag, int(round(p_aud / 2.0))))
    xc: list[float] = [float(p_mot) / float(p_aud), abs(p_mot - p_aud) / float(p_aud)]
    for ms, as_ in xc_pairs:
        xc.extend(_xc_9_varlen(ms, as_, hb, max_lag=max_lag))
    bk1 = v3._find_peaks_1d(e_sm, min_dist=5, use_minima=True)
    bk2 = v3._find_peaks_1d(-hip_ay, min_dist=5, use_minima=False)
    bm1 = v3._find_peaks_1d(bt, min_dist=6, use_minima=False)
    bm2 = v3._find_peaks_1d(on, min_dist=6, use_minima=False)
    bas_feats = v3._bas_pair(bk1, bm1) + v3._bas_pair(bk2, bm1) + v3._bas_pair(bk2, bm2)
    xs: list[float] = []
    for ms, as_ in xs_pairs:
        xs.extend(_xspec_7_varlen(ms, as_))
    sm_m = v3._motion_summary(m_raw, e_t, a_mag)
    sm_a = v3._audio_summary(on, bt, fl)
    vec = np.concatenate([np.asarray(xc + bas_feats + xs, dtype=np.float32), sm_m, sm_a])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def build_varlen_split(
    mot_cache: dict[str, np.ndarray],
    aud_cache: dict[str, np.ndarray],
    flux_cache: dict[str, np.ndarray] | None,
    seq_ids: list[str],
    stats: tuple[np.ndarray, ...],
    clip_len: int,
    n_wins: int,
    dataset: str,
    seed: int,
    *,
    delta: int = v3.PRIMARY_DELTA,
    max_lag: int = 12,
) -> v3.SplitData:
    rng = np.random.default_rng(seed)
    mu_m, sd_m, mu_a, sd_a = stats
    if dataset == "aist":
        tracks = sorted({v3.parse_music_id(s) for s in seq_ids})
        paired_digits = {d: pair for pair in v3.AIST_FOLDS[0] for d in pair}
        donors_map = {}
        for tid in tracks:
            sg = [d for d in tracks if d != tid and d[1:3] == tid[1:3]]
            pr = [d for d in sg if d[-1] in paired_digits[tid[-1]]]
            donors_map[tid] = pr or sg
    n = len(seq_ids) * n_wins * 6
    M = np.empty((n, clip_len, 36), dtype=np.float32)
    A = np.empty((n, clip_len, 14), dtype=np.float32)
    F_arr = np.empty((n, clip_len), dtype=np.float32) if flux_cache is not None else None
    y = np.zeros(n, dtype=np.int64)
    corr = np.tile(np.array(["aligned_positive", *v3.CORRUPTION_KEYS], dtype=object), n // 6)
    seq_arr = np.empty(n, dtype=object)
    mid_arr = np.empty(n, dtype=object)
    don_arr = np.empty(n, dtype=object)
    offset = np.zeros(n, dtype=np.float32)
    ov = np.isin(corr, v3.SHIFT_KEYS).astype(np.float32)

    row = 0
    for sid in seq_ids:
        tid = v3.parse_music_id(sid) if dataset == "aist" else sid
        mot, aud = mot_cache[sid], aud_cache[tid]
        flx = flux_cache[sid] if flux_cache is not None else None
        n_min = min(len(mot), len(aud))
        margin = max(32, delta)
        lo, hi = margin, n_min - clip_len - margin
        assert hi >= lo, f"Too short: {sid} len={n_min} clip_len={clip_len}"
        starts = [int(round(x)) for x in np.linspace(lo, hi, n_wins)]
        donors = donors_map[tid] if dataset == "aist" else [s for s in seq_ids if s != sid]
        for st in starts:
            m0, a0 = mot[st : st + clip_len], aud[st : st + clip_len]
            sa, sm = rng.choice([-1, 1], size=2) * delta
            donor = str(rng.choice(donors))
            da = aud_cache[donor]
            d_lo = min(32, max(0, (len(da) - clip_len) // 4))
            d_hi = max(d_lo, len(da) - clip_len - d_lo)
            d_st = int(rng.integers(d_lo, d_hi + 1))

            blk = slice(row, row + 6)
            M[blk] = [m0, m0, mot[st + sm : st + sm + clip_len], m0, m0, v3.corrupt_motion_clip(m0, mu_m, sd_m, rng)]
            A[blk] = [
                a0, aud[st + sa : st + sa + clip_len], a0,
                da[d_st : d_st + clip_len],
                v3.warp_audio_118(aud, st, clip_len, 1.18), a0,
            ]
            if F_arr is not None and flx is not None:
                f0 = flx[st : st + clip_len]
                fd = flux_cache[donor]
                F_arr[blk] = [
                    f0, flx[st + sa : st + sa + clip_len], f0,
                    fd[d_st : d_st + clip_len],
                    v3.warp_1d_118(flx, st, clip_len, 1.18), f0,
                ]
            y[row] = 1
            seq_arr[blk], mid_arr[blk], don_arr[blk] = sid, tid, tid
            don_arr[row + 3] = donor
            offset[row + 1 : row + 3] = (sa, -sm)
            row += 6

    X = np.empty((n, v3.N_FEATURES), dtype=np.float32)
    for i in range(n):
        X[i] = extract_descriptor_varlen(M[i], A[i], dataset, None if F_arr is None else F_arr[i], max_lag=max_lag)
    return v3.SplitData(
        M_raw=M, A_raw=A, flux=F_arr, y=y, corr=corr, seq_id=seq_arr,
        music_id=mid_arr, donor_music_id=don_arr, offset=offset, offset_valid=ov,
        X=X, M_std=((M - mu_m) / sd_m).astype(np.float32), A_std=((A - mu_a) / sd_a).astype(np.float32),
    )


def eval_aliasing_half_vs_full(
    mot_cache: dict[str, np.ndarray],
    aud_cache: dict[str, np.ndarray],
    flux_cache: dict[str, np.ndarray] | None,
    test_ids: list[str],
    tempo: dict[str, dict[str, float]],
    stats: tuple[np.ndarray, ...],
    clip_len: int,
    dataset: str,
    histgb_models: list[Any],
    tcn_models: list[nn.Module],
    device: torch.device,
    max_lag: int = 12,
) -> dict[str, float]:
    """Evaluate exact half-beat (0.5*P_a) vs integer-beat (1.0*P_a) shift AUROC on paired windows."""
    mu_m, sd_m, mu_a, sd_a = stats
    M_pos, A_pos, F_pos = [], [], []
    M_hb, A_hb, F_hb = [], [], []
    M_fb, A_fb, F_fb = [], [], []
    for sid in test_ids:
        tid = v3.parse_music_id(sid) if dataset == "aist" else sid
        mot, aud = mot_cache[sid], aud_cache[tid]
        flx = flux_cache[sid] if flux_cache is not None else None
        p_a = tempo[tid]["beat_period_frames"]
        d_hb = max(4, int(round(0.5 * p_a)))
        d_fb = max(8, int(round(1.0 * p_a)))
        margin = max(32, d_fb + 2)
        n_min = min(len(mot), len(aud))
        lo, hi = margin, n_min - clip_len - margin
        if hi < lo:
            continue
        st = (lo + hi) // 2
        M_pos.append(mot[st : st + clip_len]); A_pos.append(aud[st : st + clip_len])
        M_hb.append(mot[st : st + clip_len]); A_hb.append(aud[st + d_hb : st + d_hb + clip_len])
        M_fb.append(mot[st : st + clip_len]); A_fb.append(aud[st + d_fb : st + d_fb + clip_len])
        if flx is not None:
            F_pos.append(flx[st : st + clip_len])
            F_hb.append(flx[st + d_hb : st + d_hb + clip_len])
            F_fb.append(flx[st + d_fb : st + d_fb + clip_len])

    def score_pair(Mp, Ap, Fp, Mn, An, Fn):
        M_all = np.stack(Mp + Mn, axis=0).astype(np.float32)
        A_all = np.stack(Ap + An, axis=0).astype(np.float32)
        F_all = np.stack(Fp + Fn, axis=0).astype(np.float32) if flux_cache is not None else None
        y = np.r_[np.ones(len(Mp), dtype=np.int64), np.zeros(len(Mn), dtype=np.int64)]
        X = np.stack([extract_descriptor_varlen(M_all[i], A_all[i], dataset, None if F_all is None else F_all[i], max_lag=max_lag) for i in range(len(y))], axis=0)
        p_h = np.mean([m.predict_proba(X)[:, 1] for m in histgb_models], axis=0)
        Ms = ((M_all - mu_m) / sd_m).astype(np.float32)
        As = ((A_all - mu_a) / sd_a).astype(np.float32)
        p_t = np.mean([v3.predict_neural(m.to(device), Ms, As, device)[0] for m in tcn_models], axis=0)
        for m in tcn_models:
            m.cpu()
        return float(roc_auc_score(y, p_h)), float(roc_auc_score(y, p_t))

    h_hb, t_hb = score_pair(M_pos, A_pos, F_pos, M_hb, A_hb, F_hb)
    h_fb, t_fb = score_pair(M_pos, A_pos, F_pos, M_fb, A_fb, F_fb)
    return {
        "n_paired_windows": int(len(M_pos)),
        "histgb_half_beat_auroc": h_hb,
        "histgb_full_beat_auroc": h_fb,
        "histgb_aliasing_drop": h_hb - h_fb,
        "tcn_half_beat_auroc": t_hb,
        "tcn_full_beat_auroc": t_fb,
        "tcn_aliasing_drop": t_hb - t_fb,
    }


# ---------------------------------------------------------------------------
# Single-Thread CPU Timing Helper
# ---------------------------------------------------------------------------
def time_hybrid_cpu(
    model: HybridPhaseTCN, te: v3.SplitData, stats: tuple[np.ndarray, ...]
) -> dict[str, Any]:
    mu_m, sd_m, mu_a, sd_a = stats
    scaler: StandardScaler = model._desc_scaler
    torch.set_num_threads(1)
    model.eval().cpu()
    rng = np.random.default_rng(60061)
    clip_idxs = rng.choice(len(te.y), size=20, replace=False)
    sample_m = [te.M_raw[i] for i in clip_idxs]
    sample_a = [te.A_raw[i] for i in clip_idxs]

    def run_once(m_raw: np.ndarray, a_raw: np.ndarray):
        t0 = time.perf_counter()
        vec, _, _ = v3.extract_descriptor_single(m_raw, a_raw, "aist")
        x_s = np.clip((vec - scaler.mean_) / scaler.scale_, -10.0, 10.0).astype(np.float32)[None, :]
        m_s = ((m_raw - mu_m) / sd_m).astype(np.float32)[None, :, :]
        a_s = ((a_raw - mu_a) / sd_a).astype(np.float32)[None, :, :]
        t1 = time.perf_counter()
        with torch.no_grad():
            _ = model(torch.from_numpy(m_s), torch.from_numpy(a_s), torch.from_numpy(x_s))
        t2 = time.perf_counter()
        return (t2 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    for i in range(20):
        run_once(sample_m[i % 20], sample_a[i % 20])
    totals, preps, infers = [], [], []
    for _ in range(10):
        for i in range(20):
            tot, pr, inf = run_once(sample_m[i], sample_a[i])
            totals.append(tot); preps.append(pr); infers.append(inf)
    t_arr = np.array(totals)
    return {
        "total_cpu_ms_median": float(np.median(t_arr)),
        "total_cpu_ms_iqr": float(np.percentile(t_arr, 75) - np.percentile(t_arr, 25)),
        "feature_prep_ms_median": float(np.median(preps)),
        "model_infer_ms_median": float(np.median(infers)),
        "size_mb": float(v3._serialized_size_mb(model.state_dict())),
        "complexity_count": int(sum(p.numel() for p in model.parameters())),
        "complexity_unit": "weights",
    }


# ---------------------------------------------------------------------------
# Export Real AIST++ Signal-Level Case for Fig. 2
# ---------------------------------------------------------------------------
def export_fig2_signal_case(
    motion: dict[str, np.ndarray],
    audio: dict[str, np.ndarray],
    te: v3.SplitData,
    tempo: dict[str, dict[str, float]],
    stats: tuple[np.ndarray, ...],
    histgb_models: list[Any],
    tcn_models: list[nn.Module],
    device: torch.device,
) -> dict[str, Any]:
    """Find a crisp, representative AIST++ test-split clip where aligned peaks cleanly at tau=0,
    half-beat shift inverts phase, and full-beat shift exhibits periodic aliasing."""
    mu_m, sd_m, mu_a, sd_a = stats
    test_sids = sorted({str(s) for s in te.seq_id})
    best_score = -1e9
    best_payload = None

    for sid in test_sids:
        tid = v3.parse_music_id(sid)
        p_a = tempo[tid]["beat_period_frames"]
        bpm = tempo[tid]["bpm"]
        if not (13.5 <= p_a <= 17.5):  # crisp ~105-130 BPM beat period (~15 fr = 0.5 s)
            continue
        mot, aud = motion[sid], audio[tid]
        n_min = min(len(mot), len(aud))
        d_hb = int(round(0.5 * p_a))
        d_fb = int(round(1.0 * p_a))
        if n_min < v3.CLIP_LEN + 2 * d_fb + 20:
            continue
        st = (n_min - v3.CLIP_LEN) // 2
        m0 = mot[st : st + v3.CLIP_LEN]
        a_al = aud[st : st + v3.CLIP_LEN]
        a_hb = aud[st + d_hb : st + d_hb + v3.CLIP_LEN]
        a_fb = aud[st + d_fb : st + d_fb + v3.CLIP_LEN]

        e0 = m0[:, :17].mean(axis=1)
        bp = filtfilt(v3._BP_B, v3._BP_A, np.stack([e0, a_al[:, 0], a_hb[:, 0], a_fb[:, 0]]).astype(np.float64), axis=1).astype(np.float32)
        r_al = v3._xcorr_profile(bp[0], bp[1], max_lag=20)
        r_hb = v3._xcorr_profile(bp[0], bp[2], max_lag=20)
        r_fb = v3._xcorr_profile(bp[0], bp[3], max_lag=20)

        # Look for strong positive zero-lag peak when aligned, strong negative dip at half-beat,
        # and deceptive positive re-peaking at full-beat shift!
        score = float(r_al[20] - r_hb[20] + 0.7 * r_fb[20] - 0.5 * abs(r_al[20] - max(r_al[18:23])))
        if score > best_score:
            best_score = score
            best_payload = (sid, tid, bpm, p_a, d_hb, d_fb, st, m0, a_al, a_hb, a_fb)

    assert best_payload is not None
    sid, tid, bpm, p_a, d_hb, d_fb, st, m0, a_al, a_hb, a_fb = best_payload

    conds = {}
    for cname, delta_f, a_cur in (("aligned", 0, a_al), ("half_beat", d_hb, a_hb), ("full_beat", d_fb, a_fb)):
        e_t = m0[:, :17].mean(axis=1)
        on_t = a_cur[:, 0]
        bt_t = a_cur[:, 1]
        bp = filtfilt(v3._BP_B, v3._BP_A, np.stack([e_t, on_t, bt_t]).astype(np.float64), axis=1).astype(np.float32)
        e_bp, on_bp, bt_bp = bp
        # Normalize bandpass signals to unit SD for clean visual overlay
        e_bp_n = (e_bp / (np.std(e_bp) + 1e-8)).tolist()
        on_bp_n = (on_bp / (np.std(on_bp) + 1e-8)).tolist()
        bt_bp_n = (bt_bp / (np.std(bt_bp) + 1e-8)).tolist()
        r20 = v3._xcorr_profile(e_bp, on_bp, max_lag=20).tolist()
        r20_bt = v3._xcorr_profile(e_bp, bt_bp, max_lag=20).tolist()

        # Welch cross-spectral coherence curve across 0.4..5.2 Hz
        ms = np.stack([e_t[s : s + 75] for s in v3._SEG_STARTS], axis=0)
        as_ = np.stack([on_t[s : s + 75] for s in v3._SEG_STARTS], axis=0)
        ms = (ms - ms.mean(axis=1, keepdims=True)) * v3._HANN_75
        as_ = (as_ - as_.mean(axis=1, keepdims=True)) * v3._HANN_75
        Xm = np.fft.rfft(ms, axis=1)
        Xa = np.fft.rfft(as_, axis=1)
        Sxy = np.mean(Xm * np.conj(Xa), axis=0)
        Sxx = np.mean(np.abs(Xm) ** 2, axis=0)
        Syy = np.mean(np.abs(Xa) ** 2, axis=0)
        C = Sxy / (np.sqrt(Sxx * Syy) + 1e-8)
        freqs = np.fft.rfftfreq(75, d=1.0 / 30.0)
        fmask = (freqs >= 0.4) & (freqs <= 5.2)

        vec, bas_val, vrx_val = v3.extract_descriptor_single(m0, a_cur, "aist")
        p_histgb = float(np.mean([m.predict_proba(vec[None, :])[:, 1][0] for m in histgb_models]))
        ms_t = ((m0 - mu_m) / sd_m).astype(np.float32)[None, :, :]
        as_t = ((a_cur - mu_a) / sd_a).astype(np.float32)[None, :, :]
        p_tcn = float(np.mean([v3.predict_neural(m.to(device), ms_t, as_t, device)[0][0] for m in tcn_models]))
        for m in tcn_models:
            m.cpu()

        conds[cname] = {
            "delta_frames": int(delta_f),
            "phi_beats": float(delta_f / p_a),
            "time_sec": (np.arange(v3.CLIP_LEN) / 30.0).tolist(),
            "e_bp_norm": e_bp_n,
            "onset_bp_norm": on_bp_n,
            "beat_bp_norm": bt_bp_n,
            "lags_frames": list(range(-20, 21)),
            "xcorr_e_onset": r20,
            "xcorr_e_beat": r20_bt,
            "xcorr_zero": float(r20[20]),
            "freqs_hz": freqs[fmask].tolist(),
            "coherence_abs": np.abs(C[fmask]).tolist(),
            "coherence_real": np.real(C[fmask]).tolist(),
            "pred_histgb": p_histgb,
            "pred_tcn": p_tcn,
            "bas_scalar": float(bas_val),
            "vrx_scalar": float(vrx_val),
        }

    payload = {
        "seq_id": sid,
        "music_id": tid,
        "genre_code": sid.split("_")[0],
        "bpm": float(bpm),
        "beat_period_frames": float(p_a),
        "half_beat_frames": int(d_hb),
        "full_beat_frames": int(d_fb),
        "window_start_frame": int(st),
        "conditions": conds,
    }
    return payload


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    device = v3.get_device()
    v3.log(f"RhySync supplementary experiments starting on device={device}")

    # Load AIST++ and FineDance caches once
    motion, audio, seq_ids = v3.build_aist_cache(ROOT)
    tempo_tup = {trk: v3.estimate_track_beat_period(arr) for trk, arr in audio.items()}
    tempo = {trk: {"beat_period_frames": float(p), "bpm": float(b)} for trk, (p, b) in tempo_tup.items()}

    # Primary AIST++ fold 0
    splits, mu_m, sd_m, mu_a, sd_a, split_meta = v3.build_aist_splits_track_disjoint(
        motion, audio, seq_ids, train_digits=("0", "5"), val_digits=("2", "3"), test_digits=("1", "4"), track_tempo=tempo_tup
    )
    stats = (mu_m, sd_m, mu_a, sd_a)
    tr, va, te = splits["train"], splits["val"], splits["test"]

    # FineDance splits (140/18/45)
    fd_splits, fd_meta = v3.build_finedance_splits(ROOT)
    fd_tr, fd_va, fd_te = fd_splits["train"], fd_splits["val"], fd_splits["test"]

    # =====================================================================
    # SUITE 1 & 3 (Core Models): Convergence Closure + Hybrid Models + 3-Fold CV
    # =====================================================================
    v3.log("=== SUITE 1: AIST++ 3-Fold Fairness (Cosine LR, patience=15) & FineDance Convergence (150 ep) ===")

    # Primary fold-0 baseline shallow models + Phase-MLP + Cosine XCorr-TCN + Hybrid Phase-TCN + Late-Fusion
    histgb_models_f0 = v3.fit_shallow_models(tr, v3.IDX_FULL)
    p_va_h0 = [m.predict_proba(va.X)[:, 1] for m in histgb_models_f0]
    p_te_h0 = [m.predict_proba(te.X)[:, 1] for m in histgb_models_f0]

    # Train 3-fold CV fairly for HistGB, Cosine Cross-correlation TCN, Hybrid Phase-TCN, and Late-Fusion
    aist_3fold_results: dict[str, list[dict[str, Any]]] = {
        "Phase-coupling HistGB (ours)": [],
        "Cross-correlation TCN (cosine)": [],
        "Hybrid Phase-TCN (ours)": [],
        "Late-Fusion HistGB+TCN (ours)": [],
    }
    tcn_models_f0: list[nn.Module] = []
    hybrid_models_f0: list[HybridPhaseTCN] = []
    p_va_t0: list[np.ndarray] = []
    p_te_t0: list[np.ndarray] = []
    p_va_hy0: list[np.ndarray] = []
    p_te_hy0: list[np.ndarray] = []
    tcn_f0_infos, hy_f0_infos = [], []

    for fidx, (tr_d, va_d, te_d) in enumerate(v3.AIST_FOLDS):
        if fidx == 0:
            f_tr, f_va, f_te = tr, va, te
            h_mods = histgb_models_f0
            pv_h, pt_h = p_va_h0, p_te_h0
        else:
            f_splits, *_, _ = v3.build_aist_splits_track_disjoint(
                motion, audio, seq_ids, train_digits=tr_d, val_digits=va_d, test_digits=te_d, track_tempo=tempo_tup
            )
            f_tr, f_va, f_te = f_splits["train"], f_splits["val"], f_splits["test"]
            h_mods = v3.fit_shallow_models(f_tr, v3.IDX_FULL)
            pv_h = [m.predict_proba(f_va.X)[:, 1] for m in h_mods]
            pt_h = [m.predict_proba(f_te.X)[:, 1] for m in h_mods]

        pv_t, pt_t, t_infos = [], [], []
        pv_hy, pt_hy, hy_infos = [], [], []
        for sd in v3.SEEDS:
            mt, pvt, ptt, it = train_neural_cosine(
                "Cross-correlation TCN", f_tr, f_va, f_te, sd, device,
                lr=1.5e-3, max_epochs=100, patience=15, batch_size=128
            )
            pv_t.append(pvt); pt_t.append(ptt); t_infos.append(it)
            if fidx == 0:
                tcn_models_f0.append(mt)
                p_va_t0.append(pvt); p_te_t0.append(ptt); tcn_f0_infos.append(it)

            mhy, pvhy, pthy, ihy = train_neural_cosine(
                "Hybrid Phase-TCN", f_tr, f_va, f_te, sd, device,
                lr=1.2e-3, max_epochs=100, patience=15, batch_size=128
            )
            pv_hy.append(pvhy); pt_hy.append(pthy); hy_infos.append(ihy)
            if fidx == 0:
                hybrid_models_f0.append(mhy)
                p_va_hy0.append(pvhy); p_te_hy0.append(pthy); hy_f0_infos.append(ihy)

            v3.log(
                f"  Fold {fidx} seed {sd}: TCN val={it['best_val_auroc']:.3f} ep={it['best_epoch']}/{it['stopped_epoch']} | "
                f"Hybrid val={ihy['best_val_auroc']:.3f} ep={ihy['best_epoch']}/{ihy['stopped_epoch']}"
            )

        # Late-fusion on fold ensemble
        pv_lf, pt_lf, lf_meta = fit_late_fusion(
            f_va.y, np.mean(pv_h, axis=0), np.mean(pv_t, axis=0),
            np.mean(pt_h, axis=0), np.mean(pt_t, axis=0),
        )

        for name, pvs, pts, extra in (
            ("Phase-coupling HistGB (ours)", pv_h, pt_h, {}),
            ("Cross-correlation TCN (cosine)", pv_t, pt_t, {"runs": t_infos}),
            ("Hybrid Phase-TCN (ours)", pv_hy, pt_hy, {"runs": hy_infos}),
        ):
            s_evs = [v3.evaluate_predictions(f_te.y, f_te.corr, pt, f_va.y, pv) for pv, pt in zip(pvs, pts)]
            e_ev = v3.evaluate_predictions(f_te.y, f_te.corr, np.mean(pts, axis=0), f_va.y, np.mean(pvs, axis=0))
            mfar = compute_matched_far_metrics(f_te.y, f_te.corr, np.mean(pts, axis=0))
            aist_3fold_results[name].append({
                "fold": fidx, "test_digits": list(te_d),
                "single": v3.aggregate_seed_metrics(s_evs),
                "ensemble": e_ev, "ensemble_matched_far": mfar, **extra,
            })

        lf_ev = v3.evaluate_predictions(f_te.y, f_te.corr, pt_lf, f_va.y, pv_lf)
        lf_mfar = compute_matched_far_metrics(f_te.y, f_te.corr, pt_lf)
        aist_3fold_results["Late-Fusion HistGB+TCN (ours)"].append({
            "fold": fidx, "test_digits": list(te_d),
            "ensemble": lf_ev, "ensemble_matched_far": lf_mfar, "weights": lf_meta,
        })
        v3.log(
            f"  [Fold {fidx} summary] HistGB={aist_3fold_results['Phase-coupling HistGB (ours)'][-1]['ensemble']['auroc']:.3f} | "
            f"TCN={aist_3fold_results['Cross-correlation TCN (cosine)'][-1]['ensemble']['auroc']:.3f} | "
            f"Hybrid={aist_3fold_results['Hybrid Phase-TCN (ours)'][-1]['ensemble']['auroc']:.3f} | "
            f"LateFusion={lf_ev['auroc']:.3f}"
        )

    # Summarize 3-fold means/SDs
    aist_3fold_summary = {}
    for name, folds in aist_3fold_results.items():
        aucs = [f["ensemble"]["auroc"] for f in folds]
        coups = [f["ensemble"]["coupling_auroc_pooled"] for f in folds]
        shfs = [f["ensemble"]["shift_auroc_pooled"] for f in folds]
        d10 = [f["ensemble_matched_far"]["det_at_far10_coupling"] for f in folds]
        aist_3fold_summary[name] = {
            "folds": folds,
            "ens_auroc_mean": float(np.mean(aucs)), "ens_auroc_sd": float(np.std(aucs, ddof=1)),
            "ens_coupling_mean": float(np.mean(coups)), "ens_coupling_sd": float(np.std(coups, ddof=1)),
            "ens_shift_mean": float(np.mean(shfs)), "ens_shift_sd": float(np.std(shfs, ddof=1)),
            "ens_det10_coupling_mean": float(np.mean(d10)),
        }

    # FineDance Convergence Closure (max_epochs=150, patience=18, cosine LR, bs=64)
    v3.log("--- FineDance convergence closure (150 epochs, patience=18, cosine LR) ---")
    fd_histgb_models = v3.fit_shallow_models(fd_tr, v3.IDX_FULL)
    fd_pv_h = [m.predict_proba(fd_va.X)[:, 1] for m in fd_histgb_models]
    fd_pt_h = [m.predict_proba(fd_te.X)[:, 1] for m in fd_histgb_models]

    fd_models_out: dict[str, Any] = {}
    fd_neural_specs = [
        ("Dual-branch TCN", 1e-3, 64),
        ("Dual-branch GRU", 1e-3, 64),
        ("Lightweight transformer", 8e-4, 64),
        ("Cross-correlation TCN", 1.5e-3, 64),
        ("Hybrid Phase-TCN", 1.2e-3, 64),
    ]
    fd_tcn_models: list[nn.Module] = []
    fd_pv_t: list[np.ndarray] = []
    fd_pt_t: list[np.ndarray] = []
    for mname, lr_c, bs_c in fd_neural_specs:
        pvs, pts, infos = [], [], []
        for sd in v3.SEEDS:
            mod, pv_i, pt_i, inf_i = train_neural_cosine(
                mname, fd_tr, fd_va, fd_te, sd, device,
                lr=lr_c, batch_size=bs_c, max_epochs=150, patience=18
            )
            pvs.append(pv_i); pts.append(pt_i); infos.append(inf_i)
            if mname == "Cross-correlation TCN":
                fd_tcn_models.append(mod)
                fd_pv_t.append(pv_i); fd_pt_t.append(pt_i)
        s_evs = [v3.evaluate_predictions(fd_te.y, fd_te.corr, pt, fd_va.y, pv) for pv, pt in zip(pvs, pts)]
        e_ev = v3.evaluate_predictions(fd_te.y, fd_te.corr, np.mean(pts, axis=0), fd_va.y, np.mean(pvs, axis=0))
        fd_models_out[mname] = {
            "lr": lr_c, "batch_size": bs_c, "runs": infos,
            "any_hit_epoch_cap": any(x["hit_epoch_cap"] for x in infos),
            "single": v3.aggregate_seed_metrics(s_evs),
            "ensemble": e_ev,
            "ensemble_matched_far": compute_matched_far_metrics(fd_te.y, fd_te.corr, np.mean(pts, axis=0)),
        }
        v3.log(
            f"  FD {mname}: single={fd_models_out[mname]['single']['auroc_mean']:.3f}, "
            f"ens={e_ev['auroc']:.3f}, coup={e_ev['coupling_auroc_pooled']:.3f}, "
            f"hit_cap={fd_models_out[mname]['any_hit_epoch_cap']}, eps={[x['best_epoch'] for x in infos]}"
        )

    # FineDance HistGB + Late-Fusion
    fd_h_sevs = [v3.evaluate_predictions(fd_te.y, fd_te.corr, pt, fd_va.y, pv) for pv, pt in zip(fd_pv_h, fd_pt_h)]
    fd_h_eev = v3.evaluate_predictions(fd_te.y, fd_te.corr, np.mean(fd_pt_h, axis=0), fd_va.y, np.mean(fd_pv_h, axis=0))
    fd_models_out["Phase-coupling HistGB (ours)"] = {
        "single": v3.aggregate_seed_metrics(fd_h_sevs),
        "ensemble": fd_h_eev,
        "ensemble_matched_far": compute_matched_far_metrics(fd_te.y, fd_te.corr, np.mean(fd_pt_h, axis=0)),
    }
    fd_pv_lf, fd_pt_lf, fd_lf_w = fit_late_fusion(
        fd_va.y, np.mean(fd_pv_h, axis=0), np.mean(fd_pv_t, axis=0),
        np.mean(fd_pt_h, axis=0), np.mean(fd_pt_t, axis=0),
    )
    fd_models_out["Late-Fusion HistGB+TCN (ours)"] = {
        "weights": fd_lf_w,
        "ensemble": v3.evaluate_predictions(fd_te.y, fd_te.corr, fd_pt_lf, fd_va.y, fd_pv_lf),
        "ensemble_matched_far": compute_matched_far_metrics(fd_te.y, fd_te.corr, fd_pt_lf),
    }

    suite1 = {
        "aist_3fold_fair_cv": aist_3fold_summary,
        "finedance_converged": fd_models_out,
    }
    v3.assert_no_nan_or_null(suite1)
    (OUT_DIR / "suite1_convergence.json").write_text(json.dumps(suite1, indent=2))
    v3.log("Saved suite1_convergence.json")

    # =====================================================================
    # SUITE 2: Pure Phase Decoupling (Iso-Tempo & Tempo-Matched CIs) + Matched-FAR Suite
    # =====================================================================
    v3.log("=== SUITE 2: Matched-FAR Operating Points & Iso-Tempo Pure Phase Controls ===")

    # Re-evaluate all shallow/scalar/neural models on primary fold 0 for unified Matched-FAR table
    matched_far_aist: dict[str, Any] = {}
    fold0_probs_te: dict[str, np.ndarray] = {}

    for mname in ("Beat Align Score", "Visual-rhythm xcorr", "Motion-only summary HistGB",
                  "Audio-only summary HistGB", "Summary-only HistGB", "Phase-coupling LR"):
        mods, pvs, pts, _ = v3.fit_method(mname, splits, device)
        ens_p = np.mean(pts, axis=0)
        fold0_probs_te[mname] = ens_p
        matched_far_aist[mname] = {
            "ensemble": v3.evaluate_predictions(te.y, te.corr, ens_p, va.y, np.mean(pvs, axis=0)),
            "matched_far": compute_matched_far_metrics(te.y, te.corr, ens_p),
        }

    # Add Phase-MLP on explicit 184-dim descriptors
    mlp_pvs, mlp_pts, mlp_infos = [], [], []
    for sd in v3.SEEDS:
        pv_m, pt_m, im = fit_phase_mlp(tr, va, te, sd, device)
        mlp_pvs.append(pv_m); mlp_pts.append(pt_m); mlp_infos.append(im)
    p_te_mlp = np.mean(mlp_pts, axis=0)
    fold0_probs_te["Phase-coupling MLP"] = p_te_mlp
    matched_far_aist["Phase-coupling MLP"] = {
        "runs": mlp_infos,
        "single": v3.aggregate_seed_metrics([v3.evaluate_predictions(te.y, te.corr, pt, va.y, pv) for pv, pt in zip(mlp_pvs, mlp_pts)]),
        "ensemble": v3.evaluate_predictions(te.y, te.corr, p_te_mlp, va.y, np.mean(mlp_pvs, axis=0)),
        "matched_far": compute_matched_far_metrics(te.y, te.corr, p_te_mlp),
    }
    v3.log(f"  Phase-coupling MLP fold-0 ens AUROC={matched_far_aist['Phase-coupling MLP']['ensemble']['auroc']:.3f}")

    # Pooled neural comparators on AIST++ fold 0 (cosine LR, patience=15)
    for mname in ("Dual-branch TCN", "Dual-branch GRU", "Lightweight transformer"):
        pvs, pts = [], []
        for sd in v3.SEEDS:
            _, pvi, pti, _ = train_neural_cosine(mname, tr, va, te, sd, device, lr=1.5e-3, max_epochs=80, patience=12)
            pvs.append(pvi); pts.append(pti)
        ens_p = np.mean(pts, axis=0)
        fold0_probs_te[mname] = ens_p
        matched_far_aist[mname] = {
            "ensemble": v3.evaluate_predictions(te.y, te.corr, ens_p, va.y, np.mean(pvs, axis=0)),
            "matched_far": compute_matched_far_metrics(te.y, te.corr, ens_p),
        }

    # Add fold-0 HistGB, Cosine TCN, Hybrid Phase-TCN, Late-Fusion
    p_te_h_ens = np.mean(p_te_h0, axis=0)
    p_te_t_ens = np.mean(p_te_t0, axis=0)
    p_te_hy_ens = np.mean(p_te_hy0, axis=0)
    p_va_lf0, p_te_lf0, lf0_w = fit_late_fusion(va.y, np.mean(p_va_h0, axis=0), np.mean(p_va_t0, axis=0), p_te_h_ens, p_te_t_ens)

    for nm, pv_e, pt_e in (
        ("Phase-coupling HistGB (ours)", np.mean(p_va_h0, axis=0), p_te_h_ens),
        ("Cross-correlation TCN (cosine)", np.mean(p_va_t0, axis=0), p_te_t_ens),
        ("Hybrid Phase-TCN (ours)", np.mean(p_va_hy0, axis=0), p_te_hy_ens),
        ("Late-Fusion HistGB+TCN (ours)", p_va_lf0, p_te_lf0),
    ):
        fold0_probs_te[nm] = pt_e
        matched_far_aist[nm] = {
            "ensemble": v3.evaluate_predictions(te.y, te.corr, pt_e, va.y, pv_e),
            "matched_far": compute_matched_far_metrics(te.y, te.corr, pt_e),
        }

    # Paired 20-track cluster CIs on fold 0 for Hybrid & Late-Fusion vs TCN & HistGB
    fold0_paired_cis = {
        "hybrid_vs_tcn_all": paired_cluster_custom(te, te.music_id, p_te_hy_ens, p_te_t_ens, tuple(v3.CORRUPTION_KEYS), 9501),
        "hybrid_vs_tcn_coupling": paired_cluster_custom(te, te.music_id, p_te_hy_ens, p_te_t_ens, v3.COUPLING_KEYS, 9502),
        "hybrid_vs_histgb_all": paired_cluster_custom(te, te.music_id, p_te_hy_ens, p_te_h_ens, tuple(v3.CORRUPTION_KEYS), 9503),
        "latefusion_vs_tcn_all": paired_cluster_custom(te, te.music_id, p_te_lf0, p_te_t_ens, tuple(v3.CORRUPTION_KEYS), 9504),
        "latefusion_vs_tcn_coupling": paired_cluster_custom(te, te.music_id, p_te_lf0, p_te_t_ens, v3.COUPLING_KEYS, 9505),
        "latefusion_vs_histgb_all": paired_cluster_custom(te, te.music_id, p_te_lf0, p_te_h_ens, tuple(v3.CORRUPTION_KEYS), 9506),
    }

    # Control 2b: Time-Stretched Within-Genre ISO-TEMPO Wrong-Music (0 BPM Gap!)
    v3.log("--- Iso-Tempo (0 BPM gap) within-genre Wrong-music control (test-only & iso-trained) ---")
    tr_iso, tr_iso_meta = make_iso_tempo_split(tr, audio, tempo, stats, seed=88001)
    va_iso, va_iso_meta = make_iso_tempo_split(va, audio, tempo, stats, seed=88002)
    te_iso, te_iso_meta = make_iso_tempo_split(te, audio, tempo, stats, seed=88003)

    # Evaluate primary-trained models on iso-tempo test split
    no_tr_idx = list(range(2, 184))
    histgb_notr_models = v3.fit_shallow_models(tr, no_tr_idx)
    sum_models = v3.fit_shallow_models(tr, v3.IDX_SUM)
    aud_models = v3.fit_shallow_models(tr, v3.IDX_SUM_A)

    def eval_on_iso(split_eval: v3.SplitData, h_m, h_notr_m, s_m, a_m, t_m, hy_m):
        ph = np.mean([m.predict_proba(split_eval.X)[:, 1] for m in h_m], axis=0)
        ph_nt = np.mean([m.predict_proba(split_eval.X[:, no_tr_idx])[:, 1] for m in h_notr_m], axis=0)
        ps = np.mean([m.predict_proba(split_eval.X[:, v3.IDX_SUM])[:, 1] for m in s_m], axis=0)
        pa = np.mean([m.predict_proba(split_eval.X[:, v3.IDX_SUM_A])[:, 1] for m in a_m], axis=0)
        pt = np.mean([v3.predict_neural(m.to(device), split_eval.M_std, split_eval.A_std, device)[0] for m in t_m], axis=0)
        phy = np.mean([
            predict_hybrid(m.to(device), split_eval.M_std, split_eval.A_std,
                           np.clip(m._desc_scaler.transform(split_eval.X), -10.0, 10.0).astype(np.float32), device)[0]
            for m in hy_m
        ], axis=0)
        for m in t_m + hy_m:
            m.cpu()
        return {
            "Phase-coupling HistGB (ours)": v3.evaluate_predictions(split_eval.y, split_eval.corr, ph),
            "No-tempo-ratio HistGB (182d)": v3.evaluate_predictions(split_eval.y, split_eval.corr, ph_nt),
            "Summary-only HistGB": v3.evaluate_predictions(split_eval.y, split_eval.corr, ps),
            "Audio-only summary HistGB": v3.evaluate_predictions(split_eval.y, split_eval.corr, pa),
            "Cross-correlation TCN": v3.evaluate_predictions(split_eval.y, split_eval.corr, pt),
            "Hybrid Phase-TCN (ours)": v3.evaluate_predictions(split_eval.y, split_eval.corr, phy),
            "paired_cis_wrong_music": {
                "histgb_vs_summary": paired_cluster_custom(split_eval, split_eval.music_id, ph, ps, ("wrong_music",), 9601),
                "notr_vs_summary": paired_cluster_custom(split_eval, split_eval.music_id, ph_nt, ps, ("wrong_music",), 9602),
                "tcn_vs_summary": paired_cluster_custom(split_eval, split_eval.music_id, pt, ps, ("wrong_music",), 9603),
                "hybrid_vs_summary": paired_cluster_custom(split_eval, split_eval.music_id, phy, ps, ("wrong_music",), 9604),
                "hybrid_vs_tcn": paired_cluster_custom(split_eval, split_eval.music_id, phy, pt, ("wrong_music",), 9605),
            },
        }

    iso_test_only = eval_on_iso(te_iso, histgb_models_f0, histgb_notr_models, sum_models, aud_models, tcn_models_f0, hybrid_models_f0)
    v3.log(
        f"  Iso-tempo (test-only) WM AUROC: HistGB={iso_test_only['Phase-coupling HistGB (ours)']['auroc_wrong_music']:.3f}, "
        f"NoTR={iso_test_only['No-tempo-ratio HistGB (182d)']['auroc_wrong_music']:.3f}, "
        f"Summary={iso_test_only['Summary-only HistGB']['auroc_wrong_music']:.3f}, "
        f"TCN={iso_test_only['Cross-correlation TCN']['auroc_wrong_music']:.3f}, "
        f"Hybrid={iso_test_only['Hybrid Phase-TCN (ours)']['auroc_wrong_music']:.3f}"
    )

    # Also train models directly on ISO-TEMPO train/val and evaluate on ISO-TEMPO test!
    h_iso_m = v3.fit_shallow_models(tr_iso, v3.IDX_FULL)
    h_notr_iso_m = v3.fit_shallow_models(tr_iso, no_tr_idx)
    s_iso_m = v3.fit_shallow_models(tr_iso, v3.IDX_SUM)
    a_iso_m = v3.fit_shallow_models(tr_iso, v3.IDX_SUM_A)
    t_iso_m = [train_neural_cosine("Cross-correlation TCN", tr_iso, va_iso, te_iso, sd, device, max_epochs=80, patience=12)[0] for sd in v3.SEEDS]
    hy_iso_m = [train_neural_cosine("Hybrid Phase-TCN", tr_iso, va_iso, te_iso, sd, device, lr=1.2e-3, max_epochs=80, patience=12)[0] for sd in v3.SEEDS]
    iso_trained = eval_on_iso(te_iso, h_iso_m, h_notr_iso_m, s_iso_m, a_iso_m, t_iso_m, hy_iso_m)
    v3.log(
        f"  Iso-tempo (iso-trained) WM AUROC: HistGB={iso_trained['Phase-coupling HistGB (ours)']['auroc_wrong_music']:.3f}, "
        f"Summary={iso_trained['Summary-only HistGB']['auroc_wrong_music']:.3f}, "
        f"TCN={iso_trained['Cross-correlation TCN']['auroc_wrong_music']:.3f}, "
        f"Hybrid={iso_trained['Hybrid Phase-TCN (ours)']['auroc_wrong_music']:.3f}"
    )

    # Motion-stress evaluation for Hybrid Phase-TCN & Late-Fusion (to compare with HistGB & TCN!)
    v3.log("--- Motion-stress check for Hybrid Phase-TCN & Late-Fusion ---")
    stress_modes = ["Clean motion", "Feature jitter", "Feature dropout", "Temporal smoothing"]
    stress_hybrid: dict[str, Any] = {}
    for smode in stress_modes:
        M_s = v3.apply_motion_stress(te.M_raw, mu_m, sd_m, smode, np.random.default_rng(7001))
        X_s, _, _ = v3.extract_descriptors_batch(M_s, te.A_raw, "aist")
        Ms_std = ((M_s - mu_m) / sd_m).astype(np.float32)
        ph = np.mean([m.predict_proba(X_s)[:, 1] for m in histgb_models_f0], axis=0)
        pt = np.mean([v3.predict_neural(m.to(device), Ms_std, te.A_std, device)[0] for m in tcn_models_f0], axis=0)
        phy = np.mean([
            predict_hybrid(m.to(device), Ms_std, te.A_std,
                           np.clip(m._desc_scaler.transform(X_s), -10.0, 10.0).astype(np.float32), device)[0]
            for m in hybrid_models_f0
        ], axis=0)
        for m in tcn_models_f0 + hybrid_models_f0:
            m.cpu()
        _, plf, _ = fit_late_fusion(va.y, np.mean(p_va_h0, axis=0), np.mean(p_va_t0, axis=0), ph, pt)
        stress_hybrid[smode] = {
            "Phase-coupling HistGB (ours)": v3.evaluate_predictions(te.y, te.corr, ph),
            "Cross-correlation TCN": v3.evaluate_predictions(te.y, te.corr, pt),
            "Hybrid Phase-TCN (ours)": v3.evaluate_predictions(te.y, te.corr, phy),
            "Late-Fusion HistGB+TCN (ours)": v3.evaluate_predictions(te.y, te.corr, plf),
        }

    # Single-thread CPU latency & size for Hybrid Phase-TCN
    hybrid_cpu = time_hybrid_cpu(hybrid_models_f0[0], te, stats)
    v3.log(
        f"  Hybrid Phase-TCN CPU: {hybrid_cpu['total_cpu_ms_median']:.3f} ms (IQR {hybrid_cpu['total_cpu_ms_iqr']:.3f}), "
        f"{hybrid_cpu['size_mb']:.3f} MB, {hybrid_cpu['complexity_count']} weights"
    )

    suite2 = {
        "matched_far_aist_fold0": matched_far_aist,
        "fold0_paired_cis": fold0_paired_cis,
        "iso_tempo_meta": {"train": tr_iso_meta, "val": va_iso_meta, "test": te_iso_meta},
        "iso_tempo_test_only": iso_test_only,
        "iso_tempo_trained": iso_trained,
        "motion_stress_comparison": stress_hybrid,
        "hybrid_cpu_efficiency": hybrid_cpu,
    }
    v3.assert_no_nan_or_null(suite2)
    (OUT_DIR / "suite2_phase_and_far.json").write_text(json.dumps(suite2, indent=2))
    v3.log("Saved suite2_phase_and_far.json")

    # =====================================================================
    # SUITE 3: Window-Length Sensitivity & Beat-Period Aliasing (AIST++ & FineDance)
    # =====================================================================
    v3.log("=== SUITE 3: Window-Length Sensitivity & Aliasing (AIST++ 3s-8s/10s & FineDance 3s-15s) ===")
    common_240_ids = [s for s in seq_ids if min(len(motion[s]), len(audio[v3.parse_music_id(s)])) >= 240 + 64]
    aist_wl_results: dict[str, Any] = {}
    for L in (90, 150, 240):
        tr_ids = [s for s in common_240_ids if v3.parse_music_id(s)[-1] in ("0", "5")]
        va_ids = [s for s in common_240_ids if v3.parse_music_id(s)[-1] in ("2", "3")]
        te_ids = [s for s in common_240_ids if v3.parse_music_id(s)[-1] in ("1", "4")]
        sp_tr = build_varlen_split(motion, audio, None, tr_ids, stats, L, 4, "aist", 30100 + L)
        sp_va = build_varlen_split(motion, audio, None, va_ids, stats, L, 2, "aist", 30200 + L)
        sp_te = build_varlen_split(motion, audio, None, te_ids, stats, L, 2, "aist", 30300 + L)

        hm = v3.fit_shallow_models(sp_tr, v3.IDX_FULL)
        ph = np.mean([m.predict_proba(sp_te.X)[:, 1] for m in hm], axis=0)
        pvh = np.mean([m.predict_proba(sp_va.X)[:, 1] for m in hm], axis=0)
        tm, pvt_l, ptt_l = [], [], []
        for sd in v3.SEEDS:
            mod, pvi, pti, _ = train_neural_cosine("Cross-correlation TCN", sp_tr, sp_va, sp_te, sd, device, max_epochs=80, patience=12)
            tm.append(mod); pvt_l.append(pvi); ptt_l.append(pti)
        pt = np.mean(ptt_l, axis=0)
        pvt = np.mean(pvt_l, axis=0)

        alias_ev = eval_aliasing_half_vs_full(motion, audio, None, te_ids, tempo, stats, L, "aist", hm, tm, device)
        aist_wl_results[f"L_{L}"] = {
            "clip_len_frames": L, "clip_len_sec": L / 30.0,
            "n_seqs_common": len(common_240_ids),
            "n_train_clips": int(len(sp_tr.y)), "n_test_clips": int(len(sp_te.y)),
            "histgb": v3.evaluate_predictions(sp_te.y, sp_te.corr, ph, sp_va.y, pvh),
            "tcn": v3.evaluate_predictions(sp_te.y, sp_te.corr, pt, sp_va.y, pvt),
            "aliasing": alias_ev,
        }
        v3.log(
            f"  AIST common-568 L={L} ({L/30:.0f}s): HistGB={aist_wl_results[f'L_{L}']['histgb']['auroc']:.3f} "
            f"(hb={alias_ev['histgb_half_beat_auroc']:.3f}, fb={alias_ev['histgb_full_beat_auroc']:.3f}) | "
            f"TCN={aist_wl_results[f'L_{L}']['tcn']['auroc']:.3f} "
            f"(hb={alias_ev['tcn_half_beat_auroc']:.3f}, fb={alias_ev['tcn_full_beat_auroc']:.3f})"
        )

    # FineDance full 203-sequence window-length sweep (3s, 5s, 8s, 10s, 15s)
    m_dir = ROOT / "data" / "raw" / "FineDance" / "motion"
    a_dir = ROOT / "data" / "raw" / "FineDance" / "music_npy"
    fd_common = sorted(set(p.stem for p in m_dir.glob("*.npy")) & set(p.stem for p in a_dir.glob("*.npy")))
    fd_perm = list(np.random.default_rng(2026).permutation(fd_common))
    fd_ids = {"train": sorted(fd_perm[:140]), "val": sorted(fd_perm[140:158]), "test": sorted(fd_perm[158:203])}
    fd_mot_cache = {s: v3.load_finedance_motion_36(m_dir / f"{s}.npy") for s in fd_common}
    fd_aud_cache, fd_flx_cache = {}, {}
    for s in fd_common:
        fd_aud_cache[s], fd_flx_cache[s] = v3.load_finedance_audio_14(a_dir / f"{s}.npy")
    fd_tempo = {s: {"beat_period_frames": float(p), "bpm": float(b)} for s, (p, b) in ((s, v3.estimate_track_beat_period(fd_aud_cache[s])) for s in fd_common)}
    fd_stats = v3.fit_stream_stats((fd_mot_cache[s] for s in fd_ids["train"]), (fd_aud_cache[s] for s in fd_ids["train"]))

    fd_wl_results: dict[str, Any] = {}
    for L in (90, 150, 240, 300, 450):
        sp_tr = build_varlen_split(fd_mot_cache, fd_aud_cache, fd_flx_cache, fd_ids["train"], fd_stats, L, 6, "finedance", 40100 + L)
        sp_va = build_varlen_split(fd_mot_cache, fd_aud_cache, fd_flx_cache, fd_ids["val"], fd_stats, L, 4, "finedance", 40200 + L)
        sp_te = build_varlen_split(fd_mot_cache, fd_aud_cache, fd_flx_cache, fd_ids["test"], fd_stats, L, 4, "finedance", 40300 + L)

        hm = v3.fit_shallow_models(sp_tr, v3.IDX_FULL)
        ph = np.mean([m.predict_proba(sp_te.X)[:, 1] for m in hm], axis=0)
        pvh = np.mean([m.predict_proba(sp_va.X)[:, 1] for m in hm], axis=0)
        tm, pvt_l, ptt_l = [], [], []
        for sd in v3.SEEDS:
            mod, pvi, pti, _ = train_neural_cosine("Cross-correlation TCN", sp_tr, sp_va, sp_te, sd, device, lr=1.5e-3, batch_size=64, max_epochs=100, patience=15)
            tm.append(mod); pvt_l.append(pvi); ptt_l.append(pti)
        pt = np.mean(ptt_l, axis=0)
        pvt = np.mean(pvt_l, axis=0)

        alias_ev = eval_aliasing_half_vs_full(fd_mot_cache, fd_aud_cache, fd_flx_cache, fd_ids["test"], fd_tempo, fd_stats, L, "finedance", hm, tm, device)
        fd_wl_results[f"L_{L}"] = {
            "clip_len_frames": L, "clip_len_sec": L / 30.0,
            "n_train_clips": int(len(sp_tr.y)), "n_test_clips": int(len(sp_te.y)),
            "histgb": v3.evaluate_predictions(sp_te.y, sp_te.corr, ph, sp_va.y, pvh),
            "tcn": v3.evaluate_predictions(sp_te.y, sp_te.corr, pt, sp_va.y, pvt),
            "aliasing": alias_ev,
        }
        v3.log(
            f"  FineDance all-203 L={L} ({L/30:.0f}s): HistGB={fd_wl_results[f'L_{L}']['histgb']['auroc']:.3f} "
            f"(hb={alias_ev['histgb_half_beat_auroc']:.3f}, fb={alias_ev['histgb_full_beat_auroc']:.3f}) | "
            f"TCN={fd_wl_results[f'L_{L}']['tcn']['auroc']:.3f} "
            f"(hb={alias_ev['tcn_half_beat_auroc']:.3f}, fb={alias_ev['tcn_full_beat_auroc']:.3f})"
        )

    suite3 = {
        "aist_window_length": aist_wl_results,
        "finedance_window_length": fd_wl_results,
    }
    v3.assert_no_nan_or_null(suite3)
    (OUT_DIR / "suite3_window_length.json").write_text(json.dumps(suite3, indent=2))
    v3.log("Saved suite3_window_length.json")

    # =====================================================================
    # SUITE 4: Zero-Shot Cross-Corpus Generalization (AIST++ <-> FineDance)
    # =====================================================================
    v3.log("=== SUITE 4: Zero-Shot Cross-Corpus Transfer (AIST++ <-> FineDance) ===")

    # Prepare canonical 4x3 physical streams (clip-z-normalized for domain invariance!)
    aist_m4_tr, aist_a3_tr = extract_canonical_4x3(tr.M_raw, tr.A_raw, "aist")
    aist_m4_va, aist_a3_va = extract_canonical_4x3(va.M_raw, va.A_raw, "aist")
    aist_m4_te, aist_a3_te = extract_canonical_4x3(te.M_raw, te.A_raw, "aist")

    fd_m4_tr, fd_a3_tr = extract_canonical_4x3(fd_tr.M_raw, fd_tr.A_raw, "finedance", fd_tr.flux)
    fd_m4_va, fd_a3_va = extract_canonical_4x3(fd_va.M_raw, fd_va.A_raw, "finedance", fd_va.flux)
    fd_m4_te, fd_a3_te = extract_canonical_4x3(fd_te.M_raw, fd_te.A_raw, "finedance", fd_te.flux)

    # Clip-standardized canonical 4x3 arrays
    a_c4 = (clip_zscore(aist_m4_tr), clip_zscore(aist_a3_tr), clip_zscore(aist_m4_va), clip_zscore(aist_a3_va), clip_zscore(aist_m4_te), clip_zscore(aist_a3_te))
    f_c4 = (clip_zscore(fd_m4_tr), clip_zscore(fd_a3_tr), clip_zscore(fd_m4_va), clip_zscore(fd_a3_va), clip_zscore(fd_m4_te), clip_zscore(fd_a3_te))

    def eval_transfer_direction(
        src_name: str, tgt_name: str,
        s_tr: v3.SplitData, s_va: v3.SplitData, s_te: v3.SplitData,
        t_te: v3.SplitData,
        s_c4: tuple[np.ndarray, ...], t_c4_te: tuple[np.ndarray, np.ndarray],
        raw_tcn_models: list[nn.Module],
    ) -> dict[str, Any]:
        # 1. Explicit 184-dim HistGB (full)
        h_full = v3.fit_shallow_models(s_tr, v3.IDX_FULL)
        p_hfull = np.mean([m.predict_proba(t_te.X)[:, 1] for m in h_full], axis=0)
        # 2. Explicit 162-dim Phase-only HistGB (scale-invariant, zero marginal summaries!)
        h_phase = v3.fit_shallow_models(s_tr, v3.IDX_PHASE)
        p_hphase = np.mean([m.predict_proba(t_te.X[:, v3.IDX_PHASE])[:, 1] for m in h_phase], axis=0)
        # 3. Explicit 162-dim Phase-only LR
        lr_phase = v3.fit_shallow_models(s_tr, v3.IDX_PHASE, logistic=True)
        p_lrphase = np.mean([clf.predict_proba(sc.transform(t_te.X[:, v3.IDX_PHASE]))[:, 1] for sc, clf in lr_phase], axis=0)
        # 4. Summary-only HistGB (22 dims) — control showing marginal statistics collapse across corpora!
        h_sum = v3.fit_shallow_models(s_tr, v3.IDX_SUM)
        p_hsum = np.mean([m.predict_proba(t_te.X[:, v3.IDX_SUM])[:, 1] for m in h_sum], axis=0)
        # 5. Canonical 4x3 clip-z Cross-correlation TCN (schema-aligned physical neural comparator)
        c4_models = [
            train_neural_cosine("Cross-correlation TCN", s_tr, s_va, s_te, sd, device,
                                lr=1.5e-3, max_epochs=80, patience=12, use_custom_arrays=s_c4)[0]
            for sd in v3.SEEDS
        ]
        p_c4_tcn = np.mean([v3.predict_neural(m.to(device), t_c4_te[0], t_c4_te[1], device)[0] for m in c4_models], axis=0)
        p_c4_in = np.mean([v3.predict_neural(m.to(device), s_c4[4], s_c4[5], device)[0] for m in c4_models], axis=0)
        for m in c4_models:
            m.cpu()
        # 6. Raw 36x14 Cross-correlation TCN (evaluated with target's own z-stats)
        p_raw_tcn = np.mean([v3.predict_neural(m.to(device), t_te.M_std, t_te.A_std, device)[0] for m in raw_tcn_models], axis=0)
        for m in raw_tcn_models:
            m.cpu()
        # 7. Training-free heuristics
        p_bas = t_te.bas
        p_vrx = t_te.vrx

        res = {}
        for label, probs in (
            ("Beat Align Score (zero-shot)", p_bas),
            ("Visual-rhythm xcorr (zero-shot)", p_vrx),
            ("Summary-only HistGB (22d)", p_hsum),
            ("Phase-only LR (162d)", p_lrphase),
            ("Phase-only HistGB (162d)", p_hphase),
            ("Phase-coupling HistGB (184d)", p_hfull),
            ("Raw 36x14 Cross-correlation TCN", p_raw_tcn),
            ("Canonical 4x3 Cross-correlation TCN", p_c4_tcn),
        ):
            # For raw scalar heuristics, evaluate rank metrics directly
            ev = v3.evaluate_predictions(t_te.y, t_te.corr, probs)
            mfar = compute_matched_far_metrics(t_te.y, t_te.corr, probs)
            res[label] = {"metrics": ev, "matched_far": mfar}
        res["canonical_4x3_tcn_in_domain_auroc"] = float(roc_auc_score(s_te.y, p_c4_in))
        # Paired cluster CI on target (Phase-only 162d HistGB vs Raw TCN & Canonical 4x3 TCN)
        res["paired_cis_all"] = {
            "phase162_vs_raw_tcn": paired_cluster_custom(t_te, t_te.music_id, p_hphase, p_raw_tcn, tuple(v3.CORRUPTION_KEYS), 9701),
            "phase162_vs_canonical_tcn": paired_cluster_custom(t_te, t_te.music_id, p_hphase, p_c4_tcn, tuple(v3.CORRUPTION_KEYS), 9702),
            "phase162_vs_summary": paired_cluster_custom(t_te, t_te.music_id, p_hphase, p_hsum, tuple(v3.CORRUPTION_KEYS), 9703),
        }
        v3.log(
            f"  Transfer {src_name} -> {tgt_name}: "
            f"Phase162-HistGB={res['Phase-only HistGB (162d)']['metrics']['auroc']:.3f} (coup={res['Phase-only HistGB (162d)']['metrics']['coupling_auroc_pooled']:.3f}) | "
            f"Full184-HistGB={res['Phase-coupling HistGB (184d)']['metrics']['auroc']:.3f} | "
            f"Canon4x3-TCN={res['Canonical 4x3 Cross-correlation TCN']['metrics']['auroc']:.3f} (in-dom={res['canonical_4x3_tcn_in_domain_auroc']:.3f}) | "
            f"Raw36x14-TCN={res['Raw 36x14 Cross-correlation TCN']['metrics']['auroc']:.3f} | "
            f"Summary22={res['Summary-only HistGB (22d)']['metrics']['auroc']:.3f}"
        )
        return res

    suite4 = {
        "aist_to_finedance": eval_transfer_direction("AIST++", "FineDance", tr, va, te, fd_te, a_c4, (f_c4[4], f_c4[5]), tcn_models_f0),
        "finedance_to_aist": eval_transfer_direction("FineDance", "AIST++", fd_tr, fd_va, fd_te, te, f_c4, (a_c4[4], a_c4[5]), fd_tcn_models),
    }
    v3.assert_no_nan_or_null(suite4)
    (OUT_DIR / "suite4_cross_corpus.json").write_text(json.dumps(suite4, indent=2))
    v3.log("Saved suite4_cross_corpus.json")

    # =====================================================================
    # SUITE 5: Real AIST++ Signal-Level Case Export for New Fig. 2
    # =====================================================================
    v3.log("=== Exporting real AIST++ test-split signal case for Fig. 2 ===")
    fig2_case = export_fig2_signal_case(motion, audio, te, tempo, stats, histgb_models_f0, tcn_models_f0, device)
    v3.assert_no_nan_or_null(fig2_case)
    (OUT_DIR / "fig2_signal_case.json").write_text(json.dumps(fig2_case, indent=2))
    v3.log(
        f"Saved fig2_signal_case.json: {fig2_case['seq_id']} ({fig2_case['bpm']:.1f} BPM, P={fig2_case['beat_period_frames']:.1f} fr) | "
        f"rho(0): aligned={fig2_case['conditions']['aligned']['xcorr_zero']:.3f}, "
        f"half={fig2_case['conditions']['half_beat']['xcorr_zero']:.3f}, "
        f"full={fig2_case['conditions']['full_beat']['xcorr_zero']:.3f}"
    )

    summary_v4 = {
        "runtime_sec": float(time.perf_counter() - t_start),
        "suite1_convergence": suite1,
        "suite2_phase_and_far": suite2,
        "suite3_window_length": suite3,
        "suite4_cross_corpus": suite4,
        "fig2_signal_case_summary": {k: v for k, v in fig2_case.items() if k != "conditions"},
    }
    v3.assert_no_nan_or_null(summary_v4)
    (OUT_DIR / "summary_v4.json").write_text(json.dumps(summary_v4, indent=2))
    v3.log(f"ALL RhySync supplementary experiments COMPLETE in {summary_v4['runtime_sec']:.1f}s!")


if __name__ == "__main__":
    main()
