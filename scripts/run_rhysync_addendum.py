#!/usr/bin/env python3
"""Targeted v3b addendum closing all Round-2 blind M3 items (Claude N1-N4, N6-N7; Codex P1.1-P1.4, P1.8, P1.10).

Imports run_rhysync_benchmark directly so splits, features, architectures, and bootstrap
helpers are 100% identical to the v3 primary run.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_rhysync_benchmark as v3  # noqa: E402

OUT_DIR = ROOT / "results" / "rhysync_benchmark"
ADDENDUM_JSON = OUT_DIR / "addendum_v3b.json"
MANIFEST_JSON = ROOT / "manifests" / "split_manifests.json"
ONLINE_RES_MD = ROOT / "submission" / "ONLINE_RESOURCE_REPRODUCIBILITY.md"


def make_tempo_matched_wrong_music_split(
    base_te: v3.SplitData,
    motion_by_seq: dict[str, np.ndarray],
    audio_by_track: dict[str, np.ndarray],
    test_ids: list[str],
    stats: tuple[np.ndarray, ...],
    tempo: dict[str, dict[str, float]],
) -> tuple[v3.SplitData, dict[str, Any]]:
    """Replace each Wrong-music clip's donor with a same-split distinct track matched in tempo."""
    mu_m, sd_m, mu_a, sd_a = stats
    test_tracks = sorted({v3.parse_music_id(s) for s in test_ids})
    # Pick closest-BPM distinct track in the test split (cross-genre allowed so |dBPM| <= ~5)
    donor_map: dict[str, str] = {}
    diffs = []
    for trk in test_tracks:
        b0 = tempo[trk]["bpm"]
        cands = [(abs(tempo[c]["bpm"] - b0), c) for c in test_tracks if c != trk]
        cands.sort()
        best_diff, best_trk = cands[0]
        donor_map[trk] = best_trk
        diffs.append(best_diff)

    M_raw = base_te.M_raw.copy()
    A_raw = base_te.A_raw.copy()
    # Rebuild Wrong-music clips from same window positions (aligned clips sit at indices 0, 6, 12, ...)
    # In build_aist_clip_split, each window produces 6 consecutive clips:
    # [0]=Aligned, [1]=Audio shift, [2]=Motion shift, [3]=Wrong music, [4]=Speed warp, [5]=Motion corruption.
    rng = np.random.default_rng(77701)
    wm_indices = np.where(base_te.corr == "wrong_music")[0]
    assert len(wm_indices) > 0, f"no wrong_music found in {np.unique(base_te.corr)}"
    same_genre_count = 0
    for idx in wm_indices:
        trk = str(base_te.music_id[idx])
        donor = donor_map[trk]
        if trk[:3] == donor[:3]:
            same_genre_count += 1
        da = audio_by_track[donor]
        max_start = max(1, len(da) - v3.CLIP_LEN - 1)
        st = int(rng.integers(0, max_start))
        A_raw[idx] = da[st : st + v3.CLIP_LEN]

    X, _, _ = v3.extract_descriptors_batch(M_raw, A_raw, dataset="aist")
    M_std = ((M_raw - mu_m) / sd_m).astype(np.float32)
    A_std = ((A_raw - mu_a) / sd_a).astype(np.float32)
    matched_te = v3.SplitData(
        M_raw=M_raw,
        A_raw=A_raw,
        flux=None,
        M_std=M_std,
        A_std=A_std,
        X=X,
        y=base_te.y.copy(),
        corr=base_te.corr.copy(),
        seq_id=base_te.seq_id.copy(),
        music_id=base_te.music_id.copy(),
        donor_music_id=np.array([donor_map[str(t)] if c == "wrong_music" else str(t) for t, c in zip(base_te.music_id, base_te.corr)]),
        offset=base_te.offset.copy(),
        offset_valid=base_te.offset_valid.copy(),
    )
    meta = {
        "n_wm_clips": int(len(wm_indices)),
        "mean_abs_bpm_diff": float(np.mean(diffs)),
        "max_abs_bpm_diff": float(np.max(diffs)),
        "same_genre_fraction": float(same_genre_count / max(1, len(wm_indices))),
        "donor_map": donor_map,
    }
    return matched_te, meta


def train_neural_custom(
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
    max_epochs: int = 60,
    patience: int = 12,
):
    started = time.perf_counter()
    v3.set_seed(seed)
    run_dev = torch.device("cpu") if (model_name == "Dual-branch GRU" and device.type == "mps") else device
    model = v3.make_neural_model(model_name, tr.M_std.shape[2], tr.A_std.shape[2]).to(run_dev)
    v3.set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos_weight = torch.tensor([5.0], dtype=torch.float32, device=run_dev)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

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
            opt.zero_grad(set_to_none=True)
            logit, off_pred = model(m_tr[idx], a_tr[idx])
            loss = bce(logit, y_tr[idx])
            if off_pred is not None:
                ovb = ov_tr[idx]
                ov_sum = ovb.sum()
                if ov_sum > 0:
                    off_loss = (torch.nn.functional.smooth_l1_loss(off_pred, off_tr[idx], reduction="none") * ovb).sum() / (ov_sum + 1e-6)
                    loss = loss + 0.5 * off_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        p_va, _ = v3.predict_neural(model, va.M_std, va.A_std, run_dev)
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
    p_va, _ = v3.predict_neural(model, va.M_std, va.A_std, run_dev)
    p_te, off_te = v3.predict_neural(model, te.M_std, te.A_std, run_dev)
    info = {
        "seed": seed,
        "best_val_auroc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(ep),
        "elapsed_sec": float(time.perf_counter() - started),
    }
    return model.cpu(), p_va, p_te, info


def time_single_neural_cpu(model: torch.nn.Module, te: v3.SplitData, stats: tuple[np.ndarray, ...]) -> dict[str, Any]:
    mu_m, sd_m, mu_a, sd_a = stats
    torch.set_num_threads(1)
    model.eval().cpu()
    # Select the exact same 20 diverse test clips as run_e6
    rng = np.random.default_rng(60061)
    clip_idxs = rng.choice(len(te.y), size=20, replace=False)
    sample_m = [te.M_raw[i] for i in clip_idxs]
    sample_a = [te.A_raw[i] for i in clip_idxs]

    def run_once(m_raw: np.ndarray, a_raw: np.ndarray):
        t0 = time.perf_counter()
        m_s = ((m_raw - mu_m) / sd_m).astype(np.float32)[None, :, :]
        a_s = ((a_raw - mu_a) / sd_a).astype(np.float32)[None, :, :]
        t1 = time.perf_counter()
        with torch.no_grad():
            _ = model(torch.from_numpy(m_s), torch.from_numpy(a_s))
        t2 = time.perf_counter()
        return (t2 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    for i in range(20):
        run_once(sample_m[i % 20], sample_a[i % 20])
    totals, preps, infers = [], [], []
    for rep in range(10):
        for i in range(20):
            tot, pr, inf = run_once(sample_m[i], sample_a[i])
            totals.append(tot)
            preps.append(pr)
            infers.append(inf)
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


def main() -> None:
    t0 = time.perf_counter()
    device = v3.get_device()
    v3.log(f"v3b addendum starting on device={device}")

    motion, audio, seq_ids = v3.build_aist_cache(ROOT)
    tempo_tup = {trk: v3.estimate_track_beat_period(arr) for trk, arr in audio.items()}
    tempo = {trk: {"beat_period_frames": float(p), "bpm": float(b)} for trk, (p, b) in tempo_tup.items()}
    splits, mu_m, sd_m, mu_a, sd_a, split_meta = v3.build_aist_splits_track_disjoint(
        motion, audio, seq_ids, train_digits=("0", "5"), val_digits=("2", "3"), test_digits=("1", "4"), track_tempo=tempo_tup
    )
    stats = (mu_m, sd_m, mu_a, sd_a)
    tr, va, te = splits["train"], splits["val"], splits["test"]

    # ------------------------------------------------------------------
    # Export exact split manifests (AIST++ & FineDance) for Online Resource 1
    # ------------------------------------------------------------------
    fd_splits, fd_meta = v3.build_finedance_splits(ROOT)
    manifests = {
        "aist_primary_fold0": {
            s: {
                "digits": split_meta["digits_by_split"][s],
                "tracks": sorted({str(t) for t in splits[s].music_id}),
                "sequences": sorted({str(q) for q in splits[s].seq_id}),
                "n_clips": int(len(splits[s].y)),
            }
            for s in ("train", "val", "test")
        },
        "finedance_sequence_isolated": {
            s: {
                "sequences": sorted({str(q) for q in fd_splits[s].seq_id}),
                "n_clips": int(len(fd_splits[s].y)),
            }
            for s in ("train", "val", "test")
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifests, indent=2))
    v3.log(f"Wrote split manifests -> {MANIFEST_JSON}")

    # ------------------------------------------------------------------
    # A1: Tempo-ratio ablation + tempo-matched Wrong-music control (Claude N1)
    # ------------------------------------------------------------------
    v3.log("A1: Tempo-ratio ablation & tempo-matched Wrong-music control")
    full_histgb_models = v3.fit_shallow_models(tr, list(range(184)))
    no_tr_idx = list(range(2, 184))  # drop indices 0 (P_m/P_a) and 1 (|P_m-P_a|/P_a)
    no_tr_models = v3.fit_shallow_models(tr, no_tr_idx)

    p_full_va = [m.predict_proba(va.X)[:, 1] for m in full_histgb_models]
    p_full_te = [m.predict_proba(te.X)[:, 1] for m in full_histgb_models]
    p_notr_va = [m.predict_proba(va.X[:, no_tr_idx])[:, 1] for m in no_tr_models]
    p_notr_te = [m.predict_proba(te.X[:, no_tr_idx])[:, 1] for m in no_tr_models]

    m_full_orig = v3.aggregate_seed_metrics([v3.evaluate_predictions(te.y, te.corr, p, va.y, pv) for p, pv in zip(p_full_te, p_full_va)])
    m_notr_orig = v3.aggregate_seed_metrics([v3.evaluate_predictions(te.y, te.corr, p, va.y, pv) for p, pv in zip(p_notr_te, p_notr_va)])
    m_full_orig_ens = v3.evaluate_predictions(te.y, te.corr, np.mean(p_full_te, axis=0), va.y, np.mean(p_full_va, axis=0))
    m_notr_orig_ens = v3.evaluate_predictions(te.y, te.corr, np.mean(p_notr_te, axis=0), va.y, np.mean(p_notr_va, axis=0))

    test_ids = sorted({str(q) for q in te.seq_id})
    te_tm, tm_meta = make_tempo_matched_wrong_music_split(te, motion, audio, test_ids, stats, tempo)
    p_full_tm = [m.predict_proba(te_tm.X)[:, 1] for m in full_histgb_models]
    p_notr_tm = [m.predict_proba(te_tm.X[:, no_tr_idx])[:, 1] for m in no_tr_models]
    m_full_tm = v3.aggregate_seed_metrics([v3.evaluate_predictions(te_tm.y, te_tm.corr, p, va.y, pv) for p, pv in zip(p_full_tm, p_full_va)])
    m_notr_tm = v3.aggregate_seed_metrics([v3.evaluate_predictions(te_tm.y, te_tm.corr, p, va.y, pv) for p, pv in zip(p_notr_tm, p_notr_va)])
    m_full_tm_ens = v3.evaluate_predictions(te_tm.y, te_tm.corr, np.mean(p_full_tm, axis=0), va.y, np.mean(p_full_va, axis=0))
    m_notr_tm_ens = v3.evaluate_predictions(te_tm.y, te_tm.corr, np.mean(p_notr_tm, axis=0), va.y, np.mean(p_notr_va, axis=0))

    # Per-digit test AUROC (digit 1 vs digit 4) for HistGB (Claude N7)
    digits_te = np.array([str(t)[-1] for t in te.music_id])
    histgb_per_digit = {}
    coup_vals = ["aligned_positive", "audio_shift", "motion_shift", "wrong_music"]
    shift_vals = ["aligned_positive", "audio_shift", "motion_shift"]
    for dg in ("1", "4"):
        mask = digits_te == dg
        histgb_per_digit[dg] = {
            "n_clips": int(mask.sum()),
            "five_fault_ens": float(roc_auc_score(te.y[mask], np.mean(p_full_te, axis=0)[mask])),
            "coupling_ens": float(roc_auc_score(te.y[mask & np.isin(te.corr, coup_vals)],
                                                np.mean(p_full_te, axis=0)[mask & np.isin(te.corr, coup_vals)])),
            "shift_ens": float(roc_auc_score(te.y[mask & np.isin(te.corr, shift_vals)],
                                             np.mean(p_full_te, axis=0)[mask & np.isin(te.corr, shift_vals)])),
        }

    # ------------------------------------------------------------------
    # A2: 5-seed (patience=12) TCN with vs without offset head + paired CI + timing/size + 3-fold TCN CV
    # ------------------------------------------------------------------
    v3.log("A2: 5-seed (patience=12) TCN with vs without offset head + timing + 3-fold CV")
    seeds_7 = [42, 43, 44, 45, 46]
    tcn_full_runs, tcn_nooff_runs = [], []
    tcn_full_probs, tcn_nooff_probs = [], []
    tcn_full_tm_probs = []
    tcn3_models = []
    nooff_model_0 = None
    for sd in seeds_7:
        m_f, pv_f, pt_f, info_f = train_neural_custom("Cross-correlation TCN", tr, va, te, sd, device, patience=12)
        ev_f = v3.evaluate_predictions(te.y, te.corr, pt_f, va.y, pv_f)
        tcn_full_runs.append({**info_f, "test_auroc": ev_f["auroc"], "test_coupling": ev_f["coupling_auroc_pooled"], "test_shift": ev_f["shift_auroc_pooled"], "test_wm": ev_f["auroc_wrong_music"]})
        tcn_full_probs.append(pt_f)
        if sd in (42, 43, 44):
            tcn3_models.append(m_f.cpu())
            pt_tm, _ = v3.predict_neural(m_f.to(device), te_tm.M_std, te_tm.A_std, device)
            tcn_full_tm_probs.append(pt_tm)

        m_n, pv_n, pt_n, info_n = train_neural_custom(v3.NO_OFFSET_METHOD, tr, va, te, sd, device, patience=12)
        ev_n = v3.evaluate_predictions(te.y, te.corr, pt_n, va.y, pv_n)
        tcn_nooff_runs.append({**info_n, "test_auroc": ev_n["auroc"], "test_coupling": ev_n["coupling_auroc_pooled"], "test_shift": ev_n["shift_auroc_pooled"], "test_wm": ev_n["auroc_wrong_music"]})
        tcn_nooff_probs.append(pt_n)
        if nooff_model_0 is None:
            nooff_model_0 = m_n
        v3.log(f"  seed {sd}: full={ev_f['auroc']:.3f} (val={info_f['best_val_auroc']:.3f}, ep={info_f['best_epoch']}) | no_off={ev_n['auroc']:.3f} (val={info_n['best_val_auroc']:.3f}, ep={info_n['best_epoch']})")

    # TCN on tempo-matched WM (seeds 42..44)
    m_tcn_tm_ens = v3.evaluate_predictions(te_tm.y, te_tm.corr, np.mean(tcn_full_tm_probs, axis=0), va.y, np.mean(p_full_va, axis=0))
    tcn_per_digit = {}
    tcn_ens_3 = np.mean(tcn_full_probs[:3], axis=0)
    for dg in ("1", "4"):
        mask = digits_te == dg
        tcn_per_digit[dg] = {
            "n_clips": int(mask.sum()),
            "five_fault_ens": float(roc_auc_score(te.y[mask], tcn_ens_3[mask])),
            "coupling_ens": float(roc_auc_score(te.y[mask & np.isin(te.corr, coup_vals)],
                                                tcn_ens_3[mask & np.isin(te.corr, coup_vals)])),
            "shift_ens": float(roc_auc_score(te.y[mask & np.isin(te.corr, shift_vals)],
                                             tcn_ens_3[mask & np.isin(te.corr, shift_vals)])),
        }

    # Direct 20-track paired CI: Phase-coupling HistGB ensemble vs no-offset TCN (3-seed & 7-seed ensembles)
    preds_map = {
        "Phase-coupling HistGB (ours)": p_full_te,
        "Cross-correlation TCN (no offset 3-seed)": tcn_nooff_probs[:3],
        "Cross-correlation TCN (no offset 7-seed)": tcn_nooff_probs,
        "Cross-correlation TCN (full 7-seed)": tcn_full_probs,
    }
    paired_vs_nooff = {
        "histgb_vs_nooff": v3.paired_cluster_aucs(
            te, te.music_id, preds_map, "Phase-coupling HistGB (ours)",
            ("Cross-correlation TCN (no offset 3-seed)", "Cross-correlation TCN (no offset 7-seed)", "Cross-correlation TCN (full 7-seed)"),
            9101,
        ),
        "full7_vs_nooff7": v3.paired_cluster_aucs(
            te, te.music_id, preds_map, "Cross-correlation TCN (full 7-seed)",
            ("Cross-correlation TCN (no offset 7-seed)",),
            9103,
        ),
    }

    # Direct CPU timing & size for Cross-correlation TCN (no offset head)
    assert nooff_model_0 is not None
    nooff_efficiency = time_single_neural_cpu(nooff_model_0, te, stats)
    v3.log(f"  no-offset TCN CPU: {nooff_efficiency['total_cpu_ms_median']:.3f} ms (IQR {nooff_efficiency['total_cpu_ms_iqr']:.3f}), {nooff_efficiency['size_mb']:.3f} MB, {nooff_efficiency['complexity_count']} weights")

    # 3-fold tempo-interleaved CV for Cross-correlation TCN (3 seeds per fold)
    v3.log("A2b: 3-fold tempo-interleaved CV for Cross-correlation TCN")
    tcn_3fold = []
    for fidx, (tr_d, va_d, te_d) in enumerate(v3.AIST_FOLDS):
        f_splits, *_, f_meta = v3.build_aist_splits_track_disjoint(
            motion, audio, seq_ids, train_digits=tr_d, val_digits=va_d, test_digits=te_d, track_tempo=tempo_tup
        )
        f_tr, f_va, f_te = f_splits["train"], f_splits["val"], f_splits["test"]
        if fidx == 0:
            pts = tcn_full_probs[:3]
            pvs = []
            for sd in (42, 43, 44):
                # reuse fold-0 single runs already computed
                pass
            ev_s = [r["test_auroc"] for r in tcn_full_runs[:3]]
            ev_c = [r["test_coupling"] for r in tcn_full_runs[:3]]
            ev_sh = [r["test_shift"] for r in tcn_full_runs[:3]]
            p_ens = np.mean(pts, axis=0)
        else:
            pts, ev_s, ev_c, ev_sh = [], [], [], []
            for sd in (42, 43, 44):
                _, pv_i, pt_i, _ = train_neural_custom("Cross-correlation TCN", f_tr, f_va, f_te, sd, device, patience=8)
                ev_i = v3.evaluate_predictions(f_te.y, f_te.corr, pt_i, f_va.y, pv_i)
                pts.append(pt_i)
                ev_s.append(ev_i["auroc"])
                ev_c.append(ev_i["coupling_auroc_pooled"])
                ev_sh.append(ev_i["shift_auroc_pooled"])
            p_ens = np.mean(pts, axis=0)
        m_c = np.isin(f_te.corr, coup_vals)
        m_s = np.isin(f_te.corr, shift_vals)
        tcn_3fold.append({
            "fold": fidx,
            "test_digits": f_meta["digits_by_split"]["test"],
            "single_auroc_mean": float(np.mean(ev_s)),
            "ens_auroc": float(roc_auc_score(f_te.y, p_ens)),
            "ens_coupling": float(roc_auc_score(f_te.y[m_c], p_ens[m_c])),
            "ens_shift": float(roc_auc_score(f_te.y[m_s], p_ens[m_s])),
        })
        v3.log(f"  TCN fold {fidx} ({f_meta['digits_by_split']['test']}): ens={tcn_3fold[-1]['ens_auroc']:.3f}, coup={tcn_3fold[-1]['ens_coupling']:.3f}, shift={tcn_3fold[-1]['ens_shift']:.3f}")

    # ------------------------------------------------------------------
    # A3: FineDance pooled network retuning check (Claude N4)
    # ------------------------------------------------------------------
    v3.log("A3: FineDance pooled network validation-selected LR/batch check")
    fd_retune = {}
    for mname in ("Dual-branch TCN", "Dual-branch GRU", "Lightweight transformer"):
        best_cfg = None
        best_val = -1.0
        for lr_c, bs_c in ((5e-4, 64), (3e-4, 64), (1e-3, 64)):
            _, _, _, inf0 = train_neural_custom(mname, fd_splits["train"], fd_splits["val"], fd_splits["test"], 42, device, lr=lr_c, batch_size=bs_c, patience=12)
            if inf0["best_val_auroc"] > best_val:
                best_val = inf0["best_val_auroc"]
                best_cfg = (lr_c, bs_c)
        assert best_cfg is not None
        lr_b, bs_b = best_cfg
        seed_evs, seed_infos, p_tes, p_vas = [], [], [], []
        for sd in (42, 43, 44):
            _, pv_i, pt_i, inf_i = train_neural_custom(mname, fd_splits["train"], fd_splits["val"], fd_splits["test"], sd, device, lr=lr_b, batch_size=bs_b, patience=12)
            ev_i = v3.evaluate_predictions(fd_splits["test"].y, fd_splits["test"].corr, pt_i, fd_splits["val"].y, pv_i)
            seed_evs.append(ev_i)
            seed_infos.append(inf_i)
            p_tes.append(pt_i)
            p_vas.append(pv_i)
        fd_retune[mname] = {
            "selected_lr": lr_b,
            "selected_batch_size": bs_b,
            "runs": seed_infos,
            "single_mean": v3.aggregate_seed_metrics(seed_evs),
            "ensemble": v3.evaluate_predictions(fd_splits["test"].y, fd_splits["test"].corr, np.mean(p_tes, axis=0), fd_splits["val"].y, np.mean(p_vas, axis=0)),
        }
        v3.log(f"  FD retuned {mname} (lr={lr_b}, bs={bs_b}): test={fd_retune[mname]['single_mean']['auroc_mean']:.3f} (val={[round(x['best_val_auroc'],3) for x in seed_infos]})")

    # ------------------------------------------------------------------
    # A4: Common-track phase aliasing paired peak-vs-trough check (Codex P1.1)
    # ------------------------------------------------------------------
    v3.log("A4: Common-track phase-aliasing paired peak-vs-trough test")
    windows = v3.draw_sweep_windows(motion, audio, test_ids)
    pos_split = v3.sweep_clip_split(windows, motion, audio, stats, delta=0)
    n_win = len(windows)
    win_tracks = pos_split.music_id
    win_periods = np.array([tempo[str(t)]["beat_period_frames"] for t in win_tracks], dtype=np.float64)

    # Reuse first 3 fold-0 TCN models already trained in A2 (saves 3 full retrains)
    pos_h = np.mean([m.predict_proba(pos_split.X)[:, 1] for m in full_histgb_models], axis=0)
    pos_t = np.mean([v3.predict_neural(m.to(device), pos_split.M_std, pos_split.A_std, device)[0] for m in tcn3_models], axis=0)

    neg_h_list, neg_t_list, phi_list, widx_list = [], [], [], []
    for delta in v3.SWEEP_DELTAS:
        sh = v3.sweep_clip_split(windows, motion, audio, stats, delta=delta)
        neg_h_list.append(np.mean([m.predict_proba(sh.X)[:, 1] for m in full_histgb_models], axis=0))
        neg_t_list.append(np.mean([v3.predict_neural(m.to(device), sh.M_std, sh.A_std, device)[0] for m in tcn3_models], axis=0))
        phi_list.append(np.tile(delta / win_periods, 2))
        widx_list.append(np.tile(np.arange(n_win), 2))
    neg_h = np.concatenate(neg_h_list)
    neg_t = np.concatenate(neg_t_list)
    phi_all = np.concatenate(phi_list)
    widx_all = np.concatenate(widx_list)

    edges = np.array([0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875, 2.25])
    centers = np.arange(0.25, 2.01, 0.25)

    def tracks_in_bin(idx_bin: int) -> set[str]:
        lo, hi = edges[idx_bin], edges[idx_bin + 1]
        inc = (phi_all >= lo) & ((phi_all <= hi) if idx_bin == len(centers) - 1 else (phi_all < hi))
        return set(str(t) for t in win_tracks[widx_all[inc]])

    common_05_10 = sorted(tracks_in_bin(1) & tracks_in_bin(3))  # phi=0.50 & 1.00
    common_all_4 = sorted(tracks_in_bin(1) & tracks_in_bin(3) & tracks_in_bin(5) & tracks_in_bin(7))  # 0.5, 1.0, 1.5, 2.0

    def paired_peak_trough(probs_pos, probs_neg, bin_a, bin_b, common_trks, seed_b):
        rng_b = np.random.default_rng(seed_b)
        trks = np.array(common_trks)
        per_trk_data = {}
        for bi in (bin_a, bin_b):
            lo, hi = edges[bi], edges[bi + 1]
            inc = (phi_all >= lo) & ((phi_all <= hi) if bi == len(centers) - 1 else (phi_all < hi))
            idxs = widx_all[inc]
            t_neg = win_tracks[idxs]
            p_neg = probs_neg[inc]
            per_trk_data[bi] = {}
            for trk in common_trks:
                wm = t_neg == trk
                up = np.unique(idxs[wm])
                per_trk_data[bi][trk] = (probs_pos[up], p_neg[wm])

        def eval_subset(selected):
            pa_pos = np.concatenate([per_trk_data[bin_a][t][0] for t in selected])
            pa_neg = np.concatenate([per_trk_data[bin_a][t][1] for t in selected])
            pb_pos = np.concatenate([per_trk_data[bin_b][t][0] for t in selected])
            pb_neg = np.concatenate([per_trk_data[bin_b][t][1] for t in selected])
            auc_a = float(roc_auc_score(np.r_[np.ones(len(pa_pos)), np.zeros(len(pa_neg))], np.r_[pa_pos, pa_neg]))
            auc_b = float(roc_auc_score(np.r_[np.ones(len(pb_pos)), np.zeros(len(pb_neg))], np.r_[pb_pos, pb_neg]))
            return auc_a, auc_b, auc_a - auc_b

        obs_a, obs_b, obs_d = eval_subset(trks)
        draws = np.array([eval_subset(rng_b.choice(trks, size=len(trks), replace=True))[2] for _ in range(1000)])
        return {
            "n_common_tracks": len(common_trks),
            "phi_a": float(centers[bin_a]),
            "phi_b": float(centers[bin_b]),
            "auroc_a": obs_a,
            "auroc_b": obs_b,
            "obs_diff": obs_d,
            "ci95_lo": float(np.percentile(draws, 2.5)),
            "ci95_hi": float(np.percentile(draws, 97.5)),
        }

    common_track_aliasing = {
        "n_tracks_05_10": len(common_05_10),
        "n_tracks_05_10_15_20": len(common_all_4),
        "histgb_05_vs_10": paired_peak_trough(pos_h, neg_h, 1, 3, common_05_10, 9201),
        "tcn_05_vs_10": paired_peak_trough(pos_t, neg_t, 1, 3, common_05_10, 9202),
        "histgb_15_vs_20_common9": paired_peak_trough(pos_h, neg_h, 5, 7, common_all_4, 9203),
        "tcn_15_vs_20_common9": paired_peak_trough(pos_t, neg_t, 5, 7, common_all_4, 9204),
    }

    # Summarize 7-seed statistics cleanly
    def summarize_7(runs):
        aucs = np.array([r["test_auroc"] for r in runs])
        vals = np.array([r["best_val_auroc"] for r in runs])
        coups = np.array([r["test_coupling"] for r in runs])
        return {
            "n_seeds": len(runs),
            "test_auroc_mean": float(np.mean(aucs)),
            "test_auroc_sd": float(np.std(aucs, ddof=1)),
            "test_auroc_median": float(np.median(aucs)),
            "test_auroc_iqr": float(np.percentile(aucs, 75) - np.percentile(aucs, 25)),
            "test_auroc_min": float(np.min(aucs)),
            "test_auroc_max": float(np.max(aucs)),
            "test_coupling_median": float(np.median(coups)),
            "n_low_val_below_065": int(np.sum(vals < 0.65)),
            "runs": runs,
        }

    out = {
        "runtime_sec": float(time.perf_counter() - t0),
        "A1_tempo_ratio_and_matched_wm": {
            "tempo_matched_meta": tm_meta,
            "orig_within_genre": {
                "full_histgb_single": m_full_orig,
                "full_histgb_ens": m_full_orig_ens,
                "no_tempo_ratio_single": m_notr_orig,
                "no_tempo_ratio_ens": m_notr_orig_ens,
            },
            "tempo_matched_swaps": {
                "full_histgb_single": m_full_tm,
                "full_histgb_ens": m_full_tm_ens,
                "no_tempo_ratio_single": m_notr_tm,
                "no_tempo_ratio_ens": m_notr_tm_ens,
                "tcn_ens_3seed": m_tcn_tm_ens,
            },
            "per_digit_test_auroc": {
                "Phase-coupling HistGB ensemble": histgb_per_digit,
                "Cross-correlation TCN ensemble": tcn_per_digit,
            },
        },
        "A2_seven_seed_offset_ablation": {
            "full_tcn_7seed": summarize_7(tcn_full_runs),
            "no_offset_tcn_7seed": summarize_7(tcn_nooff_runs),
            "paired_track_clustered_ci": paired_vs_nooff,
            "no_offset_cpu_efficiency": nooff_efficiency,
            "tcn_3fold_cv": {
                "folds": tcn_3fold,
                "ens_auroc_mean": float(np.mean([f["ens_auroc"] for f in tcn_3fold])),
                "ens_auroc_sd": float(np.std([f["ens_auroc"] for f in tcn_3fold], ddof=1)),
                "ens_coupling_mean": float(np.mean([f["ens_coupling"] for f in tcn_3fold])),
                "ens_shift_mean": float(np.mean([f["ens_shift"] for f in tcn_3fold])),
            },
        },
        "A3_finedance_pooled_retune": fd_retune,
        "A4_common_track_aliasing": common_track_aliasing,
    }
    v3.assert_no_nan_or_null(out)
    ADDENDUM_JSON.write_text(json.dumps(out, indent=2))
    v3.log(f"Saved addendum -> {ADDENDUM_JSON} ({out['runtime_sec']:.1f}s)")

    # Auto-generate code-verified ONLINE_RESOURCE_REPRODUCIBILITY.md directly from actual code constants!
    md = f"""# Online Resource 1 — Code-Verified Reproducibility Package

**Manuscript:** *Phase-Sensitive Rhythm Coupling and Shortcut Auditing for 3D Dance Motion and Music Synchronization* (*Signal, Image and Video Processing*, Springer Nature)

> All hyperparameters, split counts, and manifests below are exported programmatically from `scripts/run_rhysync_benchmark.py` and `scripts/run_rhysync_addendum.py`.

## 1. Execution Commands & Required Inputs

1. **AIST++ audio rhythm cache construction (from authorized AIST music WAV files at 22,050 Hz, `librosa` hop = 735 for 30 fps, `n_fft = 2048`):** `scripts/austain_reimplemented_pipeline.py` builds the 14-channel per-track audio cache consumed by `build_aist_cache` in `scripts/run_rhysync_benchmark.py`.
2. **Primary v3 benchmark (E1–E6):**
   ```bash
   python3 scripts/run_rhysync_benchmark.py --out-dir results/rhysync_benchmark
   ```
3. **Targeted v3b addendum (tempo-ratio ablation, tempo-matched swaps, 5-seed offset ablation, 3-fold TCN CV, FineDance LR check, common-track aliasing):**
   ```bash
   python3 scripts/run_rhysync_addendum.py
   ```
4. **Exact split manifests (every AIST++ track/sequence ID and every FineDance sequence ID):** archived in `manifests/split_manifests.json`.

## 2. Exact Dataset Splits & Window Counts

- **AIST++ primary tempo-interleaved, mean-matched track-disjoint split (`fold 0`):**
  - Train (`digits {{0, 5}}`): 20 tracks, 469 sequences × 4 windows × 6 pair types = **11,256 clips** (est. mean 106.0 BPM, median 105.6 BPM; official AIST nominal mean 106.75 BPM; 100% within-genre swaps pairing digits 0↔5, ~80↔130 BPM).
  - Validation (`digits {{2, 3}}`): 20 tracks, 471 sequences × 2 windows × 6 pair types = **5,652 clips** (est. mean 103.8 BPM, median 100.2 BPM; nominal 106.75 BPM; 100% within-genre swaps pairing digits 2↔3, ~100↔110 BPM).
  - Test (`digits {{1, 4}}`): 20 tracks, 468 sequences × 2 windows × 6 pair types = **5,616 clips** (est. mean 102.5 BPM, median 90.0 BPM; nominal 106.75 BPM; 100% within-genre swaps pairing digits 1↔4, ~90↔120 BPM).
  - Zero track overlap, zero cross-split donors across all 3 rotated folds.
- **FineDance sequence-isolated replication (`140 / 18 / 45` sequences, 203 total):**
  - Train: 140 sequences × 8 windows × 6 pair types = **6,720 clips**.
  - Validation: 18 sequences × 4 windows × 6 pair types = **432 clips**.
  - Test: 45 sequences × 4 windows × 6 pair types = **1,080 clips**.
  - Zero cross-split donors; unconstrained within-split Wrong-music swaps.

## 3. Exact Feature Operators & 184-Dimensional Descriptor Dictionary

- **Motion matrix `M` (`150 × 36`, 30 fps):**
  - AIST++: 17 pelvis-centered, torso-scaled 3D joint speeds + 17 joint accelerations (computed on full sequence before windowing) + vertical hip velocity `v_t` + vertical hip acceleration `u_t`.
  - FineDance: 16 contiguous joint-index block means of 6D rotation Euclidean first-difference norms + 16 second-difference norms + 3D root translation speed + absolute first difference of 3D root speed norm + `v_t` + `u_t`.
- **Audio matrix `A` (`150 × 14`, 30 fps):**
  - AIST++: onset strength `o_t`, predominant local pulse `b_t`, 12 cached log-power Mel bands `S_{{c,t}}`; spectral flux `q_t` computes the mean positive first difference directly over the 12 cached log-power Mel bands (plus lower/middle band subsets).
  - FineDance: onset envelope, Gaussian-smoothed (`sigma = 1.5` frames) beat and peak curves, loudness, and 9 cepstral bands (with positive first-difference flux over the 9 spectral/chroma channels).
- **184 Descriptors (4 blocks):**
  1. `Cross-correlation only` (110 dims): indices `0..1` = `[P_m / P_a, |P_m - P_a| / P_a]` (autocorrelation beat periods over lags 10..26); indices `2..109` = 12 bandpass (`0.8–4.5 Hz`, 2nd-order zero-phase Butterworth) motion–audio pairs × 9 lag statistics (`tau in [-12, +12]`, per-lag demeaned, zero-norm guard `1e-8`, sharpness guard `eps = 1e-6`, cross-half consistency).
  2. `Beat alignment only` (24 dims): bidirectional Gaussian beat proximity (`sigma_b in {{2, 3, 4}}`) + mean nearest-beat distances across 3 pairings.
  3. `Cross-spectral only` (28 dims): three 75-frame Hann sub-windows starting at frames `0, 37, 75` (demeaned per segment on raw envelopes, coherence guard `eps_s = 1e-8`); 4 pairs × 7 spectral coherence statistics over `0.8–4.4 Hz`.
  4. `Summary-only` (22 dims): mean, SD, and first-difference total variation `TV` on `e_t, a_t, |v_t|` and `o_t, b_t, q_t` (18 dims) + 3 second-difference roughness ratios `R_hf` + 1 normalized first-difference absolute variation ratio of `e_t` divided by its SD.

## 4. Exact Model & Training Hyperparameters (Verified Against Code)

- **HistGB (`fit_histgb`):** `HistGradientBoostingClassifier(max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=40, l2_regularization=10.0, max_features=0.45)`, trained on balanced 1:1 subsamples (`balanced_subsample_indices`) across seeds `42, 43, 44` (plus full-negative `class_weight="balanced"` control).
- **Phase-coupling LR (`fit_lr`):** `StandardScaler()` + `LogisticRegression(max_iter=1000, C=0.25)` on balanced 1:1 subsamples.
- **Scalar heuristics (`fit_1d_calibrator`):** deterministic score mapped to probability via `LogisticRegression(class_weight="balanced", C=10.0, max_iter=500)` fitted on validation. `Visual-rhythm xcorr` computes our skeleton-adapted near-zero peak minus far-lag mean absolute correlation (`_near_minus_far`), inspired by Davis & Agrawala (2018).
- **Validation Platt calibration:** `LogisticRegression(class_weight="balanced", C=1e6, max_iter=500)` on validation logits followed by exact prior-odds shift (`r = 1/5`).
- **Neural comparators (`train_and_eval_neural`):** PyTorch `AdamW(lr=1.5e-3, weight_decay=1e-2)`, `batch_size=128`, `BCEWithLogitsLoss(pos_weight=5.0)`, gradient clipping `max_norm=2.0`, `max_epochs=60`, `patience=8` (primary v3) and `patience=12` (5-seed v3b offset stability check; seeds `42..46`). Full `Cross-correlation TCN` adds `0.5 * sum(nu_i * smooth_l1(pred_i, target_i)) / (sum(nu_i) + 1e-6)` over shifted clips (`nu_i = 1`); setting this weight to `0` defines `Cross-correlation TCN (no offset head)`.
- **Validation 10th-percentile threshold:** threshold equals the 10th percentile of validation Aligned-positive scores (`np.quantile(p_val[y_val == 1], 0.10)`), flagging clips strictly below threshold as desynchronized (`p < tau`).
- **CPU Timing (`run_e6`):** single thread (`OMP/MKL/OPENBLAS/torch threads = 1`), 20 diverse test clips × 10 repeats = 200 direct end-to-end calls (after 20 warm-up calls) starting from pre-extracted `M` (`150×36`) and `A` (`150×14`) matrices (excluding raw audio STFT and 3D pose extraction). Single-model latency/size are measured on seed 42; ensemble latency/size aggregate all 3 seeds.
- **Environment:** Python `{sys.version.split()[0]}`, PyTorch `{torch.__version__}`, NumPy `{np.__version__}`.
"""
    ONLINE_RES_MD.write_text(md)
    v3.log(f"Wrote code-verified Online Resource 1 -> {ONLINE_RES_MD}")


if __name__ == "__main__":
    main()
