#!/usr/bin/env python3
"""Complete 3-fold rotated AIST++ CV + single-thread CPU latency/size for all 14 Table-1 models.

Supports parallel per-fold execution with immediate per-model checkpointing:
  python3 scripts/run_rhysync_full14_3fold.py --fold 0
  python3 scripts/run_rhysync_full14_3fold.py --fold 1
  python3 scripts/run_rhysync_full14_3fold.py --fold 2
  python3 scripts/run_rhysync_full14_3fold.py --latency
  python3 scripts/run_rhysync_full14_3fold.py --merge
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_rhysync_benchmark as v3
import run_rhysync_experiments as v4


OUT_DIR = ROOT / "results" / "rhysync_experiments"
OUT_PATH = OUT_DIR / "suite1_full14_3fold.json"

NEW_MODELS = [
    "Beat Align Score",
    "Visual rhythm correlation",
    "Kinematic summary HistGB",
    "Audio summary HistGB",
    "Stream summary HistGB",
    "Phase logistic regression",
    "Phase MLP",
    "Dual-branch TCN",
    "Dual-branch GRU",
    "Lightweight transformer",
]

ALL_14_ORDER = [
    "Beat Align Score",
    "Visual rhythm correlation",
    "Kinematic summary HistGB",
    "Audio summary HistGB",
    "Stream summary HistGB",
    "Phase logistic regression",
    "Phase MLP",
    "Dual-branch TCN",
    "Dual-branch GRU",
    "Lightweight transformer",
    "Cross-correlation TCN",
    "Phase HistGB (ours)",
    "Hybrid Phase-TCN (ours)",
    "Score-level fusion (ours)",
]


def _serialized_size_mb(obj: Any) -> float:
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)) / 1_000_000.0


def _assert_no_nan(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert np.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan(v, f"{path}[{i}]")


def summarize_3fold(folds: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_sd(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1))

    metrics_map = {
        "overall": [f["ensemble"]["auroc"] for f in folds],
        "coupling": [f["ensemble"]["coupling_auroc_pooled"] for f in folds],
        "shift": [f["ensemble"]["shift_auroc_pooled"] for f in folds],
        "integrity": [f["ensemble"]["integrity_auroc_macro"] for f in folds],
        "brier_prior_adj": [f["ensemble"]["brier_prior_adj"] for f in folds],
        "bacc": [f["ensemble"]["bacc"] for f in folds],
        "audio_shift": [f["ensemble"]["auroc_audio_shift"] for f in folds],
        "motion_shift": [f["ensemble"]["auroc_motion_shift"] for f in folds],
        "wrong_music": [f["ensemble"]["auroc_wrong_music"] for f in folds],
        "speed_warp": [f["ensemble"]["auroc_speed_warp"] for f in folds],
        "motion_noise": [f["ensemble"]["auroc_motion_corruption"] for f in folds],
        "tpr10_coupling": [f["ensemble_matched_far"]["det_at_far10_coupling"] for f in folds],
        "pauc10_coupling": [f["ensemble_matched_far"]["pauroc10_std_coupling"] for f in folds],
    }
    summary: dict[str, Any] = {"folds": folds}
    for k, vals in metrics_map.items():
        m, s = mean_sd(vals)
        summary[f"{k}_mean"] = m
        summary[f"{k}_sd"] = s
    return summary


def run_single_fold(fidx: int) -> None:
    ckpt_path = OUT_DIR / f"full14_fold{fidx}.json"
    saved: dict[str, Any] = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {}
    device = v3.get_device()
    tr_d, va_d, te_d = v3.AIST_FOLDS[fidx]
    v3.log(f"[Fold {fidx}] starting on device={device} (train={tr_d}, val={va_d}, test={te_d})")

    motion, audio, seq_ids = v3.build_aist_cache(ROOT)
    tempo_tup = {trk: v3.estimate_track_beat_period(arr) for trk, arr in audio.items()}
    splits, *_ = v3.build_aist_splits_track_disjoint(
        motion, audio, seq_ids, train_digits=tr_d, val_digits=va_d, test_digits=te_d, track_tempo=tempo_tup
    )
    tr, va, te = splits["train"], splits["val"], splits["test"]

    def save_ckpt(label: str, rec: dict[str, Any]) -> None:
        saved[label] = rec
        ckpt_path.write_text(json.dumps(saved, indent=2))
        v3.log(
            f"[Fold {fidx}] saved {label}: overall={rec['ensemble']['auroc']:.3f} "
            f"cpl={rec['ensemble']['coupling_auroc_pooled']:.3f} shf={rec['ensemble']['shift_auroc_pooled']:.3f}"
        )

    for label, v3_name in (
        ("Beat Align Score", "Beat Align Score"),
        ("Visual rhythm correlation", "Visual-rhythm xcorr"),
    ):
        if label in saved:
            continue
        _, pvs, pts, _ = v3.fit_method(v3_name, splits, device)
        ev = v3.evaluate_predictions(te.y, te.corr, pts[0], va.y, pvs[0])
        mfar = v4.compute_matched_far_metrics(te.y, te.corr, pts[0])
        save_ckpt(label, {"fold": fidx, "test_digits": list(te_d), "ensemble": ev, "ensemble_matched_far": mfar})

    for label, v3_name in (
        ("Kinematic summary HistGB", "Motion-only summary HistGB"),
        ("Audio summary HistGB", "Audio-only summary HistGB"),
        ("Stream summary HistGB", "Summary-only HistGB"),
        ("Phase logistic regression", "Phase-coupling LR"),
    ):
        if label in saved:
            continue
        _, pvs, pts, _ = v3.fit_method(v3_name, splits, device)
        s_evs = [v3.evaluate_predictions(te.y, te.corr, pt, va.y, pv) for pv, pt in zip(pvs, pts)]
        e_ev = v3.evaluate_predictions(te.y, te.corr, np.mean(pts, axis=0), va.y, np.mean(pvs, axis=0))
        mfar = v4.compute_matched_far_metrics(te.y, te.corr, np.mean(pts, axis=0))
        save_ckpt(
            label,
            {
                "fold": fidx,
                "test_digits": list(te_d),
                "single": v3.aggregate_seed_metrics(s_evs),
                "ensemble": e_ev,
                "ensemble_matched_far": mfar,
            },
        )

    if "Phase MLP" not in saved:
        pvs_mlp, pts_mlp, mlp_runs = [], [], []
        for sd in v3.SEEDS:
            pv, pt, info = v4.fit_phase_mlp(tr, va, te, sd, device)
            pvs_mlp.append(pv); pts_mlp.append(pt); mlp_runs.append(info)
        s_evs = [v3.evaluate_predictions(te.y, te.corr, pt, va.y, pv) for pv, pt in zip(pvs_mlp, pts_mlp)]
        e_ev = v3.evaluate_predictions(te.y, te.corr, np.mean(pts_mlp, axis=0), va.y, np.mean(pvs_mlp, axis=0))
        mfar = v4.compute_matched_far_metrics(te.y, te.corr, np.mean(pts_mlp, axis=0))
        save_ckpt(
            "Phase MLP",
            {
                "fold": fidx,
                "test_digits": list(te_d),
                "single": v3.aggregate_seed_metrics(s_evs),
                "ensemble": e_ev,
                "ensemble_matched_far": mfar,
                "runs": mlp_runs,
            },
        )

    for mname in ("Dual-branch TCN", "Dual-branch GRU", "Lightweight transformer"):
        if mname in saved:
            continue
        pvs, pts, runs = [], [], []
        for sd in v3.SEEDS:
            _, pv, pt, info = v4.train_neural_cosine(
                mname, tr, va, te, sd, device, lr=1.5e-3, max_epochs=100, patience=15, batch_size=128
            )
            pvs.append(pv); pts.append(pt); runs.append(info)
            v3.log(f"[Fold {fidx}] {mname} seed {sd}: val={info['best_val_auroc']:.3f} ep={info['best_epoch']}/{info['stopped_epoch']} cap={info['hit_epoch_cap']}")
        s_evs = [v3.evaluate_predictions(te.y, te.corr, pt, va.y, pv) for pv, pt in zip(pvs, pts)]
        e_ev = v3.evaluate_predictions(te.y, te.corr, np.mean(pts, axis=0), va.y, np.mean(pvs, axis=0))
        mfar = v4.compute_matched_far_metrics(te.y, te.corr, np.mean(pts, axis=0))
        save_ckpt(
            mname,
            {
                "fold": fidx,
                "test_digits": list(te_d),
                "single": v3.aggregate_seed_metrics(s_evs),
                "ensemble": e_ev,
                "ensemble_matched_far": mfar,
                "runs": runs,
            },
        )
    v3.log(f"[Fold {fidx}] COMPLETE -> {ckpt_path}")


def run_latency() -> None:
    lat_path = OUT_DIR / "full14_extra_latency.json"
    device = v3.get_device()
    motion, audio, seq_ids = v3.build_aist_cache(ROOT)
    tempo_tup = {trk: v3.estimate_track_beat_period(arr) for trk, arr in audio.items()}
    tr_d, va_d, te_d = v3.AIST_FOLDS[0]
    splits, mu_m, sd_m, mu_a, sd_a, _ = v3.build_aist_splits_track_disjoint(
        motion, audio, seq_ids, train_digits=tr_d, val_digits=va_d, test_digits=te_d, track_tempo=tempo_tup
    )
    tr, va, te = splits["train"], splits["val"], splits["test"]

    rng = np.random.default_rng(20260601)
    tracks = np.unique(te.music_id)
    kinds = ("aligned_positive", *v3.CORRUPTION_KEYS)
    clip_indices = [
        int(rng.choice(np.flatnonzero((te.music_id == tid) & (te.corr == kinds[i % len(kinds)]))))
        for i, tid in enumerate(tracks)
    ]
    clips = [(te.M_raw[i], te.A_raw[i]) for i in clip_indices]

    v3.set_seed(42)
    sc = StandardScaler()
    X_tr = np.clip(sc.fit_transform(tr.X), -10.0, 10.0).astype(np.float32)
    X_va = np.clip(sc.transform(va.X), -10.0, 10.0).astype(np.float32)
    mlp = v4.PhaseMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))
    xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(tr.y.astype(np.float32)).to(device)
    xv = torch.from_numpy(X_va).to(device)
    best_auc, best_st, no_imp = -1.0, None, 0
    for ep in range(1, 81):
        mlp.train()
        perm = torch.randperm(len(yt), device=device)
        for i in range(0, len(yt), 128):
            idx = perm[i : i + 128]
            opt.zero_grad(set_to_none=True)
            bce(mlp(xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
        mlp.eval()
        with torch.no_grad():
            pv = torch.sigmoid(mlp(xv)).cpu().numpy()
        auc = float(v3.roc_auc_score(va.y, pv))
        if auc > best_auc + 1e-4:
            best_auc, no_imp = auc, 0
            best_st = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= 12:
                break
    mlp.load_state_dict(best_st)
    mlp = mlp.cpu().eval()

    histgb = v3.fit_shallow_models(tr, v3.IDX_FULL)[0]
    tcn, pv_t, _, _ = v4.train_neural_cosine(
        "Cross-correlation TCN", tr, va, te, 42, device, lr=1.5e-3, max_epochs=100, patience=15, batch_size=128
    )
    tcn = tcn.cpu().eval()
    pv_h = histgb.predict_proba(va.X)[:, 1]
    def _to_logit(p):
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc))
    meta = LogisticRegression(class_weight="balanced", C=1.0, max_iter=500)
    meta.fit(np.column_stack([_to_logit(pv_h), _to_logit(pv_t)]), va.y)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    out: dict[str, dict[str, float]] = {}
    try:
        with threadpool_limits(limits=1):
            @torch.no_grad()
            def run_mlp(m, a):
                desc = v3.extract_descriptor_single(m, a, "aist")[0].reshape(1, -1)
                x = np.clip(sc.transform(desc), -10.0, 10.0).astype(np.float32)
                return torch.sigmoid(mlp(torch.from_numpy(x)))

            @torch.no_grad()
            def run_fusion(m, a):
                desc = v3.extract_descriptor_single(m, a, "aist")[0].reshape(1, -1)
                ph = histgb.predict_proba(desc)[:, 1]
                mt = torch.from_numpy(((m - mu_m) / sd_m)[None])
                at = torch.from_numpy(((a - mu_a) / sd_a)[None])
                logit_t, _ = tcn(mt, at)
                pt = torch.sigmoid(logit_t).numpy()
                z = np.column_stack([_to_logit(ph), _to_logit(pt)])
                return meta.predict_proba(z)[:, 1]

            for label, fn, size_obj in (
                ("Phase MLP", run_mlp, (sc, mlp.state_dict())),
                ("Score-level fusion (ours)", run_fusion, (histgb, tcn.state_dict(), meta)),
            ):
                for m, a in clips:
                    fn(m, a)
                times = []
                for _ in range(10):
                    for m, a in clips:
                        t0 = time.perf_counter_ns()
                        fn(m, a)
                        times.append((time.perf_counter_ns() - t0) / 1e6)
                assert len(times) == 200
                out[label] = {
                    "total_cpu_ms_median": float(np.median(times)),
                    "total_cpu_ms_iqr": float(np.percentile(times, 75) - np.percentile(times, 25)),
                    "serialized_size_mb": float(_serialized_size_mb(size_obj)),
                }
                v3.log(
                    f"[Latency] {label}: {out[label]['total_cpu_ms_median']:.2f} "
                    f"({out[label]['total_cpu_ms_iqr']:.2f}) ms | {out[label]['serialized_size_mb']:.2f} MB"
                )
    finally:
        torch.set_num_threads(prev_threads)
    lat_path.write_text(json.dumps(out, indent=2))
    v3.log(f"[Latency] COMPLETE -> {lat_path}")


def run_merge() -> None:
    s1 = json.loads((OUT_DIR / "suite1_convergence.json").read_text())
    existing_flagships = {
        "Cross-correlation TCN": s1["aist_3fold_fair_cv"]["Cross-correlation TCN (cosine)"]["folds"],
        "Phase HistGB (ours)": s1["aist_3fold_fair_cv"]["Phase-coupling HistGB (ours)"]["folds"],
        "Hybrid Phase-TCN (ours)": s1["aist_3fold_fair_cv"]["Hybrid Phase-TCN (ours)"]["folds"],
        "Score-level fusion (ours)": s1["aist_3fold_fair_cv"]["Late-Fusion HistGB+TCN (ours)"]["folds"],
    }
    fold_ckpts = [json.loads((OUT_DIR / f"full14_fold{i}.json").read_text()) for i in range(3)]
    extra_latency = json.loads((OUT_DIR / "full14_extra_latency.json").read_text())

    models_summary: dict[str, Any] = {}
    for m in ALL_14_ORDER:
        if m in existing_flagships:
            folds = existing_flagships[m]
        else:
            folds = [fc[m] for fc in fold_ckpts]
        models_summary[m] = summarize_3fold(folds)

    v3_eff_map: dict[str, dict[str, str]] = {}
    with (ROOT / "results" / "rhysync_benchmark" / "e6_efficiency.csv").open() as f:
        for row in csv.DictReader(f):
            v3_eff_map[row["method"]] = row

    s2 = json.loads((OUT_DIR / "suite2_phase_and_far.json").read_text())
    hy = s2["hybrid_cpu_efficiency"]

    v3_name_lookup = {
        "Beat Align Score": "Beat Align Score",
        "Visual rhythm correlation": "Visual-rhythm xcorr",
        "Kinematic summary HistGB": "Motion-only summary HistGB",
        "Audio summary HistGB": "Audio-only summary HistGB",
        "Stream summary HistGB": "Summary-only HistGB",
        "Phase logistic regression": "Phase-coupling LR",
        "Dual-branch TCN": "Dual-branch TCN",
        "Dual-branch GRU": "Dual-branch GRU",
        "Lightweight transformer": "Lightweight transformer",
        "Cross-correlation TCN": "Cross-correlation TCN",
        "Phase HistGB (ours)": "Phase-coupling HistGB (ours)",
    }
    latency_all: dict[str, dict[str, float]] = {}
    for m in ALL_14_ORDER:
        if m in extra_latency:
            latency_all[m] = extra_latency[m]
        elif m == "Hybrid Phase-TCN (ours)":
            latency_all[m] = {
                "total_cpu_ms_median": float(hy["total_cpu_ms_median"]),
                "total_cpu_ms_iqr": float(hy["total_cpu_ms_iqr"]),
                "serialized_size_mb": float(hy["size_mb"]),
            }
        else:
            r = v3_eff_map[v3_name_lookup[m]]
            latency_all[m] = {
                "total_cpu_ms_median": float(r["total_cpu_ms_median"]),
                "total_cpu_ms_iqr": float(r["total_cpu_ms_iqr"]),
                "serialized_size_mb": float(r["size_mb"]),
            }

    payload = {
        "protocol": "AIST++ 3-fold rotated track-disjoint CV (uniform CosineAnnealingLR, max_epochs=100, patience=15)",
        "model_order": ALL_14_ORDER,
        "models_3fold": models_summary,
        "latency_cpu_1thread": latency_all,
    }
    _assert_no_nan(payload)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print("\n=== 14-MODEL 3-FOLD CV SUMMARY (ZERO NaN / ZERO MISSING) ===")
    for m in ALL_14_ORDER:
        d = models_summary[m]
        lat = latency_all[m]
        print(
            f"{m:28s} | All={d['overall_mean']:.3f}±{d['overall_sd']:.3f} | "
            f"Cpl={d['coupling_mean']:.3f} | Shf={d['shift_mean']:.3f} | "
            f"TPR10={d['tpr10_coupling_mean']:.3f} | pAUC={d['pauc10_coupling_mean']:.3f} | "
            f"Brier={d['brier_prior_adj_mean']:.3f} | {lat['total_cpu_ms_median']:.2f}({lat['total_cpu_ms_iqr']:.2f})ms / {lat['serialized_size_mb']:.2f}MB"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=(0, 1, 2))
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.fold is not None:
        run_single_fold(args.fold)
    elif args.latency:
        run_latency()
    elif args.merge:
        run_merge()
    else:
        for i in range(3):
            run_single_fold(i)
        run_latency()
        run_merge()


if __name__ == "__main__":
    main()
