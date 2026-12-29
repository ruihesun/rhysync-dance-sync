# RhySync: Explicit Rhythm Features and Temporal Fusion for 3D Dance and Music Synchronization

This repository provides the anonymized evaluation code, track-disjoint split manifests, and figure generation scripts accompanying the manuscript **"Explicit Rhythm Features and Temporal Fusion for 3D Dance and Music Synchronization"**.

## Repository Structure

```text
.
├── manifests/
│   └── split_manifests.json              # AIST++ 3-fold track-disjoint splits & FineDance 140/18/45 split
├── scripts/
│   ├── run_rhysync_benchmark.py          # 184-dim explicit rhythm descriptors, baselines, SyncNet-TCN, RhySync
│   ├── run_rhysync_addendum.py           # Cross-genre & nominal iso-tempo controls, calibration & bootstrap CIs
│   ├── run_rhysync_experiments.py        # 2x2 shortcut audit, beat-phase aliasing, window sweeps, transfer
│   ├── run_rhysync_full14_3fold.py       # Full 14-model 3-fold rotated AIST++ benchmark
│   ├── generate_fig1_overview.py         # Figure 1 (protocol & architecture overview)
│   ├── generate_fig2_signal_mechanism.py # Figure 2 (real-signal phase attenuation & Welch coherency)
│   ├── generate_fig3_shortcut_stress.py  # Figure 3 (shortcut audit, per-fault dispersion, kinematic stress)
│   └── generate_fig4_aliasing_transfer.py # Figure 4 (beat-phase aliasing, window sweeps, transfer, CPU cost)
├── requirements.txt
└── README.md
```

## Datasets

This study uses exclusively publicly released, de-identified 3D dance motion and music corpora:
- **AIST++** (3D skeletal keypoints, 1,408 sequences, 60 tracks across 10 genres) and **AIST Dance Video Database** music audio.
- **FineDance** (public 7.7-hour subset, 203 sequences, 52 six-dimensional joint rotations and 35-dimensional music features).

Raw third-party datasets are not redistributed here; please obtain them from their official release portals and place them under `data/` according to the directory layout expected by `scripts/run_rhysync_benchmark.py`.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing Core Benchmarks

1. **AIST++ 3-fold track-disjoint benchmark (14 models):**
   ```bash
   python3 scripts/run_rhysync_full14_3fold.py
   ```
2. **Shortcut audit, beat-phase aliasing, window sweeps, and cross-corpus transfer:**
   ```bash
   python3 scripts/run_rhysync_experiments.py
   python3 scripts/run_rhysync_addendum.py
   ```

## Anonymity & License

This release is anonymized for double-blind peer review. Code is released under the MIT License.
