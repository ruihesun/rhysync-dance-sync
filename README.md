# RhySync: Explicit Rhythm Features and Temporal Fusion for 3D Dance and Music Synchronization

This repository provides the anonymized evaluation code, track-disjoint split manifests, and figure generation scripts accompanying the manuscript **"Explicit Rhythm Features and Temporal Fusion for 3D Dance and Music Synchronization"**.

## Repository Structure

```text
.
├── manifests/
│   └── split_manifests.json               # AIST++ 3-fold track-disjoint splits & FineDance 140/18/45 split
├── scripts/
│   ├── run_rhysync_benchmark.py           # 184-dim explicit rhythm descriptors, baselines, SyncNet-TCN, RhySync
│   ├── run_rhysync_addendum.py            # Cross-genre & nominal iso-tempo controls, calibration & bootstrap CIs
│   ├── run_rhysync_experiments.py         # 2x2 shortcut audit, beat-phase aliasing, window sweeps, transfer
│   ├── run_rhysync_full14_3fold.py        # Full 14-model 3-fold rotated AIST++ benchmark
│   ├── generate_fig1_overview.py          # Figure 1 (protocol & architecture overview)
│   ├── generate_fig2_signal_mechanism.py  # Figure 2 (real-signal phase attenuation & Welch coherency)
│   ├── generate_fig3_base.py              # Shared Figure 3 data loader & plotting helpers
│   ├── generate_fig3_shortcut_stress.py   # Figure 3 (shortcut audit, per-fault dispersion, kinematic stress)
│   ├── generate_fig4_base.py              # Shared Figure 4 data loader & plotting helpers
│   └── generate_fig4_aliasing_transfer.py # Figure 4 (beat-phase aliasing, window sweeps, transfer, CPU cost)
├── requirements.txt
└── README.md
```

## Datasets & Preprocessing Prerequisites

This study uses exclusively publicly released, de-identified 3D dance motion and music corpora:
- **AIST++** (35 professional street dancers, 1,408 sequences, 60 tracks across 10 street dance genres) and **AIST Dance Video Database** music audio (22,050 Hz mono WAV, 735-sample hop at 30 fps, 2,048-point STFT).
- **FineDance** (public 7.7-hour subset, 203 sequences spanning 22 genres, 52 six-dimensional joint rotations and 35-dimensional music features).

Raw third-party datasets are not redistributed here; please obtain them from their official release portals and place pre-extracted 30 fps motion and acoustic caches under `data/` according to the directory layout expected by `scripts/run_rhysync_benchmark.py`.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Execution Order

1. **Primary benchmark (Fold-0 models, ablations, FineDance replication, and CPU latency):**
   ```bash
   python3 scripts/run_rhysync_benchmark.py --out-dir results/rhysync_benchmark
   ```
2. **Shortcut audit, beat-phase aliasing, window sweeps, and cross-corpus transfer:**
   ```bash
   python3 scripts/run_rhysync_experiments.py
   ```
3. **Full 14-model 3-fold rotated AIST++ benchmark:**
   ```bash
   python3 scripts/run_rhysync_full14_3fold.py
   ```
4. **Tempo-matched / nominal iso-tempo controls and paired cluster bootstrap CIs:**
   ```bash
   python3 scripts/run_rhysync_addendum.py
   ```
5. **Publication figures (Figures 1–4):**
   ```bash
   python3 scripts/generate_fig1_overview.py
   python3 scripts/generate_fig2_signal_mechanism.py
   python3 scripts/generate_fig3_shortcut_stress.py
   python3 scripts/generate_fig4_aliasing_transfer.py
   ```

## Anonymity & License

This release is anonymized for double-blind peer review. Code is released under the MIT License.
