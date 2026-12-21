# Validation report

This document reports the checks that go beyond the default train/test split. Every number below is
reproducible from the committed scripts and is stored as raw JSON in
[`validation.json`](validation.json) and [`federated.json`](federated.json).

The short version: the default benchmark is not a single lucky seed. Supervised performance holds
across five fresh seeds and across an unseen mission-family geometry, and transfers with a visible
domain-shift penalty to an independently coded second simulator. The LSTM autoencoder is the best
unsupervised ranker on both the primary test split and the cross-source test.

## 1. What was fixed after review

The earlier unsupervised pipeline fitted its `StandardScaler` on the mixed training split, which
let anomaly statistics influence the normal-only comparison. **Fixed:** the scaler is now fitted only
on normal training windows (`metadata["scaler_scope"] == "normal_train_only"`), and the LSTM
sequence normalisation follows the same rule. A regression test verifies the scaler mean/scale
against the normal training subset and confirms they differ from the mixed split. The default
benchmark numbers below are regenerated from that corrected pipeline.

## 2. Multi-seed validation (5 seeds)

Each seed regenerates 110 missions (10 normal per family + 10 per anomaly class), rebuilds the
window/sequence tensors, and retrains all four detectors from scratch. Seeds:
`20261220, 7, 42, 1234, 2026`. Values are mean ± population standard deviation across the five runs;
supervised metrics use the held-out test split of each run.

| Metric | Mean ± std |
|---|---:|
| Supervised accuracy | **0.982 ± 0.003** |
| Supervised macro-F1 | **0.935 ± 0.014** |
| Anomaly precision | 0.935 ± 0.015 |
| Anomaly recall | 0.920 ± 0.027 |
| Anomaly F1 | **0.927 ± 0.013** |
| Anomaly ROC-AUC | **0.997 ± 0.001** |
| False-positive rate | 0.009 ± 0.002 |

| Unsupervised detector (normal-only training) | ROC-AUC | Recall @ q99 | F1 @ q99 |
|---|---:|---:|---:|
| MLP autoencoder | 0.975 ± 0.009 | 0.592 ± 0.099 | 0.683 ± 0.061 |
| LSTM autoencoder | 0.973 ± 0.004 | 0.490 ± 0.037 | 0.603 ± 0.033 |
| Isolation Forest | 0.925 ± 0.014 | 0.210 ± 0.024 | 0.325 ± 0.030 |

The default single-seed run (macro-F1 0.919) sits below the five-seed mean (0.935), so the mean is
not inflated by a lucky seed; quote the mean as the main estimate. Unsupervised thresholded recall has
much more run-to-run variance than ROC-AUC, as expected from a 99th-percentile threshold calibrated
on normal windows.

## 3. Unseen trajectory geometry (leave-one-family-out)

For each of the five mission families, the model is trained on the **training split of the other
four families** and tested on **all missions of the held-out family**. The held-out family geometry
is never seen during training. Permutation importance is skipped for these runs; everything else is
identical to the main benchmark.

| Held-out family | Train → test windows | Macro-F1 | Anomaly F1 | IF AUC | MLP AE AUC | LSTM AE AUC |
|---|---:|---:|---:|---:|---:|---:|
| `survey` | 1,575 → 823 | 0.876 | 0.798 | 0.941 | 0.987 | 0.988 |
| `corridor` | 1,957 → 540 | 0.960 | 0.952 | 0.926 | 0.975 | 0.968 |
| `perimeter` | 1,767 → 584 | 0.931 | 0.919 | 0.933 | 0.972 | 0.976 |
| `delivery` | 1,990 → 481 | 0.905 | 0.914 | 0.920 | 0.969 | 0.962 |
| `orbit` | 1,843 → 708 | 0.915 | 0.904 | 0.918 | 0.951 | 0.936 |
| **Mean** | — | **0.918 ± 0.028** | **0.897 ± 0.052** | — | — | — |

Every family remains well above chance; the serpentine `survey` geometry is the hardest transfer
target (macro-F1 0.876). This is a genuinely unseen-route test, though the anomaly mechanisms and
telemetry schema are shared with training by design.

## 4. Independent second telemetry source

`alt_pure_pursuit_v1` (`src/offcourse/alt_source.py`) is a separately written simulator that produces
the same 28 telemetry columns through a different pipeline:

- **Unseen geometries**: `figure8`, ascending `spiral`, and zig-zag `cascade` (none is in the primary
  five mission families).
- **Different controller/dynamics**: pure-pursuit target bearing, first-order turn-rate lag,
  airspeed lag, different waypoint acceptance radius, hold time, cruise speeds and mission lengths.
- **Different sensors**: independent noise levels, wind model, motor mixing, battery drain, plus its
  own implementations and parameter planner for all six anomaly classes.
- **Split**: 36 missions (4 normal per shape + 4 per anomaly class, 12 + 24) and 2,011 windows; all
  are used as the external test set.

The supervised classifier and every unsupervised model are trained on the **primary simulator's
training split only** and evaluated unchanged on the alternate source:

| Detector | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervised) | — | 0.821 | 0.847 | 0.989 | 0.009 |
| MLP autoencoder | — | 0.497 | 0.576 | 0.900 | 0.018 |
| LSTM autoencoder | — | 0.455 | 0.567 | **0.960** | 0.012 |
| Isolation Forest | — | 0.524 | 0.444 | 0.797 | 0.065 |

Supervised accuracy on the alternate source is 0.977 and macro-F1 is **0.829**. Per-class F1
exposes the domain shift:

| Fault | Supervised F1 on alternate source |
|---|---:|
| `gps_jamming` | 0.94 |
| `motor_fault` | 0.91 |
| `compass_fault` | 0.86 |
| `gps_spoofing` | 0.85 |
| `waypoint_skip` | 0.85 |
| `wind_gust` | **0.41** |

The wind-gust detector relies on primary-simulator signatures that do not transfer cleanly to the
alternate source's gust dynamics. This is reported as a real limitation of synthetic-to-synthetic
transfer, not tuned away. The LSTM autoencoder's cross-source ROC-AUC (0.960) is the best
unsupervised result, which is the main argument for keeping the temporal branch.

**This is a cross-simulator check, not PX4 SITL / Gazebo and not real flight data.** PX4, Gazebo,
AirSim and Unreal Engine were not present in the development environment. A PX4 ULog or MAVLink
export mapped to the 28-column schema can be passed to the same detectors and `StreamingDetector`.

## 5. Federated learning experiment (FedAvg)

`offcourse federated` / `python scripts/generate_federated.py` simulates five drone clients with a
non-IID split of the **normal training windows** (one mission family per client):

| Client | Mission family | Normal training windows |
|---|---|---:|
| `drone-0` | survey | 635 |
| `drone-1` | corridor | 290 |
| `drone-2` | perimeter | 445 |
| `drone-3` | delivery | 256 |
| `drone-4` | orbit | 407 |

Protocol: one-hidden-layer tanh MLP autoencoder (57 → 16 → 57, NumPy, analytic gradients checked
against finite differences); 6 communication rounds × 2 local Adam epochs; server-side FedAvg
weighted by client window count. Raw telemetry and feature windows never leave a client. Shared
messages are model weights, weighted aggregate normalisation mean/variance, and one scalar local
99th-percentile reconstruction error for threshold calibration.

| Model | Precision | Recall | F1 | ROC-AUC | FPR | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Federated FedAvg | 0.836 | 0.434 | **0.571** | **0.968** | 0.012 | 3.198 |
| Centralized baseline (same architecture/budget) | 0.818 | 0.425 | 0.559 | 0.968 | 0.013 | 1.587 |

On this benchmark, federation matches the centralized baseline on ranking and slightly exceeds it
on thresholded F1; the experiment is a software simulation, not a multi-drone deployment. The
threshold scales differ because local quantiles and pooled errors are calibrated differently.

## 6. Real-time streaming check

`StreamingDetector` consumes one telemetry row at a time and scores the latest complete 24-tick
window every 6 new ticks. A test replays an anomalous mission tick-by-tick and compares every
emitted event with offline `score_recording`: the event count, window start/end times, predicted
class, anomaly probability and confidence match for every window, confirming causal parity with
the offline pipeline. The live server/dashboard is covered by HTTP endpoint tests and the committed
screenshot [`live-dashboard.png`](live-dashboard.png).

## 7. Reproduce

```sh
python scripts/generate_validation.py    # writes docs/validation.json (~4 min on a laptop)
python scripts/generate_federated.py     # writes docs/federated.json (~7 s)
python scripts/generate_benchmark.py     # writes docs/results.json, docs/report.html, docs/hero.png
```

Environment used for the committed artifacts: Python 3.14, NumPy/SciPy/scikit-learn/matplotlib,
CPU only; CI runs the same tests on Python 3.11, 3.12 and 3.13.
