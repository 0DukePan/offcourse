<div align="center">

<img src="docs/hero.png" width="860" alt="Six simulated UAV missions showing GPS spoofing, GPS jamming, wind gust, motor fault, compass fault and waypoint skip against their planned routes">

# offcourse

**Every UAV mission has a plan. Offcourse shows when — and how — it leaves it.**

A deterministic UAV flight simulator, an anomaly injector, and a machine-learning benchmark that
turns telemetry into a labelled, reproducible, self-contained anomaly report — now with a temporal
LSTM autoencoder, causal real-time detection, a live 3D dashboard, multi-seed / unseen-trajectory /
cross-source validation, and a simulated federated-learning experiment.

[![CI](https://github.com/0DukePan/offcourse/actions/workflows/ci.yml/badge.svg)](https://github.com/0DukePan/offcourse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

</div>

---

## What it does

`offcourse` builds the whole pipeline proposed by the project brief, and goes further on validation:

1. **Simulates UAV missions** — five route families, an autopilot that follows waypoints, wind,
   and realistic GPS, barometer, compass, IMU, motor and battery telemetry at 5 Hz.
2. **Injects behavioural anomalies** — six distinct fault families, each with a physical or
   sensor-level signature, injected into known mission windows and labelled.
3. **Learns what normal looks like** — 57 windowed tabular features plus 20 per-tick sequence
   channels feed three unsupervised detectors trained only on normal flights (Isolation Forest, MLP
   autoencoder, NumPy LSTM autoencoder) and one supervised classifier that also names the fault.
4. **Validates beyond one flattering split** — five independent seeds, leave-one-mission-family-out
   tests on unseen trajectory geometry, and an independently coded second simulator
   (`alt_pure_pursuit_v1`) with different shapes, controller, sensor noise and anomaly mechanisms.
5. **Streams and visualises** — `offcourse live` scores telemetry tick-by-tick with the same
   causal window pipeline and serves a dependency-free 3D dashboard (planned route, reported and
   true tracks, detected spans, probability timeline).
6. **Explores federated learning** — five non-IID "drone" clients train a shared reconstruction
   autoencoder with FedAvg while exchanging only weights, aggregate normalisation statistics and a
   scalar threshold quantile.
7. **Reports the evidence** — a self-contained HTML receipt with trajectory gallery, detection
   timeline, confusion matrix, feature importance, per-class metrics and honest limitations.

The primary simulator is written from scratch in Python/NumPy, so the benchmark needs no GPU, no
Unreal Engine, no PX4 toolchain and no network, and runs identically in CI. PX4 SITL/Gazebo are not
installed in the development environment; the independent second simulator is a cross-simulator
domain-shift check, **not** a substitute for PX4/Gazebo or real flight logs. The 28-column telemetry
schema remains the adapter seam; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md#8-against-real-telemetry).

> **Projet d'origine (FR) :** *Simulation et détection des anomalies comportementales dans les
> trajectoires des UAV par apprentissage automatique* — proposé par **Bahia ZEBBANE** et
> **Sana MEDJADBA**. Lettre de cadrage, objectifs et méthodologie en français :
> [docs/PROJET.md](docs/PROJET.md).

## The demo

```sh
pip install -e .
offcourse demo --open
```

It generates 110 simulated missions (50 normal + 60 anomalous), extracts 3,136 labelled windows,
trains all four detectors and writes a report in tens of seconds on a laptop:

```console
$ offcourse demo
dataset  110 missions | 77 train / 33 test | 21062 ticks | 4190s
windows  2283 train / 853 test | 57 features
supervised  acc=0.980 macro-F1=0.919 | anomaly precision=0.959 recall=0.887 F1=0.922 AUC=0.995 FPR=0.005
  normal         P=0.98 R=0.99 F1=0.99 n=747
  gps_spoofing   P=1.00 R=1.00 F1=1.00 n=19
  gps_jamming    P=0.94 R=1.00 F1=0.97 n=16
  wind_gust      P=0.93 R=0.82 F1=0.88 n=17
  motor_fault    P=1.00 R=0.71 F1=0.83 n=21
  compass_fault  P=0.87 R=0.95 F1=0.91 n=21
  waypoint_skip  P=1.00 R=0.75 F1=0.86 n=12
Isolation Forest        recall=0.245 F1=0.366 AUC=0.907 FPR=0.013 (threshold=0.591)
MLP autoencoder reconstruction error recall=0.443 F1=0.591 AUC=0.958 FPR=0.008 (threshold=4.119)
LSTM autoencoder reconstruction error recall=0.434 F1=0.561 AUC=0.966 FPR=0.016 (threshold=3.177)
```

The committed report from that exact run is [docs/report.html](docs/report.html); the raw metrics
are in [docs/results.json](docs/results.json). The hero image above is generated from the same
test missions.

## Live 3D dashboard

![offcourse live 3D dashboard](docs/live-dashboard.png)

```sh
offcourse live --model offcourse-demo/model.joblib --open
```

`offcourse live` builds a deterministic mission (e.g. `orbit` with `gps_spoofing`), replays its
telemetry ticks at 5 Hz (or `--speed N`), and feeds each tick into `StreamingDetector`. Every 6 new
ticks the detector scores the most recent 24-tick window — using the same feature vector and LSTM
sequence tensor as offline scoring, with no future ticks — and publishes state to a local HTTP
server. The dashboard is a single embedded HTML page with a Canvas 3D scene, telemetry tiles,
probability timeline, detected spans and the injected truth clearly labelled *simulation only*.

- **3D scene**: planned waypoint route, reported telemetry path, simulator true airframe path,
  detected anomaly segments, current UAV marker / heading / ground drop line.
- **Interaction**: drag to orbit, scroll to zoom; no external libraries, fonts, CDNs or network.
- **CLI options**: `--mission-kind`, `--anomaly random|none|<fault>`, `--seed`, `--port`, `--host`,
  `--threshold`, `--speed`, `--linger`, `--open`. Port `0` picks a free port.
- **Reproduce the committed screenshot** (requires Microsoft Edge or Chrome):
  `python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib --out docs/live-dashboard.png`.

## The anomalies

| Label | Mechanism in the simulator | What the detector can see |
|---|---|---|
| `gps_spoofing` | GPS position/altitude bias ramps smoothly away from the IMU truth | GPS–IMU acceleration residual, GPS–baro altitude residual, path deviation |
| `gps_jamming` | Satellite dropouts, high HDOP, jittery position and velocity | Satellite count, HDOP, GPS–IMU residual, position jitter |
| `wind_gust` | Lateral/vertical gust pushes ground velocity away from heading | Course–heading crab angle, ground/air speed difference, acceleration spike |
| `motor_fault` | One motor loses thrust; yaw and altitude disturbances follow | Motor spread/saturation, lowest motor output, vertical speed/altitude, battery draw |
| `compass_fault` | Compass heading bias ramps up and steers the autopilot off course | Compass–gyro residual, course–heading mismatch, curved path, turn rate |
| `waypoint_skip` | Guidance jumps to a later mission item | Waypoint index jump, distance-to-waypoint jump, turn/acceleration spike |

Normal flight includes varied wind, noise, five mission geometries, altitude changes and turns, so
the task is not a set of trivial thresholds.

## Results

Default benchmark: seed `20261220`, 110 missions, split by mission (77 train / 33 test), 2,283
training windows and 853 held-out test windows (106 anomalous). Reproduce with `offcourse demo` or
`python scripts/generate_benchmark.py`.

The unsupervised feature scaler and LSTM sequence normalisation are fitted **only on normal training
windows** (never on the mixed training split), and every unsupervised model and its 99th-percentile
threshold see normal training windows only.

| Detector | Precision | Recall | F1 | ROC-AUC | False-positive rate |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervised) | 0.959 | 0.887 | **0.922** | 0.995 | 0.005 |
| MLP autoencoder (normal-only training) | 0.887 | 0.443 | 0.591 | 0.958 | 0.008 |
| LSTM autoencoder (normal-only training) | 0.793 | 0.434 | 0.561 | 0.966 | 0.016 |
| Isolation Forest (normal-only training) | 0.722 | 0.245 | 0.366 | 0.907 | 0.013 |

The supervised model reaches **0.980 accuracy** and **0.919 macro-F1** over the seven window
classes. Unsupervised detectors rank anomalies well (ROC-AUC 0.907–0.966) but a single 99th-percentile
threshold is conservative; the LSTM autoencoder has the highest unsupervised AUC here and is the
strongest unsupervised transfer model on the independent simulator below. Labels buy both higher
recall and fault attribution.

Most influential features on held-out windows (permutation importance, drop in macro-F1):

| Feature | Importance |
|---|---:|
| `course_heading_diff_mean` (crab angle) | 0.237 |
| `gps_baro_residual_mean` | 0.151 |
| `wp_index_jump_max` | 0.113 |
| `gps_sats_mean` | 0.096 |
| `motor_spread_mean` | 0.087 |
| `accel_h_max` | 0.034 |
| `battery_drop` | 0.026 |
| `airspeed_ground_diff_mean` | 0.023 |

### Validation beyond the default split

Full details, per-family and per-class tables: [docs/VALIDATION.md](docs/VALIDATION.md). Raw JSON:
[docs/validation.json](docs/validation.json) and [docs/federated.json](docs/federated.json).
Reproduce with `python scripts/generate_validation.py` and `python scripts/generate_federated.py`.

| Check | Held out | Headline result |
|---|---|---|
| **Multi-seed** (5 seeds × 110 missions, retrained from scratch) | fresh dataset + fresh model per seed | supervised macro-F1 **0.935 ± 0.014**, anomaly F1 **0.927 ± 0.013**, ROC-AUC **0.997 ± 0.001**, FPR **0.009 ± 0.002**; unsupervised AUC: MLP AE 0.975 ± 0.009, LSTM AE 0.973 ± 0.004, Isolation Forest 0.925 ± 0.014 |
| **Unseen trajectory family** (leave-one-family-out, mean of 5) | entire mission family geometry; train on the other four families' training split | macro-F1 **0.918 ± 0.028**, anomaly F1 **0.897 ± 0.052**; range 0.876 (`survey`) to 0.960 (`corridor`) |
| **Independent second simulator** (train primary → test `alt_pure_pursuit_v1`) | three unseen shapes (`figure8`, `spiral`, `cascade`), pure-pursuit controller, own noise/sensor/anomaly code; 36 missions / 2,011 windows | supervised accuracy 0.977, macro-F1 **0.829**, anomaly F1 **0.847**, recall 0.821, ROC-AUC **0.989**, FPR 0.009; LSTM AE AUC **0.960** (best unsupervised, FPR 0.012). `wind_gust` F1 falls to **0.41** — visible domain shift, reported rather than hidden |
| **Federated FedAvg** (5 non-IID clients, 6 rounds × 2 local epochs, normal-only autoencoder) | raw client windows never shared; evaluated on held-out test split | federated ROC-AUC **0.968**, F1 **0.571**, FPR 0.012 vs centralized ROC-AUC 0.968, F1 0.559, FPR 0.013 — federation matches the centralized baseline on this task |

## Quickstart

Requires Python 3.11+.

```sh
pip install -e .

offcourse demo --out offcourse-demo --open      # generate, train 4 detectors, evaluate, write report.html
offcourse live --model offcourse-demo/model.joblib --open   # real-time replay + 3D dashboard
offcourse validate --out validation.json        # multi-seed + unseen family + cross-source suite
offcourse federated --data offcourse-demo/dataset --out federated.json  # FedAvg experiment
offcourse simulate --out dataset                # dataset only (manifest.json + telemetry/*.csv)
offcourse train --data dataset --model model.joblib --results results.json --report report.html
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv --json
```

`detect` scores recorded telemetry offline and prints merged anomaly spans or JSON with every window
score:

```console
$ offcourse detect --model offcourse-demo/model.joblib --telemetry offcourse-demo/dataset/telemetry/m091-compass_fault-corridor.csv
m091-compass_fault-corridor.csv | 189 ticks | 37.6s | 28 windows | threshold 0.50
detected anomaly spans
     8.4s ->   20.2s  compass_fault   mean p=1.00  max p=1.00  (7 windows)
```

Useful flags: `--seed`, `--normal-per-kind`, `--anomaly-per-class`, `--no-autoencoder`,
`--no-temporal`, `--threshold`, `--plots`.

## What it does NOT do

- **It is still a simulation, not real-flight validation.** The primary airframe is a kinematic
  autopilot with sensor models, and the second source is another synthetic simulator (pure-pursuit
  controller, rate-limited dynamics, different noise/anomaly code). Neither is 6-DOF aerodynamics,
  a PX4/Gazebo run, or a claim about accuracy on a real UAV. The cross-source drop on `wind_gust` is
  evidence that domain shift matters and should be measured, not hidden.
- **No PX4 SITL / Gazebo / AirSim / Unreal Engine integration is bundled.** None of those tools was
  available in the development environment, and the self-contained simulators keep every experiment
  deterministic and CI-friendly. The 28-column schema and `StreamingDetector` are the plug-in seam
  for ULog/MAVLink or simulator exports; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- **No onboard flight-controller deployment.** The streaming detector and 3D dashboard run real-time
  on a laptop against a simulated feed; they are not embedded firmware, do not claim hard real-time
  latency and do not control a vehicle.
- **Federated learning is a simulated experiment.** Clients are non-IID partitions of simulated
  normal windows, not deployed drones; weight aggregation is FedAvg with scalar threshold exchange.
- **No intent verdicts.** An anomaly class is a behaviour label, not an accusation about an
  operator. One vehicle and at most one injected anomaly per mission are modelled.
- **No packet capture, no upload, no telemetry.** Everything is local and synthetic.

## Documentation

| Document | What is in it |
|---|---|
| [docs/PROJET.md](docs/PROJET.md) | French project brief: context, objectives, method, results, limits |
| [docs/REVIEW-UPGRADE.md](docs/REVIEW-UPGRADE.md) | point-by-point response to the project review (French), with evidence and remaining limits |
| [docs/VALIDATION.md](docs/VALIDATION.md) | multi-seed, unseen-family, cross-source and federated validation report |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | simulator equations, anomaly mechanisms, features, models, streaming, validation protocol, limits |
| [docs/DESIGN.md](docs/DESIGN.md) | module map, data flow, telemetry schema, CLI, HTTP and model-bundle contracts |
| [docs/report.html](docs/report.html) | committed self-contained benchmark report |
| [docs/results.json](docs/results.json) | raw default benchmark metrics |
| [docs/validation.json](docs/validation.json) | raw multi-seed / family-holdout / cross-source metrics |
| [docs/federated.json](docs/federated.json) | raw FedAvg vs centralized experiment |
| [docs/live-dashboard.png](docs/live-dashboard.png) | screenshot of the live 3D dashboard |
| [CONTRIBUTING.md](CONTRIBUTING.md) | dev loop and house rules |

## Repository layout

```
src/offcourse/
  missions.py        five deterministic mission-plan families
  simulator.py       primary autopilot, wind, sensors, anomaly effects
  anomalies.py       anomaly catalogue and deterministic parameter planning
  telemetry.py       28-column onboard telemetry schema + CSV I/O
  features.py        57-feature sliding-window extractor
  sequences.py       20 per-tick sequence channels pooled to 12 timesteps
  dataset.py         mission/split planner, dataset writer/loader, window labels
  models.py          Isolation Forest, MLP autoencoder, LSTM branch, HistGradientBoosting
  lstm.py            dependency-free NumPy LSTM encoder-decoder autoencoder (BPTT)
  evaluate.py        binary/multiclass/unsupervised metrics
  report.py          charts + self-contained HTML report
  streaming.py       causal tick-by-tick window scorer + span tracker
  live.py            live replay session + local HTTP server
  dashboard_page.py  embedded 3D dashboard HTML/CSS/JS (Canvas, no external assets)
  alt_source.py      independent pure-pursuit second telemetry source
  validation.py      multi-seed, leave-one-family-out, cross-source validation
  federated.py       NumPy MLP autoencoder + FedAvg experiment
  cli.py             demo / live / validate / federated / simulate / train / detect / version
tests/               simulator, temporal, streaming, live, validation, alt-source, federated, CLI tests
docs/                brief, validation, methodology, design, benchmark artefacts, screenshot
scripts/             benchmark / validation / federated / live-screenshot regeneration
```

## License

MIT.
