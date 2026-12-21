<div align="center">

<img src="docs/hero.png" width="860" alt="Six simulated UAV missions showing GPS spoofing, GPS jamming, wind gust, motor fault, compass fault and waypoint skip against their planned routes">

# offcourse

**Every UAV mission has a plan. Offcourse shows when — and how — it leaves it.**

A deterministic UAV flight simulator, an anomaly injector, and a machine-learning benchmark that
turns telemetry into a labelled, reproducible, self-contained anomaly report.

[![CI](https://github.com/0DukePan/offcourse/actions/workflows/ci.yml/badge.svg)](https://github.com/0DukePan/offcourse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

</div>

---

## What it does

`offcourse` builds the whole pipeline proposed by the project brief:

1. **Simulates UAV missions** — five route families, an autopilot that follows waypoints, wind,
   and realistic GPS, barometer, compass, IMU, motor and battery telemetry at 5 Hz.
2. **Injects behavioural anomalies** — six distinct fault families, each with a physical or
   sensor-level signature, injected into known mission windows and labelled.
3. **Learns what normal looks like** — windowed features (57 of them) feed two unsupervised
   detectors trained only on normal flights and one supervised classifier that also names the fault.
4. **Reports the evidence** — a self-contained HTML receipt with trajectory gallery, detection
   timeline, confusion matrix, feature importance, per-class metrics and honest limitations.

The simulator is written from scratch in Python/NumPy so the benchmark needs no GPU, no Unreal
Engine, no PX4 toolchain and no network, and runs identically in CI. The same telemetry schema can
score real logs; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md#against-real-telemetry).

> **Projet d'origine (FR) :** *Simulation et détection des anomalies comportementales dans les
> trajectoires des UAV par apprentissage automatique* — proposé par **Bahia ZEBANE** et
> **Sana MEDJADBA**. Lettre de cadrage, objectifs et méthodologie en français :
> [docs/PROJET.md](docs/PROJET.md).

## The demo

```sh
pip install -e .
offcourse demo --open
```

It generates 110 simulated missions (50 normal + 60 anomalous), extracts 3,136 labelled windows,
trains all three detectors and writes a report in about half a minute on a laptop:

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
MLP autoencoder reconstruction error recall=0.613 F1=0.718 AUC=0.973 FPR=0.013 (threshold=0.541)
```

The committed report from that exact run is [docs/report.html](docs/report.html); the raw metrics
are in [docs/results.json](docs/results.json). The hero image above is generated from the same
test missions.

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

| Detector | Precision | Recall | F1 | ROC-AUC | False-positive rate |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervised) | 0.959 | 0.887 | **0.922** | 0.995 | 0.005 |
| MLP autoencoder (normal-only training) | 0.867 | 0.613 | 0.718 | 0.973 | 0.013 |
| Isolation Forest (normal-only training) | 0.722 | 0.245 | 0.366 | 0.907 | 0.013 |

The supervised model reaches **0.980 accuracy** and **0.919 macro-F1** over the seven window
classes. Unsupervised thresholds are the 99th percentile of normal training scores; the
false-positive rate above is measured on held-out test missions. The unsupervised detectors are
useful when no labelled faults exist yet — especially the autoencoder, which recovers 61% of
anomalies at 1.3% false positives — while labels buy both higher recall and fault attribution.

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

## Quickstart

Requires Python 3.11+.

```sh
pip install -e .

offcourse demo --out offcourse-demo --open   # generate, train, evaluate, write report.html
offcourse simulate --out dataset             # dataset only (manifest.json + telemetry/*.csv)
offcourse train --data dataset --model model.joblib --results results.json --report report.html
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv --json
```

`detect` prints merged anomaly spans or JSON with every window score:

```console
$ offcourse detect --model offcourse-demo/model.joblib --telemetry offcourse-demo/dataset/telemetry/m091-compass_fault-corridor.csv
m091-compass_fault-corridor.csv | 189 ticks | 37.6s | 28 windows | threshold 0.50
detected anomaly spans
     8.4s ->   20.2s  compass_fault   mean p=1.00  max p=1.00  (7 windows)
```

Useful flags: `--seed`, `--normal-per-kind`, `--anomaly-per-class`, `--no-autoencoder`,
`--threshold`, `--plots`.

## What it does NOT do

- **It is a simulation, not real flight validation.** The physical model is a kinematic autopilot
  with sensor models, not 6-DOF aerodynamics; the numbers above measure the pipeline on synthetic
  telemetry and are not a claim about accuracy on a real UAV.
- **No PX4 SITL / AirSim / Unreal Engine integration is bundled.** The brief allowed these
  environments; a self-contained simulator was chosen so every experiment is deterministic and
  runs in seconds without a GPU or simulator install. The telemetry schema is documented so logs
  from those tools can be adapted; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- **No intent verdicts.** An anomaly class is a behaviour label, not an accusation about an
  operator.
- **No packet capture, no upload, no telemetry.** Everything is local and synthetic.
- **No online/onboard deployment.** Detection runs offline over recorded windows.

## Documentation

| Document | What is in it |
|---|---|
| [docs/PROJET.md](docs/PROJET.md) | French project brief: context, objectives, method, results, limits |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | simulator equations, anomaly mechanisms, features, models, evaluation protocol, real-telemetry notes |
| [docs/DESIGN.md](docs/DESIGN.md) | module map, data flow, telemetry schema, CLI and model-bundle contracts |
| [docs/report.html](docs/report.html) | committed self-contained benchmark report |
| [docs/results.json](docs/results.json) | raw benchmark metrics |
| [CONTRIBUTING.md](CONTRIBUTING.md) | dev loop and house rules |

## Repository layout

```
src/offcourse/
  missions.py     five deterministic mission-plan families
  simulator.py    autopilot, wind, sensors, anomaly effects
  anomalies.py    anomaly catalogue and deterministic parameter planning
  telemetry.py    28-column onboard telemetry schema + CSV I/O
  features.py     57-feature sliding-window extractor
  dataset.py      mission/split planner, dataset writer/loader, window labels
  models.py       Isolation Forest, MLP autoencoder, HistGradientBoosting
  evaluate.py     binary/multiclass/unsupervised metrics
  report.py       charts + self-contained HTML report
  cli.py          demo / simulate / train / detect / version
tests/            simulator, features, dataset, models, report and CLI tests
docs/             project brief, methodology, design, benchmark artefacts
scripts/          benchmark regeneration
```

## License

MIT.
