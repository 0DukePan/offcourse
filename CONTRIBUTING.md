# Contributing

## Development loop

```sh
pip install -e ".[dev]"
pytest -q
offcourse demo --out offcourse-demo
```

The benchmark is deterministic for a given seed. Regenerate the committed docs artefacts with:

```sh
python scripts/generate_benchmark.py     # docs/hero.png, docs/report.html, docs/results.json
python scripts/generate_validation.py    # docs/validation.json (multi-seed, family holdout, cross-source)
python scripts/generate_federated.py     # docs/federated.json
python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib  # docs/live-dashboard.png
```

## House rules

- Every feature must be computed from onboard telemetry columns only. Hidden simulator truth
  (true position, wind, fault flags) must never leak into `features.py`, `sequences.py` or the
  model inputs. A model bundle saved with the temporal branch requires `X_seq` and must fail loudly
  if it is missing.
- **Normal-only means normal-only.** The unsupervised scaler, LSTM sequence normalisation, model
  fitting and 99th-percentile thresholds must be computed on normal training windows only. Tests
  assert the scaler statistics against the normal subset.
- Keep the train/test split by mission. If a change makes two splits share a mission, tests fail.
- New anomaly classes need: an injector with a clear physical/sensor mechanism, a test proving the
  mechanism changes telemetry, and a row in the methodology table. Update `alt_source.py` separately
  if the anomaly should appear in the cross-source check.
- Streaming must stay causal: `StreamingDetector` may only use the buffered past window; the parity
  test against offline `score_recording` must keep passing.
- Reports and the live dashboard must stay self-contained: inline CSS, data-URI images, embedded
  scripts only where the dashboard needs Canvas polling, no external requests, fonts or CDNs.
- Prefer deterministic parameters and seeded RNGs; a failing test should reproduce exactly.
  Gradient changes in `lstm.py` / `federated.py` must keep the finite-difference tests green.
- New mission families or features must update the docs and regenerate the committed artefacts
  (benchmark, validation, federated, screenshot as applicable).
