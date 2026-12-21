# Contributing

## Development loop

```sh
pip install -e ".[dev]"
pytest -q
offcourse demo --out offcourse-demo
```

The benchmark is deterministic for a given seed. Regenerate the committed docs artefacts with:

```sh
python scripts/generate_benchmark.py
```

## House rules

- Every feature must be computed from onboard telemetry columns only. Hidden simulator truth
  (true position, wind, fault flags) must never leak into `features.py` or the model inputs.
- Keep the train/test split by mission. If a change makes two splits share a mission, tests fail.
- New anomaly classes need: an injector with a clear physical/sensor mechanism, a test proving the
  mechanism changes telemetry, and a row in the methodology table.
- New mission families or features must update the docs and regenerate the committed benchmark.
- Reports must stay self-contained: inline CSS, data-URI images, no scripts, no external requests.
- Prefer deterministic parameters and seeded RNGs; a failing test should reproduce exactly.
