#!/usr/bin/env python3
"""Regenerate docs/federated.json (FedAvg experiment across non-IID clients).

Usage: python scripts/generate_federated.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from offcourse.config import DEFAULT_SEED  # noqa: E402
from offcourse.dataset import generate_in_memory  # noqa: E402
from offcourse.federated import (  # noqa: E402
    format_federated_summary,
    run_federated_experiment,
)


def main() -> int:
    docs = REPO / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    dataset = generate_in_memory(seed=DEFAULT_SEED)
    window_dataset = dataset.window_dataset()
    payload = run_federated_experiment(
        window_dataset,
        clients=5,
        rounds=6,
        local_epochs=2,
        hidden=16,
        seed=DEFAULT_SEED,
    )
    payload["dataset"] = dataset.summary()
    (docs / "federated.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(format_federated_summary(payload))
    print(f"wrote docs/federated.json in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
