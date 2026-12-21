#!/usr/bin/env python3
"""Regenerate docs/validation.json (multi-seed, unseen family, cross-source).

Usage: python scripts/generate_validation.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from offcourse.validation import (  # noqa: E402
    DEFAULT_VALIDATION_SEEDS,
    format_validation_summary,
    run_validation,
)


def main() -> int:
    docs = REPO / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    total_seeds = len(DEFAULT_VALIDATION_SEEDS)

    def progress(position: int, total: int, seed: int, metrics: dict) -> None:
        supervised = metrics["supervised"]
        print(
            f"  seed {position}/{total} ({seed}): macro-F1={supervised['macro_f1']:.3f} "
            f"anomaly-F1={supervised['anomaly_f1']:.3f}",
            flush=True,
        )

    payload = run_validation(
        seeds=DEFAULT_VALIDATION_SEEDS,
        progress=progress,
    )
    (docs / "validation.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(format_validation_summary(payload))
    print(f"wrote docs/validation.json in {time.perf_counter() - started:.1f}s")
    print(f"seeds: {total_seeds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
