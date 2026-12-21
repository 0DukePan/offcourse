#!/usr/bin/env python3
"""Regenerate the committed benchmark artifacts under docs/.

Usage: python scripts/generate_benchmark.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from offcourse.config import DEFAULT_SEED  # noqa: E402
from offcourse.dataset import generate_dataset  # noqa: E402
from offcourse.models import train_and_evaluate  # noqa: E402
from offcourse.report import (  # noqa: E402
    build_plots,
    render_report,
    save_png,
    write_report,
)


def main() -> int:
    docs = REPO / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="offcourse-benchmark-") as temp:
        dataset = generate_dataset(Path(temp) / "dataset", seed=DEFAULT_SEED)
        window_dataset = dataset.window_dataset()
        result = train_and_evaluate(window_dataset, seed=DEFAULT_SEED)
        results = result.results
        results["dataset"] = dataset.summary()
        plots = build_plots(dataset, result.bundle, results)
        save_png(plots["hero"], docs / "hero.png")
        write_report(
            docs / "report.html",
            render_report(results, plots, dataset_summary=results["dataset"]),
        )
        (docs / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        binary = results["models"]["supervised"]["binary"]
        multi = results["models"]["supervised"]["multiclass"]
        print(
            f"wrote docs/hero.png, docs/report.html, docs/results.json in "
            f"{time.perf_counter() - started:.1f}s"
        )
        print(
            f"supervised accuracy={multi['accuracy']:.3f} macro_f1={multi['macro_f1']:.3f} "
            f"anomaly_f1={binary['f1']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
