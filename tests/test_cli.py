from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from offcourse import __version__
from offcourse.cli import _spans_from_predictions, main
from offcourse.features import WindowInfo


def test_version_via_module_entrypoint() -> None:
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "offcourse", "--version"],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo,
        timeout=60,
    )
    assert result.returncode == 0
    assert f"offcourse {__version__}" in result.stdout


def test_simulate_train_detect_pipeline(tmp_path, capsys) -> None:
    dataset_dir = tmp_path / "dataset"
    assert main(
        [
            "simulate",
            "--out",
            str(dataset_dir),
            "--seed",
            "11",
            "--normal-per-kind",
            "1",
            "--anomaly-per-class",
            "2",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "simulated" in out
    assert (dataset_dir / "manifest.json").is_file()

    model_path = tmp_path / "model.joblib"
    results_path = tmp_path / "results.json"
    report_path = tmp_path / "report.html"
    plots_dir = tmp_path / "plots"
    assert main(
        [
            "train",
            "--data",
            str(dataset_dir),
            "--model",
            str(model_path),
            "--results",
            str(results_path),
            "--report",
            str(report_path),
            "--plots",
            str(plots_dir),
            "--seed",
            "11",
            "--no-autoencoder",
            "--no-temporal",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "supervised" in out
    assert model_path.is_file()
    assert results_path.is_file()
    assert report_path.is_file()
    assert (plots_dir / "hero.png").is_file()
    assert "data:image/png;base64," in report_path.read_text(encoding="utf-8")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["format"] == "offcourse-results-v1"
    assert "supervised" in results["models"]
    assert "isolation_forest" in results["models"]["unsupervised"]
    assert "autoencoder" not in results["models"]["unsupervised"]
    assert "temporal" not in results["models"]["unsupervised"]

    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    telemetry_path = dataset_dir / manifest["missions"][0]["telemetry"]

    assert main(
        [
            "detect",
            "--model",
            str(model_path),
            "--telemetry",
            str(telemetry_path),
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ticks"] > 0
    assert payload["windows"] > 0
    assert isinstance(payload["spans"], list)
    assert len(payload["window_predictions"]) == payload["windows"]
    for window in payload["window_predictions"]:
        assert 0.0 <= window["anomaly_prob"] <= 1.0
        assert 0.0 <= window["confidence"] <= 1.0

    assert main(
        ["detect", "--model", str(model_path), "--telemetry", str(telemetry_path)]
    ) == 0
    text = capsys.readouterr().out
    assert telemetry_path.name in text


def test_cli_reports_errors_without_tracebacks(tmp_path, capsys) -> None:
    code = main(["detect", "--model", str(tmp_path / "missing.joblib"), "--telemetry", "x.csv"])
    assert code == 2
    captured = capsys.readouterr()
    assert "error" in captured.err
    assert "Traceback" not in captured.err

    code = main(["train", "--data", str(tmp_path / "nope")])
    assert code == 2
    captured = capsys.readouterr()
    assert "not found" in captured.err


def test_span_merging_and_threshold_apply() -> None:
    windows = [
        WindowInfo(0, 24, 0.0, 4.6, 2.3),
        WindowInfo(6, 30, 1.2, 5.8, 3.5),
        WindowInfo(12, 36,2.4, 7.0, 4.7),
        WindowInfo(18, 42, 3.6, 8.2, 5.9),
        WindowInfo(24, 48, 4.8, 9.4, 7.1),
        WindowInfo(30, 54, 6.0, 10.6, 8.3),
    ]
    predicted = ["wind_gust", "wind_gust", "normal", "gps_spoofing", "gps_spoofing", "normal"]
    probs = [0.9, 0.7, 0.1, 0.8, 0.3, 0.2]
    spans = _spans_from_predictions(windows, predicted, probs, threshold=0.5)
    assert len(spans) == 2
    assert spans[0]["label"] == "wind_gust"
    assert spans[0]["start_s"] == 0.0
    assert spans[0]["end_s"] == 5.8
    assert spans[0]["windows"] == 2
    # The second gps_spoofing window is below threshold and must be dropped.
    assert spans[1]["label"] == "gps_spoofing"
    assert spans[1]["windows"] == 1
    assert spans[1]["start_s"] == 3.6
    assert spans[1]["end_s"] == 8.2
