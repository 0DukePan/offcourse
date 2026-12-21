from __future__ import annotations

import json

from offcourse.cli import main
from offcourse.dataset import generate_in_memory
from offcourse.validation import (
    format_validation_summary,
    run_cross_source_validation,
    run_family_holdout_validation,
    run_multiseed_validation,
    run_validation,
)


def test_multiseed_validation_aggregates_small_runs() -> None:
    payload = run_multiseed_validation(
        seeds=[11, 12],
        normal_per_kind=2,
        anomaly_per_class=2,
        include_autoencoder=False,
        include_temporal=False,
    )
    assert payload["seeds"] == [11, 12]
    assert len(payload["runs"]) == 2
    supervised = payload["summary"]["supervised"]
    assert supervised["macro_f1"]["n"] == 2
    assert 0.0 <= supervised["macro_f1"]["mean"] <= 1.0
    assert len(supervised["macro_f1"]["values"]) == 2
    assert supervised["macro_f1"]["std"] >= 0.0
    text = format_validation_summary({"multiseed": payload})
    assert "multi-seed" in text and "macro_f1" in text


def test_family_holdout_validation_marks_unseen_family() -> None:
    dataset = generate_in_memory(seed=5, normal_per_kind=2, anomaly_per_class=2)
    holdout = run_family_holdout_validation(
        dataset,
        seed=5,
        include_autoencoder=False,
        include_temporal=False,
    )
    assert len(holdout["records"]) == 5
    for record in holdout["records"]:
        assert record["family"] != ""
        assert "skipped" not in record
        assert record["metrics"]["supervised"]["macro_f1"] >= 0.0
    assert holdout["summary"]["supervised"]["macro_f1"]["n"] == 5


def test_validate_cli_writes_payload(tmp_path, capsys) -> None:
    out = tmp_path / "validation.json"
    exit_code = main(
        [
            "validate",
            "--seed-list",
            "3,4",
            "--normal-per-kind",
            "2",
            "--anomaly-per-class",
            "2",
            "--skip-family",
            "--skip-cross-source",
            "--no-autoencoder",
            "--no-temporal",
            "--out",
            str(out),
        ]
    )
    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["format"] == "offcourse-validation-v1"
    assert payload["multiseed"]["seeds"] == [3, 4]
    assert "family_holdout" not in payload
    assert "cross_source" not in payload
    assert "multi-seed" in capsys.readouterr().out


def test_run_validation_without_multiseed_still_family_checks() -> None:
    payload = run_validation(
        seeds=[6],
        normal_per_kind=2,
        anomaly_per_class=2,
        include_autoencoder=False,
        include_temporal=False,
        multiseed=False,
        family_holdout=True,
        cross_source=False,
    )
    assert "multiseed" not in payload
    assert "family_holdout" in payload
    assert "cross_source" not in payload


def test_cross_source_validation_reports_independent_source() -> None:
    dataset = generate_in_memory(seed=5, normal_per_kind=2, anomaly_per_class=2)
    cross = run_cross_source_validation(
        dataset,
        seed=5,
        normal_per_shape=1,
        anomaly_per_class=1,
        include_autoencoder=False,
        include_temporal=False,
    )
    assert cross["test_source"] == "alt_pure_pursuit_v1"
    assert cross["unseen_shapes"] == ["figure8", "spiral", "cascade"]
    alt = cross["alternate"]
    assert alt["missions"] == 9
    assert alt["windows"] > 50
    metrics = alt["metrics"]
    assert 0.0 <= metrics["supervised"]["roc_auc"] <= 1.0
    assert "normal" in metrics["supervised"]["per_class_f1"]
    text = format_validation_summary({"cross_source": cross})
    assert "cross-source" in text and "alt_pure_pursuit_v1" in text
