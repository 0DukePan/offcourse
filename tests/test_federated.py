from __future__ import annotations

import json

import numpy as np
import pytest

from offcourse.cli import main
from offcourse.config import NORMAL
from offcourse.federated import (
    MLPAutoencoder,
    format_federated_summary,
    run_federated_experiment,
)


def test_mlp_autoencoder_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(3)
    model = MLPAutoencoder(input_dim=4, hidden=3, seed=7)
    X = rng.normal(size=(5, 4))
    _, grads = model.loss_and_grads(X)
    eps = 1e-5
    for name in ("W1", "b1", "W2", "b2"):
        flat = model.params[name].reshape(-1)
        for index in (0, flat.size // 2, flat.size - 1):
            original = flat[index]
            flat[index] = original + eps
            plus, _ = model.loss_and_grads(X)
            flat[index] = original - eps
            minus, _ = model.loss_and_grads(X)
            flat[index] = original
            numeric = (plus - minus) / (2 * eps)
            analytic = grads[name].reshape(-1)[index]
            assert abs(numeric - analytic) / max(1.0, abs(numeric), abs(analytic)) < 1e-5


def test_federated_experiment_structure_and_partition(tiny_windows) -> None:
    payload = run_federated_experiment(
        tiny_windows,
        clients=5,
        rounds=2,
        local_epochs=1,
        hidden=8,
        seed=5,
    )
    assert payload["format"] == "offcourse-federated-v1"
    assert payload["config"]["clients"] == 5
    clients = payload["clients"]
    assert len(clients) == 5
    assert len({tuple(client["mission_kinds"]) for client in clients}) == 5
    normal_train = tiny_windows.subset("train")
    normal_train = normal_train.where(normal_train.y == NORMAL)
    assert sum(client["normal_windows"] for client in clients) == len(normal_train)
    assert all(client["normal_windows"] > 0 for client in clients)
    assert len(payload["rounds"]) == 2
    assert all(entry["global_loss"] >= 0 for entry in payload["rounds"])
    assert "raw telemetry" in payload["protocol"]["not_shared"]
    for name in ("federated", "centralized"):
        metrics = payload[name]["metrics"]
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["false_positive_rate"] <= 1.0
        assert payload[name]["threshold"] >= 0.0
    assert payload["centralized"]["epochs"] == 2
    # Result payload is pure JSON (only weights/scalars, never raw rows).
    json.dumps(payload, allow_nan=False)
    assert "rows" not in json.dumps(payload)
    text = format_federated_summary(payload)
    assert "federated learning" in text and "drone-0" in text


def test_federated_validation_rejects_bad_configuration(tiny_windows) -> None:
    with pytest.raises(ValueError, match="clients"):
        run_federated_experiment(tiny_windows, clients=6)
    with pytest.raises(ValueError, match="clients"):
        run_federated_experiment(tiny_windows, clients=1)
    with pytest.raises(ValueError, match="rounds"):
        run_federated_experiment(tiny_windows, rounds=0)
    with pytest.raises(ValueError, match="local_epochs"):
        run_federated_experiment(tiny_windows, local_epochs=0)


def test_federated_cli_writes_results(tiny_dataset_path, tmp_path, capsys) -> None:
    out = tmp_path / "federated.json"
    exit_code = main(
        [
            "federated",
            "--data",
            str(tiny_dataset_path),
            "--out",
            str(out),
            "--clients",
            "3",
            "--rounds",
            "1",
            "--local-epochs",
            "1",
            "--hidden",
            "4",
        ]
    )
    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    all_kinds = sorted(kind for client in payload["clients"] for kind in client["mission_kinds"])
    assert all_kinds == sorted(["survey", "corridor", "perimeter", "delivery", "orbit"])
    assert "survey" in payload["clients"][0]["mission_kinds"]
    assert len(payload["clients"]) == 3
    assert "federated" in payload and "centralized" in payload
    stdout = capsys.readouterr().out
    assert "federated learning" in stdout
