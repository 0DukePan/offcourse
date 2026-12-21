"""Federated anomaly-detection experiment (FedAvg on non-IID drone clients).

Each client owns the normal training windows of one mission family and never
shares its raw telemetry. Clients exchange only model parameters plus aggregate
normalization statistics and scalar reconstruction-error quantiles:

1. the server aggregates per-client feature mean/variance (weighted by window
   count) into a shared normalisation — no raw windows leave a client;
2. every round, each client starts from the global weights, runs a few local
   Adam epochs on its own normal windows and sends its weight delta;
3. the server averages weights (weighted by client window count);
4. after the last round, each client reports its local 99th-percentile
   reconstruction error; the server combines these scalars into the threshold.

The global model is evaluated against a centralized autoencoder of the same
architecture and training budget on the held-out missions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .config import ALL_LABELS, MISSION_KINDS, NORMAL
from .dataset import Dataset, WindowDataset
from .evaluate import unsupervised_metrics


def _sigmoid_free_tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


@dataclass
class MLPAutoencoder:
    """One-hidden-layer tanh autoencoder with explicit NumPy parameters."""

    input_dim: int
    hidden: int = 16
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(int(self.seed) & 0x7FFFFFFF)
        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / self.input_dim), (self.input_dim, self.hidden)),
            "b1": np.zeros(self.hidden, dtype=float),
            "W2": rng.normal(0.0, np.sqrt(1.0 / self.hidden), (self.hidden, self.input_dim)),
            "b2": np.zeros(self.input_dim, dtype=float),
        }

    def copy_parameters(self) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self.params.items()}

    def load_parameters(self, parameters: dict[str, np.ndarray]) -> None:
        self.params = {key: np.asarray(value, dtype=float).copy() for key, value in parameters.items()}

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        hidden = _sigmoid_free_tanh(X @ p["W1"] + p["b1"])
        reconstruction = hidden @ p["W2"] + p["b2"]
        return reconstruction, hidden

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=float)
        reconstruction, _ = self.forward(X)
        return np.mean((reconstruction - X) ** 2, axis=1)

    def loss_and_grads(self, X: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        reconstruction, hidden = self.forward(X)
        diff = reconstruction - X
        n, dim = X.shape
        loss = float(np.mean(diff * diff))
        d_recon = (2.0 / (n * dim)) * diff
        grads = {
            "W2": hidden.T @ d_recon,
            "b2": d_recon.sum(axis=0),
        }
        d_hidden = d_recon @ self.params["W2"].T
        d_pre = d_hidden * (1.0 - hidden * hidden)
        grads["W1"] = X.T @ d_pre
        grads["b1"] = d_pre.sum(axis=0)
        return loss, grads

    def train_local(
        self,
        X: np.ndarray,
        epochs: int,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-5,
        seed: int = 0,
    ) -> list[float]:
        if len(X) == 0:
            return []
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        m = {key: np.zeros_like(value) for key, value in self.params.items()}
        v = {key: np.zeros_like(value) for key, value in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        losses: list[float] = []
        for _epoch in range(max(0, int(epochs))):
            order = rng.permutation(len(X))
            epoch_loss = 0.0
            batches = 0
            for start in range(0, len(order), batch_size):
                batch = X[order[start : start + batch_size]]
                loss, grads = self.loss_and_grads(batch)
                epoch_loss += loss
                batches += 1
                step += 1
                for key in ("W1", "b1", "W2", "b2"):
                    grad = np.clip(grads[key], -5.0, 5.0) + weight_decay * self.params[key]
                    m[key] = beta1 * m[key] + (1.0 - beta1) * grad
                    v[key] = beta2 * v[key] + (1.0 - beta2) * (grad * grad)
                    m_hat = m[key] / (1.0 - beta1**step)
                    v_hat = v[key] / (1.0 - beta2**step)
                    self.params[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            if batches:
                losses.append(epoch_loss / batches)
        return losses


def _partition_clients(window_dataset: WindowDataset, clients: int) -> list[dict[str, Any]]:
    if clients < 2 or clients > len(MISSION_KINDS):
        raise ValueError(
            f"clients must be between 2 and {len(MISSION_KINDS)} (one mission family per client slot)"
        )
    train = window_dataset.subset("train")
    normal_mask = train.y == NORMAL
    train = train.where(normal_mask)
    buckets: list[dict[str, Any]] = [
        {"client_id": f"drone-{index}", "mission_kinds": [], "indices": []} for index in range(clients)
    ]
    for kind_index, kind in enumerate(MISSION_KINDS):
        mask = train.mission_kind == kind
        indices = np.flatnonzero(mask)
        bucket = buckets[kind_index % clients]
        bucket["mission_kinds"].append(kind)
        bucket["indices"].extend(int(i) for i in indices)
    for bucket in buckets:
        bucket["indices"] = np.asarray(bucket["indices"], dtype=int)
        if len(bucket["indices"]) == 0:
            raise ValueError("one client received no normal training windows; generate a larger dataset")
    return buckets


def _weighted_average_params(
    client_params: Sequence[dict[str, np.ndarray]],
    weights: Sequence[int],
) -> dict[str, np.ndarray]:
    total = float(sum(weights))
    averaged: dict[str, np.ndarray] = {}
    for key in client_params[0]:
        averaged[key] = sum(
            (weight / total) * params[key] for params, weight in zip(client_params, weights)
        )
    return averaged


def _central_train(
    X_normal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden: int,
    epochs: int,
    seed: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    model = MLPAutoencoder(input_dim=X_normal.shape[1], hidden=hidden, seed=seed)
    model.train_local(X_normal, epochs=epochs, batch_size=batch_size, seed=seed + 3)
    train_scores = model.reconstruction_error(X_normal)
    threshold = float(np.quantile(train_scores, 0.99))
    test_scores = model.reconstruction_error(X_test)
    metrics = unsupervised_metrics(y_test, test_scores, threshold, list(ALL_LABELS))
    return {"threshold": threshold, "metrics": metrics, "epochs": epochs}


def run_federated_experiment(
    window_dataset: WindowDataset,
    clients: int = 5,
    rounds: int = 6,
    local_epochs: int = 2,
    hidden: int = 16,
    seed: int = 0,
    batch_size: int = 64,
    learning_rate: float = 0.01,
) -> dict[str, Any]:
    """Train a FedAvg autoencoder and compare it with a centralized baseline."""
    if rounds < 1 or local_epochs < 1:
        raise ValueError("rounds and local_epochs must be at least 1")
    train = window_dataset.subset("train")
    test = window_dataset.subset("test")
    if len(train) == 0 or len(test) == 0:
        raise ValueError("both train and test splits need windows")
    if not np.any(train.y == NORMAL) or not np.any(test.y == NORMAL):
        raise ValueError("the experiment needs normal windows in train and test splits")

    buckets = _partition_clients(window_dataset, clients)
    normal_train_mask = train.y == NORMAL
    X_train_all = train.X[normal_train_mask]
    dim = int(X_train_all.shape[1])

    # Step 1: federated normalisation (weighted aggregate statistics only).
    client_sizes = np.asarray([len(bucket["indices"]) for bucket in buckets], dtype=float)
    total_normal = float(client_sizes.sum())
    client_means = [X_train_all[bucket["indices"]].mean(axis=0) for bucket in buckets]
    global_mean = sum((size / total_normal) * mean for size, mean in zip(client_sizes, client_means))
    global_var = np.zeros(dim, dtype=float)
    for size, mean, bucket in zip(client_sizes, client_means, buckets):
        local = X_train_all[bucket["indices"]]
        local_var = local.var(axis=0)
        global_var += (size / total_normal) * (local_var + (mean - global_mean) ** 2)
    global_std = np.where(global_var < 1e-12, 1.0, np.sqrt(global_var))

    def scale(X: np.ndarray) -> np.ndarray:
        return (X - global_mean[None, :]) / global_std[None, :]

    X_train_scaled = scale(X_train_all)
    X_test_scaled = scale(test.X)
    y_test = np.asarray(test.y, dtype=object)
    client_data = [X_train_scaled[bucket["indices"]] for bucket in buckets]

    # Step 2: FedAvg rounds.
    initial = MLPAutoencoder(input_dim=dim, hidden=hidden, seed=seed)
    global_params = initial.copy_parameters()
    round_log: list[dict[str, Any]] = []
    server_model = MLPAutoencoder(input_dim=dim, hidden=hidden, seed=seed)
    for round_index in range(1, rounds + 1):
        local_params: list[dict[str, np.ndarray]] = []
        local_losses: list[float] = []
        for client_index, (bucket, data) in enumerate(zip(buckets, client_data)):
            local_model = MLPAutoencoder(input_dim=dim, hidden=hidden, seed=seed + client_index * 101 + round_index)
            local_model.load_parameters(global_params)
            losses = local_model.train_local(
                data,
                epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + round_index * 1009 + client_index * 37,
            )
            local_params.append(local_model.copy_parameters())
            local_losses.append(float(np.mean(losses)) if losses else 0.0)
        global_params = _weighted_average_params(local_params, [len(data) for data in client_data])
        server_model.load_parameters(global_params)
        weighted_loss = sum(
            (len(data) / len(X_train_scaled)) * loss
            for data, loss in zip(client_data, local_losses)
        )
        global_loss = float(np.mean(server_model.reconstruction_error(X_train_scaled)))
        round_log.append(
            {
                "round": round_index,
                "global_loss": round(global_loss, 6),
                "mean_local_loss": round(float(weighted_loss), 6),
            }
        )

    # Step 3: distributed scalar threshold (clients share only one quantile each).
    local_quantiles = []
    for data in client_data:
        scores = server_model.reconstruction_error(data)
        local_quantiles.append(float(np.quantile(scores, 0.99)))
    federated_threshold = float(
        sum((len(data) / len(X_train_scaled)) * q for data, q in zip(client_data, local_quantiles))
    )
    federated_scores = server_model.reconstruction_error(X_test_scaled)
    federated_metrics = unsupervised_metrics(
        y_test, federated_scores, federated_threshold, list(ALL_LABELS)
    )

    # Centralized baseline: same architecture, normal-only pooled training,
    # equal total local epochs budget.
    centralized = _central_train(
        X_train_scaled,
        X_test_scaled,
        y_test,
        hidden=hidden,
        epochs=rounds * local_epochs,
        seed=seed,
        batch_size=batch_size,
    )

    return {
        "format": "offcourse-federated-v1",
        "config": {
            "clients": int(clients),
            "rounds": int(rounds),
            "local_epochs": int(local_epochs),
            "hidden": int(hidden),
            "seed": int(seed),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
        },
        "protocol": {
            "shared_by_clients": [
                "model weights each round",
                "weighted aggregate feature mean/variance",
                "one scalar 99th-percentile reconstruction error",
            ],
            "not_shared": ["raw telemetry", "raw feature windows", "window timestamps"],
            "aggregation": "FedAvg weighted by client normal-window count",
            "clients": "normal training windows partitioned by mission family (non-IID)",
        },
        "clients": [
            {
                "client_id": bucket["client_id"],
                "mission_kinds": bucket["mission_kinds"],
                "normal_windows": int(len(bucket["indices"])),
                "threshold_quantile": round(float(q), 6),
            }
            for bucket, q in zip(buckets, local_quantiles)
        ],
        "rounds": round_log,
        "federated": {
            "threshold": round(federated_threshold, 6),
            "metrics": federated_metrics,
        },
        "centralized": {
            "threshold": round(float(centralized["threshold"]), 6),
            "metrics": centralized["metrics"],
            "epochs": centralized["epochs"],
        },
        "data": {
            "normal_train_windows": int(len(X_train_scaled)),
            "test_windows": int(len(X_test_scaled)),
            "input_features": dim,
        },
    }


def format_federated_summary(payload: dict[str, Any]) -> str:
    config = payload["config"]
    lines = [
        f"federated learning | {config['clients']} clients | "
        f"{config['rounds']} rounds x {config['local_epochs']} local epochs"
    ]
    for client in payload["clients"]:
        lines.append(
            f"  {client['client_id']:<9s} {','.join(client['mission_kinds']):<18s} "
            f"{client['normal_windows']} normal windows"
        )
    for name in ("federated", "centralized"):
        metrics = payload[name]["metrics"]
        lines.append(
            f"  {name:<11s} AUC {metrics['roc_auc']:.3f} | F1 {metrics['f1']:.3f} | "
            f"recall {metrics['recall']:.3f} | FPR {metrics['false_positive_rate']:.3f} | "
            f"threshold {payload[name]['threshold']:.4f}"
        )
    return "\n".join(lines)
