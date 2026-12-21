"""A small NumPy LSTM encoder-decoder autoencoder.

No deep-learning framework is required: this keeps the project installable with
NumPy/scikit-learn only and makes the federated-friendly parameter structure
explicit. The encoder reads a pooled window of sequence channels, compresses
it into a latent vector, and an LSTM decoder reconstructs the window; the
mean squared reconstruction error is the anomaly score.

Gradients are analytic (BPTT) and verified against finite differences in the
tests. Training is deterministic for a given seed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _lstm_forward(
    x: np.ndarray,
    wx: np.ndarray,
    wh: np.ndarray,
    b: np.ndarray,
    h0: np.ndarray | None = None,
    c0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[Any, ...]]]:
    n, t_steps, _ = x.shape
    hidden = wh.shape[0]
    h = np.zeros((n, hidden), dtype=float) if h0 is None else h0
    c = np.zeros((n, hidden), dtype=float) if c0 is None else c0
    hs = np.zeros((n, t_steps, hidden), dtype=float)
    caches: list[tuple[Any, ...]] = []
    for t in range(t_steps):
        h_prev = h
        c_prev = c
        x_t = x[:, t, :]
        z = x_t @ wx + h_prev @ wh + b
        i = sigmoid(z[:, :hidden])
        f = sigmoid(z[:, hidden : 2 * hidden])
        g = np.tanh(z[:, 2 * hidden : 3 * hidden])
        o = sigmoid(z[:, 3 * hidden :])
        c = f * c_prev + i * g
        tanh_c = np.tanh(c)
        h = o * tanh_c
        hs[:, t, :] = h
        caches.append((x_t, h_prev, c_prev, i, f, g, o, tanh_c))
    return h, c, hs, caches


def _lstm_backward(
    dhs: np.ndarray,
    dh_final: np.ndarray | None,
    dc_final: np.ndarray | None,
    caches: list[tuple[Any, ...]],
    wx: np.ndarray,
    wh: np.ndarray,
    hidden: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, t_steps, _ = dhs.shape
    dwx = np.zeros_like(wx)
    dwh = np.zeros_like(wh)
    db = np.zeros(4 * hidden, dtype=float)
    dx = np.zeros((n, t_steps, wx.shape[0]), dtype=float)
    dh_next = np.zeros((n, hidden), dtype=float)
    dc_next = np.zeros((n, hidden), dtype=float)

    for t in range(t_steps - 1, -1, -1):
        x_t, h_prev, c_prev, i, f, g, o, tanh_c = caches[t]
        dh = dhs[:, t, :] + dh_next
        dc_future = dc_next
        if t == t_steps - 1:
            if dh_final is not None:
                dh = dh + dh_final
            if dc_final is not None:
                dc_future = dc_future + dc_final
        do = dh * tanh_c
        dc = dh * o * (1.0 - tanh_c * tanh_c) + dc_future
        dz = np.zeros((n, 4 * hidden), dtype=float)
        dz[:, :hidden] = dc * g * i * (1.0 - i)
        dz[:, hidden : 2 * hidden] = dc * c_prev * f * (1.0 - f)
        dz[:, 2 * hidden : 3 * hidden] = dc * i * (1.0 - g * g)
        dz[:, 3 * hidden :] = do * o * (1.0 - o)
        dwx += x_t.T @ dz
        dwh += h_prev.T @ dz
        db += dz.sum(axis=0)
        dx[:, t, :] = dz @ wx.T
        dh_next = dz @ wh.T
        dc_next = dc * f
    return dwx, dwh, db, dx, dh_next, dc_next


class NumpyLSTMAutoencoder:
    """LSTM encoder → latent → LSTM decoder → linear reconstruction."""

    PARAM_NAMES = ("Wx_e", "Wh_e", "b_e", "Wx_d", "Wh_d", "b_d", "Wo", "bo")

    def __init__(
        self,
        input_channels: int,
        sequence_length: int,
        hidden: int = 16,
        seed: int = 0,
    ) -> None:
        self.input_channels = int(input_channels)
        self.sequence_length = int(sequence_length)
        self.hidden = int(hidden)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

        def scale(fan_in: int) -> float:
            return math.sqrt(1.0 / max(1, fan_in))

        self.params: dict[str, np.ndarray] = {
            "Wx_e": rng.normal(0.0, scale(input_channels), (input_channels, 4 * hidden)),
            "Wh_e": rng.normal(0.0, scale(hidden), (hidden, 4 * hidden)),
            "b_e": np.zeros(4 * hidden, dtype=float),
            "Wx_d": rng.normal(0.0, scale(hidden), (hidden, 4 * hidden)),
            "Wh_d": rng.normal(0.0, scale(hidden), (hidden, 4 * hidden)),
            "b_d": np.zeros(4 * hidden, dtype=float),
            "Wo": rng.normal(0.0, scale(hidden), (hidden, input_channels)),
            "bo": np.zeros(input_channels, dtype=float),
        }
        self.channel_mean = np.zeros(input_channels, dtype=float)
        self.channel_std = np.ones(input_channels, dtype=float)
        self.loss_history: list[float] = []
        self.epochs_trained = 0

    # --- normalisation ----------------------------------------------------

    def _normalise(self, sequences: np.ndarray) -> np.ndarray:
        return (sequences - self.channel_mean[None, None, :]) / self.channel_std[None, None, :]

    def _set_norm(self, normal_sequences: np.ndarray) -> None:
        mean = normal_sequences.mean(axis=(0, 1))
        std = normal_sequences.std(axis=(0, 1))
        std = np.where(std < 1e-6, 1.0, std)
        self.channel_mean = mean.astype(float)
        self.channel_std = std.astype(float)

    # --- forward / backward ------------------------------------------------

    def _forward(self, x: np.ndarray):
        n, t_steps, _ = x.shape
        hidden = self.hidden
        p = self.params
        h_e, c_e, _hs_e, cache_e = _lstm_forward(x, p["Wx_e"], p["Wh_e"], p["b_e"])
        latent = h_e
        dec_in = np.repeat(latent[:, None, :], t_steps, axis=1)
        h_d, _c_d, hs_d, cache_d = _lstm_forward(
            dec_in, p["Wx_d"], p["Wh_d"], p["b_d"], h0=latent, c0=c_e
        )
        yhat = hs_d @ p["Wo"] + p["bo"]
        return yhat, {
            "x": x,
            "cache_e": cache_e,
            "cache_d": cache_d,
            "hs_d": hs_d,
            "latent": latent,
            "c_e": c_e,
            "n": n,
            "t": t_steps,
            "hidden": hidden,
        }

    def loss_and_grads(
        self, x_normalised: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        yhat, cache = self._forward(x_normalised)
        diff = yhat - cache["x"]
        n, t_steps = cache["n"], cache["t"]
        loss = float(np.mean(diff * diff))
        d_y = (2.0 / (n * t_steps * self.input_channels)) * diff

        p = self.params
        hidden = self.hidden
        grads: dict[str, np.ndarray] = {}

        d_wo = np.einsum("nth,ntc->hc", cache["hs_d"], d_y)
        d_bo = d_y.sum(axis=(0, 1))
        d_hs_d = d_y @ p["Wo"].T

        d_wx_d, d_wh_d, d_b_d, d_dec_in, d_h0_d, d_c0_d = _lstm_backward(
            d_hs_d, None, None, cache["cache_d"], p["Wx_d"], p["Wh_d"], hidden
        )
        d_latent = d_dec_in.sum(axis=1)

        d_h_e = d_latent + (d_h0_d if d_h0_d is not None else 0.0)
        d_c_e = d_c0_d if d_c0_d is not None else 0.0
        zeros = np.zeros((n, t_steps, hidden), dtype=float)
        d_wx_e, d_wh_e, d_b_e, _, _, _ = _lstm_backward(
            zeros, d_h_e, d_c_e, cache["cache_e"], p["Wx_e"], p["Wh_e"], hidden
        )

        grads["Wx_e"] = d_wx_e
        grads["Wh_e"] = d_wh_e
        grads["b_e"] = d_b_e
        grads["Wx_d"] = d_wx_d
        grads["Wh_d"] = d_wh_d
        grads["b_d"] = d_b_d
        grads["Wo"] = d_wo
        grads["bo"] = d_bo
        return loss, grads

    # --- public API --------------------------------------------------------

    def fit(
        self,
        normal_sequences: np.ndarray,
        epochs: int = 35,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-5,
        seed: int = 0,
    ) -> "NumpyLSTMAutoencoder":
        if normal_sequences.ndim != 3:
            raise ValueError("normal_sequences must be (n, time, channels)")
        if normal_sequences.shape[0] == 0:
            raise ValueError("no normal sequences to train on")
        if normal_sequences.shape[2] != self.input_channels:
            raise ValueError("sequence channel count does not match model")
        if normal_sequences.shape[1] != self.sequence_length:
            raise ValueError("sequence length does not match model")

        self._set_norm(normal_sequences)
        x_all = self._normalise(normal_sequences)
        rng = np.random.default_rng((int(seed) + 17_171) & 0xFFFFFFFF)
        m = {name: np.zeros_like(value) for name, value in self.params.items()}
        v = {name: np.zeros_like(value) for name, value in self.params.items()}
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        self.loss_history = []
        for _epoch in range(epochs):
            order = rng.permutation(x_all.shape[0])
            epoch_losses = []
            for start in range(0, len(order), batch_size):
                batch = x_all[order[start : start + batch_size]]
                loss, grads = self.loss_and_grads(batch)
                epoch_losses.append(loss)
                step += 1
                for name in self.PARAM_NAMES:
                    grad = np.clip(grads[name], -5.0, 5.0) + weight_decay * self.params[name]
                    m[name] = beta1 * m[name] + (1.0 - beta1) * grad
                    v[name] = beta2 * v[name] + (1.0 - beta2) * (grad * grad)
                    m_hat = m[name] / (1.0 - beta1**step)
                    v_hat = v[name] / (1.0 - beta2**step)
                    self.params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            self.loss_history.append(float(np.mean(epoch_losses)))
            self.epochs_trained += 1
        return self

    def reconstruct(self, sequences: np.ndarray) -> np.ndarray:
        if sequences.ndim != 3 or sequences.shape[2] != self.input_channels:
            raise ValueError("sequences must be (n, time, channels)")
        x = self._normalise(sequences)
        yhat, _ = self._forward(x)
        return yhat

    def reconstruction_error(self, sequences: np.ndarray) -> np.ndarray:
        sequences = np.asarray(sequences, dtype=float)
        if len(sequences) == 0:
            return np.empty(0, dtype=float)
        x = self._normalise(sequences)
        yhat, _ = self._forward(x)
        return np.mean((yhat - x) ** 2, axis=(1, 2))
