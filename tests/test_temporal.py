from __future__ import annotations

import numpy as np

from offcourse.lstm import NumpyLSTMAutoencoder
from offcourse.missions import create_mission
from offcourse.sequences import (
    SEQUENCE_CHANNELS,
    SEQUENCE_CHANNEL_DESCRIPTIONS,
    SEQUENCE_LENGTH,
    extract_sequences,
    latest_sequence,
    sequence_channels,
    validate_sequence_shape,
)
from offcourse.features import extract_windows
from offcourse.simulator import simulate_mission


def test_sequence_channel_schema() -> None:
    assert len(SEQUENCE_CHANNELS) == len(set(SEQUENCE_CHANNELS))
    assert set(SEQUENCE_CHANNELS) == set(SEQUENCE_CHANNEL_DESCRIPTIONS)


def test_sequence_extraction_matches_windows_and_is_finite() -> None:
    result = simulate_mission(create_mission("survey", seed=12345))
    columns = {
        column: np.asarray([row[column] for row in result.rows], dtype=float)
        for column in result.rows[0]
    }
    per_tick = sequence_channels(columns)
    assert per_tick.shape == (len(result.rows), len(SEQUENCE_CHANNELS))
    assert np.all(np.isfinite(per_tick))

    _, windows = extract_windows(columns, window_ticks=24, stride=6)
    seqs = extract_sequences(columns, windows, SEQUENCE_LENGTH)
    validate_sequence_shape(seqs, SEQUENCE_LENGTH)
    assert seqs.shape == (len(windows), SEQUENCE_LENGTH, len(SEQUENCE_CHANNELS))
    assert np.all(np.isfinite(seqs))
    latest = latest_sequence(columns, window_ticks=24, sequence_length=SEQUENCE_LENGTH)
    assert latest.shape == (1, SEQUENCE_LENGTH, len(SEQUENCE_CHANNELS))


def test_lstm_analytic_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(3)
    model = NumpyLSTMAutoencoder(input_channels=3, sequence_length=4, hidden=3, seed=5)
    x = rng.normal(size=(2, 4, 3))
    _, grads = model.loss_and_grads(x)
    epsilon = 1e-5
    for name in model.PARAM_NAMES:
        flat = model.params[name].reshape(-1)
        for index in {0, flat.size // 2, flat.size - 1}:
            original = flat[index]
            flat[index] = original + epsilon
            plus, _ = model.loss_and_grads(x)
            flat[index] = original - epsilon
            minus, _ = model.loss_and_grads(x)
            flat[index] = original
            numeric = (plus - minus) / (2 * epsilon)
            analytic = grads[name].reshape(-1)[index]
            relative = abs(numeric - analytic) / max(1.0, abs(numeric), abs(analytic))
            assert relative < 1e-5, f"{name}[{index}]: numeric={numeric} analytic={analytic}"


def test_lstm_learns_normal_sequences_and_flags_perturbations() -> None:
    rng = np.random.default_rng(1)
    n, t_steps, channels = 240, 6, 4
    phase = rng.normal(0.0, 0.08, (n, 1, 1))
    time_axis = np.linspace(0.0, 1.0, t_steps)[None, :, None]
    normal = np.concatenate(
        [
            np.sin(2 * np.pi * time_axis + phase),
            np.cos(2 * np.pi * time_axis + phase),
            time_axis + rng.normal(0.0, 0.02, (n, t_steps, 1)),
            0.5 + rng.normal(0.0, 0.03, (n, t_steps, 1)),
        ],
        axis=2,
    )
    model = NumpyLSTMAutoencoder(channels, t_steps, hidden=8, seed=2)
    model.fit(normal, epochs=25, batch_size=64, seed=2)
    assert model.loss_history[-1] < model.loss_history[0]
    errors = model.reconstruction_error(normal)
    perturbed = normal[:20].copy()
    perturbed[:, :, 0] += 2.0
    perturbed_errors = model.reconstruction_error(perturbed)
    assert float(perturbed_errors.mean()) > float(errors.mean()) * 3.0
