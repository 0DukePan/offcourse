from __future__ import annotations

import math

import pytest

from offcourse.anomalies import make_anomaly
from offcourse.config import ANOMALY_KINDS


@pytest.mark.parametrize("kind", ANOMALY_KINDS)
def test_every_anomaly_is_deterministic_and_inside_the_mission(kind: str) -> None:
    first = make_anomaly(kind, nominal_duration_s=40.0, seed=99)
    second = make_anomaly(kind, nominal_duration_s=40.0, seed=99)

    assert first == second
    assert first.kind == kind
    assert 0.0 <= first.start_s < 40.0
    assert first.end_s is not None
    assert first.end_s > first.start_s
    assert first.end_s <= 40.0
    for value in first.params.values():
        assert math.isfinite(value)


def test_unknown_anomaly_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown anomaly kind"):
        make_anomaly("alien_abduction", nominal_duration_s=30.0, seed=1)
