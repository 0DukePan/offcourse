from __future__ import annotations

import math

import pytest

from offcourse.config import MISSION_KINDS
from offcourse.missions import create_mission, mission_path_length


@pytest.mark.parametrize("kind", MISSION_KINDS)
def test_every_mission_kind_is_deterministic_and_well_formed(kind: str) -> None:
    first = create_mission(kind, seed=1234)
    second = create_mission(kind, seed=1234)

    assert first.waypoints == second.waypoints
    assert first.cruise_speed_mps == second.cruise_speed_mps
    assert len(first.waypoints) >= 4
    assert 8.0 <= first.cruise_speed_mps <= 11.5
    assert mission_path_length(first) > 60.0

    # The plan starts at the origin after recentring.
    assert abs(first.waypoints[0].x_m) < 1e-9
    assert abs(first.waypoints[0].y_m) < 1e-9
    for point in first.waypoints:
        assert all(math.isfinite(value) for value in (point.x_m, point.y_m, point.alt_m))
        assert point.alt_m >= 15.0


def test_different_seeds_change_the_mission() -> None:
    a = create_mission("survey", seed=1)
    b = create_mission("survey", seed=2)
    assert a.waypoints != b.waypoints


def test_unknown_mission_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown mission kind"):
        create_mission("loop-the-loop", seed=1)
