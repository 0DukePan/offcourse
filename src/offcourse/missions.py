"""Synthetic mission planner.

A mission is a list of waypoints in a local east/north/altitude frame (metres).
Five mission families give the detector different geometry, speeds and turn
patterns, so it cannot learn one route shape by heart:

* ``survey``    — serpentine sweep over a rectangular area
* ``corridor``  — linear inspection with gentle lateral offsets
* ``perimeter`` — closed polygon patrol
* ``delivery``  — out-and-back run with a shortcut home
* ``orbit``     — transit to a point then a circular loiter
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import MISSION_KINDS


@dataclass(frozen=True)
class Waypoint:
    x_m: float
    y_m: float
    alt_m: float

    def as_dict(self) -> dict[str, float]:
        return {
            "x_m": round(float(self.x_m), 3),
            "y_m": round(float(self.y_m), 3),
            "alt_m": round(float(self.alt_m), 3),
        }


@dataclass(frozen=True)
class MissionPlan:
    mission_id: str
    kind: str
    seed: int
    waypoints: list[Waypoint]
    cruise_speed_mps: float

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.mission_id,
            "kind": self.kind,
            "seed": self.seed,
            "cruise_speed_mps": round(self.cruise_speed_mps, 3),
            "waypoints": [point.as_dict() for point in self.waypoints],
        }


def _rotate(points: list[tuple[float, float]], angle: float) -> list[tuple[float, float]]:
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    out = []
    for x, y in points:
        out.append((x * cos_a - y * sin_a, x * sin_a + y * cos_a))
    return out


def _recentre(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    x0, y0 = points[0]
    return [(x - x0, y - y0) for x, y in points]


def _survey_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    half_leg = float(rng.uniform(42.0, 62.0))
    step = float(rng.uniform(34.0, 52.0))
    return [
        (-step, -half_leg),
        (-step, half_leg),
        (0.0, half_leg),
        (0.0, -half_leg),
        (step, -half_leg),
        (step, half_leg),
    ]


def _corridor_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    length = float(rng.uniform(180.0, 260.0))
    wobble = float(rng.uniform(9.0, 22.0))
    fractions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    signs = [0.0, 1.0, -1.0, 1.0, -1.0, 0.0]
    return [(length * frac, wobble * sign) for frac, sign in zip(fractions, signs)]


def _perimeter_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    sides = int(rng.integers(5, 8))
    radius = float(rng.uniform(38.0, 62.0))
    phase = float(rng.uniform(0.0, math.tau))
    points = []
    for i in range(sides):
        angle = phase + math.tau * i / sides
        points.append((radius * math.cos(angle), radius * math.sin(angle)))
    points.append(points[0])
    return points


def _delivery_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    distance = float(rng.uniform(110.0, 170.0))
    skew = float(rng.uniform(-25.0, 25.0))
    drop = (distance * 0.75, skew)
    return [
        (0.0, 0.0),
        (distance * 0.35, skew * 0.4 + 12.0),
        drop,
        (distance * 0.55, skew * 0.6 - 16.0),
        (0.0, 0.0),
    ]


def _orbit_shape(rng: np.random.Generator) -> list[tuple[float, float]]:
    transit = float(rng.uniform(65.0, 110.0))
    radius = float(rng.uniform(28.0, 44.0))
    phase = float(rng.uniform(0.0, math.tau))
    points = [(0.0, 0.0), (transit, 0.0)]
    for i in range(7):
        angle = phase + math.tau * i / 7
        points.append((transit + radius * math.cos(angle), radius * math.sin(angle)))
    return points


_SHAPES = {
    "survey": _survey_shape,
    "corridor": _corridor_shape,
    "perimeter": _perimeter_shape,
    "delivery": _delivery_shape,
    "orbit": _orbit_shape,
}


def create_mission(kind: str, seed: int, mission_id: str | None = None) -> MissionPlan:
    """Build one deterministic mission plan for ``kind`` and ``seed``."""
    if kind not in _SHAPES:
        raise ValueError(f"unknown mission kind {kind!r}; expected one of {', '.join(MISSION_KINDS)}")

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    points = _SHAPES[kind](rng)
    points = _rotate(points, float(rng.uniform(0.0, math.tau)))
    points = _recentre(points)

    base_alt = float(rng.uniform(32.0, 58.0))
    altitude_wobble = float(rng.uniform(0.0, 7.0))
    waypoints = []
    for index, (x, y) in enumerate(points):
        alt = base_alt + altitude_wobble * math.sin(index * 1.3 + rng.uniform(0.0, 0.7))
        waypoints.append(Waypoint(float(x), float(y), float(max(15.0, alt))))

    cruise = float(rng.uniform(8.0, 11.5))
    if mission_id is None:
        mission_id = f"m-{kind}-{int(seed)}"
    return MissionPlan(
        mission_id=mission_id,
        kind=kind,
        seed=int(seed),
        waypoints=waypoints,
        cruise_speed_mps=cruise,
    )


def mission_path_length(plan: MissionPlan) -> float:
    return sum(
        math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)
        for a, b in zip(plan.waypoints, plan.waypoints[1:])
    )
