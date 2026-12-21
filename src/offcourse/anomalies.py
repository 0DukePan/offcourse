"""Anomaly catalogue and deterministic parameter planning.

Each anomaly class is a different failure mode with a physical or sensor
signature. The simulator takes the parameters below; the detector only sees the
resulting telemetry.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .config import ANOMALY_KINDS


@dataclass(frozen=True)
class AnomalySpec:
    """One injected anomaly window inside a mission."""

    kind: str
    start_s: float
    end_s: float | None
    params: dict[str, float] = field(default_factory=dict)

    def as_dict(self, resolved_end_s: float | None = None) -> dict[str, object]:
        end_s = self.end_s if self.end_s is not None else resolved_end_s
        return {
            "kind": self.kind,
            "start_s": round(float(self.start_s), 3),
            "end_s": None if end_s is None else round(float(end_s), 3),
            "params": {key: round(float(value), 4) for key, value in self.params.items()},
        }


def make_anomaly(kind: str, nominal_duration_s: float, seed: int) -> AnomalySpec:
    """Pick a sensible time window and severity for ``kind`` from ``seed``.

    The window sits in the middle of the mission so every recording has normal
    flight before and after it.
    """
    if kind not in ANOMALY_KINDS:
        raise ValueError(f"unknown anomaly kind {kind!r}; expected one of {', '.join(ANOMALY_KINDS)}")

    rng = random.Random(int(seed))
    duration = max(float(nominal_duration_s), 12.0)

    def start_at(fraction: float) -> float:
        return round(duration * fraction, 2)

    if kind == "gps_spoofing":
        start = start_at(rng.uniform(0.28, 0.52))
        length = rng.uniform(6.0, 10.0)
        end = min(start + length, duration - 1.0)
        angle = rng.uniform(0.0, math.tau)
        magnitude = rng.uniform(13.0, 24.0)
        return AnomalySpec(
            kind=kind,
            start_s=start,
            end_s=end,
            params={
                "dx_m": math.cos(angle) * magnitude,
                "dy_m": math.sin(angle) * magnitude,
                "alt_m": rng.uniform(1.5, 3.5) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.8, 3.0),
            },
        )

    if kind == "gps_jamming":
        start = start_at(rng.uniform(0.28, 0.55))
        length = rng.uniform(5.0, 8.0)
        end = min(start + length, duration - 1.0)
        return AnomalySpec(
            kind=kind,
            start_s=start,
            end_s=end,
            params={
                "pos_sigma_m": rng.uniform(1.4, 2.6),
                "vel_sigma_mps": rng.uniform(2.0, 3.8),
                "sat_drop": rng.uniform(6.0, 10.0),
                "hdop_add": rng.uniform(3.5, 7.0),
                "ramp_s": rng.uniform(0.4, 0.9),
            },
        )

    if kind == "wind_gust":
        start = start_at(rng.uniform(0.28, 0.52))
        length = rng.uniform(5.5, 9.0)
        end = min(start + length, duration - 1.0)
        angle = rng.uniform(0.0, math.tau)
        magnitude = rng.uniform(5.5, 9.5)
        return AnomalySpec(
            kind=kind,
            start_s=start,
            end_s=end,
            params={
                "wx_mps": math.cos(angle) * magnitude,
                "wy_mps": math.sin(angle) * magnitude,
                "wz_mps": rng.uniform(0.6, 1.6) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.0, 1.8),
            },
        )

    if kind == "motor_fault":
        start = start_at(rng.uniform(0.28, 0.52))
        length = rng.uniform(6.5, 10.0)
        end = min(start + length, duration - 1.0)
        return AnomalySpec(
            kind=kind,
            start_s=start,
            end_s=end,
            params={
                "motor": float(rng.randrange(4)),
                "loss": rng.uniform(0.55, 0.78),
                "yaw_sign": float(rng.choice((-1.0, 1.0))),
                "ramp_s": rng.uniform(0.4, 0.9),
            },
        )

    if kind == "compass_fault":
        start = start_at(rng.uniform(0.27, 0.50))
        length = rng.uniform(7.0, 10.0)
        end = min(start + length, duration - 1.0)
        return AnomalySpec(
            kind=kind,
            start_s=start,
            end_s=end,
            params={
                "bias_deg": rng.uniform(28.0, 58.0) * rng.choice((-1.0, 1.0)),
                "ramp_s": rng.uniform(1.3, 2.2),
            },
        )

    # waypoint_skip: a guidance discontinuity followed by a recovery on the
    # remaining mission items. The detector looks for the jump itself; the
    # short window records the re-route, not the rest of the flight.
    start = start_at(rng.uniform(0.25, 0.45))
    length = rng.uniform(2.5, 3.5)
    end = min(start + length, duration - 1.0)
    return AnomalySpec(
        kind=kind,
        start_s=start,
        end_s=end,
        params={"skip": 2.0},
    )
