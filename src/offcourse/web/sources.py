"""Prepared mission builders for each supported telemetry source."""

from __future__ import annotations

from typing import Any

from ..alt_source import ALT_SHAPES, ALT_SOURCE_NAME, generate_alternate_mission_bundle
from ..anomalies import AnomalySpec
from ..adapters import PreparedMission, SOURCE_MODES
from ..config import (
    ANOMALY_KINDS,
    DEFAULT_SEED,
    MISSION_KINDS,
)
from ..live import build_live_mission
from .recordings import RecordingStore


def resolve_anomaly_kind(raw: str | None, seed: int) -> str | None:
    if raw in (None, "", "none"):
        return None
    if raw == "random":
        return ANOMALY_KINDS[int(seed) % len(ANOMALY_KINDS)]
    if raw in ANOMALY_KINDS:
        return raw
    raise ValueError(
        f"unknown anomaly_kind {raw!r}; expected random, none, or one of {', '.join(ANOMALY_KINDS)}"
    )


def _truth_from_spec(
    anomaly: AnomalySpec | None,
    origin: str,
    engine: str,
) -> dict[str, Any]:
    if anomaly is None:
        return {
            "kind": None,
            "start_s": None,
            "end_s": None,
            "origin": origin,
            "injected": False,
            "engine": engine,
        }
    return {
        "kind": anomaly.kind,
        "start_s": float(anomaly.start_s),
        "end_s": None if anomaly.end_s is None else float(anomaly.end_s),
        "origin": origin,
        "injected": True,
        "engine": engine,
    }


def _prepare_simulation(config: dict[str, Any]) -> PreparedMission:
    mission_kind = config.get("mission_kind") or "orbit"
    if mission_kind not in MISSION_KINDS:
        raise ValueError(
            f"unknown mission_kind {mission_kind!r}; expected one of {', '.join(MISSION_KINDS)}"
        )
    seed = int(config.get("seed", DEFAULT_SEED))
    chosen_anomaly = resolve_anomaly_kind(config.get("anomaly_kind", "random"), seed)
    scenario = build_live_mission(
        seed=seed,
        mission_kind=mission_kind,
        anomaly_kind="none" if chosen_anomaly is None else chosen_anomaly,
    )
    plan = scenario["plan"]
    result = scenario["result"]
    rows = result.rows
    true_positions = [
        (float(x), float(y), float(z))
        for x, y, z in zip(result.true_x_m, result.true_y_m, result.true_alt_m)
    ]
    if len(true_positions) != len(rows):
        true_positions = []
    truth = _truth_from_spec(
        result.anomaly,
        origin="simulator_ground_truth",
        engine="offcourse primary simulator",
    )
    if truth["injected"]:
        truth["start_s"] = float(result.anomaly_start_s or 0.0)
        truth["end_s"] = (
            float(result.anomaly_end_s)
            if result.anomaly_end_s is not None
            else float(result.duration_s)
        )
    return PreparedMission(
        mission_id=plan.mission_id,
        title=f"Simulation · {plan.kind} · {chosen_anomaly or 'nominal'}",
        source="simulation",
        source_mode="precomputed_simulation_playback",
        source_description=(
            "Primary offcourse simulator rows generated for this session, then streamed tick-by-tick. "
            "Inference is online/causal per completed window; telemetry is precomputed simulation "
            "playback, NOT a live sensor feed. Physical truth trajectory is simulator ground truth "
            "shown separately from measured GPS telemetry."
        ),
        rows=rows,
        plan_waypoints=[
            [float(point.x_m), float(point.y_m), float(point.alt_m)] for point in plan.waypoints
        ],
        truth=truth,
        truth_known=True,
        sim_truth_positions=true_positions or None,
        duration_s=round(float(result.duration_s), 3),
        metadata={
            "mission_kind": plan.kind,
            "anomaly_kind": chosen_anomaly,
            "seed": seed,
            "engine": "offcourse.simulator",
            "mission_seed": plan.seed,
            "ticks": len(rows),
            "true_trajectory_source": "offcourse.simulator SimulationResult.true_x_m/true_y_m/true_alt_m",
            "source_mode_note": SOURCE_MODES["precomputed_simulation_playback"],
        },
    )


def _prepare_independent(config: dict[str, Any]) -> PreparedMission:
    shape = config.get("shape") or config.get("mission_kind") or "figure8"
    if shape not in ALT_SHAPES:
        raise ValueError(
            f"unknown independent-source shape {shape!r}; expected one of {', '.join(ALT_SHAPES)}"
        )
    seed = int(config.get("seed", DEFAULT_SEED))
    chosen_anomaly = resolve_anomaly_kind(config.get("anomaly_kind", "random"), seed)
    mission_id = f"alt-{shape}-{seed}"
    bundle = generate_alternate_mission_bundle(
        shape=shape,
        anomaly_kind=chosen_anomaly,
        mission_seed=seed,
        mission_id=mission_id,
        split="test",
    )
    record = bundle.record
    true_positions = bundle.true_positions if len(bundle.true_positions) == len(record.rows) else []
    anomaly = record.anomaly
    if anomaly is None:
        truth = {
            "kind": None,
            "start_s": None,
            "end_s": None,
            "origin": "alternate_simulator_ground_truth",
            "injected": False,
            "engine": ALT_SOURCE_NAME,
        }
    else:
        truth = {
            "kind": anomaly.kind,
            "start_s": float(anomaly.start_s),
            "end_s": float(anomaly.end_s),
            "origin": "alternate_simulator_ground_truth",
            "injected": True,
            "engine": ALT_SOURCE_NAME,
        }
    return PreparedMission(
        mission_id=record.mission_id,
        title=f"Independent source · {shape} · {chosen_anomaly or 'nominal'}",
        source="independent",
        source_mode="precomputed_independent_playback",
        source_description=(
            f"Independent cross-source simulator {ALT_SOURCE_NAME} (pure-pursuit dynamics, unseen "
            "shapes, separate anomaly implementations), streamed as precomputed simulation playback. "
            "Not PX4/Gazebo and not real-flight data; physical truth is alternate-simulator truth."
        ),
        rows=record.rows,
        plan_waypoints=[
            [float(point.x_m), float(point.y_m), float(point.alt_m)]
            for point in record.plan.waypoints
        ],
        truth=truth,
        truth_known=True,
        sim_truth_positions=true_positions or None,
        duration_s=round(float(record.duration_s), 3),
        metadata={
            "shape": shape,
            "anomaly_kind": chosen_anomaly,
            "seed": seed,
            "engine": ALT_SOURCE_NAME,
            "ticks": len(record.rows),
            "true_trajectory_source": "offcourse.alt_source._fly true_x/true_y/true_alt (exposed via AlternateMissionBundle)",
            "source_mode_note": SOURCE_MODES["precomputed_independent_playback"],
        },
    )


def _prepare_recording(config: dict[str, Any], store: RecordingStore) -> PreparedMission:
    recording_id = config.get("recording_id")
    if not recording_id:
        raise ValueError("recording_id is required when source='recording'")
    loaded = store.load_recording(str(recording_id))
    return PreparedMission(
        mission_id=str(recording_id),
        title=loaded["title"],
        source="recording",
        source_mode="recording_replay",
        source_description=loaded["source_description"],
        rows=loaded["rows"],
        plan_waypoints=loaded["plan_waypoints"],
        truth=loaded["truth"],
        truth_known=bool(loaded["truth_known"]),
        sim_truth_positions=None,
        duration_s=float(loaded["duration_s"]),
        metadata={
            **loaded.get("metadata", {}),
            "ticks": len(loaded["rows"]),
            "source_mode_note": SOURCE_MODES["recording_replay"],
        },
    )


def prepare_mission(config: dict[str, Any], recording_store: RecordingStore) -> PreparedMission:
    source = config.get("source")
    if source == "simulation":
        return _prepare_simulation(config)
    if source == "independent":
        return _prepare_independent(config)
    if source == "recording":
        return _prepare_recording(config, recording_store)
    raise ValueError(f"unknown source {source!r}; expected simulation, independent or recording")
