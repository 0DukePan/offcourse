from __future__ import annotations

import pytest

from offcourse.adapters import (
    PX4_TOPIC_MAPPING,
    PX4TelemetryAdapter,
    SOURCE_MODES,
    PreparedMission,
    TelemetrySource,
    validate_px4_mapping,
)
from offcourse.telemetry import TELEMETRY_COLUMNS


def test_mapping_covers_every_telemetry_column() -> None:
    validate_px4_mapping()
    mapped = {column for entry in PX4_TOPIC_MAPPING for column in entry["target_columns"]}
    assert mapped == set(TELEMETRY_COLUMNS) - {"t_s"}
    for entry in PX4_TOPIC_MAPPING:
        assert entry["conversion"] and entry["topic"] and entry["fields"]


def test_px4_adapter_is_explicitly_unverified_and_raises() -> None:
    adapter = PX4TelemetryAdapter()
    assert adapter.source_mode == "live_telemetry"
    with pytest.raises(NotImplementedError, match="not implemented|not validated|not flight-validated"):
        adapter.prepare({})


def test_source_modes_do_not_claim_precomputed_is_live() -> None:
    assert set(SOURCE_MODES) == {
        "precomputed_simulation_playback",
        "precomputed_independent_playback",
        "recording_replay",
        "live_telemetry",
    }
    assert "precomputed" in SOURCE_MODES["precomputed_simulation_playback"]
    assert "not a live sensor feed" in SOURCE_MODES["recording_replay"]
    assert "No such adapter" in SOURCE_MODES["live_telemetry"]


def test_prepared_mission_contract() -> None:
    prepared = PreparedMission(
        mission_id="m1",
        title="Test",
        source="simulation",
        source_mode="precomputed_simulation_playback",
        source_description="test",
        rows=[],
        plan_waypoints=None,
        truth=None,
        truth_known=False,
        sim_truth_positions=None,
        duration_s=0.0,
    )
    assert prepared.has_physical_truth is False
    assert isinstance(PX4TelemetryAdapter(), TelemetrySource)
