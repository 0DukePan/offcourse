"""Pydantic request models for the web API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..config import DEFAULT_SEED


class SessionCreateRequest(BaseModel):
    source: Literal["simulation", "independent", "recording"]
    mission_kind: str | None = None
    anomaly_kind: str | None = "random"
    seed: int = DEFAULT_SEED
    shape: str | None = None
    recording_id: str | None = None
    model_id: str | None = None
    speed: float = Field(default=1.0, ge=0.05, le=32.0)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    autoplay: bool = True


class SessionControlRequest(BaseModel):
    action: Literal["pause", "resume", "restart", "seek", "speed", "stop"]
    tick: int | None = None
    t_s: float | None = None
    speed: float | None = Field(default=None, ge=0.05, le=32.0)
