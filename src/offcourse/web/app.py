"""FastAPI application: REST + WebSocket streaming + static SPA serving."""

from __future__ import annotations

import asyncio
import copy
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from .. import __version__
from ..adapters import SOURCE_MODES
from ..config import ANOMALY_KINDS, DEFAULT_SEED, MISSION_KINDS
from ..explanations import SCORE_DEFINITIONS
from ..alt_source import ALT_SHAPES, ALT_SOURCE_NAME
from .models_registry import ModelRegistry, ValidationStore, meta_payload
from .recordings import RecordingStore
from .reports import render_mission_report_html, report_json_bytes, trajectory_for_report
from .schemas import SessionControlRequest, SessionCreateRequest
from .sessions import SessionManager
from .sources import prepare_mission  # noqa: F401  (re-exported for tests/tools)


def _resolve_dir(explicit: str | Path | None, env_name: str, default: Path) -> Path:
    import os

    if explicit is not None:
        return Path(explicit).resolve()
    env_value = os.environ.get(env_name)
    if env_value:
        return Path(env_value).resolve()
    return default.resolve()


def _resolve_static_dir(static_dir: str | Path | None) -> Path | None:
    import os

    if static_dir is not None:
        return Path(static_dir).resolve()
    env_value = os.environ.get("OFFCOURSE_STATIC_DIR")
    if env_value:
        return Path(env_value).resolve()
    cwd = Path.cwd()
    for candidate in (cwd / "frontend" / "dist", cwd.parent / "frontend" / "dist"):
        if candidate.exists():
            return candidate.resolve()
    return None


def create_app(
    model_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    static_dir: str | Path | None = None,
    validation_file: str | Path | None = None,
) -> FastAPI:
    registry = ModelRegistry(_resolve_dir(model_dir, "OFFCOURSE_MODEL_DIR", Path.cwd() / "artifacts" / "models"))
    recording_store = RecordingStore(_resolve_dir(data_dir, "OFFCOURSE_DATA_DIR", Path.cwd() / "data"))
    validation_store = ValidationStore(validation_file)
    static_root = _resolve_static_dir(static_dir)
    manager = SessionManager(registry, recording_store)

    # Optional CORS for the Vite dev server; production Docker serves same-origin.
    import os

    cors_origins = [
        origin.strip()
        for origin in os.environ.get(
            "OFFCOURSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await manager.shutdown()

    app = FastAPI(
        title="offcourse interactive 3D UAV platform",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.registry = registry
    app.state.recording_store = recording_store
    app.state.validation_store = validation_store
    app.state.manager = manager
    app.state.static_root = static_root

    @app.exception_handler(KeyError)
    async def key_error_handler(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc.args[0]) if exc.args else "not found"})

    @app.exception_handler(FileNotFoundError)
    async def file_not_found_handler(_request: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ------------------------------------------------------------------
    # Meta / models / validation
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/meta")
    async def meta() -> dict[str, Any]:
        payload = meta_payload()
        payload.update(
            {
                "mission_kinds": list(MISSION_KINDS),
                "anomaly_kinds": list(ANOMALY_KINDS),
                "alt_shapes": list(ALT_SHAPES),
                "alt_source": ALT_SOURCE_NAME,
                "default_seed": DEFAULT_SEED,
                "source_modes": SOURCE_MODES,
                "score_definitions": SCORE_DEFINITIONS,
                "telemetry_buffer_limits": {
                    "max_telemetry_history": 5000,
                    "max_predictions": 2000,
                },
            }
        )
        return payload

    @app.get("/api/models")
    async def models_list() -> dict[str, Any]:
        entries = registry.list_models()
        return {"models": entries, "errors": copy.deepcopy(registry._errors)}

    @app.get("/api/models/{model_id:path}")
    async def model_detail(model_id: str) -> dict[str, Any]:
        return registry.detail(model_id)

    @app.get("/api/validation")
    async def validation() -> dict[str, Any]:
        return validation_store.payload()

    # ------------------------------------------------------------------
    # Recordings
    # ------------------------------------------------------------------

    @app.get("/api/recordings")
    async def recordings_list() -> dict[str, Any]:
        return {"recordings": recording_store.list_recordings()}

    @app.post("/api/recordings")
    async def recording_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        from .recordings import MAX_UPLOAD_BYTES

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"recording upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )
        recording = recording_store.save_upload(file.filename or "upload.csv", content)
        return {"recording": recording, "recordings": recording_store.list_recordings()}

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    @app.post("/api/sessions")
    async def create_session(request: SessionCreateRequest) -> dict[str, Any]:
        session = manager.create_session(request)
        await session.start()
        return session.snapshot()

    @app.get("/api/sessions")
    async def sessions_list() -> dict[str, Any]:
        return {"sessions": manager.list_sessions()}

    @app.get("/api/sessions/{session_id}")
    async def session_detail(session_id: str) -> dict[str, Any]:
        return manager.get(session_id).snapshot()

    @app.post("/api/sessions/{session_id}/control")
    async def session_control(session_id: str, control: SessionControlRequest) -> dict[str, Any]:
        session = manager.get(session_id)
        return await session.apply_control(control)

    @app.delete("/api/sessions/{session_id}")
    async def session_delete(session_id: str) -> dict[str, Any]:
        await manager.delete(session_id)
        return {"deleted": True, "session_id": session_id}

    @app.get("/api/sessions/{session_id}/report")
    async def session_report(session_id: str, format: str = "html") -> Response:
        session = manager.get(session_id)
        snapshot = session.snapshot()
        trajectory = trajectory_for_report(session)
        if format == "json":
            body = report_json_bytes(snapshot, trajectory)
            return Response(
                content=body,
                media_type="application/json; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="offcourse-{session_id}.json"'
                },
            )
        if format == "html":
            body = render_mission_report_html(snapshot, trajectory).encode("utf-8")
            return Response(
                content=body,
                media_type="text/html; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="offcourse-{session_id}.html"'
                },
            )
        raise ValueError("format must be 'html' or 'json'")

    # ------------------------------------------------------------------
    # WebSocket streaming
    # ------------------------------------------------------------------

    @app.websocket("/ws/sessions/{session_id}")
    async def session_websocket(websocket: WebSocket, session_id: str) -> None:
        try:
            session = manager.get(session_id)
        except KeyError:
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "error",
                    "seq": 0,
                    "generation": 0,
                    "session_id": session_id,
                    "data": {"code": "session_not_found", "message": f"session not found: {session_id}"},
                }
            )
            await websocket.close(code=4404)
            return
        await websocket.accept()
        queue = session.subscribe()
        try:
            await websocket.send_json(session.snapshot_message())

            async def sender() -> None:
                while True:
                    message = await queue.get()
                    await websocket.send_json(message)

            async def receiver() -> None:
                while True:
                    raw = await websocket.receive_text()
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        if data.get("type") == "ping":
                            await websocket.send_json({"type": "pong"})
                        elif data.get("type") == "control":
                            try:
                                control = SessionControlRequest.model_validate(data)
                                await session.apply_control(control)
                            except Exception as error:
                                await websocket.send_json(
                                    {
                                        "type": "error",
                                        "seq": session._seq,
                                        "generation": session._generation,
                                        "session_id": session.id,
                                        "data": {"code": "invalid_control", "message": str(error)},
                                    }
                                )

            send_task = asyncio.create_task(sender())
            receive_task = asyncio.create_task(receiver())
            done, pending = await asyncio.wait(
                {send_task, receive_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            for task in pending:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            for task in done:
                try:
                    task.result()
                except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                    pass
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            session.unsubscribe(queue)
            try:
                await websocket.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Static SPA serving (after API + WS routes)
    # ------------------------------------------------------------------

    async def spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path.startswith("api") and full_path == "api":
            raise HTTPException(status_code=404, detail="not found")
        if static_root is None or not static_root.is_dir():
            if full_path in ("", "index.html"):
                return JSONResponse(
                    {
                        "service": "offcourse web platform",
                        "version": __version__,
                        "status": "frontend_not_built",
                        "hint": "build frontend (cd frontend && npm install && npm run build) "
                        "or run the Vite dev server",
                    }
                )
            raise HTTPException(status_code=404, detail="not found")
        candidate = (static_root / full_path).resolve()
        try:
            inside = candidate == static_root or static_root in candidate.parents
        except ValueError:
            inside = False
        if inside and candidate.is_file():
            return FileResponse(candidate)
        index_path = static_root / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail="not found")

    @app.get("/")
    async def root() -> Response:
        return await spa_fallback("index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def fallback(full_path: str) -> Response:
        return await spa_fallback(full_path)

    return app
