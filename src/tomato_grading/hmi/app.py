"""Starlette ASGI web server exposing the Field Operator Touchscreen HMI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from tomato_grading.domain import BatchMode
from tomato_grading.hmi.controller import HmiPlcController

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_hmi_app(controller: HmiPlcController | None = None) -> Starlette:
    """Create the ASGI Starlette application for the Field Operator HMI."""
    owns_controller = controller is None
    active_controller = controller if controller is not None else HmiPlcController()

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_controller:
                active_controller.close()

    async def index(_request: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    async def static_asset(request: Request) -> Response:
        filename = str(request.path_params["filename"])
        if "/" in filename or "\\" in filename or ".." in filename:
            return JSONResponse({"error": "Invalid asset path"}, status_code=400)
        target = STATIC_DIR / filename
        if not target.exists() or not target.is_file():
            return JSONResponse({"error": f"Asset not found: {filename}"}, status_code=404)
        if filename.endswith(".css"):
            media_type = "text/css"
        elif filename.endswith(".js"):
            media_type = "application/javascript"
        else:
            media_type = "application/octet-stream"
        return FileResponse(target, media_type=media_type)

    async def api_state(_request: Request) -> Response:
        return JSONResponse(active_controller.get_state())

    async def api_preset(request: Request) -> Response:
        try:
            payload: dict[str, Any] = await request.json()
            preset_id = str(payload["preset_id"])
            reset_counters = bool(payload.get("reset_counters", False))
            state = active_controller.apply_preset(preset_id, reset_counters=reset_counters)
            return JSONResponse(state)
        except (KeyError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_custom(request: Request) -> Response:
        try:
            payload: dict[str, Any] = await request.json()
            batch_mode = BatchMode(str(payload["batch_mode"]))
            min_rip = payload.get("min_ripeness_pct")
            max_rip = payload.get("max_ripeness_pct")
            raw_grades = payload.get("allowed_grade_ids")
            allowed_grades = (
                [int(g) for g in raw_grades] if raw_grades is not None else None
            )
            min_conf = float(payload.get("min_confidence", 0.0))
            eject_anom = bool(payload.get("eject_on_size_anomaly", True))
            state = active_controller.update_custom_recipe(
                batch_mode=batch_mode,
                min_ripeness_pct=float(min_rip) if min_rip is not None else None,
                max_ripeness_pct=float(max_rip) if max_rip is not None else None,
                allowed_grade_ids=allowed_grades,
                min_confidence=min_conf,
                eject_on_size_anomaly=eject_anom,
            )
            return JSONResponse(state)
        except (KeyError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_conveyor_step(request: Request) -> Response:
        try:
            count = 1
            raw_body = await request.body()
            if raw_body:
                payload: dict[str, Any] = await request.json()
                count = int(payload.get("count", 1))
            state = active_controller.step_conveyor(count=count)
            return JSONResponse(state)
        except (KeyError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_conveyor_reset(_request: Request) -> Response:
        return JSONResponse(active_controller.reset_telemetry())

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/static/{filename:str}", static_asset, methods=["GET"]),
        Route("/api/state", api_state, methods=["GET"]),
        Route("/api/recipe/preset", api_preset, methods=["POST"]),
        Route("/api/recipe/custom", api_custom, methods=["POST"]),
        Route("/api/conveyor/step", api_conveyor_step, methods=["POST"]),
        Route("/api/conveyor/reset", api_conveyor_reset, methods=["POST"]),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
