"""Integration tests for the Field Operator Touchscreen HMI and native PLC backend."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from tomato_grading.hmi import HmiPlcController, create_hmi_app
from tomato_grading.schema import resolve_repo_root


@pytest.fixture()
def hmi_env(tmp_path: Path) -> Iterator[tuple[HmiPlcController, Starlette]]:
    controller = HmiPlcController(
        repo_root=resolve_repo_root(),
        build_dir=tmp_path / "plc_build",
    )
    app = create_hmi_app(controller)
    try:
        yield controller, app
    finally:
        controller.close()


async def _req(
    app: Starlette,
    method: str,
    path: str,
    json_body: dict[str, object] | None = None,
) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.request(method, path, json=json_body)


def test_hmi_serves_html_and_static_assets_offline(
    hmi_env: tuple[HmiPlcController, Starlette],
) -> None:
    _, app = hmi_env
    res_html = asyncio.run(_req(app, "GET", "/"))
    res_css = asyncio.run(_req(app, "GET", "/static/styles.css"))
    res_js = asyncio.run(_req(app, "GET", "/static/app.js"))

    assert res_html.status_code == 200
    assert "TOMATO GRADING PLC" in res_html.text
    assert "https://cdn" not in res_html.text
    assert res_css.status_code == 200
    assert ".hmi-shell" in res_css.text
    assert res_js.status_code == 200
    assert "/api/state" in res_js.text


def test_hmi_initial_state_and_standard_slider_monotonic_yield(
    hmi_env: tuple[HmiPlcController, Starlette],
) -> None:
    _, app = hmi_env
    state = asyncio.run(_req(app, "GET", "/api/state")).json()
    assert state["engine_info"]["backend"] == "native_c_plc"
    assert state["active_recipe"]["recipe_id"] == "retail_ready_red_orange"

    kept_counts: list[int] = []
    for min_pct in (20, 50, 70, 90):
        res = asyncio.run(
            _req(
                app,
                "POST",
                "/api/recipe/custom",
                {
                    "batch_mode": "standard",
                    "min_ripeness_pct": min_pct,
                    "max_ripeness_pct": 100,
                    "allowed_grade_ids": [0, 1, 2, 3, 4],
                },
            )
        )
        assert res.status_code == 200
        preview = res.json()["batch_impact_preview"]
        kept_counts.append(int(preview["kept_fruits"]))
        if min_pct == 20:
            by_id = {g["grade_id"]: g for g in preview["per_grade_breakdown"]}
            assert by_id[1]["kept"] > 0

    assert kept_counts == sorted(kept_counts, reverse=True)
    assert kept_counts[0] > kept_counts[-1]


def test_hmi_export_window_ejects_both_unripe_and_overripe(
    hmi_env: tuple[HmiPlcController, Starlette],
) -> None:
    _, app = hmi_env
    res = asyncio.run(
        _req(
            app,
            "POST",
            "/api/recipe/custom",
            {
                "batch_mode": "standard",
                "min_ripeness_pct": 40,
                "max_ripeness_pct": 85,
                "allowed_grade_ids": [0, 1, 2, 3, 4],
            },
        )
    )
    assert res.status_code == 200
    breakdown = {
        g["grade_id"]: g for g in res.json()["batch_impact_preview"]["per_grade_breakdown"]
    }
    assert breakdown[0]["kept"] == 0
    assert breakdown[4]["ejected"] >= 95
    assert breakdown[4]["kept"] < breakdown[3]["kept"]
    assert breakdown[2]["kept"] > 20
    assert breakdown[3]["kept"] > 20


def test_hmi_cherry_color_cards_keep_dark_green_specialty_and_reject_invalid_inputs(
    hmi_env: tuple[HmiPlcController, Starlette],
) -> None:
    _, app = hmi_env

    # Switch to Dark Green Specialty preset and stream all 23 Cherry fruits through native C PLC
    res_preset = asyncio.run(
        _req(
            app,
            "POST",
            "/api/recipe/preset",
            {"preset_id": "cherry_dark_green_specialty", "reset_counters": True},
        )
    )
    assert res_preset.status_code == 200
    assert res_preset.json()["active_recipe"]["min_ripeness_pct"] is None

    res_step = asyncio.run(_req(app, "POST", "/api/conveyor/step", {"count": 23}))
    assert res_step.status_code == 200
    tel = res_step.json()["telemetry"]
    assert tel["valid_fruits"] == 23
    assert tel["kept_count"] == 8
    assert tel["ejected_count"] == 15

    # Multi-select Red + Dark Green Specialty -> 15 kept, 8 ejected
    res_mix = asyncio.run(
        _req(
            app,
            "POST",
            "/api/recipe/custom",
            {"batch_mode": "cherry", "allowed_grade_ids": [6, 7]},
        )
    )
    assert res_mix.status_code == 200
    preview = res_mix.json()["batch_impact_preview"]
    assert preview["kept_fruits"] == 15
    assert preview["ejected_fruits"] == 8

    # Reject empty color selection and ripeness % in Cherry mode
    res_empty = asyncio.run(
        _req(
            app,
            "POST",
            "/api/recipe/custom",
            {"batch_mode": "cherry", "allowed_grade_ids": []},
        )
    )
    assert res_empty.status_code == 400

    res_pct = asyncio.run(
        _req(
            app,
            "POST",
            "/api/recipe/custom",
            {
                "batch_mode": "cherry",
                "allowed_grade_ids": [6],
                "min_ripeness_pct": 70,
            },
        )
    )
    assert res_pct.status_code == 400


def test_hmi_conveyor_step_and_reset_telemetry(
    hmi_env: tuple[HmiPlcController, Starlette],
) -> None:
    _, app = hmi_env
    res_step = asyncio.run(_req(app, "POST", "/api/conveyor/step", {"count": 12}))
    assert res_step.status_code == 200
    body = res_step.json()
    assert body["telemetry"]["valid_fruits"] == 12
    assert len(body["recent_events"]) == 12

    res_reset = asyncio.run(_req(app, "POST", "/api/conveyor/reset", {}))
    assert res_reset.status_code == 200
    reset_body = res_reset.json()
    assert reset_body["telemetry"]["valid_fruits"] == 0
    assert reset_body["recent_events"] == []
