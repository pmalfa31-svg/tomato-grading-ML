"""Automated verification suite for the WebAssembly & FP32 Optical Digital Twin demo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tomato_grading.schema import resolve_repo_root
from tomato_grading.web_export import export_web_digital_twin_bundle

REPO_ROOT = resolve_repo_root()
JS_PREFIX = "window.TG_PLC_BUNDLE = "


def test_export_web_digital_twin_bundle_structure_and_determinism(tmp_path: Path) -> None:
    """Verify exported JS bundle prefix, JSON schema, forests, 8-grade transits, and 291 fruits."""
    out_a = tmp_path / "plc_data_a.js"
    out_b = tmp_path / "plc_data_b.js"

    returned_path = export_web_digital_twin_bundle(repo_root=REPO_ROOT, output_path=out_a)
    export_web_digital_twin_bundle(repo_root=REPO_ROOT, output_path=out_b)

    assert returned_path == out_a
    assert out_a.exists()
    raw_text = out_a.read_text(encoding="utf-8")
    assert raw_text == out_b.read_text(encoding="utf-8")
    assert raw_text.startswith(JS_PREFIX)
    assert raw_text.endswith(";\n")

    json_str = raw_text[len(JS_PREFIX) : -2]
    bundle = json.loads(json_str)

    # Verify both Standard and Cherry preorder forests
    assert "forests" in bundle
    std_forest = bundle["forests"]["standard"]
    chr_forest = bundle["forests"]["cherry"]

    assert std_forest["class_ids"] == [0, 1, 2, 3, 4]
    assert std_forest["n_classes"] == 5
    assert std_forest["n_trees"] >= 1
    assert len(std_forest["tree_roots"]) == std_forest["n_trees"]
    assert len(std_forest["thresholds"]) == std_forest["total_nodes"]
    assert len(std_forest["leaf_probs_flat"]) == std_forest["total_leaves"] * 5

    assert chr_forest["class_ids"] == [5, 6, 7]
    assert chr_forest["n_classes"] == 3
    assert chr_forest["n_trees"] >= 1
    assert len(chr_forest["tree_roots"]) == chr_forest["n_trees"]
    assert len(chr_forest["thresholds"]) == chr_forest["total_nodes"]
    assert len(chr_forest["leaf_probs_flat"]) == chr_forest["total_leaves"] * 3

    # Verify authentic raw multi-slice transits across all 8 grades (<= 80 total, <= 10/grade)
    transits = bundle["transits"]
    assert 8 <= len(transits) <= 80
    grade_counts: dict[int, int] = {}
    for tr in transits:
        gid = int(tr["true_grade_id"])
        grade_counts[gid] = grade_counts.get(gid, 0) + 1
        assert tr["campaign_id"]
        assert tr["batch_mode"] in ("standard", "cherry")
        slices = tr["slices"]
        assert isinstance(slices, list) and len(slices) >= 1
        for slice_row in slices:
            assert len(slice_row) == 17
            assert all(isinstance(v, int) for v in slice_row)

    assert set(grade_counts) == {0, 1, 2, 3, 4, 5, 6, 7}
    assert all(1 <= count <= 10 for count in grade_counts.values())

    # Verify precomputed 291-fruit campaign summary for instant live yield & accuracy curves
    campaign_fruits = bundle["campaign_fruits"]
    assert len(campaign_fruits) == 291
    std_count = sum(1 for item in campaign_fruits if item["batch_mode"] == "standard")
    chr_count = sum(1 for item in campaign_fruits if item["batch_mode"] == "cherry")
    assert std_count == 268
    assert chr_count == 23

    for fruit in campaign_fruits:
        assert fruit["transit_len"] > 0
        assert fruit["valid_slices"] >= 1
        assert fruit["true_grade_id"] in range(8)
        probs = fruit["class_probs"]
        assert pytest.approx(sum(probs.values()), abs=1e-4) == 1.0


def test_demo_static_assets_zero_external_cdns_and_dual_runtime() -> None:
    """Verify Digital Twin HTML/CSS/JS have zero external CDN URLs and proper runtime badges."""
    demo_dir = REPO_ROOT / "docs" / "demo"
    index_html = (demo_dir / "index.html").read_text(encoding="utf-8")
    styles_css = (demo_dir / "styles.css").read_text(encoding="utf-8")
    sim_js = (demo_dir / "sim.js").read_text(encoding="utf-8")

    assert "https://" not in index_html
    assert "http://" not in index_html
    assert "https://" not in styles_css
    assert "http://" not in styles_css
    assert "https://" not in sim_js

    assert "./plc_data.js" in index_html
    assert "./sim.js" in index_html
    assert "conveyor-canvas" in index_html
    assert "Open Engineering Dossier" in index_html

    assert "RUNTIME: C99 WEBASSEMBLY (tomato_plc.wasm)" in sim_js
    assert "RUNTIME: DETERMINISTIC FP32 PLC ENGINE" in sim_js
    assert "_tg_predict_standard" in sim_js
    assert "_tg_predict_cherry" in sim_js
    assert "< MIN RIPENESS" in sim_js
    assert "> MAX RIPENESS" in sim_js
    assert "CULTIVAR EXCLUDED" in sim_js
    assert "SIZE ANOMALY" in sim_js


def test_wasm_build_script_and_pages_workflow() -> None:
    """Verify Emscripten build script and GitHub Pages deployment workflow contents."""
    wasm_script_path = REPO_ROOT / "plc" / "wasm" / "build_wasm.sh"
    pages_workflow_path = REPO_ROOT / ".github" / "workflows" / "pages.yml"

    assert wasm_script_path.exists()
    assert b"\r\n" not in wasm_script_path.read_bytes()
    wasm_script = wasm_script_path.read_text(encoding="utf-8")
    for token in (
        "emcc -O3 -Iplc/include",
        "plc/src/tomato_plc.c",
        "plc/src/tomato_model_weights.c",
        "docs/demo/tomato_plc.js",
        'EXPORT_NAME="createTomatoPlcModule"',
        "_tg_predict_standard",
        "_tg_predict_cherry",
        "_tg_sizeof_engine",
        "_tg_sizeof_lane_state",
        "_tg_sizeof_tree_node",
        "HEAPF32",
    ):
        assert token in wasm_script

    assert pages_workflow_path.exists()
    pages_yml = pages_workflow_path.read_text(encoding="utf-8")
    for token in (
        "workflow_dispatch:",
        "pages: write",
        "id-token: write",
        'group: "pages"',
        "cancel-in-progress: false",
        "mymindstorm/setup-emscripten@v14",
        "tomato-grading train",
        "tomato-grading export-plc",
        "tomato-grading export-web",
        "bash plc/wasm/build_wasm.sh",
        "cp docs/reports/technical_report_bundle.html docs/demo/report.html",
        "actions/configure-pages@v5",
        "actions/upload-pages-artifact@v3",
        "path: docs/demo",
        "actions/deploy-pages@v4",
    ):
        assert token in pages_yml


def test_web_demo_files_contain_no_legacy_version_markers() -> None:
    """Ensure all web demo, exporter, WASM script, and workflow files avoid legacy strings."""
    forbidden = (
        "v1.0",
        "v2.0",
        "Legacy v1",
        "v1_legacy",
        "v2_invariant",
        "v2_full_hybrid",
    )
    checked_paths = (
        REPO_ROOT / "src" / "tomato_grading" / "web_export.py",
        REPO_ROOT / "docs" / "demo" / "index.html",
        REPO_ROOT / "docs" / "demo" / "styles.css",
        REPO_ROOT / "docs" / "demo" / "sim.js",
        REPO_ROOT / "plc" / "wasm" / "build_wasm.sh",
        REPO_ROOT / ".github" / "workflows" / "pages.yml",
    )
    for file_path in checked_paths:
        text = file_path.read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"Forbidden string {marker!r} found in {file_path}"

