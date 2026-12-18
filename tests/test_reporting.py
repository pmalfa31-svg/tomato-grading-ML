"""Verification tests for automated stakeholder technical reports and charts."""

from __future__ import annotations

import re
from pathlib import Path

from tomato_grading.reporting import generate_technical_reports
from tomato_grading.schema import resolve_repo_root


def test_generate_technical_reports_produces_all_charts_markdown_and_html(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "reports"
    artifacts = generate_technical_reports(
        repo_root=resolve_repo_root(),
        output_dir=out_dir,
    )

    assert len(artifacts.chart_paths) == 6
    for png_path in artifacts.chart_paths:
        assert png_path.exists()
        raw = png_path.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(raw) > 10_000

    assert len(artifacts.markdown_paths) == 3
    md_texts = {p.name: p.read_text(encoding="utf-8") for p in artifacts.markdown_paths}

    exec_md = md_texts["01_executive_and_buyer_quality_report.md"]
    ml_md = md_texts["02_ml_and_spectral_validation_report.md"]
    plc_md = md_texts["03_plc_and_hmi_integration_manual.md"]

    assert "Dark Green Specialty" in exec_md
    assert "98.88%" in exec_md
    assert "78.73%" in ml_md
    assert "tg_sorting_recipe_t" in plc_md
    assert "63.70 KB" in plc_md

    for md_text in md_texts.values():
        for rel_img in re.findall(r"!\[[^\]]*\]\((assets/[^)]+)\)", md_text):
            assert (out_dir / rel_img).exists(), f"Missing linked chart {rel_img}"

    html_text = artifacts.html_bundle_path.read_text(encoding="utf-8")
    assert artifacts.html_bundle_path.exists()
    assert html_text.count("data:image/png;base64,") == 6
    assert "@media print" in html_text
    assert "https://cdn" not in html_text
