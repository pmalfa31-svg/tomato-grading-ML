"""Tests for visual asset generators, Docker packaging, and the Colab quickstart notebook."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tomato_grading.schema import resolve_repo_root
from tomato_grading.visuals import generate_hero_gif, generate_social_preview_png


def test_generate_hero_gif(tmp_path: Path) -> None:
    out_gif = tmp_path / "hero_pipeline.gif"
    result = generate_hero_gif(out_gif)

    assert result == out_gif
    assert out_gif.exists()
    file_size = out_gif.stat().st_size
    assert 10_000 < file_size < 1_500_000 < 2_000_000

    with Image.open(out_gif) as img:
        assert img.format == "GIF"
        assert img.size == (920, 440)
        assert getattr(img, "n_frames", 1) == 20


def test_generate_social_preview_png(tmp_path: Path) -> None:
    out_png = tmp_path / "social_preview.png"
    result = generate_social_preview_png(out_png)

    assert result == out_png
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000

    with Image.open(out_png) as img:
        assert img.format == "PNG"
        assert img.size == (1280, 640)


def test_dockerfile_and_dockerignore_exist_and_configured() -> None:
    repo_root = resolve_repo_root()
    dockerfile = repo_root / "Dockerfile"
    dockerignore = repo_root / ".dockerignore"

    assert dockerfile.exists()
    assert dockerignore.exists()

    dockerfile_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile_text
    assert "EXPOSE 8000" in dockerfile_text
    assert "tomato-grading" in dockerfile_text
    assert "export-plc --verify-compile" in dockerfile_text

    ignore_lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for expected in (
        ".git",
        ".venv",
        "venv",
        ".pio",
        ".cache",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "*.pyc",
    ):
        assert expected in ignore_lines


def test_quickstart_notebook_valid_json_and_clean_taxonomy() -> None:
    repo_root = resolve_repo_root()
    nb_path = repo_root / "notebooks" / "quickstart_ml_to_plc.ipynb"
    assert nb_path.exists()

    raw_text = nb_path.read_text(encoding="utf-8")
    nb_data = json.loads(raw_text)

    assert nb_data["nbformat"] == 4
    assert nb_data["nbformat_minor"] >= 5

    cells = nb_data["cells"]
    assert isinstance(cells, list)
    assert len(cells) >= 6
    assert cells[0]["cell_type"] == "markdown"

    combined_source = "\n".join("".join(cell.get("source", [])) for cell in cells)
    assert "MultiLaneStreamProcessor" in combined_source
    assert "invariant_spectral" in combined_source
    assert "et_35_d7" in combined_source
    assert "export_plc_models" in combined_source

    forbidden_tokens = (
        "v1" + ".0",
        "v2" + ".0",
        "Legacy " + "v1",
        "v1_" + "legacy",
        "v2_" + "invariant",
        "v2_" + "full_hybrid",
    )
    for token in forbidden_tokens:
        assert token not in raw_text, f"Forbidden token {token!r} present in notebook"
