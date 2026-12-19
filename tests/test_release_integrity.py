"""Release integrity tests for packaging, CI, firmware, documentation, and README links."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from tomato_grading import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_is_1_0_0_everywhere() -> None:
    assert __version__ == "1.0.0"
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "1.0.0"


def test_ci_workflow_enforces_all_quality_and_plc_gates() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "tests.yml"
    assert wf_path.exists()
    text = wf_path.read_text(encoding="utf-8")
    for required in (
        "ruff check src tests",
        "mypy src",
        "tomato-grading validate-schema",
        "tomato-grading train",
        "tomato-grading export-plc --verify-compile",
        "tomato-grading export-iec61131",
        "tomato-grading export-web",
        "pytest -v",
        "pio run -d firmware/esp32_plc_demo",
    ):
        assert required in text


def test_esp32_demo_consumes_plc_directly_without_duplication() -> None:
    fw_root = REPO_ROOT / "firmware"
    demo_dir = fw_root / "esp32_plc_demo"
    assert (fw_root / "README.md").exists()
    assert (demo_dir / "platformio.ini").exists()
    assert (demo_dir / "wokwi.toml").exists()
    assert (demo_dir / "src" / "main.cpp").exists()

    diagram = json.loads((demo_dir / "diagram.json").read_text(encoding="utf-8"))
    assert any(part["id"] == "esp" for part in diagram["parts"])

    ini_text = (demo_dir / "platformio.ini").read_text(encoding="utf-8")
    assert "plc/include" in ini_text
    assert "<../../../plc/src/tomato_plc.c>" in ini_text
    assert "<../../../plc/src/tomato_model_weights.c>" in ini_text

    main_cpp = (demo_dir / "src" / "main.cpp").read_text(encoding="utf-8")
    assert '#include "tomato_plc.hpp"' in main_cpp
    assert "tomato_plc::SortingFunctionBlock" in main_cpp

    plc_headers_text = (
        (REPO_ROOT / "plc" / "include" / "tomato_plc.h").read_text(encoding="utf-8")
        + "\n"
        + (REPO_ROOT / "plc" / "include" / "tomato_model_weights.h").read_text(encoding="utf-8")
    )
    for token in sorted(set(re.findall(r"\bTG_[A-Z0-9_]+\b", main_cpp))):
        assert token in plc_headers_text, f"Undefined PLC symbol {token!r} in main.cpp"

    # Zero duplicated headers or generated weight files inside firmware/
    forbidden = (
        "tomato_plc.h",
        "tomato_plc.hpp",
        "tomato_model_weights.c",
        "tomato_core.c",
    )
    for forbidden_name in forbidden:
        matches = list(fw_root.rglob(forbidden_name))
        assert matches == [], f"Unexpected duplicated file under firmware/: {matches}"


def test_readme_relative_links_and_images_exist_on_disk() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.exists()
    content = readme_path.read_text(encoding="utf-8")

    # Verify key documentation badges and relative Markdown links / HTML img tags resolve cleanly
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", content)
    img_srcs = re.findall(r'<img[^>]+src="([^"]+)"', content)
    targets = links + img_srcs
    assert len(targets) >= 12
    for target in targets:
        clean = target.split("#", 1)[0].strip()
        if not clean or clean.startswith(("http://", "https://")):
            continue
        resolved = (REPO_ROOT / clean).resolve()
        assert resolved.exists(), f"Broken relative README link/image: {target}"


def test_docs_have_no_legacy_v1_or_v2_framing() -> None:
    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "firmware" / "README.md",
        REPO_ROOT / "plc" / "iec61131" / "README.md",
        *sorted((REPO_ROOT / "docs" / "reports").glob("*.md")),
    ]
    forbidden_tokens = (
        "v1.0",
        "v2.0",
        "Legacy v1",
        "v1_legacy",
        "v2_invariant",
        "v2_full_hybrid",
    )
    for doc_path in doc_paths:
        text = doc_path.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in text, f"Found {token!r} in {doc_path}"
