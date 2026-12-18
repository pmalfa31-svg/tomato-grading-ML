# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-18

### Added

- Multi-lane `O(1)` memory Welford streaming slice aggregator (`src/tomato_grading/streaming.py`) with 16-bit rotary encoder wrap-around handling and belt-background (`validity_flag == 4`) filtering.
- Illumination-invariant multi-spectral ML pipeline (`src/tomato_grading/features.py`, `src/tomato_grading/modeling.py`, `src/tomato_grading/evaluation.py`) aligned to `np.float32` precision for Standard ripeness stages and Cherry cultivar colors.
- Buyer recipe decision engine (`src/tomato_grading/recipes.py`) supporting continuous `0%–100%` ripeness windows for Standard tomatoes and multi-color cultivar selection (Yellow, Red, Dark Green Specialty) for Cherry cultivars.
- Zero-heap reentrant C99 / C++17 PLC runtime SDK (`plc/`) with 8-byte preorder tree nodes, static `.bss` 32-lane state (`11,936 B`), and `tomato_plc::SortingFunctionBlock`.
- Air-gapped Field Operator Touchscreen SCADA/HMI (`src/tomato_grading/hmi/`) backed by the live compiled native C/C++17 shared library.
- Automated stakeholder technical reporting suite (`src/tomato_grading/reporting.py`) generating high-DPI charts, Markdown reports, and a printable HTML engineering dossier.
- Reproducible PlatformIO + Wokwi ESP32 firmware demo (`firmware/esp32_plc_demo/`) consuming `plc/` directly.
- Multi-stage GitHub Actions CI pipeline verifying `ruff`, `mypy --strict`, schema contracts, C99/C++17 PLC compilation, ESP32 firmware compilation, and `pytest`.
