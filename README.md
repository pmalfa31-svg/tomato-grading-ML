# Tomato Grading ML — Industrial Optical Sorting Platform (v2.0 Rewrite)

> **Branch status (`v2/rewrite`)**: Active block-by-block industrial v2.0 reconstruction. The original v1.0 implementation is preserved at tag `v1.0.0-legacy` (`legacy/v1` branch).

## Overview

`tomato-grading` is an end-to-end industrial optical sorting platform for high-speed multi-lane tomato sorting lines (RGB + 3-band Near-Infrared + HSI telemetry synchronized with a belt quadrature encoder).

The v2.0 architecture targets real-world packinghouse and processing-plant operations:

1. **Continuous Ripeness Index (`0%–100%`) & Buyer Recipes**: Translates model class probabilities into a continuous ripeness score and evaluates buyer-specific sorting recipes (e.g. keep `>= 70%` ripeness for retail, `>= 86%` for canning, `45%–84%` band for cold-chain export, or cultivar-specific cherry selection).
2. **Versioned Data Contracts (`data/schema/`)**: Strict 17-column raw telemetry schema and explicit multi-campaign manifest (`campaign_2026_07_09_day1`, `campaign_2026_07_10_day2`) to audit illumination/calibration domain shift.
3. **Industrial PLC C++17 Runtime & Field Touch HMI** *(upcoming blocks)*: Dependency-free FP32 decision-forest + `O(1)` Welford streaming feature extraction in C/C++17, paired with a touchscreen field operator interface and stakeholder technical reports.

## Current CLI Usage (Block 1 Foundation)

```bash
pip install -e ".[dev]"

# Show canonical grade taxonomy and buyer presets
tomato-grading info

# Validate all raw campaign CSVs against data/schema/sensor_frame_schema.json
tomato-grading validate-schema

# Simulate a buyer sorting recipe across canonical grades
tomato-grading simulate-recipe --preset retail_ready_red_orange --min-ripeness 70
```

## Quality Gates

```bash
ruff check src tests
mypy src
pytest -v
```
