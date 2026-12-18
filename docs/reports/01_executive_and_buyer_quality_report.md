# Executive & Buyer Quality Report — Tomato Optical Sorting v2.0

## 1. Executive Summary

The **Tomato Grading v2.0** platform upgrades the field optical sorting pipeline from an experimental prototype into an industrial **multi-lane PLC & touchscreen HMI system** built for dynamic buyer specifications.

- **Real Field Validation**: Evaluated on **291 valid fruits** (2647 raw sensor slices, with 74 belt-background transits automatically filtered) across two acquisition days (`2026-07-09` and `2026-07-10`).
- **Two Operational Modes**:
  - **Standard Tomatoes (`268` samples)**: Continuous **0%–100% ripeness index** mapped directly to fruit color, achieving **98.88%** ordinal accuracy within ±1 ripeness stage (`QWK = 0.953`, Ripeness MAE **8.38%**) and **95.15%** sorting agreement at the common **70% Retail Ready** cutoff.
  - **Cherry Cultivars (`23` samples)**: Pure **cultivar color selection** (**Yellow**, **Red**, **Dark Green Specialty**) with **100.00%** cross-validated separation across all 5 cherry presets (treating *Dark Green* as an independent gourmet cultivar, not unripe).
- **Industrial PLC Readiness**: Compiles natively to zero-dependency C99/C++17 with **63.70 KB** Flash weights and **1.42 µs** (Standard) / **0.82 µs** (Cherry) inference latency.

---

## 2. Visual Ripeness Scale & Cherry Cultivar Color Model

| Batch Mode | Grade ID | Color Label | Ripeness Scale | Commercial Role |
| :---: | :---: | :--- | :---: | :--- |
| Standard | `0` | **Green** | `0%` | Unripe reject / green specialty |
| Standard | `1` | **Yellow-Green** | `25%` | Early breaker / retail reject |
| Standard | `2` | **Orange-Yellow** | `50%` | Turning / long-transit export |
| Standard | `3` | **Red-Orange** | `75%` | Retail ready / shelf-ripening |
| Standard | `4` | **Full Red** | `100%` | Mature red / canning & retail |
| Cherry | `5` | **Yellow** | Cultivar Color | Yellow cherry punnets |
| Cherry | `6` | **Red** | Cultivar Color | Red cherry punnets |
| Cherry | `7` | **Dark Green Specialty** | Cultivar Color | Gourmet dark-green cultivar |

---

## 3. Buyer Preset Performance & Expected Lot Yield

| Preset ID | Batch | Acceptance Criteria | Optical Accuracy | Expected Field Yield |
| :--- | :---: | :--- | :---: | :---: |
| `canning_sauce_red` | STANDARD | 90%–100% | 83.96% | 24.6% (66/268) |
| `retail_ready_red_orange` | STANDARD | 70%–100% | 95.15% | 47.4% (127/268) |
| `standard_commercial` | STANDARD | 40%–100% | 97.76% | 57.8% (155/268) |
| `export_long_shelf_life` | STANDARD | 40%–85% | 88.43% | 20.5% (55/268) |
| `cherry_red_only` | CHERRY | Red | 100.00% | 30.4% (7/23) |
| `cherry_yellow_only` | CHERRY | Yellow | 100.00% | 34.8% (8/23) |
| `cherry_dark_green_specialty` | CHERRY | Dark Green Specialty | 100.00% | 34.8% (8/23) |
| `cherry_red_yellow_mix` | CHERRY | Yellow, Red | 100.00% | 65.2% (15/23) |
| `cherry_gourmet_trio` | CHERRY | Yellow, Red, Dark Green Specialty | 100.00% | 100.0% (23/23) |

Key field takeaways from the continuous cutoff sweep:
- **Commercial (`>= 40%`)**: **97.76%** pneumatic agreement, **64.2%** optical yield (**57.8%** with size guard).
- **Retail Ready (`>= 70%`)**: **95.15%** pneumatic agreement, **52.6%** optical yield (**47.4%** with size guard).
- **Canning / Pure Red (`>= 90%`)**: **83.96%** pneumatic agreement, **28.0%** optical yield (**24.6%** with size guard).

![Buyer Yield and Accuracy Curves](assets/03_buyer_yield_and_accuracy_curves.png)

![Ripeness Calibration Distribution](assets/06_ripeness_calibration_distribution.png)

---

## 4. Known Operational Caveats

1. **Physical Caliber Overlap (`transit_len <= 12`)**: The unified 12-encoder-step batch anomaly guard catches 100% of cherry tomatoes if mixed into a standard lot, but triggers on **39/268 (14.6%)** small standard tomatoes. Operators can toggle `Eject Batch Size Anomaly` on the HMI when running small-caliber standard varieties.
2. **Cherry Sample Size**: Cherry metrics (`100.00%` CV across `23` samples) should be re-validated once additional field campaigns expand cultivar coverage across seasons and illumination conditions.
