# Tomato Grading ML — Industrial Optical Sorting & PLC SDK

[![Industrial CI & PLC SDK Verification](https://github.com/pmalfa31-svg/Tomato-Grading-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/pmalfa31-svg/Tomato-Grading-ML/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PLC Runtime C99 / C++17](https://img.shields.io/badge/PLC%20Runtime-ISO%20C99%20%2F%20C%2B%2B17-00599C.svg)](plc/include/tomato_plc.hpp)
[![Zero Heap Allocation](https://img.shields.io/badge/Heap%20Allocation-0%20Bytes-16A34A.svg)](plc/include/tomato_plc.h)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-261230.svg)](pyproject.toml)
[![Typed: mypy strict](https://img.shields.io/badge/Typed-mypy%20strict-1E40AF.svg)](pyproject.toml)

Industrial multi-spectral optical tomato sorting platform combining an **illumination-invariant Python ML pipeline**, a **zero-heap reentrant C99 / C++17 PLC runtime (`plc/`)**, a **rugged offline touchscreen SCADA/HMI** for field operators (`tomato-grading hmi`), **stakeholder technical dossiers** (`tomato-grading report`), and a **reproducible ESP32 / Wokwi hardware demo** (`firmware/esp32_plc_demo/`).

---

## 1. Real-World Field Operational Model

Agricultural sorting lines handle two fundamentally different harvest product lines with distinct buyer specifications:

### Standard Tomatoes (`BatchMode.STANDARD`, Grades `0–4`) — Continuous Ripeness Window
Field operators select buyer quality cutoffs on an intuitive **0%–100% color-anchored Ripeness Scale** (`E[ripeness] = sum_g P(g) * anchor_g`):

| Grade ID | Code | Color Label | Ripeness Anchor | Commercial Harvest Role |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `STD_GREEN` | **Green** | `0%` | Unripe reject / green specialty |
| `1` | `STD_BREAKER` | **Yellow-Green** | `25%` | Early breaker / retail reject |
| `2` | `STD_TURNING` | **Orange-Yellow** | `50%` | Turning / long-transit export |
| `3` | `STD_LIGHT_RED` | **Red-Orange** | `75%` | Retail ready / shelf-ripening |
| `4` | `STD_MATURE_RED` | **Full Red** | `100%` | Mature red / canning & retail |

<table>
  <tr>
    <td align="center"><img src="data/photos/01_green.jpg" width="150" alt="0% Green"><br/><sub><b>0% Green</b></sub></td>
    <td align="center"><img src="data/photos/02_yellow_green.jpg" width="150" alt="25% Yellow-Green"><br/><sub><b>25% Yellow-Green</b></sub></td>
    <td align="center"><img src="data/photos/03_orange_yellow.jpg" width="150" alt="50% Orange-Yellow"><br/><sub><b>50% Orange-Yellow</b></sub></td>
    <td align="center"><img src="data/photos/04_red_orange.jpg" width="150" alt="75% Red-Orange"><br/><sub><b>75% Red-Orange</b></sub></td>
    <td align="center"><img src="data/photos/05_full_red.jpg" width="150" alt="100% Full Red"><br/><sub><b>100% Full Red</b></sub></td>
  </tr>
</table>

- **Retail Ready Cutoff (`>= 70%`)**: Keeps **Red-Orange (`75%`) & Full Red (`100%`)**, ejects unripe or turning fruit.
- **Canning / Pure Red (`>= 90%`)**: Keeps only mature **Full Red (`100%`)** lots.
- **Long-Shelf-Life Export (`40%–85%` window)**: Keeps **Orange-Yellow (`50%`) to Red-Orange (`75%`)** and rejects over-ripe tomatoes likely to spoil in transit.

### Cherry Tomatoes (`BatchMode.CHERRY`, Grades `5–7`) — Cultivar Color Selection
Cherry batches **never use ripeness percentages** (`ripeness_pct = None`): *Dark Green Mottled Cherry* is a prized gourmet specialty cultivar rather than an unripe `0%` tomato. Operators toggle exact combinations of cultivars via bitmask:

| Grade ID | Code | Cultivar Color | Selection Mode |
| :---: | :--- | :--- | :---: |
| `5` | `CHR_YELLOW` | **Yellow Cherry** | Bitmask `1 << 5` |
| `6` | `CHR_RED` | **Red Cherry** | Bitmask `1 << 6` |
| `7` | `CHR_DARK_GREEN` | **Dark Green Specialty** | Bitmask `1 << 7` |

---

## 2. System Architecture

```mermaid
flowchart LR
    Sensor["17-Col Optical Line-Scan Bar<br/>(6 VIS/NIR + HSI + 16-bit Encoder)"] --> Stream["O(1) Multi-Lane Welford Aggregator<br/>(368 B/lane | Belt Filter | Peak IR2)"]
    Stream --> Features["18 Illumination-Invariant Spectral Features (FP32)<br/>(Chromaticity | RG/NIR NDVI | Peak Sig)"]
    Features --> Forest["8-Byte Preorder ExtraTrees Forest<br/>(35 Trees | Depth <= 7 | 63.70 KB ROM)"]
    Forest --> Recipe["Dynamic Buyer Recipe Engine<br/>(Std Ripeness Window | Cherry Mask | Size Guard)"]
    Recipe --> Valve["Encoder-Synced Pneumatic Ejector<br/>(NOZZLE_ID + ENC_EJECT_TRIGGER)"]
    HMI["Field Touchscreen SCADA HMI<br/>(1-Tap Presets + Live Yield Preview)"] -->|"Native ctypes / PLC Register"| Recipe
```

---

## 3. Spectral Invariance & Verified Field Benchmarks

Raw acquisition data (`data/raw/`) spans **2,647 optical slices / 365 fruit transits** across two acquisition campaigns (`2026-07-09` Day 1 and `2026-07-10` Day 2), yielding **291 clean valid fruits** (**268 Standard**, **23 Cherry**) after automatic `validity_flag == 4` belt-background filtering (74 belt-only transits discarded).

Between Day 1 and Day 2, raw reflected ADC amplitude (`red_mean`, `ir1_mean`) dropped by **~2x** due to ambient illumination/gain shift — causing Day-2 Full Red raw `red_mean` (`1,734`) to fall below Day-1 Green (`1,857`). Using **`invariant_spectral`** (zero-ADC chromaticity ratios, `RG-NDVI`, `NIR-VIS NDVI`, equatorial peak-`IR2` signature, HSI `hue`/`sat`, and `valid_slice_ratio`) eliminates that covariate shift.

![Domain Shift Invariance](docs/reports/assets/01_domain_shift_invariance.png)

### Standard & Cherry Cross-Validation (5-Fold `StratifiedKFold`, `np.float32` Precision)

| Pipeline Configuration | Std 5-Class Acc | Macro-F1 | Adj ±1 Stage Acc | QWK | Ripeness MAE | Day1→Day2 Shift | Cherry 3-Class CV | Flash ROM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw ADC Baseline (`raw_adc_baseline` + `rf_35_d6`) | 73.88% | 68.50% | — | — | 9.69% | 89.19% | 100.00% | 37.2 KB |
| **`invariant_spectral` + `et_35_d7` (Champion)** | **78.73%** | **73.16%** | **98.88%** | **0.953** | **8.38%** | **100.00%** | **100.00%** | **63.70 KB** |

![Confusion Matrices](docs/reports/assets/02_confusion_matrices.png)

![Ripeness Calibration Distribution](docs/reports/assets/06_ripeness_calibration_distribution.png)

### Buyer Sorting Agreement & Pareto Frontier

| Buyer Preset ID | Batch Mode | Acceptance Criteria | Optical Sorting Agreement | Expected Lot Yield |
| :--- | :---: | :--- | :---: | :---: |
| `standard_commercial` | `STANDARD` | `40%–100%` (Orange-Yellow to Full Red) | **97.76%** | 57.8% (`155/268`) |
| `retail_ready_red_orange` | `STANDARD` | `70%–100%` (Red-Orange & Full Red) | **95.15%** | 47.4% (`127/268`) |
| `export_long_shelf_life` | `STANDARD` | `40%–85%` (Turning to Red-Orange) | **88.43%** | 20.5% (`55/268`) |
| `canning_sauce_red` | `STANDARD` | `90%–100%` (Mature Full Red only) | **83.96%** | 24.6% (`66/268`) |
| `cherry_red_only` | `CHERRY` | Red Cherry only | **100.00%** | 30.4% (`7/23`) |
| `cherry_yellow_only` | `CHERRY` | Yellow Cherry only | **100.00%** | 34.8% (`8/23`) |
| `cherry_dark_green_specialty` | `CHERRY` | Dark Green Specialty only | **100.00%** | 34.8% (`8/23`) |
| `cherry_red_yellow_mix` | `CHERRY` | Yellow + Red Cherry | **100.00%** | 65.2% (`15/23`) |
| `cherry_gourmet_trio` | `CHERRY` | Yellow + Red + Dark Green Specialty | **100.00%** | 100.0% (`23/23`) |

<details>
<summary>View Buyer Yield Sweep & 15-Configuration Model Ablation Charts</summary>

![Buyer Yield and Accuracy Curves](docs/reports/assets/03_buyer_yield_and_accuracy_curves.png)

![Ablation and Pareto Frontier](docs/reports/assets/04_ablation_and_pareto_frontier.png)

</details>

---

## 4. Deterministic C99 / C++17 PLC Runtime SDK (`plc/`)

The PLC runtime is engineered as a deterministic, reentrant **ISO C99 & C++17 Function Block SDK** with **zero dynamic memory allocation (`malloc`/`free`)**, **`-fno-exceptions -fno-rtti` compatibility**, and **zero warnings** under MSVC (`/W4 /WX`), GCC (`-Wall -Wextra -Werror`), and Clang.

| Metric | Measured Value | Engineering Guarantee |
| :--- | :---: | :--- |
| Preorder Tree Node (`tg_tree_node_t`) | **8 bytes** | `float32` threshold, `int16_t` feature index, `uint16_t` jump/leaf |
| Per-Lane Streaming State (`tg_lane_state_t`) | **368 bytes** | `O(1)` online Welford `double` accumulators (no raw slice buffer) |
| Full 32-Lane Engine (`tg_engine_t`) | **11,936 bytes** | Active recipe + telemetry + 32 concurrent lanes (`0 B` heap) |
| Flash Weight Tables (`tomato_model_weights.c`) | **63.70 KB** | `57.58 KB` Standard (`3,251` nodes) + `6.12 KB` Cherry (`427` nodes) |
| Native x64 Inference Latency | **< 1 µs** per fruit (Standard & Cherry) | Host-dependent; reproduce with `tomato-grading export-plc --verify-compile` |
| Python ↔ C/C++17 Decision Parity | **100.00%** | `<= 1.8e-7` FP32 delta across all **2,647 raw slices** and **9 presets** (`1,187/1,187` decisions) |

### Cyclic PLC Integration Example ([`plc/include/tomato_plc.hpp`](plc/include/tomato_plc.hpp))

```cpp
#include "tomato_plc.hpp"

// Allocates 11,936 bytes statically in .bss (32 lanes, zero heap allocation)
static tomato_plc::SortingFunctionBlock g_sorter;

void on_standard_shift_start() {
    // Intuitive field cutoff: keep tomatoes >= 70% ripeness (Red-Orange & Full Red)
    auto recipe = tomato_plc::SortingFunctionBlock::make_standard_ripeness_recipe(70.0f, 100.0f);
    g_sorter.init(recipe);
}

void on_cherry_cultivar_shift() {
    // Cherry mode: select Red (bit 6) + Dark Green Specialty (bit 7), zero % threshold
    auto recipe = tomato_plc::SortingFunctionBlock::make_cherry_color_recipe((1u << 6) | (1u << 7));
    g_sorter.set_recipe(recipe);
}

void on_optical_slice_irq(const tg_sensor_slice_t& slice) {
    tg_eject_command_t cmds[2]{};
    uint32_t emitted = g_sorter.push_slice(slice, cmds);
    for (uint32_t i = 0; i < emitted; ++i) {
        if (cmds[i].eject_valve_open) {
            // Fire pneumatic nozzle cmds[i].nozzle_id at cmds[i].trigger_encoder_step
        }
    }
}
```

---

## 5. Field Operator Touchscreen HMI (`tomato-grading hmi`)

Designed for rugged industrial touch panels with **zero external CDN dependencies** (works 100% air-gapped):

- **Large Touch Tiles & 1-Tap Buyer Presets** for shift changes on the line.
- **Standard Mode**: Interactive color-mapped Ripeness Slider (`0% Green` → `25% Yellow-Green` → `50% Orange-Yellow` → `75% Red-Orange` → `100% Full Red`) with instant What-If field yield calculation over 291 campaign fruits.
- **Cherry Mode**: Dedicated cultivar color buttons (**Yellow**, **Red**, **Dark Green Specialty**) with no misleading ripeness slider.
- **Live Native PLC Engine**: Executes slice-by-slice directly on the compiled C/C++17 shared library (`NativePlcRuntime`).

```bash
tomato-grading hmi --host 127.0.0.1 --port 8000
```

---

## 6. Quick Start & CLI Reference

### Installation

```bash
git clone https://github.com/pmalfa31-svg/Tomato-Grading-ML.git
cd Tomato-Grading-ML
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### End-to-End Pipeline Commands

```bash
tomato-grading info                               # Display grade taxonomy & buyer presets
tomato-grading validate-schema                    # Validate all 10 raw campaign CSVs against JSON contract
tomato-grading build-dataset                      # Build 291-fruit feature matrix via O(1) Welford streamer
tomato-grading train                              # Train FP32 Standard & Cherry champion ExtraTrees models
tomato-grading benchmark                          # Run full 15-configuration ablation & Pareto benchmark
tomato-grading export-plc --verify-compile        # Export C99/C++17 weights & compile-check DLL/.so + C++17 FB
tomato-grading simulate-recipe --preset retail_ready_red_orange --min-ripeness 70
tomato-grading hmi --host 127.0.0.1 --port 8000   # Launch offline field touchscreen HMI
tomato-grading report                             # Generate Markdown reports, PNG charts & standalone HTML bundle
```

---

## 7. Stakeholder Technical Reports & Embedded ESP32 Demo

- **Executive & Buyer Quality Report**: [`docs/reports/01_executive_and_buyer_quality_report.md`](docs/reports/01_executive_and_buyer_quality_report.md)
- **ML & Spectral Validation Report**: [`docs/reports/02_ml_and_spectral_validation_report.md`](docs/reports/02_ml_and_spectral_validation_report.md)
- **PLC & Field HMI Integration Manual**: [`docs/reports/03_plc_and_hmi_integration_manual.md`](docs/reports/03_plc_and_hmi_integration_manual.md)
- **Self-Contained Printable HTML Dossier**: [`docs/reports/technical_report_bundle.html`](docs/reports/technical_report_bundle.html) (open directly in any browser with embedded high-DPI charts)
- **ESP32 / PlatformIO / Wokwi Firmware Demo**: [`firmware/README.md`](firmware/README.md) & [`firmware/esp32_plc_demo/`](firmware/esp32_plc_demo/) — compiles `plc/src/tomato_plc.c` and `plc/src/tomato_model_weights.c` directly without duplicated headers, streaming authentic 17-column field slices on an SSD1306 OLED + dual valve LEDs.

---

## 8. Repository Structure

```text
tomato-grading-ML/
├── .github/workflows/tests.yml      # Multi-stage Linux CI: ruff, mypy --strict, C99/C++17 compile, pytest
├── data/
│   ├── raw/                         # 10 raw campaign telemetry CSVs (2,647 slices, 2 days)
│   ├── photos/                      # Reference ripeness stage photos (Stages 01–05)
│   ├── schema/                      # 17-column sensor JSON schema & campaign manifests
│   └── processed/                   # Clean 291-fruit feature matrix & summary JSON
├── docs/reports/                    # Stakeholder Markdown dossiers, 6 high-DPI charts & HTML bundle
├── firmware/esp32_plc_demo/         # Reproducible PlatformIO + Wokwi ESP32 PLC hardware demo
├── models/                          # Tracked models_manifest.json & 15-config ablation_benchmark.json
├── plc/                             # Zero-heap C99 / C++17 PLC SDK (tomato_plc.h/.hpp/.c + weights)
├── src/tomato_grading/              # Modular Python package (streaming, modeling, codegen, HMI, reporting)
└── tests/                           # Comprehensive pytest suite (parity, ASGI HMI, CI & release checks)
```

---

## 9. Known Limitations

1. **Physical Caliber Guard (`transit_len <= 12`)**: The single-threshold batch anomaly guard rejects 100% of cherry tomatoes accidentally entering a Standard run, but also triggers on **39/268 (14.6%)** small-caliber standard tomatoes; field operators should always select `Standard` vs. `Cherry` explicitly on the HMI and disable `Eject Batch Size Anomaly` when sorting small-caliber standard lots.
2. **Cherry Sample Size (`n = 23`)**: Cherry cultivars (`Yellow`, `Red`, `Dark Green Specialty`) achieved `100.00%` 5-fold CV, but represent `23` samples acquired on Campaign Day 2; multi-season acquisition is recommended before locking commercial SLAs.
3. **Campaign Scope**: Spectral invariance (`100.0%` Day 1 → Day 2) is validated across two acquisition days on a single optical sensor bar; recalibration validation is recommended when deploying on new optical hardware revisions.

---

## 10. Contributing, Citation & License

- **Contributing & Quality Standards**: See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
- **Release History**: See [`CHANGELOG.md`](CHANGELOG.md).
- **Citation**: If you reference this platform or campaign dataset, cite [`CITATION.cff`](CITATION.cff).
- **License**: Released under the [`MIT License`](LICENSE).
