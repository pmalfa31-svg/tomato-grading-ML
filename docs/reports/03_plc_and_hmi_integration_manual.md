# PLC & Field HMI Integration Manual — C99 / C++17 Real-Time SDK

## 1. Architecture Overview

The v2.0 PLC runtime eliminates external code generators (`m2cgen`) and runs as a **zero-heap, reentrant C99 / C++17 library** (`plc/include/tomato_plc.h`, `plc/src/tomato_plc.c`, `plc/include/tomato_plc.hpp`, `plc/src/tomato_model_weights.c`):

- **O(1) Streaming Per Lane**: 32 concurrent optical lanes (`TG_MAX_LANES`), Welford online mean/variance in `double`, equatorial `IR2` peak tracking, and modulo-65536 encoder support.
- **Preorder 8-Byte FP32 Trees**: Static `const` Flash tables with `float32` split thresholds matching Python `np.float32` to `<= 1.8e-7` probability delta (100.00% class & decision parity across all 2,647 raw slices and 9 buyer presets).
- **C++17 Function Block**: `tomato_plc::SortingFunctionBlock` compiles cleanly with `-fno-exceptions -fno-rtti` (`/EHs-c- /GR-`) and `/W4 /WX` / `-Wall -Wextra -Werror`.

---

## 2. Verified Memory Footprint & Native Latency

| Resource | Measured Value | Notes |
| :--- | :---: | :--- |
| Preorder Tree Node (`tg_tree_node_t`) | **8 bytes** | `float threshold`, `int16_t feature_index`, `uint16_t right_or_leaf` |
| Single Lane State (`tg_lane_state_t`) | **368 bytes** | Fixed O(1) accumulators (zero slice buffer) |
| Full 32-Lane Engine (`tg_engine_t`) | **11936 bytes** | Active recipe + telemetry + 32 lanes |
| Standard Model Weights ROM | **57.58 KB** | 3251 nodes, 1643 leaves |
| Cherry Model Weights ROM | **6.12 KB** | 427 nodes, 231 leaves |
| Total Flash Weight Tables | **63.70 KB** | Stored in `const` Flash/RODATA |
| Standard Inference Latency (x64 native) | **1.42 µs** | Measured over 10,000 runs via `tg_run_batch_benchmark` |
| Cherry Inference Latency (x64 native) | **0.82 µs** | Measured over 10,000 runs via `tg_run_batch_benchmark` |

---

## 3. PLC Recipe Register Map (`tg_sorting_recipe_t`) & Diagnostic Codes

| Field | C Type | Description |
| :--- | :--- | :--- |
| `batch_mode` | `int32_t` | `0 = TG_BATCH_STANDARD`, `1 = TG_BATCH_CHERRY` |
| `use_ripeness_window` | `int32_t` | `1` for Standard (`0–100%` window), `0` for Cherry (color mask only) |
| `min_ripeness_pct` | `float` | Min ripeness % (`0..100` Standard, `-1.0f` sentinel for Cherry) |
| `max_ripeness_pct` | `float` | Max ripeness % (`0..100` Standard, `-1.0f` sentinel for Cherry) |
| `allowed_grades_mask` | `uint32_t` | 8-bit bitmask (`bit g` enables grade `g`, e.g. `0x40` Red, `0x80` Dark Green) |
| `min_confidence` | `float` | Minimum top-class probability `[0.0f, 1.0f]` |
| `eject_on_size_anomaly` | `int32_t` | `1` to eject fruits failing `transit_len` check (`> 12` Std, `<= 12` Cherry) |

**Deterministic Decision Precedence (`tg_reason_t`)**:
`1 = INVALID_SCAN` → `2 = BATCH_SIZE_ANOMALY` → `3 = LOW_CONFIDENCE` → `4 = GRADE_EXCLUDED` → `5 = BELOW_MIN_RIPENESS` → `6 = ABOVE_MAX_RIPENESS` → `0 = NONE (KEEP)`.

---

## 4. C++17 PLC Integration Example

```cpp
#include "tomato_plc.hpp"

tomato_plc::SortingFunctionBlock sorter;

void on_shift_start() {
    // Standard buyer cutoff: keep Red-Orange & Full Red (>= 70% ripeness)
    auto recipe = tomato_plc::SortingFunctionBlock::make_standard_ripeness_recipe(70.0f, 100.0f);
    sorter.init(recipe);
}

void on_cherry_specialty_shift() {
    // Cherry color selection: keep Red (bit 6) + Dark Green Specialty (bit 7)
    auto cherry = tomato_plc::SortingFunctionBlock::make_cherry_color_recipe((1u << 6) | (1u << 7));
    sorter.set_recipe(cherry);
}

void on_sensor_slice(const tg_sensor_slice_t& slice) {
    tg_eject_command_t cmds[2]{};
    uint32_t n = sorter.push_slice(slice, cmds);
    for (uint32_t i = 0; i < n; ++i) {
        if (cmds[i].eject_valve_open) {
            // Schedule pneumatic nozzle_id at trigger_encoder_step
        }
    }
}
```

---

## 5. Field Operator Touchscreen HMI

Launch the offline-capable SCADA touchscreen HMI backed live by the C/C++17 PLC:

```bash
tomato-grading hmi --host 127.0.0.1 --port 8000
```

REST endpoints: `GET /api/state`, `POST /api/recipe/preset`, `POST /api/recipe/custom`, `POST /api/conveyor/step`, `POST /api/conveyor/reset`.
