# ESP32 / Wokwi Optical Sorter Demo Firmware

Reproducible PlatformIO + Wokwi firmware demonstrating the **Tomato Grading ML v2.0 C99/C++17 PLC SDK** running directly on an ESP32 DevKitC microcontroller with zero heap allocation and no duplicated model headers.

## Key Architectural Upgrades Over Legacy v1

| Aspect | Legacy v1 (`wokwi.zip`) | Industrial v2 (`esp32_plc_demo`) |
| --- | --- | --- |
| Model & Engine Sources | Copied `tomato_core.c` snapshot | Compiles `../../plc/src/tomato_plc.c` and `../../plc/src/tomato_model_weights.c` directly via `build_src_filter` |
| C++ Interface | Raw C calls + manual feature buffers | C++17 `tomato_plc::SortingFunctionBlock` (`tomato_plc.hpp`) |
| Engine Memory | Required a `32768`-byte FreeRTOS task stack | Static `.bss` `SortingFunctionBlock` (`tg_sizeof_engine() == 11,936 B`, 32 concurrent lanes, 0 heap) |
| Feature Extraction | Hard-coded pre-computed mean arrays | Streams authentic 17-column raw optical slices (`tg_sensor_slice_t`) through `O(1)` Welford accumulators |
| Buyer Sorting Logic | Fixed single-tomato decision | Dual-mode dynamic recipes: Standard continuous ripeness cutoff (`>= 70%`) and Cherry cultivar color bitmask (`Red + Dark Green Specialty`) |

## Hardware Connections (`diagram.json`)

| ESP32 Pin | Peripheral | Function |
| --- | --- | --- |
| `GPIO 21` (`SDA`), `GPIO 22` (`SCL`) | SSD1306 128x64 I2C OLED (`0x3C`) | Displays microsecond inference benchmark, active buyer recipe, ripeness/cultivar stage, and valve state |
| `GPIO 4` | Green LED (`KEEP`, via `220 Ohm` resistor) | Illuminates when an incoming fruit satisfies the active buyer recipe |
| `GPIO 5` | Red LED (`EJECT VALVE`, via `220 Ohm` resistor) | Illuminates when the pneumatic ejector valve triggers |

## Build & Run Instructions

### Option A: PlatformIO CLI

```bash
cd firmware/esp32_plc_demo
pio run
# Flash to a connected ESP32 DevKitC and open serial telemetry at 115200 baud:
pio run --target upload && pio device monitor
```

### Option B: VS Code + Wokwi Simulator

1. Install the **PlatformIO IDE** and **Wokwi Simulator** extensions in VS Code.
2. Run `pio run` inside `firmware/esp32_plc_demo/` to build `.pio/build/esp32dev/firmware.bin` and `.elf`.
3. Open `firmware/esp32_plc_demo/diagram.json` in VS Code and click **Start Simulation**.

> **Note:** An archived interactive v1 hardware showcase remains available online at [Wokwi Project #471166580602582017](https://wokwi.com/projects/471166580602582017). The local `firmware/esp32_plc_demo/` project supersedes it with the v2 zero-duplication PLC SDK.
