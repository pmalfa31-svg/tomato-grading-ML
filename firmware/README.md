# ESP32 / Wokwi Optical Sorter Demo Firmware

Reproducible PlatformIO + Wokwi firmware demonstrating the **Tomato Grading ML C99/C++17 PLC SDK** running directly on an ESP32 DevKitC microcontroller with zero heap allocation and no duplicated model headers.

## Key Architectural Highlights

- **Zero Header / Weight Duplication**: Compiles `../../plc/src/tomato_plc.c` and `../../plc/src/tomato_model_weights.c` directly via `build_src_filter`.
- **C++17 Function Block Interface**: Instantiates `tomato_plc::SortingFunctionBlock` (`tomato_plc.hpp`) statically in `.bss` (`tg_sizeof_engine() == 11,936 B`, 32 concurrent lanes, `0 B` heap).
- **Real-Time Welford Streaming**: Streams authentic 17-column raw optical slices (`tg_sensor_slice_t`) directly through `O(1)` per-lane online accumulators.
- **Dual-Mode Buyer Recipes**: Executes both Standard continuous ripeness cutoffs (`>= 70%`) and Cherry cultivar color bitmasks (`Red + Dark Green Specialty`).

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
