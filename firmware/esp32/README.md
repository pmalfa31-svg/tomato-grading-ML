# Test on an ESP32

The program runs the sorter of `embedded/` on an ESP32 with all 153 recorded fruits.

1. **Self-test.** The fruits pass at full speed. Every grade is compared with the Python analysis, the valve must open for exactly the length of each ejected fruit, and the time of each update is measured. The serial port reports `SELF-TEST PASSED` or `SELF-TEST FAILED`.
2. **Demonstration.** The fruits pass at about one every two seconds. The display shows the last decision, and the valve LED is on while an ejected fruit is in front of the valve. Red-orange and red fruits are kept.

## Connections

| Pin | Component |
| :--- | :--- |
| GPIO 21 (SDA), GPIO 22 (SCL) | SSD1306 display, 128 × 64, address 0x3C (optional) |
| GPIO 4 | Green LED with 220 Ω resistor: last fruit kept |
| GPIO 5 | Red LED with 220 Ω resistor: valve open |

## Build and run

With [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/v5.3.2/esp32/get-started/) 5.3:

```bash
cd firmware/esp32
idf.py build
idf.py -p PORT flash monitor    # on a board
idf.py qemu monitor             # in the emulator
```

`platformio.ini` allows the same project to be built with PlatformIO (`pio run -t upload -t monitor`). `diagram.json` describes the circuit for the Wokwi simulator, which uses the PlatformIO build.

## Verification

The program was compiled with ESP-IDF 5.3.2 without warnings and run in the Espressif version of QEMU:

```text
fruits: 153, decisions: 153, equal to Python: 153
kept: 82, ejected: 71, missed: 0, valve errors: 0
memory: 68 bytes for the sorter
SELF-TEST PASSED
```

The emulator does not reproduce execution times, so the times it prints are not meaningful; they must be measured on a board. The display, the PlatformIO build and the Wokwi circuit have not been tested in this version.
