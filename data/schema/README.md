# Optical Sensor & Campaign Schema

This directory defines the machine-validated data contract between the field multi-spectral line-scan optical sorter and the `tomato_grading` software stack.

## Files

- [`sensor_frame_schema.json`](sensor_frame_schema.json): Canonical 17-column raw telemetry contract (`;` delimited, headerless integer slices), including C/C++ types, units, hardware bounds, and roles.
- [`campaigns_manifest.json`](campaigns_manifest.json): Explicit registry of field acquisition campaigns (`2026-07-09` Day 1 and `2026-07-10` Day 2), preserving `campaign_id` provenance and known calibration/domain-shift notes.

## Protocol Notes

1. **Fruit Sessionization**: Each fruit transit begins on the rising edge `frame_id == 1` (`column 1`). `total_frames` (`column 2`) records the raw slice count for that transit.
2. **Hardware Gatekeeper**: `validity_flag == 0` (`column 16`) indicates valid peel reflectance; `validity_flag == 4` marks belt background or edge drop-off frames that must be discarded before computing spectral statistics.
3. **Encoder Wrap-Around**: `enc_timestamp` (`column 3`) and `enc_eject_trigger` (`column 5`) come from a 16-bit belt quadrature encoder (`0..65535`). Downstream kinematics must handle modulo-65536 wrap-around safely.
4. **Saturation Register Bounds**: Empirical Day 2 readings for `sat` (`column 14`) reach ~11,500 due to sensor DSP gain/calibration differences, fitting within the 14-bit ADC/register range (`0..16383`).
