# Changelog

## 2.0.0 (2026-12-25)

The project was rewritten as a reproducible study.

### Corrected

- The unit of analysis is the fruit. Version 1 counted 291 lane transits as separate fruits; they belong to 153 tomatoes, or 138 without the cherry tomatoes.
- 138 empty readings that passed the validity check of the sensor are excluded. In version 1, eight transits without any signal were used as fruits.
- Version 1 reported 100% accuracy between days. That test only separated green from red fruits and involved ten tomatoes. With all five grades, the models lose accuracy on the second day.
- The 100% accuracy on cherry cultivars is withdrawn, because it was based on 15 fruits.
- Location data was removed from the reference photographs.

### Added

- Paper in LaTeX, with tables generated from the results.
- Ordinal regression and a neural network among the compared models.
- Learning curve, analysis of the errors, cost of the models and simulated changes of the sensor.
- List of the exact library versions.

### Changed

- One index with four thresholds replaces the forest of 35 trees, with equivalent accuracy.
- The C code recognises fruits across lanes, subtracts the dark level and controls the valve.
- The PLC function block has about 170 lines instead of 3378. It is compiled with an IEC 61131-3 compiler and compared with the C code at every encoder step.
- The ESP32 program tests all recorded fruits and compares the grades with the Python analysis.
- The operator interface is new and needs no additional packages.
- All figures and documentation are new, and the tables are generated from the results.

### Removed

- Browser demonstration, Docker image, notebook and commercial reports.
- Sorting of cherry tomatoes and thresholds on model confidence, which depended on the previous model.

## 1.0.0 (2026-12-18)

First release.
