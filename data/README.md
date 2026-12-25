# Data

| File | Content |
| :--- | :--- |
| `manifest.csv` | Path, date, type and grade of every log |
| `columns.csv` | Name, allowed range and description of the 17 columns |
| `raw/` | Original logs: one reading per row, fields separated by `;`, no header |
| `processed/fruits.csv` | One row per fruit with its features, written by `tomato-grading run` |
| `photos/` | One reference photograph per grade, reduced in size and without metadata |

Grades: 0 green, 1 yellow-green, 2 orange-yellow, 3 red-orange, 4 red. Cherry tomatoes have no grade.

## Structure of the logs

- Readings are grouped by lane transit: `slice` counts from 1 to `n_slices`, then the next transit begins.
- Transits of neighbouring lanes at the same encoder position belong to the same fruit.
- `encoder` is a 16-bit counter and restarts from 0 after 65535. Consecutive readings are 3 counts apart.
- A reading is usable if `invalid` is 0 and at least one band is above 1 count.

## What is not documented

These points could not be established from the logs and should be clarified before the data are reused:

- the manufacturer, model and settings of the sensor, and the wavelengths of its bands;
- the meaning of `status` and `nozzle_code`. The latter grows with the length of the transit (correlation 0.90), so it may not identify a physical nozzle;
- why logs of day 1 use lanes 14 to 17 and logs of day 2 lanes 8 to 13, and why the signal is weaker on day 2;
- who assigned the grades and with what reference, and whether any fruit was recorded more than once;
- the cultivars.
