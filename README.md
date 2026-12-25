# Ripeness grading of tomatoes from multispectral line-scan readings

Pietro Malfatto

[![Tests](https://github.com/pmalfa31-svg/tomato-grading-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/pmalfa31-svg/tomato-grading-ml/actions/workflows/tests.yml)

## Summary

Sorting machines grade tomatoes by colour while the fruit moves on a belt. This project asks how much of a five-grade ripeness scale can be recovered from the readings of one such sensor, and how complex the model needs to be.

The data are 153 tomatoes recorded on two consecutive days, 138 of them graded from green to red. There are three findings:

1. **One index performs as well as larger models.** The normalised difference between the red and green channels, with four thresholds, assigns the correct grade to 80% of the fruits (95% CI 73 to 86%). It is wrong by more than one grade in fewer than 1% of the cases. A random forest on twelve features reaches 82%, and the difference is within the statistical uncertainty.
2. **Models trained on one day do not transfer directly to the next.** On the ten graded fruits of the second day, the threshold rule is correct for seven and the more complex models for two to five.
3. **A constant dark level appears to explain the error of the rule.** The visible channels never fall below about 100 counts. Once this level is subtracted, red fruits have the same mean index on both days and the rule grades all ten fruits correctly. The test is small, so this result needs confirmation on new data.

The rule is also implemented as a sorting system: a C program for microcontrollers, tested on an emulated ESP32, an equivalent function block for PLCs, and an operator interface.

![Reference photographs of the five grades, from green to red](docs/figures/1_grades.png)

**Figure 1.** One reference fruit for each ripeness grade.

## Data

The sensor observes the belt through parallel lanes. In every lane it measures six bands (red, green, blue and three near-infrared bands) at regular steps of the belt encoder. Each log contains fruits of a single grade.

<!-- table:dataset -->
| Type | Day 1 (9 July) | Day 2 (10 July) |
| :--- | ---: | ---: |
| Grade 0: green | 24 | 5 |
| Grade 1: yellow-green | 17 | – |
| Grade 2: orange-yellow | 18 | – |
| Grade 3: red-orange | 19 | – |
| Grade 4: red | 50 | 5 |
| Cherry tomatoes (three cultivars, not graded) | – | 15 |
<!-- /table -->

Two properties of the logs matter for the analysis.

**A fruit is not a lane transit.** A tomato is usually wider than one lane, so the same fruit appears in up to four lanes at the same belt position (Figure 2). The 365 lane transits in the logs correspond to 153 fruits, and 112 of these were seen by more than one lane. The fruit is therefore the unit of analysis. Readings are assigned to the same fruit when they are less than 100 encoder counts apart; consecutive fruits start at least 669 counts apart, so the choice of this limit is not critical.

**Some accepted readings are empty.** The sensor rejects 843 of the 2647 readings. Another 138 pass its validity check although all six bands are at the minimum value. They are excluded, which leaves 1666 readings.

![Readings of three fruits by lane and belt position](docs/figures/2_lanes.png)

**Figure 2.** Three consecutive red-orange tomatoes. Each circle is a usable reading, and neighbouring lanes see the same fruit.

The columns of the logs and the open questions about them are described in [data/README.md](data/README.md).

## Method

**Redness index.** For every fruit, the red (R) and green (G) counts are summed over all usable readings:

> index = (ΣR − ΣG) / (ΣR + ΣG)

The index increases as chlorophyll disappears and red pigments accumulate. It does not change if the brightness of the whole signal is multiplied by a constant. Similar red-green indices are established measures of tomato ripeness.

**Threshold rule.** The four thresholds lie halfway between the mean indices of consecutive grades. No other parameter is fitted.

**Comparison models.** Linear discriminant analysis (LDA) and random forests use the mean and standard deviation of six band ratios, or the mean intensity of the six bands. Two controls show what can be achieved without colour: a random forest that only knows the size of the fruit, and a constant prediction of the most frequent grade.

**Validation.** All models are compared with 5-fold stratified cross-validation, repeated 20 times. Confidence intervals come from 10,000 bootstrap samples of the fruits. As fruits recorded close in time may resemble each other, a second scheme keeps consecutive fruits in the same fold ("blocked folds"). Transfer between days is tested by training on day 1 and testing on day 2.

## Results

### Accuracy within the recorded sessions

<!-- table:models -->
| Model | Accuracy, % (95% CI) | Balanced accuracy, % | Within one grade, % | Weighted κ | Accuracy, blocked folds, % |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Redness index, 4 thresholds | 79.6 (73.0 to 85.8) | 75.3 | 99.4 | 0.96 | 81.2 |
| LDA, 12 band-ratio features | 80.4 (73.8 to 86.7) | 71.7 | 98.6 | 0.96 | 81.2 |
| Random forest, 12 band-ratio features | 81.8 (75.8 to 87.5) | 75.2 | 98.5 | 0.96 | 80.4 |
| Random forest, 6 raw intensities | 77.9 (71.8 to 83.8) | 70.0 | 97.8 | 0.95 | 79.0 |
| Control: random forest, size only | 50.3 (43.0 to 57.4) | 40.3 | 82.8 | 0.70 | 50.0 |
| Control: most frequent grade | 39.9 (31.9 to 47.8) | 20.0 | 53.6 | 0.00 | 39.9 |
<!-- /table -->

The threshold rule and the random forest on band ratios differ by 2.2 percentage points in favour of the forest (95% CI −3.7 to 8.2). Blocked folds give similar values, so there is no sign that neighbouring fruits inflate the estimates.

![Accuracy of the six models with confidence intervals](docs/figures/5_models.png)

**Figure 3.** Accuracy of the models (blue) and of the two controls (grey).

The errors are concentrated between red-orange and red (Figure 4). These two grades overlap in the index itself (Figure 5), and the other models do not separate them reliably either. Orange-yellow fruits, which show several colours at once, are spread over the widest range.

<img src="docs/figures/4_confusion.png" alt="Confusion matrix of the threshold rule" width="560">

**Figure 4.** Predictions of the threshold rule, as a percentage of the fruits in each assigned grade.

![Redness index of each fruit by grade](docs/figures/3_redness.png)

**Figure 5.** Redness index of each fruit, as recorded. The dashed lines are the thresholds fitted on day 1.

### Transfer between days

<!-- table:transfer -->
| Model trained on day 1 | Correct on day 2, as recorded | Correct on day 2, dark level subtracted |
| :--- | ---: | ---: |
| Redness index, 4 thresholds | 7 of 10 | 10 of 10 |
| LDA, 12 band-ratio features | 2 of 10 | 2 of 10 |
| Random forest, 12 band-ratio features | 4 of 10 | 2 of 10 |
| Random forest, 6 raw intensities | 5 of 10 | 5 of 10 |
<!-- /table -->

As recorded, the red fruits of day 2 have a lower index (mean 0.770) than those of day 1 (0.817), and some fall below the last threshold. The green fruits also have lower values than on day 1, but this keeps them within the first grade.

Figure 6a suggests the cause. Red tomatoes reflect little blue light, yet the blue channel never falls below about 100 counts on either day, however dark the reading is. This is the behaviour of a sensor with a constant dark level. Such a level is added to both R and G and pulls the index towards zero, and the effect is stronger when the signal is weak, as on day 2.

The dark level was estimated as the lowest blue reading of day 1 (102 counts), without using day 2 or the grades, and subtracted from the visible channels on both days. The mean index of red fruits then becomes 0.858 on day 1 and 0.857 on day 2, and the rule grades 10 of 10 fruits correctly (95% CI 69 to 100%). Any level between 80 and 120 counts gives the same result. Cross-validated accuracy does not change appreciably (80.3%).

The correction does not help the other models. They also use the near-infrared bands or the absolute intensity, which differ between the days for reasons that these data cannot identify.

![Blue signal against brightness, and redness index of red fruits before and after correction](docs/figures/6_day_shift.png)

**Figure 6.** Red tomatoes on both days. (a) Each point is a reading. (b) Each point is a fruit; the solid lines are means and the dashed lines are the threshold above which a fruit is graded red.

## Limitations

- **Few fruits, two days, one sensor.** The transfer test has ten fruits, and only the two extreme grades. The dark-level explanation was formulated after seeing the transfer error on the same fruits. It should be verified with a covered sensor and with new recordings.
- **Grade and recording session are confounded.** Each grade was recorded in its own log, and grades 1 to 3 only on day 1. Differences between sessions could therefore be mistaken for differences between grades. The size-only control reaches 50% against 40% for the constant prediction, which shows that such a signal is present.
- **The grading procedure is not documented.** The repeatability of the assigned grades is unknown. The scale is not the six-stage colour classification of the United States standard, so the results cannot be compared directly with studies that use it.
- **Fruit identity was not recorded.** If the same tomato passed under the sensor more than once, the fruits are not all independent and the intervals are too narrow.
- **Cherry tomatoes are not modelled.** Five fruits for each of three cultivars are too few to train and test a classifier.

## Sorting system

The rule is simple enough to run directly on the controller of a machine. The operator chooses which grades to keep, and the controller ejects all other fruits with a valve further along the belt.

| Part | Role | Verification |
| :--- | :--- | :--- |
| [`embedded/`](embedded/tomato_sorter.h) | C99 program: recognises each fruit, grades it and times the valve | Same grades as the Python analysis on all 153 fruits |
| [`plc/`](plc/README.md) | The same logic as an IEC 61131-3 function block | Compiled with matiec; same outputs as the C program at every encoder step |
| [`firmware/esp32/`](firmware/esp32/README.md) | Self-test and demonstration on an ESP32, with display and LEDs | Self-test passed in the Espressif emulator |
| [`src/tomato_grading/hmi/`](src/tomato_grading/hmi/session.py) | Operator interface, connected to the compiled C program | Automatic tests of the simulated belt and of the server |

The C program uses no dynamic memory and needs 68 bytes for its state on the ESP32. A fruit is graded 13 encoder counts after its last reading. If it must be ejected, the valve opens while the fruit is in front of it.

![Operator interface: belt with sensor and valve, last fruit, and destination of each grade](docs/figures/7_interface.png)

**Figure 7.** Operator interface while a green fruit is ejected. The belt is drawn to scale along its length, and its position comes from the simulated encoder. The destination of each grade can be changed while the belt is moving.

The system has only been tested with recorded data. The code assumes that fruits arrive one at a time and that the belt moves forward. The distance between sensor and valve (200 counts) is an example. Neither the ESP32 program nor the PLC block has been run on physical hardware, and a real installation would also need an emergency stop and the other safety functions of the machine.

## Reproducing the results

Python 3.11 or later is required, and a C compiler for the embedded code. On Windows, the installation below includes one.

```bash
git clone https://github.com/pmalfa31-svg/tomato-grading-ml.git
cd tomato-grading-ml
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

tomato-grading run     # all results, figures and tables (a few minutes)
tomato-grading grade   # grade the recorded fruits with the C code
tomato-grading hmi     # operator interface at http://127.0.0.1:8000
pytest
```

| Path | Content |
| :--- | :--- |
| `data/` | Raw logs, reference photographs, column descriptions and the table of fruits |
| `src/tomato_grading/` | Segmentation, features, models, validation, figures and operator interface |
| `embedded/`, `plc/`, `firmware/` | Sorting program in C, PLC function block and ESP32 test |
| `results/results.json` | Every number in this document |
| `tests/` | Tests of the analysis, of the sorting system and of the numbers quoted here |

## Citation and licence

Citation details are in [CITATION.cff](CITATION.cff). Code and data are released under the [MIT License](LICENSE).
