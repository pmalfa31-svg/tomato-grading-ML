# PLC function block

`TomatoSorter.st` contains the function block `TomatoSorter` in IEC 61131-3 Structured Text, with two small functions for the 16-bit belt encoder. It behaves like `embedded/tomato_sorter.c`.

## Use

Call the block at every encoder step. When a reading is available at that step, set `HasReading` and the six bands; if several lanes give a reading at the same step, call the block once for each.

```iecst
PROGRAM Main
VAR
    Sorter : TomatoSorter;
    BeltEncoder : UINT;
    NewReading : BOOL;
    Valve : BOOL;
END_VAR
    Sorter.Keep[3] := TRUE;   (* red-orange *)
    Sorter.Keep[4] := TRUE;   (* red *)
    Sorter(Encoder := BeltEncoder, HasReading := NewReading, ValveDistance := 200);
    Valve := Sorter.ValveOpen;
END_PROGRAM
```

The bands and `Invalid` must also be connected to the sensor. In some environments the inputs of a block cannot be assigned from outside, as done here for `Keep`; pass an array in the call instead.

| Output | Meaning |
| :--- | :--- |
| `ValveOpen` | The valve must be open at this encoder step |
| `Decided` | True for one call, when a fruit has left the sensor |
| `Grade`, `Redness`, `Eject` | Decision for that fruit; `Grade` is −1 if it could not be graded, and the fruit is then ejected |
| `Kept`, `Ejected`, `Missed` | Counters; `Missed` counts fruits that reached the valve before the decision |

`ValveDistance` must exceed the length of the longest fruit by more than 13 counts.

## Verification

The block is compiled with [matiec](https://github.com/beremiz/matiec), an open IEC 61131-3 compiler. The tests in `tests/test_plc.py` feed the same data to the block and to the C program, and compare valve, decision and counters at every step. The data are all the recorded fruits, with four choices of accepted grades, and a sequence of random readings.

```bash
git clone https://github.com/beremiz/matiec && cd matiec
autoreconf -i && ./configure && make      # needs flex, bison and autotools
cd .. && MATIEC_DIR=$PWD/matiec pytest tests/test_plc.py
```

The source uses only standard types and functions, but it has not been imported into CODESYS, TwinCAT or TIA Portal. Siemens SCL in particular has its own rules for declarations.
