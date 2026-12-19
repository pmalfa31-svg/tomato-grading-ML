# IEC 61131-3 Structured Text PLC Target (`TomatoSortingFB.st`)

`tomato_grading.iec61131` transpiles trained Standard and Cherry tree ensembles and the buyer recipe decision engine into a single self-contained, vendor-portable **IEC 61131-3 Structured Text** source file (`TomatoSortingFB.st`).

This target enables direct deployment on industrial PLC runtimes where external C/C++ shared libraries are disallowed or locked behind OEM firmware licenses:

- **CODESYS v3.5** (Control Win, Control RTE, WAGO, Eaton, Festo, Schneider EcoStruxure Machine Expert)
- **Beckhoff TwinCAT 3** (TC3 XAE / XAR on CX-series Embedded PCs and IPCs)
- **Siemens TIA Portal (SCL)** (SIMATIC S7-1500 and S7-1200 via External Source Files)

---

## 1. Generating `TomatoSortingFB.st`

Export the Structured Text function block from trained Standard and Cherry batch models using Python:

```python
from pathlib import Path
from tomato_grading.domain import BatchMode
from tomato_grading.iec61131 import export_iec61131_structured_text
from tomato_grading.modeling import load_trained_model

repo_root = Path(".")
models_dir = repo_root / "models"
std_model = load_trained_model(BatchMode.STANDARD, models_dir)
chr_model = load_trained_model(BatchMode.CHERRY, models_dir)

summary = export_iec61131_structured_text(
    std_model=std_model,
    chr_model=chr_model,
    output_dir=repo_root / "plc" / "iec61131",
)
print(f"Generated {summary.st_path} ({summary.total_lines} lines, {summary.size_kb:.1f} KB)")
```

The emitted `TomatoSortingFB.st` declares three IEC 61131-3 Program Organization Units (POUs) and Data Unit Types (DUTs):

1. `TYPE ST_TgSortingRecipe` — HMI / fieldbus recipe parameter block.
2. `TYPE ST_TgDecision` — actuator command and diagnostic output block.
3. `FUNCTION_BLOCK FB_TomatoSorter` — stateless single-scan forest evaluator and deterministic sorting controller.

---

## 2. Deterministic WCET & Zero-Pointer Guarantees

Industrial PLC scan tasks require strict upper bounds on cycle time and memory access to prevent watchdog trips:

| Property | Guarantee in `FB_TomatoSorter` |
| --- | --- |
| **Dynamic Allocation** | **Zero** (`NEW`, `__NEW`, or heap allocators are never used) |
| **Pointers / References** | **Zero** (`POINTER TO` and `REFERENCE TO` are completely absent; all trees use 0-based `INT` array indices) |
| **Recursion** | **Zero** (preorder-flattened `VAR CONSTANT` arrays eliminate call-stack growth) |
| **Loop Termination** | Every tree walk uses a fixed `FOR tree_idx := 0 TO N_TREES - 1` outer loop and a depth-guarded `WHILE (feat_idx >= 0) AND (depth_steps < 64) DO` inner loop |
| **Nominal Tree Comparisons** | For the default 35-tree depth-7 ensemble (`et_35_d7`), each fruit evaluation executes at most `35 * 7 = 245` IEEE-754 `REAL` comparisons |
| **Hard Watchdog Bound** | Even under corrupted constant memory, inner iterations cannot exceed `35 * 64 = 2,240` steps, guaranteeing deterministic Worst-Case Execution Time (WCET) |
| **Floating-Point Parity** | Thresholds and leaf probabilities are quantized to IEEE-754 single-precision `REAL` (`float32`), matching `TrainedBatchModel.predict_batch_proba` within `1e-6` |

---

## 3. PLC IDE Import Instructions

### A. CODESYS v3.5

1. Open your CODESYS v3.5 project and select the target **Application** node in the **Devices** tree.
2. Create two DUT objects (`Add Object -> DUT`) named `ST_TgSortingRecipe` and `ST_TgDecision`, and paste the corresponding `TYPE ... END_TYPE` blocks from `TomatoSortingFB.st`.
3. Create one POU (`Add Object -> POU`), set **Name** to `FB_TomatoSorter`, **Type** to **Function Block**, and **Implementation Language** to **Structured Text (ST)**.
4. Paste the declaration section (`VAR_INPUT` .. `VAR CONSTANT` .. `END_VAR`) into the upper declaration pane and the executable body into the lower ST implementation pane.
5. Select **Build -> Generate Code** (`F11`) to verify zero warnings or errors.

### B. Beckhoff TwinCAT 3 (XAE / Visual Studio)

1. In Solution Explorer, expand **PLC -> \<YourProject\> -> DUTs** and **POUs**.
2. Right-click **DUTs -> Add -> DUT...** to create `ST_TgSortingRecipe.TcDUT` and `ST_TgDecision.TcDUT` from the `TYPE` declarations in `TomatoSortingFB.st`.
3. Right-click **POUs -> Add -> POU...**, name it `FB_TomatoSorter`, choose **Function block** and **Structured Text (ST)**, and paste the declaration and body sections from `TomatoSortingFB.st`.
4. Instantiate `FB_TomatoSorter` inside your high-speed EtherCAT sorting program (typically bound to a `1 ms` or `2 ms` cyclic PLC task) and run **Build -> Build Solution**.

### C. Siemens TIA Portal (SIMATIC S7-1500 / S7-1200 SCL External Source)

1. Copy or rename `TomatoSortingFB.st` to `TomatoSortingFB.scl` if your TIA Portal version filters external files by `.scl`.
   - *Note for TIA Portal UDT parser*: If importing UDTs and Function Blocks together through **External source files**, wrap type identifiers in quotes if required by your project settings (`TYPE "ST_TgSortingRecipe"`, `END_STRUCT;`), or create the two PLC data types (`ST_TgSortingRecipe`, `ST_TgDecision`) under **PLC data types** and import `FB_TomatoSorter` via **External source files**.
2. In the Project Tree under your PLC device, expand **External source files** and double-click **Add new external file**.
3. Select `TomatoSortingFB.scl`.
4. Right-click the imported external source file and choose **Generate blocks from source**.
5. TIA Portal compiles `ST_TgSortingRecipe`, `ST_TgDecision`, and `FB_TomatoSorter` into native S7-1500/S7-1200 blocks compatible with **Optimized block access**.

---

## 4. Cyclic Task Invocation Example

`FB_TomatoSorter` is stateless across fruit evaluations and should be triggered on the rising edge of each completed fruit transit from the optical lane accumulator:

```iecst
PROGRAM PRG_OpticalSortingLine
VAR
    fbSorter        : FB_TomatoSorter;
    stActiveRecipe  : ST_TgSortingRecipe;
    arFeatures      : ARRAY[0..17] OF REAL;
    rTransitLen     : REAL;
    udiValidSlices  : UDINT;
    bFruitReady     : BOOL;
    bEjectSolenoid0 : BOOL;
END_VAR

(* Configure Retail Ready Standard recipe: keep >= 70% ripeness, grades 2, 3, 4 *)
stActiveRecipe.batch_mode               := 0;                  (* 0 = STANDARD, 1 = CHERRY *)
stActiveRecipe.use_ripeness_window      := TRUE;
stActiveRecipe.min_ripeness_pct         := 70.0;
stActiveRecipe.max_ripeness_pct         := 100.0;
stActiveRecipe.allowed_grades_mask      := DWORD#16#0000001C;  (* bits 2, 3, 4 enabled *)
stActiveRecipe.min_confidence           := 0.55;
stActiveRecipe.eject_on_size_anomaly    := TRUE;
stActiveRecipe.standard_min_transit_len := 12.0;
stActiveRecipe.cherry_max_transit_len   := 12.0;

(* Execute deterministic forest + recipe evaluation only when a transit completes *)
IF bFruitReady THEN
    fbSorter(
        model_features := arFeatures,
        transit_len    := rTransitLen,
        valid_slices   := udiValidSlices,
        recipe         := stActiveRecipe
    );
    bEjectSolenoid0 := fbSorter.decision.eject_valve_open;
    bFruitReady     := FALSE;
END_IF;
END_PROGRAM
```

For multi-lane sorters (up to 32 lanes), either share a single `FB_TomatoSorter` instance across lanes sequentially within the cyclic scan or instantiate `ARRAY[0..N_LANES-1] OF FB_TomatoSorter` (constant weight tables reside in read-only code/const segments on modern IEC 61131-3 compilers).

---

## 5. Recipe Register & Decision Code Reference

### `ST_TgSortingRecipe` Registers

| Field | IEC Type | Description |
| --- | --- | --- |
| `batch_mode` | `DINT` | `0` = Standard tomato batch (5 ripeness grades `0..4`), `1` = Cherry cultivar batch (3 color grades `5..7`) |
| `use_ripeness_window` | `BOOL` | `TRUE` for Standard batches to enforce `[min_ripeness_pct, max_ripeness_pct]`; `FALSE` for Cherry batches |
| `min_ripeness_pct` | `REAL` | Minimum continuous ripeness percentage (`0.0 .. 100.0`) kept on belt in Standard mode (`-1.0` when unused) |
| `max_ripeness_pct` | `REAL` | Maximum continuous ripeness percentage (`0.0 .. 100.0`) kept on belt in Standard mode (`-1.0` when unused) |
| `allowed_grades_mask` | `DWORD` | Bitmask of permitted grade IDs (`Bit N = 1` permits `grade_id = N`, `0..4` Standard, `5..7` Cherry) |
| `min_confidence` | `REAL` | Minimum top-class probability (`0.0 .. 1.0`); lower-confidence fruits are ejected with reason `3` |
| `eject_on_size_anomaly` | `BOOL` | `TRUE` to eject fruits violating physical batch transit-length thresholds |
| `standard_min_transit_len` | `REAL` | Standard fruits must satisfy `transit_len > standard_min_transit_len` (default `12.0` encoder steps) |
| `cherry_max_transit_len` | `REAL` | Cherry fruits must satisfy `transit_len <= cherry_max_transit_len` (default `12.0` encoder steps) |

### Grade Bitmask Encoding (`allowed_grades_mask`)

| Bit | Hex Mask | `grade_id` | Batch Mode | Grade Code |
| --- | --- | --- | --- | --- |
| Bit 0 | `16#00000001` | `0` | Standard | `STD_GREEN` (0% anchor) |
| Bit 1 | `16#00000002` | `1` | Standard | `STD_BREAKER` (25% anchor) |
| Bit 2 | `16#00000004` | `2` | Standard | `STD_TURNING` (50% anchor) |
| Bit 3 | `16#00000008` | `3` | Standard | `STD_LIGHT_RED` (75% anchor) |
| Bit 4 | `16#00000010` | `4` | Standard | `STD_MATURE_RED` (100% anchor) |
| Bit 5 | `16#00000020` | `5` | Cherry | `CHR_YELLOW` |
| Bit 6 | `16#00000040` | `6` | Cherry | `CHR_RED` |
| Bit 7 | `16#00000080` | `7` | Cherry | `CHR_DARK_GREEN` |

### `ST_TgDecision` Precedence & Diagnostic Reason Codes

`FB_TomatoSorter` evaluates rejection rules in strict deterministic precedence order:

| Priority | `reason` (`DINT`) | Symbolic Name | Trigger Condition | `action` / `eject_valve_open` |
| --- | --- | --- | --- | --- |
| 1 | `1` | `INVALID_SCAN` | `valid_slices = 0` or `transit_len <= 0.0` | `1` / `TRUE` |
| 2 | `2` | `BATCH_SIZE_ANOMALY` | `size_anomaly` is `TRUE` and `recipe.eject_on_size_anomaly` is `TRUE` | `1` / `TRUE` |
| 3 | `3` | `LOW_CONFIDENCE` | `confidence < recipe.min_confidence` | `1` / `TRUE` |
| 4 | `4` | `GRADE_EXCLUDED` | `(recipe.allowed_grades_mask AND (1 << predicted_grade_id)) = 0` | `1` / `TRUE` |
| 5 | `5` | `BELOW_MIN_RIPENESS` | Standard mode with `use_ripeness_window` and `ripeness_pct < min_ripeness_pct` | `1` / `TRUE` |
| 6 | `6` | `ABOVE_MAX_RIPENESS` | Standard mode with `use_ripeness_window` and `ripeness_pct > max_ripeness_pct` | `1` / `TRUE` |
| 7 | `0` | `NONE` (`KEEP`) | All active quality gates passed | `0` / `FALSE` |
