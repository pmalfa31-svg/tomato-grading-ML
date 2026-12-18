"""Native C99/C++17 PLC compiler toolchain and ctypes runtime bridge."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tomato_grading.domain import GRADE_BY_ID, BatchMode, describe_ripeness_color
from tomato_grading.recipes import (
    DecisionAction,
    RejectionReason,
    SortingDecision,
    SortingRecipe,
)
from tomato_grading.streaming import RawSensorSlice

_REASON_BY_PLC_CODE: dict[int, RejectionReason] = {
    reason.plc_code: reason for reason in RejectionReason
}


class CTgSensorSlice(ctypes.Structure):
    """ctypes mirror of C struct tg_sensor_slice_t."""

    _fields_ = [
        ("channel_id", ctypes.c_uint32),
        ("frame_id", ctypes.c_uint32),
        ("total_frames", ctypes.c_uint32),
        ("enc_timestamp", ctypes.c_uint32),
        ("transit_len", ctypes.c_uint32),
        ("enc_eject_trigger", ctypes.c_uint32),
        ("nozzle_id", ctypes.c_uint32),
        ("status_flag", ctypes.c_uint32),
        ("ir1", ctypes.c_uint32),
        ("ir2", ctypes.c_uint32),
        ("green", ctypes.c_uint32),
        ("red", ctypes.c_uint32),
        ("blue", ctypes.c_uint32),
        ("ir3", ctypes.c_uint32),
        ("sat", ctypes.c_uint32),
        ("hue", ctypes.c_uint32),
        ("validity_flag", ctypes.c_uint32),
    ]

    @classmethod
    def from_raw_slice(cls, raw: RawSensorSlice) -> CTgSensorSlice:
        """Convert a RawSensorSlice into its C struct counterpart."""
        return cls(
            channel_id=raw.channel_id,
            frame_id=raw.frame_id,
            total_frames=raw.total_frames,
            enc_timestamp=raw.enc_timestamp,
            transit_len=raw.transit_len,
            enc_eject_trigger=raw.enc_eject_trigger,
            nozzle_id=raw.nozzle_id,
            status_flag=raw.status_flag,
            ir1=raw.ir1,
            ir2=raw.ir2,
            green=raw.green,
            red=raw.red,
            blue=raw.blue,
            ir3=raw.ir3,
            sat=raw.sat,
            hue=raw.hue,
            validity_flag=raw.validity_flag,
        )


class CTgSortingRecipe(ctypes.Structure):
    """ctypes mirror of C struct tg_sorting_recipe_t."""

    _fields_ = [
        ("batch_mode", ctypes.c_int32),
        ("use_ripeness_window", ctypes.c_int32),
        ("min_ripeness_pct", ctypes.c_float),
        ("max_ripeness_pct", ctypes.c_float),
        ("allowed_grades_mask", ctypes.c_uint32),
        ("min_confidence", ctypes.c_float),
        ("eject_on_size_anomaly", ctypes.c_int32),
        ("standard_min_transit_len", ctypes.c_float),
        ("cherry_max_transit_len", ctypes.c_float),
    ]

    @classmethod
    def from_recipe(cls, recipe: SortingRecipe) -> CTgSortingRecipe:
        """Convert a SortingRecipe into its C struct counterpart."""
        regs = recipe.to_plc_registers()
        return cls(
            batch_mode=int(regs["batch_mode"]),
            use_ripeness_window=int(regs["use_ripeness_window"]),
            min_ripeness_pct=float(regs["min_ripeness_pct"]),
            max_ripeness_pct=float(regs["max_ripeness_pct"]),
            allowed_grades_mask=int(regs["allowed_grades_mask"]),
            min_confidence=float(regs["min_confidence"]),
            eject_on_size_anomaly=int(regs["eject_on_size_anomaly"]),
            standard_min_transit_len=float(regs["standard_min_transit_len"]),
            cherry_max_transit_len=float(regs["cherry_max_transit_len"]),
        )


class CTgEjectCommand(ctypes.Structure):
    """ctypes mirror of C struct tg_eject_command_t."""

    _fields_ = [
        ("action", ctypes.c_int32),
        ("eject_valve_open", ctypes.c_int32),
        ("reason", ctypes.c_int32),
        ("predicted_grade_id", ctypes.c_int32),
        ("channel_id", ctypes.c_int32),
        ("nozzle_id", ctypes.c_int32),
        ("trigger_encoder_step", ctypes.c_uint32),
        ("raw_slices_seen", ctypes.c_uint32),
        ("valid_slices", ctypes.c_uint32),
        ("size_anomaly", ctypes.c_int32),
        ("truncated_transit", ctypes.c_int32),
        ("transit_len", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("ripeness_pct", ctypes.c_float),
        ("class_probs", ctypes.c_float * 5),
    ]


class CTgTelemetry(ctypes.Structure):
    """ctypes mirror of C struct tg_telemetry_t."""

    _fields_ = [
        ("total_slices", ctypes.c_uint64),
        ("total_transits", ctypes.c_uint64),
        ("discarded_belt_transits", ctypes.c_uint64),
        ("valid_fruits", ctypes.c_uint64),
        ("kept_count", ctypes.c_uint64),
        ("ejected_count", ctypes.c_uint64),
        ("size_anomaly_count", ctypes.c_uint64),
        ("grade_counts", ctypes.c_uint64 * 8),
    ]


@dataclass(frozen=True, slots=True)
class NativeEjectCommand:
    """Typed Python representation of one C tg_eject_command_t."""

    action: DecisionAction
    eject_valve_open: bool
    reason: RejectionReason
    predicted_grade_id: int
    predicted_grade_code: str
    predicted_color_label: str
    channel_id: int
    nozzle_id: int
    trigger_encoder_step: int
    raw_slices_seen: int
    valid_slices: int
    size_anomaly: bool
    truncated_transit: bool
    transit_len: float
    confidence: float
    ripeness_pct: float | None
    ripeness_color_stage: str | None
    class_probs: dict[int, float]


def _command_to_python(cmd: CTgEjectCommand, batch_mode: BatchMode) -> NativeEjectCommand:
    grade_id = int(cmd.predicted_grade_id)
    grade_spec = GRADE_BY_ID[grade_id]
    ripeness_val: float | None = (
        None
        if batch_mode is BatchMode.CHERRY or cmd.ripeness_pct < 0.0
        else float(cmd.ripeness_pct)
    )
    stage = describe_ripeness_color(ripeness_val, batch_mode)
    if batch_mode is BatchMode.STANDARD:
        probs = {gid: float(cmd.class_probs[gid]) for gid in range(5)}
    else:
        probs = {5 + idx: float(cmd.class_probs[idx]) for idx in range(3)}

    return NativeEjectCommand(
        action=DecisionAction.KEEP if cmd.action == 0 else DecisionAction.EJECT,
        eject_valve_open=bool(cmd.eject_valve_open),
        reason=_REASON_BY_PLC_CODE[int(cmd.reason)],
        predicted_grade_id=grade_id,
        predicted_grade_code=grade_spec.code,
        predicted_color_label=grade_spec.color_label,
        channel_id=int(cmd.channel_id),
        nozzle_id=int(cmd.nozzle_id),
        trigger_encoder_step=int(cmd.trigger_encoder_step),
        raw_slices_seen=int(cmd.raw_slices_seen),
        valid_slices=int(cmd.valid_slices),
        size_anomaly=bool(cmd.size_anomaly),
        truncated_transit=bool(cmd.truncated_transit),
        transit_len=float(cmd.transit_len),
        confidence=float(cmd.confidence),
        ripeness_pct=ripeness_val,
        ripeness_color_stage=stage,
        class_probs=probs,
    )


@dataclass(frozen=True, slots=True)
class CompilerToolchain:
    """Discovered native C/C++ compiler toolchain."""

    kind: Literal["msvc", "gcc", "clang"]
    executable_or_vcvars: Path


def find_native_compiler() -> CompilerToolchain:
    """Discover MSVC (Windows) or GCC/Clang toolchain available in the environment."""
    if sys.platform == "win32":
        vcvars_candidates = [
            Path(
                r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
                r"\VC\Auxiliary\Build\vcvars64.bat"
            ),
            Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools"
                r"\VC\Auxiliary\Build\vcvars64.bat"
            ),
            Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\Community"
                r"\VC\Auxiliary\Build\vcvars64.bat"
            ),
            Path(
                r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
                r"\VC\Auxiliary\Build\vcvars64.bat"
            ),
        ]
        for candidate in vcvars_candidates:
            if candidate.exists():
                return CompilerToolchain(kind="msvc", executable_or_vcvars=candidate)
        for root in (
            Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
            Path(r"C:\Program Files\Microsoft Visual Studio"),
        ):
            if root.exists():
                matches = sorted(root.rglob("vcvars64.bat"))
                if matches:
                    return CompilerToolchain(kind="msvc", executable_or_vcvars=matches[0])

    for cc_name in ("gcc", "clang"):
        found = shutil.which(cc_name)
        if found is not None:
            kind: Literal["gcc", "clang"] = "gcc" if cc_name == "gcc" else "clang"
            return CompilerToolchain(kind=kind, executable_or_vcvars=Path(found))

    raise FileNotFoundError(
        "No native C/C++ compiler found (checked MSVC vcvars64.bat, gcc, clang)."
    )


def _run_msvc_command(vcvars: Path, cl_args: list[str], cwd: Path) -> None:
    quoted_args = " ".join(f'"{a}"' if " " in a else a for a in cl_args)
    bat_path = cwd / "_msvc_build.bat"
    bat_path.write_text(
        f'@echo off\r\ncall "{vcvars}" >nul\r\n'
        f'if errorlevel 1 exit /b %errorlevel%\r\n'
        f"cl.exe {quoted_args}\r\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        ["cmd.exe", "/c", str(bat_path)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"MSVC compilation failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
        )


def _run_unix_compiler(args: list[str], cwd: Path) -> None:
    res = subprocess.run(args, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Compiler failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
        )


def compile_plc_shared_library(
    plc_dir: Path,
    output_dir: Path,
    *,
    language: Literal["c", "cpp17"] = "c",
) -> Path:
    """Compile plc/src/tomato_plc.c + tomato_model_weights.c into a shared library."""
    output_dir.mkdir(parents=True, exist_ok=True)
    toolchain = find_native_compiler()

    inc_dir = plc_dir / "include"
    src_plc = plc_dir / "src" / "tomato_plc.c"
    src_weights = plc_dir / "src" / "tomato_model_weights.c"
    if not src_plc.exists() or not src_weights.exists():
        raise FileNotFoundError(f"Missing PLC C sources under {plc_dir}")

    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    stem = "tomato_plc_cpp" if language == "cpp17" else "tomato_plc"
    lib_path = output_dir / f"{stem}{ext}"

    if toolchain.kind == "msvc":
        lang_flags = ["/TC"] if language == "c" else ["/TP", "/std:c++17", "/Zc:__cplusplus"]
        implib = output_dir / f"{stem}.lib"
        obj_dir = f"{output_dir}\\"
        cl_args = [
            "/nologo",
            "/O2",
            *lang_flags,
            "/W4",
            "/WX",
            "/DTG_BUILD_SHARED",
            f"/I{inc_dir}",
            f"/Fo{obj_dir}",
            str(src_plc),
            str(src_weights),
            "/LD",
            f"/Fe{lib_path}",
            "/link",
            f"/IMPLIB:{implib}",
        ]
        _run_msvc_command(toolchain.executable_or_vcvars, cl_args, output_dir)
    else:
        compiler = str(toolchain.executable_or_vcvars)
        if language == "cpp17":
            compiler = "g++" if toolchain.kind == "gcc" else "clang++"
            lang_flags = ["-std=c++17", "-fno-exceptions", "-fno-rtti"]
            src_args = ["-x", "c++", str(src_plc), str(src_weights), "-x", "none"]
        else:
            lang_flags = ["-std=c99"]
            src_args = [str(src_plc), str(src_weights)]
        args = [
            compiler,
            *lang_flags,
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-DTG_BUILD_SHARED",
            "-I",
            str(inc_dir),
            *src_args,
            "-o",
            str(lib_path),
            "-lm",
        ]
        _run_unix_compiler(args, output_dir)

    if not lib_path.exists():
        raise RuntimeError(f"Expected compiled shared library not found: {lib_path}")
    return lib_path


def compile_and_run_cpp17_wrapper_smoke_test(plc_dir: Path, output_dir: Path) -> None:
    """Compile and execute a C++17 -fno-exceptions -fno-rtti Function Block smoke test."""
    output_dir.mkdir(parents=True, exist_ok=True)
    toolchain = find_native_compiler()

    smoke_cpp = output_dir / "cpp17_fb_smoke.cpp"
    smoke_cpp.write_text(
        """#include "tomato_plc.hpp"
#include <cassert>

int main() {
    tomato_plc::SortingFunctionBlock fb;
    tg_sorting_recipe_t recipe{};
    if (tg_get_preset_recipe("retail_ready_red_orange", &recipe) != 0) return 1;
    if (!fb.init(recipe)) return 2;

    tg_sensor_slice_t s1{15u, 1u, 2u, 100u, 24u, 180u, 2u, 1u,
                         3600u, 2600u, 300u, 3800u, 180u, 4100u, 9600u, 60u, 0u};
    tg_sensor_slice_t s2{15u, 2u, 2u, 103u, 24u, 180u, 2u, 1u,
                         3700u, 2700u, 310u, 3900u, 190u, 4200u, 9700u, 55u, 0u};
    tg_eject_command_t cmds[2]{};
    if (fb.push_slice(s1, cmds) != 0u) return 3;
    if (fb.push_slice(s2, cmds) != 1u) return 4;
    if (fb.telemetry().valid_fruits != 1u) return 5;
    if (cmds[0].action != TG_ACTION_KEEP) return 6;

    // Switch to Cherry cultivar color selection without exceptions/RTTI
    auto cherry_dg = tomato_plc::SortingFunctionBlock::make_cherry_color_recipe(1u << 7);
    if (!fb.set_recipe(cherry_dg)) return 7;
    if (fb.active_recipe().use_ripeness_window != 0) return 8;
    return 0;
}
""",
        encoding="utf-8",
    )

    inc_dir = plc_dir / "include"
    src_plc = plc_dir / "src" / "tomato_plc.c"
    src_weights = plc_dir / "src" / "tomato_model_weights.c"
    exe_name = "cpp17_fb_smoke.exe" if sys.platform == "win32" else "cpp17_fb_smoke"
    exe_path = output_dir / exe_name

    if toolchain.kind == "msvc":
        cl_args = [
            "/nologo",
            "/O2",
            "/TP",
            "/std:c++17",
            "/Zc:__cplusplus",
            "/GR-",
            "/EHs-c-",
            "/W4",
            "/WX",
            f"/I{inc_dir}",
            f"/Fo{output_dir}\\",
            str(smoke_cpp),
            str(src_plc),
            str(src_weights),
            f"/Fe{exe_path}",
        ]
        _run_msvc_command(toolchain.executable_or_vcvars, cl_args, output_dir)
    else:
        compiler = "g++" if toolchain.kind == "gcc" else "clang++"
        _run_unix_compiler(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-fno-exceptions",
                "-fno-rtti",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(inc_dir),
                str(smoke_cpp),
                "-x",
                "c++",
                str(src_plc),
                str(src_weights),
                "-x",
                "none",
                "-o",
                str(exe_path),
                "-lm",
            ],
            output_dir,
        )

    run_res = subprocess.run([str(exe_path)], capture_output=True, text=True)
    if run_res.returncode != 0:
        raise RuntimeError(
            f"C++17 smoke test failed (rc={run_res.returncode}): "
            f"{run_res.stdout}\n{run_res.stderr}"
        )


class NativePlcEngineSession:
    """Stateful native C/C++ tg_engine_t streaming session."""

    def __init__(self, runtime: NativePlcRuntime, recipe: SortingRecipe) -> None:
        self._runtime = runtime
        self._active_recipe = recipe
        engine_bytes = runtime.memory_profile()["engine_bytes"]
        self._buffer = ctypes.create_string_buffer(engine_bytes)
        self._engine_ptr = ctypes.cast(self._buffer, ctypes.c_void_p)
        c_recipe = CTgSortingRecipe.from_recipe(recipe)
        rc = int(runtime._lib.tg_engine_init(self._engine_ptr, ctypes.byref(c_recipe)))
        if rc != 0:
            raise ValueError(f"tg_engine_init rejected recipe {recipe.recipe_id!r}")

    def set_recipe(self, recipe: SortingRecipe) -> None:
        """Hot-swap active buyer recipe on the running PLC engine."""
        c_recipe = CTgSortingRecipe.from_recipe(recipe)
        rc = int(self._runtime._lib.tg_engine_set_recipe(self._engine_ptr, ctypes.byref(c_recipe)))
        if rc != 0:
            raise ValueError(f"tg_engine_set_recipe rejected recipe {recipe.recipe_id!r}")
        self._active_recipe = recipe

    def reset_lanes(self) -> None:
        """Reset per-lane accumulators while preserving telemetry counters."""
        self._runtime._lib.tg_engine_reset_lanes(self._engine_ptr)

    def push_slice(self, raw_slice: RawSensorSlice) -> list[NativeEjectCommand]:
        """Push one raw 17-column slice into the C/C++ engine and return emitted commands."""
        c_slice = CTgSensorSlice.from_raw_slice(raw_slice)
        out_arr = (CTgEjectCommand * 2)()
        n_emitted = int(
            self._runtime._lib.tg_engine_push_slice(
                self._engine_ptr, ctypes.byref(c_slice), out_arr
            )
        )
        return [
            _command_to_python(out_arr[i], self._active_recipe.batch_mode)
            for i in range(n_emitted)
        ]

    def flush_all(self) -> list[NativeEjectCommand]:
        """Flush any active incomplete lanes at end-of-stream."""
        out_arr = (CTgEjectCommand * 32)()
        n_emitted = int(self._runtime._lib.tg_engine_flush_all(self._engine_ptr, out_arr, 32))
        return [
            _command_to_python(out_arr[i], self._active_recipe.batch_mode)
            for i in range(n_emitted)
        ]

    def telemetry(self) -> dict[str, Any]:
        """Query live telemetry counters from tg_engine_t."""
        tel = CTgTelemetry()
        self._runtime._lib.tg_engine_get_telemetry(self._engine_ptr, ctypes.byref(tel))
        return {
            "total_slices": int(tel.total_slices),
            "total_transits": int(tel.total_transits),
            "discarded_belt_transits": int(tel.discarded_belt_transits),
            "valid_fruits": int(tel.valid_fruits),
            "kept_count": int(tel.kept_count),
            "ejected_count": int(tel.ejected_count),
            "size_anomaly_count": int(tel.size_anomaly_count),
            "grade_counts": {gid: int(tel.grade_counts[gid]) for gid in range(8)},
        }


class NativePlcRuntime:
    """Typed ctypes wrapper around the compiled C99/C++17 tomato_plc shared library."""

    def __init__(self, library_path: Path) -> None:
        self.library_path = library_path
        self._closed = False
        self._lib = ctypes.CDLL(str(library_path))
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.tg_get_preset_recipe.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(CTgSortingRecipe),
        ]
        lib.tg_get_preset_recipe.restype = ctypes.c_int32

        lib.tg_validate_recipe.argtypes = [ctypes.POINTER(CTgSortingRecipe)]
        lib.tg_validate_recipe.restype = ctypes.c_int32

        lib.tg_check_batch_size_consistency.argtypes = [
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.tg_check_batch_size_consistency.restype = ctypes.c_int32

        lib.tg_predict_standard.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tg_predict_standard.restype = None

        lib.tg_predict_cherry.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tg_predict_cherry.restype = None

        lib.tg_evaluate_decision.argtypes = [
            ctypes.POINTER(CTgSortingRecipe),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.POINTER(CTgEjectCommand),
        ]
        lib.tg_evaluate_decision.restype = None

        lib.tg_engine_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(CTgSortingRecipe)]
        lib.tg_engine_init.restype = ctypes.c_int32

        lib.tg_engine_reset_lanes.argtypes = [ctypes.c_void_p]
        lib.tg_engine_reset_lanes.restype = None

        lib.tg_engine_set_recipe.argtypes = [ctypes.c_void_p, ctypes.POINTER(CTgSortingRecipe)]
        lib.tg_engine_set_recipe.restype = ctypes.c_int32

        lib.tg_engine_push_slice.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTgSensorSlice),
            ctypes.POINTER(CTgEjectCommand),
        ]
        lib.tg_engine_push_slice.restype = ctypes.c_uint32

        lib.tg_engine_flush_all.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTgEjectCommand),
            ctypes.c_uint32,
        ]
        lib.tg_engine_flush_all.restype = ctypes.c_uint32

        lib.tg_engine_get_telemetry.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTgTelemetry),
        ]
        lib.tg_engine_get_telemetry.restype = None

        lib.tg_run_batch_benchmark.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.tg_run_batch_benchmark.restype = ctypes.c_uint32

        lib.tg_sizeof_engine.argtypes = []
        lib.tg_sizeof_engine.restype = ctypes.c_uint32
        lib.tg_sizeof_lane_state.argtypes = []
        lib.tg_sizeof_lane_state.restype = ctypes.c_uint32
        lib.tg_sizeof_tree_node.argtypes = []
        lib.tg_sizeof_tree_node.restype = ctypes.c_uint32

    def close(self) -> None:
        """Unload native shared library handle (essential on Windows before temp cleanup)."""
        if self._closed:
            return
        self._closed = True
        if sys.platform == "win32":
            import _ctypes

            _ctypes.FreeLibrary(self._lib._handle)

    def __enter__(self) -> NativePlcRuntime:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def memory_profile(self) -> dict[str, int]:
        """Return exact C sizeof() memory profile in bytes."""
        return {
            "engine_bytes": int(self._lib.tg_sizeof_engine()),
            "lane_state_bytes": int(self._lib.tg_sizeof_lane_state()),
            "tree_node_bytes": int(self._lib.tg_sizeof_tree_node()),
        }

    def predict_proba(
        self,
        batch_mode: BatchMode,
        model_features: Sequence[float],
    ) -> dict[int, float]:
        """Run compiled native forest inference on an 18-element FP32 feature vector."""
        if len(model_features) != 18:
            raise ValueError(f"Expected 18 model features, got {len(model_features)}")
        in_arr = (ctypes.c_float * 18)(*(float(v) for v in model_features))
        if batch_mode is BatchMode.STANDARD:
            out_arr = (ctypes.c_float * 5)()
            self._lib.tg_predict_standard(in_arr, out_arr)
            return {gid: float(out_arr[gid]) for gid in range(5)}
        out_arr_c = (ctypes.c_float * 3)()
        self._lib.tg_predict_cherry(in_arr, out_arr_c)
        return {5 + idx: float(out_arr_c[idx]) for idx in range(3)}

    def evaluate_decision(
        self,
        recipe: SortingRecipe,
        class_probs: Mapping[int, float],
        transit_len: float,
        valid_slices: int,
    ) -> SortingDecision:
        """Evaluate a SortingRecipe decision inside compiled C code."""
        c_recipe = CTgSortingRecipe.from_recipe(recipe)
        c_probs: Any = (
            (ctypes.c_float * 5)(*(float(class_probs[gid]) for gid in range(5)))
            if recipe.batch_mode is BatchMode.STANDARD
            else (ctypes.c_float * 3)(*(float(class_probs[5 + idx]) for idx in range(3)))
        )

        c_cmd = CTgEjectCommand()
        self._lib.tg_evaluate_decision(
            ctypes.byref(c_recipe),
            c_probs,
            ctypes.c_float(transit_len),
            ctypes.c_uint32(max(0, valid_slices)),
            ctypes.byref(c_cmd),
        )
        py_cmd = _command_to_python(c_cmd, recipe.batch_mode)
        return SortingDecision(
            action=py_cmd.action,
            reason=py_cmd.reason,
            predicted_grade_id=py_cmd.predicted_grade_id,
            predicted_grade_code=py_cmd.predicted_grade_code,
            predicted_color_label=py_cmd.predicted_color_label,
            ripeness_pct=py_cmd.ripeness_pct,
            ripeness_color_stage=py_cmd.ripeness_color_stage,
            confidence=py_cmd.confidence,
            size_anomaly=py_cmd.size_anomaly,
        )

    def create_engine(self, recipe: SortingRecipe) -> NativePlcEngineSession:
        """Instantiate an isolated native tg_engine_t streaming session."""
        return NativePlcEngineSession(self, recipe)

    def benchmark_inference_us(
        self,
        batch_mode: BatchMode,
        model_features: Sequence[float],
        *,
        iterations: int = 20000,
    ) -> float:
        """Measure pure native C/C++ inference latency per fruit in microseconds."""
        if len(model_features) != 18:
            raise ValueError(f"Expected 18 model features, got {len(model_features)}")
        in_arr = (ctypes.c_float * 18)(*(float(v) for v in model_features))
        checksum = ctypes.c_int32(0)

        # Warmup
        self._lib.tg_run_batch_benchmark(
            batch_mode.plc_code, in_arr, 200, ctypes.byref(checksum)
        )
        t0 = time.perf_counter()
        self._lib.tg_run_batch_benchmark(
            batch_mode.plc_code, in_arr, iterations, ctypes.byref(checksum)
        )
        elapsed_s = time.perf_counter() - t0
        return (elapsed_s * 1_000_000.0) / float(iterations)
