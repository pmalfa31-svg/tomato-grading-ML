"""Native C99 & C++17 PLC SDK compilation, memory, and 2,647-slice parity tests."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tomato_grading.codegen import export_plc_models, flatten_estimator_preorder
from tomato_grading.dataset import build_feature_dataset
from tomato_grading.domain import BatchMode
from tomato_grading.modeling import (
    TrainedBatchModel,
    estimate_plc_rom_bytes,
    load_trained_model,
    train_batch_model,
)
from tomato_grading.plc_bridge import (
    NativePlcRuntime,
    compile_and_run_cpp17_wrapper_smoke_test,
    compile_plc_shared_library,
)
from tomato_grading.recipes import (
    BUYER_PRESETS,
    SortingRecipe,
    evaluate_sorting_decision,
    get_buyer_preset,
)
from tomato_grading.schema import load_campaigns_manifest, resolve_repo_root
from tomato_grading.streaming import MultiLaneStreamProcessor, RawSensorSlice


@pytest.fixture(scope="module")
def plc_dir_and_models(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[BatchMode, TrainedBatchModel]]:
    root = resolve_repo_root()
    models_dir = root / "models"
    std_path = models_dir / "model_standard.joblib"
    chr_path = models_dir / "model_cherry.joblib"
    if std_path.exists() and chr_path.exists():
        std_model = load_trained_model(BatchMode.STANDARD, models_dir)
        chr_model = load_trained_model(BatchMode.CHERRY, models_dir)
    else:
        df, _ = build_feature_dataset(root)
        std_model = train_batch_model(df, BatchMode.STANDARD)
        chr_model = train_batch_model(df, BatchMode.CHERRY)

    plc_copy = tmp_path_factory.mktemp("plc_sdk")
    (plc_copy / "include").mkdir(parents=True, exist_ok=True)
    (plc_copy / "src").mkdir(parents=True, exist_ok=True)
    for hdr in ("tomato_plc.h", "tomato_plc.hpp"):
        (plc_copy / "include" / hdr).write_text(
            (root / "plc" / "include" / hdr).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    (plc_copy / "src" / "tomato_plc.c").write_text(
        (root / "plc" / "src" / "tomato_plc.c").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    export_plc_models(std_model, chr_model, plc_copy)
    return plc_copy, {BatchMode.STANDARD: std_model, BatchMode.CHERRY: chr_model}


def test_plc_compiles_strictly_as_c_and_cpp17_and_checks_memory_layout(
    plc_dir_and_models: tuple[Path, dict[BatchMode, TrainedBatchModel]],
    tmp_path: Path,
) -> None:
    plc_dir, _ = plc_dir_and_models
    c_lib = compile_plc_shared_library(plc_dir, tmp_path / "c_build", language="c")
    cpp_lib = compile_plc_shared_library(plc_dir, tmp_path / "cpp_build", language="cpp17")
    compile_and_run_cpp17_wrapper_smoke_test(plc_dir, tmp_path / "cpp17_smoke")

    with NativePlcRuntime(c_lib) as rt_c, NativePlcRuntime(cpp_lib) as rt_cpp:
        mem_c = rt_c.memory_profile()
        mem_cpp = rt_cpp.memory_profile()
        assert mem_c == mem_cpp
        assert mem_c["tree_node_bytes"] == 8
        assert mem_c["lane_state_bytes"] <= 512
        assert mem_c["engine_bytes"] <= 16384


def test_native_fp32_forest_matches_python_across_all_291_real_fruits(
    plc_dir_and_models: tuple[Path, dict[BatchMode, TrainedBatchModel]],
    tmp_path: Path,
) -> None:
    plc_dir, models_map = plc_dir_and_models
    c_lib = compile_plc_shared_library(plc_dir, tmp_path / "c_forest", language="c")
    df, _ = build_feature_dataset(resolve_repo_root())

    with NativePlcRuntime(c_lib) as rt:
        for batch_mode in (BatchMode.STANDARD, BatchMode.CHERRY):
            model = models_map[batch_mode]
            sub = df[df["batch_mode"] == batch_mode.value].reset_index(drop=True)
            for idx in range(len(sub)):
                row = sub.iloc[idx]
                vec = [float(row[col]) for col in model.feature_columns]
                py_probs = model.predict_single_proba(vec)
                c_probs = rt.predict_proba(batch_mode, vec)

                assert set(c_probs) == set(py_probs)
                for gid, p_py in py_probs.items():
                    assert c_probs[gid] == pytest.approx(p_py, abs=1e-6)
                py_best = max(sorted(py_probs), key=lambda g: py_probs[g])
                c_best = max(sorted(c_probs), key=lambda g: c_probs[g])
                assert c_best == py_best


def test_full_raw_slice_stream_parity_across_all_2647_slices_and_all_9_presets(
    plc_dir_and_models: tuple[Path, dict[BatchMode, TrainedBatchModel]],
    tmp_path: Path,
) -> None:
    plc_dir, models_map = plc_dir_and_models
    c_lib = compile_plc_shared_library(plc_dir, tmp_path / "c_stream", language="c")
    root = resolve_repo_root()
    manifest = load_campaigns_manifest(root / "data" / "schema" / "campaigns_manifest.json")

    file_slices: list[tuple[BatchMode, list[RawSensorSlice]]] = []
    for _, entry in manifest.all_files:
        slices: list[RawSensorSlice] = []
        with (root / entry.relative_path).open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter=";"):
                if row:
                    slices.append(RawSensorSlice.from_row(row))
        file_slices.append((entry.batch_mode, slices))

    total_decisions_checked = 0
    with NativePlcRuntime(c_lib) as rt:
        for recipe_id, recipe in BUYER_PRESETS.items():
            session = rt.create_engine(recipe)
            py_decisions = []
            c_commands = []

            for file_batch, slices in file_slices:
                if file_batch is not recipe.batch_mode:
                    continue
                model = models_map[file_batch]
                py_proc = MultiLaneStreamProcessor()
                session.reset_lanes()

                for raw_slice in slices:
                    for tr in py_proc.push_slice(raw_slice):
                        if tr.is_valid_fruit:
                            vec = [tr.features[c] for c in model.feature_columns]
                            probs = model.predict_single_proba(vec)
                            dec = evaluate_sorting_decision(
                                file_batch, probs, float(tr.transit_len), tr.valid_slices, recipe
                            )
                            py_decisions.append((tr, dec))
                    c_commands.extend(session.push_slice(raw_slice))

                for tr in py_proc.flush_all():
                    if tr.is_valid_fruit:
                        vec = [tr.features[c] for c in model.feature_columns]
                        probs = model.predict_single_proba(vec)
                        dec = evaluate_sorting_decision(
                            file_batch, probs, float(tr.transit_len), tr.valid_slices, recipe
                        )
                        py_decisions.append((tr, dec))
                c_commands.extend(session.flush_all())

            assert len(c_commands) == len(py_decisions), f"Count mismatch for {recipe_id}"
            for (tr, py_dec), c_cmd in zip(py_decisions, c_commands, strict=True):
                total_decisions_checked += 1
                assert c_cmd.action is py_dec.action
                assert c_cmd.reason is py_dec.reason
                assert c_cmd.predicted_grade_id == py_dec.predicted_grade_id
                assert c_cmd.size_anomaly == py_dec.size_anomaly
                assert c_cmd.channel_id == tr.channel_id
                assert c_cmd.nozzle_id == tr.nozzle_id
                assert c_cmd.trigger_encoder_step == tr.enc_eject_trigger
                if py_dec.ripeness_pct is None:
                    assert c_cmd.ripeness_pct is None
                else:
                    assert c_cmd.ripeness_pct == pytest.approx(py_dec.ripeness_pct, abs=1e-4)

    # 268 standard fruits * 4 presets + 23 cherry fruits * 5 presets = 1187 fruit decisions
    assert total_decisions_checked == (268 * 4 + 23 * 5)


def test_multilane_interleaving_and_live_recipe_hot_swap_in_native_plc(
    plc_dir_and_models: tuple[Path, dict[BatchMode, TrainedBatchModel]],
    tmp_path: Path,
) -> None:
    plc_dir, _ = plc_dir_and_models
    c_lib = compile_plc_shared_library(plc_dir, tmp_path / "c_hotswap", language="c")

    with NativePlcRuntime(c_lib) as rt:
        session = rt.create_engine(get_buyer_preset("cherry_red_only"))
        # Dark Green Specialty slices from real cherry cultivar (grade 7)
        s_dg_1 = RawSensorSlice(
            15, 1, 2, 100, 10, 150, 2, 1, 1024, 764, 191, 368, 139, 887, 7350, 525, 0
        )
        s_dg_2 = RawSensorSlice(
            15, 2, 2, 103, 10, 150, 2, 1, 1024, 764, 191, 368, 139, 887, 7350, 525, 0
        )
        # Yellow Cherry slices (grade 5) interleaved on lane 16
        s_yl_1 = RawSensorSlice(
            16, 1, 2, 200, 9, 250, 4, 1, 1056, 812, 398, 960, 164, 1195, 10272, 626, 0
        )
        s_yl_2 = RawSensorSlice(
            16, 2, 2, 203, 9, 250, 4, 1, 1056, 812, 398, 960, 164, 1195, 10272, 626, 0
        )

        assert session.push_slice(s_dg_1) == []
        assert session.push_slice(s_yl_1) == []
        out_dg = session.push_slice(s_dg_2)
        out_yl = session.push_slice(s_yl_2)
        assert len(out_dg) == 1 and out_dg[0].predicted_grade_id == 7
        assert out_dg[0].action.value == "eject"
        assert len(out_yl) == 1 and out_yl[0].predicted_grade_id == 5
        assert out_yl[0].action.value == "eject"

        # Hot-swap to Dark Green Specialty only -> grade 7 now KEEP, grade 5 still EJECT
        session.set_recipe(SortingRecipe.for_cherry_colors([7]))
        session.push_slice(s_dg_1)
        out_dg2 = session.push_slice(s_dg_2)
        assert out_dg2[0].action.value == "keep"
        assert out_dg2[0].ripeness_pct is None

        # Hot-swap to Standard >= 70%
        session.set_recipe(get_buyer_preset("retail_ready_red_orange").with_ripeness_window(70.0))
        s_red1 = RawSensorSlice(
            16, 1, 2, 300, 28, 380, 6, 1, 3750, 2700, 300, 3900, 190, 4300, 9800, 50, 0
        )
        s_red2 = RawSensorSlice(
            16, 2, 2, 303, 28, 380, 6, 1, 3750, 2700, 300, 3900, 190, 4300, 9800, 50, 0
        )
        session.push_slice(s_red1)
        out_red = session.push_slice(s_red2)
        assert out_red[0].predicted_grade_id == 4
        assert out_red[0].action.value == "keep"
        assert out_red[0].ripeness_pct is not None and out_red[0].ripeness_pct >= 70.0

        tel = session.telemetry()
        assert tel["total_slices"] == 8
        assert tel["valid_fruits"] == 4
        assert tel["kept_count"] == 2
        assert tel["ejected_count"] == 2


def test_estimate_plc_rom_bytes_matches_flattened_forest_exactly(
    plc_dir_and_models: tuple[Path, dict[BatchMode, TrainedBatchModel]],
) -> None:
    _, models = plc_dir_and_models
    for model in (models[BatchMode.STANDARD], models[BatchMode.CHERRY]):
        flat = flatten_estimator_preorder(model)
        est_bytes = estimate_plc_rom_bytes(model.estimator)
        assert est_bytes == flat.rom_bytes
        assert model.estimated_flash_kb == pytest.approx(float(flat.rom_bytes) / 1024.0)
