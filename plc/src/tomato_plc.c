#include "tomato_plc.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

static const float TG_STANDARD_ANCHORS[TG_STANDARD_NUM_CLASSES] = {
    0.0f, 25.0f, 50.0f, 75.0f, 100.0f
};

static uint32_t tg_grade_mask_for_batch(int32_t batch_mode) {
    return (batch_mode == TG_BATCH_STANDARD) ? 0x1Fu : 0xE0u;
}

static void tg_welford_update(tg_welford_t* stats, double value) {
    double delta;
    double delta2;
    stats->count += 1u;
    delta = value - stats->mean;
    stats->mean += delta / (double)stats->count;
    delta2 = value - stats->mean;
    stats->m2 += delta * delta2;
}

static double tg_welford_std(const tg_welford_t* stats) {
    double var;
    if (stats->count < 2u) {
        return 0.0;
    }
    var = stats->m2 / (double)(stats->count - 1u);
    return (var > 0.0) ? sqrt(var) : 0.0;
}

static void tg_lane_reset(tg_lane_state_t* lane, uint32_t channel_id) {
    memset(lane, 0, sizeof(*lane));
    lane->channel_id = channel_id;
    lane->peak_ir2 = -1;
}

static void tg_predict_forest(
    const tg_forest_model_t* model,
    const float* model_features,
    float* out_probs
) {
    uint16_t t;
    uint16_t c;
    float inv_trees;

    for (c = 0u; c < model->n_classes; ++c) {
        out_probs[c] = 0.0f;
    }

    for (t = 0u; t < model->n_trees; ++t) {
        uint32_t node_idx = (uint32_t)model->tree_roots[t];
        for (;;) {
            const tg_tree_node_t* node = &model->nodes[node_idx];
            if (node->feature_index < 0) {
                const float* leaf = &model->leaf_probs[
                    (uint32_t)node->right_or_leaf * (uint32_t)model->n_classes
                ];
                for (c = 0u; c < model->n_classes; ++c) {
                    out_probs[c] += leaf[c];
                }
                break;
            }
            if (model_features[node->feature_index] <= node->threshold) {
                node_idx += 1u;
            } else {
                node_idx = (uint32_t)node->right_or_leaf;
            }
        }
    }

    inv_trees = 1.0f / (float)model->n_trees;
    for (c = 0u; c < model->n_classes; ++c) {
        out_probs[c] *= inv_trees;
    }
}

TG_API int32_t tg_get_preset_recipe(const char* preset_id, tg_sorting_recipe_t* out_recipe) {
    if (preset_id == NULL || out_recipe == NULL) {
        return -1;
    }
    memset(out_recipe, 0, sizeof(*out_recipe));
    out_recipe->min_confidence = 0.0f;
    out_recipe->eject_on_size_anomaly = 1;
    out_recipe->standard_min_transit_len = TG_DEFAULT_STANDARD_MIN_TRANSIT_LEN;
    out_recipe->cherry_max_transit_len = TG_DEFAULT_CHERRY_MAX_TRANSIT_LEN;

    if (strcmp(preset_id, "canning_sauce_red") == 0) {
        out_recipe->batch_mode = TG_BATCH_STANDARD;
        out_recipe->use_ripeness_window = 1;
        out_recipe->min_ripeness_pct = 90.0f;
        out_recipe->max_ripeness_pct = 100.0f;
        out_recipe->allowed_grades_mask = (1u << 3) | (1u << 4);
        return 0;
    }
    if (strcmp(preset_id, "retail_ready_red_orange") == 0) {
        out_recipe->batch_mode = TG_BATCH_STANDARD;
        out_recipe->use_ripeness_window = 1;
        out_recipe->min_ripeness_pct = 70.0f;
        out_recipe->max_ripeness_pct = 100.0f;
        out_recipe->allowed_grades_mask = (1u << 2) | (1u << 3) | (1u << 4);
        return 0;
    }
    if (strcmp(preset_id, "standard_commercial") == 0) {
        out_recipe->batch_mode = TG_BATCH_STANDARD;
        out_recipe->use_ripeness_window = 1;
        out_recipe->min_ripeness_pct = 40.0f;
        out_recipe->max_ripeness_pct = 100.0f;
        out_recipe->allowed_grades_mask = (1u << 2) | (1u << 3) | (1u << 4);
        return 0;
    }
    if (strcmp(preset_id, "export_long_shelf_life") == 0) {
        out_recipe->batch_mode = TG_BATCH_STANDARD;
        out_recipe->use_ripeness_window = 1;
        out_recipe->min_ripeness_pct = 40.0f;
        out_recipe->max_ripeness_pct = 85.0f;
        out_recipe->allowed_grades_mask = (1u << 2) | (1u << 3);
        return 0;
    }
    if (strcmp(preset_id, "cherry_red_only") == 0) {
        out_recipe->batch_mode = TG_BATCH_CHERRY;
        out_recipe->use_ripeness_window = 0;
        out_recipe->min_ripeness_pct = -1.0f;
        out_recipe->max_ripeness_pct = -1.0f;
        out_recipe->allowed_grades_mask = (1u << 6);
        return 0;
    }
    if (strcmp(preset_id, "cherry_yellow_only") == 0) {
        out_recipe->batch_mode = TG_BATCH_CHERRY;
        out_recipe->use_ripeness_window = 0;
        out_recipe->min_ripeness_pct = -1.0f;
        out_recipe->max_ripeness_pct = -1.0f;
        out_recipe->allowed_grades_mask = (1u << 5);
        return 0;
    }
    if (strcmp(preset_id, "cherry_dark_green_specialty") == 0) {
        out_recipe->batch_mode = TG_BATCH_CHERRY;
        out_recipe->use_ripeness_window = 0;
        out_recipe->min_ripeness_pct = -1.0f;
        out_recipe->max_ripeness_pct = -1.0f;
        out_recipe->allowed_grades_mask = (1u << 7);
        return 0;
    }
    if (strcmp(preset_id, "cherry_red_yellow_mix") == 0) {
        out_recipe->batch_mode = TG_BATCH_CHERRY;
        out_recipe->use_ripeness_window = 0;
        out_recipe->min_ripeness_pct = -1.0f;
        out_recipe->max_ripeness_pct = -1.0f;
        out_recipe->allowed_grades_mask = (1u << 5) | (1u << 6);
        return 0;
    }
    if (strcmp(preset_id, "cherry_gourmet_trio") == 0) {
        out_recipe->batch_mode = TG_BATCH_CHERRY;
        out_recipe->use_ripeness_window = 0;
        out_recipe->min_ripeness_pct = -1.0f;
        out_recipe->max_ripeness_pct = -1.0f;
        out_recipe->allowed_grades_mask = (1u << 5) | (1u << 6) | (1u << 7);
        return 0;
    }
    return -1;
}

TG_API int32_t tg_validate_recipe(const tg_sorting_recipe_t* recipe) {
    uint32_t batch_mask;
    if (recipe == NULL) {
        return -1;
    }
    if (recipe->batch_mode != TG_BATCH_STANDARD && recipe->batch_mode != TG_BATCH_CHERRY) {
        return -1;
    }
    if (recipe->min_confidence < 0.0f || recipe->min_confidence > 1.0f) {
        return -1;
    }
    if (recipe->standard_min_transit_len < 0.0f || recipe->cherry_max_transit_len < 0.0f) {
        return -1;
    }
    batch_mask = tg_grade_mask_for_batch(recipe->batch_mode);
    if ((recipe->allowed_grades_mask & batch_mask) == 0u) {
        return -1;
    }
    if (recipe->batch_mode == TG_BATCH_STANDARD) {
        if (recipe->use_ripeness_window == 0) {
            return -1;
        }
        if (recipe->min_ripeness_pct < 0.0f ||
            recipe->max_ripeness_pct > 100.0f ||
            recipe->min_ripeness_pct > recipe->max_ripeness_pct) {
            return -1;
        }
    } else {
        if (recipe->use_ripeness_window != 0) {
            return -1;
        }
    }
    return 0;
}

TG_API int32_t tg_check_batch_size_consistency(
    int32_t batch_mode,
    float transit_len,
    float standard_min_len,
    float cherry_max_len
) {
    if (batch_mode == TG_BATCH_STANDARD) {
        return (transit_len > standard_min_len) ? 1 : 0;
    }
    return (transit_len <= cherry_max_len) ? 1 : 0;
}

TG_API void tg_predict_standard(const float* model_features, float* out_probs_5) {
    tg_predict_forest(&TG_MODEL_STANDARD, model_features, out_probs_5);
}

TG_API void tg_predict_cherry(const float* model_features, float* out_probs_3) {
    tg_predict_forest(&TG_MODEL_CHERRY, model_features, out_probs_3);
}

TG_API void tg_evaluate_decision(
    const tg_sorting_recipe_t* recipe,
    const float* class_probs,
    float transit_len,
    uint32_t valid_slices,
    tg_eject_command_t* out_cmd
) {
    const tg_forest_model_t* model;
    uint16_t k;
    uint16_t best_idx = 0u;
    double total_prob = 0.0;
    double best_prob = -1.0;
    double weighted_ripeness = 0.0;
    float confidence;
    float ripeness_pct = -1.0f;
    int32_t best_grade_id;
    int32_t size_anomaly;

    if (recipe == NULL || class_probs == NULL || out_cmd == NULL) {
        return;
    }

    model = (recipe->batch_mode == TG_BATCH_STANDARD) ? &TG_MODEL_STANDARD : &TG_MODEL_CHERRY;
    for (k = 0u; k < model->n_classes; ++k) {
        double p = (class_probs[k] > 0.0f) ? (double)class_probs[k] : 0.0;
        total_prob += p;
    }
    if (total_prob <= 0.0) {
        total_prob = 1.0;
    }

    for (k = 0u; k < TG_STANDARD_NUM_CLASSES; ++k) {
        out_cmd->class_probs[k] = 0.0f;
    }
    for (k = 0u; k < model->n_classes; ++k) {
        double norm_p = ((class_probs[k] > 0.0f) ? (double)class_probs[k] : 0.0) / total_prob;
        out_cmd->class_probs[k] = (float)norm_p;
        if (norm_p > best_prob) {
            best_prob = norm_p;
            best_idx = k;
        }
        if (recipe->batch_mode == TG_BATCH_STANDARD) {
            weighted_ripeness += norm_p * (double)TG_STANDARD_ANCHORS[k];
        }
    }

    confidence = (float)best_prob;
    best_grade_id = model->class_ids[best_idx];
    if (recipe->batch_mode == TG_BATCH_STANDARD) {
        if (weighted_ripeness < 0.0) {
            weighted_ripeness = 0.0;
        } else if (weighted_ripeness > 100.0) {
            weighted_ripeness = 100.0;
        }
        ripeness_pct = (float)weighted_ripeness;
    }

    size_anomaly = tg_check_batch_size_consistency(
        recipe->batch_mode,
        transit_len,
        recipe->standard_min_transit_len,
        recipe->cherry_max_transit_len
    ) ? 0 : 1;

    out_cmd->predicted_grade_id = best_grade_id;
    out_cmd->valid_slices = valid_slices;
    out_cmd->transit_len = transit_len;
    out_cmd->confidence = confidence;
    out_cmd->ripeness_pct = ripeness_pct;
    out_cmd->size_anomaly = size_anomaly;

    if (valid_slices == 0u || transit_len <= 0.0f) {
        out_cmd->action = TG_ACTION_EJECT;
        out_cmd->eject_valve_open = 1;
        out_cmd->reason = TG_REASON_INVALID_SCAN;
        return;
    }
    if (size_anomaly != 0 && recipe->eject_on_size_anomaly != 0) {
        out_cmd->action = TG_ACTION_EJECT;
        out_cmd->eject_valve_open = 1;
        out_cmd->reason = TG_REASON_BATCH_SIZE_ANOMALY;
        return;
    }
    if (confidence < recipe->min_confidence) {
        out_cmd->action = TG_ACTION_EJECT;
        out_cmd->eject_valve_open = 1;
        out_cmd->reason = TG_REASON_LOW_CONFIDENCE;
        return;
    }
    if ((recipe->allowed_grades_mask & (1u << (uint32_t)best_grade_id)) == 0u) {
        out_cmd->action = TG_ACTION_EJECT;
        out_cmd->eject_valve_open = 1;
        out_cmd->reason = TG_REASON_GRADE_EXCLUDED;
        return;
    }
    if (recipe->batch_mode == TG_BATCH_STANDARD && recipe->use_ripeness_window != 0) {
        if (ripeness_pct < recipe->min_ripeness_pct) {
            out_cmd->action = TG_ACTION_EJECT;
            out_cmd->eject_valve_open = 1;
            out_cmd->reason = TG_REASON_BELOW_MIN_RIPENESS;
            return;
        }
        if (ripeness_pct > recipe->max_ripeness_pct) {
            out_cmd->action = TG_ACTION_EJECT;
            out_cmd->eject_valve_open = 1;
            out_cmd->reason = TG_REASON_ABOVE_MAX_RIPENESS;
            return;
        }
    }

    out_cmd->action = TG_ACTION_KEEP;
    out_cmd->eject_valve_open = 0;
    out_cmd->reason = TG_REASON_NONE;
}

static void tg_extract_all_features(const tg_lane_state_t* lane, double* out_all_33) {
    double total_f = (double)((lane->total_frames > 0u) ? lane->total_frames : 1u);
    out_all_33[0] = (double)lane->transit_len;
    out_all_33[1] = (double)lane->valid_slices;
    out_all_33[2] = (double)lane->valid_slices / total_f;

    out_all_33[3] = lane->ir1.mean;
    out_all_33[4] = lane->ir2.mean;
    out_all_33[5] = lane->green.mean;
    out_all_33[6] = lane->red.mean;
    out_all_33[7] = lane->blue.mean;
    out_all_33[8] = lane->ir3.mean;
    out_all_33[9] = lane->sat.mean;
    out_all_33[10] = lane->hue.mean;

    out_all_33[11] = tg_welford_std(&lane->ir1);
    out_all_33[12] = tg_welford_std(&lane->ir2);
    out_all_33[13] = tg_welford_std(&lane->green);
    out_all_33[14] = tg_welford_std(&lane->red);
    out_all_33[15] = tg_welford_std(&lane->blue);
    out_all_33[16] = tg_welford_std(&lane->ir3);
    out_all_33[17] = tg_welford_std(&lane->sat);
    out_all_33[18] = tg_welford_std(&lane->hue);

    out_all_33[19] = lane->red.mean / (lane->green.mean + TG_EPSILON);
    out_all_33[20] = lane->ir1.mean / (lane->ir2.mean + TG_EPSILON);
    out_all_33[21] = lane->ir3.mean / (lane->ir2.mean + TG_EPSILON);

    out_all_33[22] = lane->r_chrom.mean;
    out_all_33[23] = tg_welford_std(&lane->r_chrom);
    out_all_33[24] = lane->g_chrom.mean;
    out_all_33[25] = tg_welford_std(&lane->g_chrom);
    out_all_33[26] = lane->rg_ndvi.mean;
    out_all_33[27] = tg_welford_std(&lane->rg_ndvi);
    out_all_33[28] = lane->nir_vis_ndvi.mean;
    out_all_33[29] = tg_welford_std(&lane->nir_vis_ndvi);

    out_all_33[30] = lane->peak_hue;
    out_all_33[31] = lane->peak_rg_ndvi;
    out_all_33[32] = lane->peak_ir3_ir2_ratio;
}

static int32_t tg_finalize_lane(
    tg_engine_t* engine,
    tg_lane_state_t* lane,
    int32_t truncated,
    tg_eject_command_t* out_cmd
) {
    double all_features[TG_NUM_ALL_FEATURES];
    float model_features[TG_NUM_MODEL_FEATURES];
    float class_probs[TG_STANDARD_NUM_CLASSES];
    uint16_t k;

    engine->telemetry.total_transits += 1u;
    if (lane->valid_slices == 0u) {
        engine->telemetry.discarded_belt_transits += 1u;
        tg_lane_reset(lane, lane->channel_id);
        return 0;
    }

    tg_extract_all_features(lane, all_features);
    for (k = 0u; k < TG_NUM_MODEL_FEATURES; ++k) {
        model_features[k] = (float)all_features[TG_MODEL_FEATURE_INDICES[k]];
    }

    if (engine->active_recipe.batch_mode == TG_BATCH_STANDARD) {
        tg_predict_standard(model_features, class_probs);
    } else {
        tg_predict_cherry(model_features, class_probs);
    }

    memset(out_cmd, 0, sizeof(*out_cmd));
    tg_evaluate_decision(
        &engine->active_recipe,
        class_probs,
        (float)lane->transit_len,
        lane->valid_slices,
        out_cmd
    );
    out_cmd->channel_id = (int32_t)lane->channel_id;
    out_cmd->nozzle_id = (int32_t)lane->nozzle_id;
    out_cmd->trigger_encoder_step = lane->enc_eject_trigger;
    out_cmd->raw_slices_seen = lane->raw_slices_seen;
    out_cmd->truncated_transit = truncated;

    engine->telemetry.valid_fruits += 1u;
    if (out_cmd->action == TG_ACTION_KEEP) {
        engine->telemetry.kept_count += 1u;
    } else {
        engine->telemetry.ejected_count += 1u;
    }
    if (out_cmd->size_anomaly != 0) {
        engine->telemetry.size_anomaly_count += 1u;
    }
    if (out_cmd->predicted_grade_id >= 0 && out_cmd->predicted_grade_id < (int32_t)TG_NUM_GRADES) {
        engine->telemetry.grade_counts[out_cmd->predicted_grade_id] += 1u;
    }

    tg_lane_reset(lane, lane->channel_id);
    return 1;
}

static void tg_update_lane_with_slice(tg_lane_state_t* lane, const tg_sensor_slice_t* slice) {
    double ir1;
    double ir2;
    double green;
    double red;
    double blue;
    double ir3;
    double sat;
    double hue;
    double vis_sum;
    double r_chrom;
    double g_chrom;
    double rg_ndvi;
    double nir_vis_ndvi;

    if (lane->active == 0) {
        lane->active = 1;
        lane->channel_id = slice->channel_id;
        lane->nozzle_id = slice->nozzle_id;
        lane->total_frames = slice->total_frames;
        lane->enc_start = slice->enc_timestamp;
        lane->enc_eject_trigger = slice->enc_eject_trigger;
        lane->transit_len = slice->transit_len;
        lane->peak_ir2 = -1;
    } else if (slice->frame_id != lane->last_frame_id + 1u) {
        lane->non_monotonic_frame = 1;
    }

    lane->last_frame_id = slice->frame_id;
    lane->raw_slices_seen += 1u;
    lane->enc_end = slice->enc_timestamp;
    lane->status_flag_mask |= slice->status_flag;

    if (slice->validity_flag != 0u) {
        return;
    }

    lane->valid_slices += 1u;
    ir1 = (double)slice->ir1;
    ir2 = (double)slice->ir2;
    green = (double)slice->green;
    red = (double)slice->red;
    blue = (double)slice->blue;
    ir3 = (double)slice->ir3;
    sat = (double)slice->sat;
    hue = (double)slice->hue;

    tg_welford_update(&lane->ir1, ir1);
    tg_welford_update(&lane->ir2, ir2);
    tg_welford_update(&lane->green, green);
    tg_welford_update(&lane->red, red);
    tg_welford_update(&lane->blue, blue);
    tg_welford_update(&lane->ir3, ir3);
    tg_welford_update(&lane->sat, sat);
    tg_welford_update(&lane->hue, hue);

    vis_sum = red + green + blue + TG_EPSILON;
    r_chrom = red / vis_sum;
    g_chrom = green / vis_sum;
    rg_ndvi = (red - green) / (red + green + TG_EPSILON);
    nir_vis_ndvi = (ir1 - red) / (ir1 + red + TG_EPSILON);

    tg_welford_update(&lane->r_chrom, r_chrom);
    tg_welford_update(&lane->g_chrom, g_chrom);
    tg_welford_update(&lane->rg_ndvi, rg_ndvi);
    tg_welford_update(&lane->nir_vis_ndvi, nir_vis_ndvi);

    if ((int32_t)slice->ir2 > lane->peak_ir2) {
        lane->peak_ir2 = (int32_t)slice->ir2;
        lane->peak_hue = hue;
        lane->peak_rg_ndvi = rg_ndvi;
        lane->peak_ir3_ir2_ratio = ir3 / (ir2 + TG_EPSILON);
    }
}

TG_API int32_t tg_engine_init(
    tg_engine_t* engine,
    const tg_sorting_recipe_t* initial_recipe
) {
    uint32_t i;
    if (engine == NULL || tg_validate_recipe(initial_recipe) != 0) {
        return -1;
    }
    memset(engine, 0, sizeof(*engine));
    engine->active_recipe = *initial_recipe;
    for (i = 0u; i < TG_MAX_LANES; ++i) {
        tg_lane_reset(&engine->lanes[i], i);
    }
    return 0;
}

TG_API void tg_engine_reset_lanes(tg_engine_t* engine) {
    uint32_t i;
    if (engine == NULL) {
        return;
    }
    for (i = 0u; i < TG_MAX_LANES; ++i) {
        tg_lane_reset(&engine->lanes[i], i);
    }
}

TG_API int32_t tg_engine_set_recipe(
    tg_engine_t* engine,
    const tg_sorting_recipe_t* recipe
) {
    if (engine == NULL || tg_validate_recipe(recipe) != 0) {
        return -1;
    }
    engine->active_recipe = *recipe;
    return 0;
}

TG_API uint32_t tg_engine_push_slice(
    tg_engine_t* engine,
    const tg_sensor_slice_t* slice,
    tg_eject_command_t* out_commands_2
) {
    tg_lane_state_t* lane;
    uint32_t emitted = 0u;

    if (engine == NULL || slice == NULL || out_commands_2 == NULL) {
        return 0u;
    }
    if (slice->channel_id >= TG_MAX_LANES) {
        return 0u;
    }

    engine->telemetry.total_slices += 1u;
    lane = &engine->lanes[slice->channel_id];

    if (lane->active != 0 && slice->frame_id == 1u) {
        if (tg_finalize_lane(engine, lane, 1, &out_commands_2[emitted]) != 0) {
            emitted += 1u;
        }
    }

    tg_update_lane_with_slice(lane, slice);

    if (slice->frame_id >= slice->total_frames) {
        if (tg_finalize_lane(engine, lane, 0, &out_commands_2[emitted]) != 0) {
            emitted += 1u;
        }
    }
    return emitted;
}

TG_API uint32_t tg_engine_flush_all(
    tg_engine_t* engine,
    tg_eject_command_t* out_commands,
    uint32_t max_commands
) {
    uint32_t i;
    uint32_t emitted = 0u;
    if (engine == NULL || out_commands == NULL || max_commands == 0u) {
        return 0u;
    }
    for (i = 0u; i < TG_MAX_LANES && emitted < max_commands; ++i) {
        if (engine->lanes[i].active != 0) {
            if (tg_finalize_lane(engine, &engine->lanes[i], 1, &out_commands[emitted]) != 0) {
                emitted += 1u;
            }
        }
    }
    return emitted;
}

TG_API void tg_engine_get_telemetry(
    const tg_engine_t* engine,
    tg_telemetry_t* out_telemetry
) {
    if (engine != NULL && out_telemetry != NULL) {
        *out_telemetry = engine->telemetry;
    }
}

TG_API void tg_engine_get_recipe(
    const tg_engine_t* engine,
    tg_sorting_recipe_t* out_recipe
) {
    if (engine != NULL && out_recipe != NULL) {
        *out_recipe = engine->active_recipe;
    }
}

TG_API uint32_t tg_run_batch_benchmark(
    int32_t batch_mode,
    const float* model_features,
    uint32_t iterations,
    int32_t* out_checksum
) {
    uint32_t i;
    int32_t checksum = 0;
    float probs[TG_STANDARD_NUM_CLASSES];
    uint16_t n_classes =
        (batch_mode == TG_BATCH_STANDARD) ? TG_STANDARD_NUM_CLASSES : TG_CHERRY_NUM_CLASSES;

    if (model_features == NULL || iterations == 0u) {
        return 0u;
    }

    for (i = 0u; i < iterations; ++i) {
        uint16_t c;
        uint16_t best = 0u;
        if (batch_mode == TG_BATCH_STANDARD) {
            tg_predict_standard(model_features, probs);
        } else {
            tg_predict_cherry(model_features, probs);
        }
        for (c = 1u; c < n_classes; ++c) {
            if (probs[c] > probs[best]) {
                best = c;
            }
        }
        checksum ^= (int32_t)best;
    }

    if (out_checksum != NULL) {
        *out_checksum = checksum;
    }
    return iterations;
}

TG_API uint32_t tg_sizeof_engine(void) {
    return (uint32_t)sizeof(tg_engine_t);
}

TG_API uint32_t tg_sizeof_lane_state(void) {
    return (uint32_t)sizeof(tg_lane_state_t);
}

TG_API uint32_t tg_sizeof_tree_node(void) {
    return (uint32_t)sizeof(tg_tree_node_t);
}
