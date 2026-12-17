#ifndef TOMATO_PLC_H
#define TOMATO_PLC_H

#include <stdint.h>

#include "tomato_model_weights.h"

#ifndef TG_API
#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef TG_BUILD_SHARED
#define TG_API __declspec(dllexport)
#else
#define TG_API
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define TG_API __attribute__((visibility("default")))
#else
#define TG_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TG_MAX_LANES 32u
#define TG_NUM_GRADES 8u
#define TG_EPSILON 1e-5
#define TG_DEFAULT_STANDARD_MIN_TRANSIT_LEN 12.0f
#define TG_DEFAULT_CHERRY_MAX_TRANSIT_LEN 12.0f

typedef enum {
    TG_BATCH_STANDARD = 0,
    TG_BATCH_CHERRY = 1
} tg_batch_mode_t;

typedef enum {
    TG_ACTION_KEEP = 0,
    TG_ACTION_EJECT = 1
} tg_action_t;

typedef enum {
    TG_REASON_NONE = 0,
    TG_REASON_INVALID_SCAN = 1,
    TG_REASON_BATCH_SIZE_ANOMALY = 2,
    TG_REASON_LOW_CONFIDENCE = 3,
    TG_REASON_GRADE_EXCLUDED = 4,
    TG_REASON_BELOW_MIN_RIPENESS = 5,
    TG_REASON_ABOVE_MAX_RIPENESS = 6
} tg_reason_t;

typedef struct {
    uint32_t channel_id;
    uint32_t frame_id;
    uint32_t total_frames;
    uint32_t enc_timestamp;
    uint32_t transit_len;
    uint32_t enc_eject_trigger;
    uint32_t nozzle_id;
    uint32_t status_flag;
    uint32_t ir1;
    uint32_t ir2;
    uint32_t green;
    uint32_t red;
    uint32_t blue;
    uint32_t ir3;
    uint32_t sat;
    uint32_t hue;
    uint32_t validity_flag;
} tg_sensor_slice_t;

typedef struct {
    uint32_t count;
    double mean;
    double m2;
} tg_welford_t;

typedef struct {
    int32_t active;
    uint32_t channel_id;
    uint32_t nozzle_id;
    uint32_t total_frames;
    uint32_t raw_slices_seen;
    uint32_t valid_slices;
    uint32_t last_frame_id;
    int32_t non_monotonic_frame;
    uint32_t enc_start;
    uint32_t enc_end;
    uint32_t enc_eject_trigger;
    uint32_t transit_len;
    uint32_t status_flag_mask;
    int32_t peak_ir2;
    double peak_hue;
    double peak_rg_ndvi;
    double peak_ir3_ir2_ratio;
    tg_welford_t ir1;
    tg_welford_t ir2;
    tg_welford_t green;
    tg_welford_t red;
    tg_welford_t blue;
    tg_welford_t ir3;
    tg_welford_t sat;
    tg_welford_t hue;
    tg_welford_t r_chrom;
    tg_welford_t g_chrom;
    tg_welford_t rg_ndvi;
    tg_welford_t nir_vis_ndvi;
} tg_lane_state_t;

typedef struct {
    int32_t batch_mode;
    int32_t use_ripeness_window;
    float min_ripeness_pct;
    float max_ripeness_pct;
    uint32_t allowed_grades_mask;
    float min_confidence;
    int32_t eject_on_size_anomaly;
    float standard_min_transit_len;
    float cherry_max_transit_len;
} tg_sorting_recipe_t;

typedef struct {
    int32_t action;
    int32_t eject_valve_open;
    int32_t reason;
    int32_t predicted_grade_id;
    int32_t channel_id;
    int32_t nozzle_id;
    uint32_t trigger_encoder_step;
    uint32_t raw_slices_seen;
    uint32_t valid_slices;
    int32_t size_anomaly;
    int32_t truncated_transit;
    float transit_len;
    float confidence;
    float ripeness_pct;
    float class_probs[TG_STANDARD_NUM_CLASSES];
} tg_eject_command_t;

typedef struct {
    uint64_t total_slices;
    uint64_t total_transits;
    uint64_t discarded_belt_transits;
    uint64_t valid_fruits;
    uint64_t kept_count;
    uint64_t ejected_count;
    uint64_t size_anomaly_count;
    uint64_t grade_counts[TG_NUM_GRADES];
} tg_telemetry_t;

typedef struct {
    tg_sorting_recipe_t active_recipe;
    tg_telemetry_t telemetry;
    tg_lane_state_t lanes[TG_MAX_LANES];
} tg_engine_t;

TG_API int32_t tg_get_preset_recipe(const char* preset_id, tg_sorting_recipe_t* out_recipe);
TG_API int32_t tg_validate_recipe(const tg_sorting_recipe_t* recipe);
TG_API int32_t tg_check_batch_size_consistency(
    int32_t batch_mode,
    float transit_len,
    float standard_min_len,
    float cherry_max_len
);

TG_API void tg_predict_standard(const float* model_features, float* out_probs_5);
TG_API void tg_predict_cherry(const float* model_features, float* out_probs_3);

TG_API void tg_evaluate_decision(
    const tg_sorting_recipe_t* recipe,
    const float* class_probs,
    float transit_len,
    uint32_t valid_slices,
    tg_eject_command_t* out_cmd
);

TG_API int32_t tg_engine_init(
    tg_engine_t* engine,
    const tg_sorting_recipe_t* initial_recipe
);
TG_API void tg_engine_reset_lanes(tg_engine_t* engine);
TG_API int32_t tg_engine_set_recipe(
    tg_engine_t* engine,
    const tg_sorting_recipe_t* recipe
);
TG_API uint32_t tg_engine_push_slice(
    tg_engine_t* engine,
    const tg_sensor_slice_t* slice,
    tg_eject_command_t* out_commands_2
);
TG_API uint32_t tg_engine_flush_all(
    tg_engine_t* engine,
    tg_eject_command_t* out_commands,
    uint32_t max_commands
);
TG_API void tg_engine_get_telemetry(
    const tg_engine_t* engine,
    tg_telemetry_t* out_telemetry
);
TG_API void tg_engine_get_recipe(
    const tg_engine_t* engine,
    tg_sorting_recipe_t* out_recipe
);

TG_API uint32_t tg_run_batch_benchmark(
    int32_t batch_mode,
    const float* model_features,
    uint32_t iterations,
    int32_t* out_checksum
);

TG_API uint32_t tg_sizeof_engine(void);
TG_API uint32_t tg_sizeof_lane_state(void);
TG_API uint32_t tg_sizeof_tree_node(void);

#ifdef __cplusplus
}
#endif

#endif /* TOMATO_PLC_H */
