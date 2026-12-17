#ifndef TOMATO_PLC_HPP
#define TOMATO_PLC_HPP

#include <cstdint>

#include "tomato_plc.h"

namespace tomato_plc {

/**
 * @brief Zero-allocation C++17 PLC Function Block wrapper (-fno-exceptions, -fno-rtti safe).
 */
class SortingFunctionBlock {
public:
    SortingFunctionBlock() noexcept = default;

    bool init(const tg_sorting_recipe_t& initial_recipe) noexcept {
        return tg_engine_init(&engine_, &initial_recipe) == 0;
    }

    bool load_preset(const char* preset_id) noexcept {
        tg_sorting_recipe_t recipe{};
        if (tg_get_preset_recipe(preset_id, &recipe) != 0) {
            return false;
        }
        return tg_engine_set_recipe(&engine_, &recipe) == 0;
    }

    bool set_recipe(const tg_sorting_recipe_t& recipe) noexcept {
        return tg_engine_set_recipe(&engine_, &recipe) == 0;
    }

    void reset_lanes() noexcept {
        tg_engine_reset_lanes(&engine_);
    }

    uint32_t push_slice(
        const tg_sensor_slice_t& slice,
        tg_eject_command_t (&out_commands)[2]
    ) noexcept {
        return tg_engine_push_slice(&engine_, &slice, out_commands);
    }

    uint32_t flush_all(tg_eject_command_t* out_commands, uint32_t max_commands) noexcept {
        return tg_engine_flush_all(&engine_, out_commands, max_commands);
    }

    const tg_telemetry_t& telemetry() const noexcept {
        return engine_.telemetry;
    }

    const tg_sorting_recipe_t& active_recipe() const noexcept {
        return engine_.active_recipe;
    }

    static tg_sorting_recipe_t make_standard_ripeness_recipe(
        float min_ripeness_pct,
        float max_ripeness_pct = 100.0f,
        uint32_t allowed_grades_mask = 0x1Fu,
        float min_confidence = 0.0f,
        bool eject_on_size_anomaly = true
    ) noexcept {
        tg_sorting_recipe_t r{};
        r.batch_mode = TG_BATCH_STANDARD;
        r.use_ripeness_window = 1;
        r.min_ripeness_pct = min_ripeness_pct;
        r.max_ripeness_pct = max_ripeness_pct;
        r.allowed_grades_mask = allowed_grades_mask;
        r.min_confidence = min_confidence;
        r.eject_on_size_anomaly = eject_on_size_anomaly ? 1 : 0;
        r.standard_min_transit_len = TG_DEFAULT_STANDARD_MIN_TRANSIT_LEN;
        r.cherry_max_transit_len = TG_DEFAULT_CHERRY_MAX_TRANSIT_LEN;
        return r;
    }

    static tg_sorting_recipe_t make_cherry_color_recipe(
        uint32_t allowed_grades_mask,
        float min_confidence = 0.0f,
        bool eject_on_size_anomaly = true
    ) noexcept {
        tg_sorting_recipe_t r{};
        r.batch_mode = TG_BATCH_CHERRY;
        r.use_ripeness_window = 0;
        r.min_ripeness_pct = -1.0f;
        r.max_ripeness_pct = -1.0f;
        r.allowed_grades_mask = allowed_grades_mask;
        r.min_confidence = min_confidence;
        r.eject_on_size_anomaly = eject_on_size_anomaly ? 1 : 0;
        r.standard_min_transit_len = TG_DEFAULT_STANDARD_MIN_TRANSIT_LEN;
        r.cherry_max_transit_len = TG_DEFAULT_CHERRY_MAX_TRANSIT_LEN;
        return r;
    }

private:
    tg_engine_t engine_{};
};

}  // namespace tomato_plc

#endif  // TOMATO_PLC_HPP
