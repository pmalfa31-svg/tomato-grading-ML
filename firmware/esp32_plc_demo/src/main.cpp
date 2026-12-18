#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <esp_timer.h>

#include <cstdint>

#include "tomato_plc.hpp"

namespace {

constexpr uint8_t OLED_ADDR = 0x3C;
constexpr int SCREEN_WIDTH = 128;
constexpr int SCREEN_HEIGHT = 64;
constexpr int PIN_LED_KEEP = 4;
constexpr int PIN_LED_EJECT = 5;

Adafruit_SSD1306 g_display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

// Static 11,936-byte 32-lane PLC engine in .bss (zero heap allocation, zero FreeRTOS stack bloat).
static tomato_plc::SortingFunctionBlock g_sorter;

struct DemoTransit {
    const char* label;
    const tg_sensor_slice_t* slices;
    uint32_t count;
};

// Authentic multi-slice transits from data/raw/ (2026-07-09 & 2026-07-10 field campaigns)
const tg_sensor_slice_t kStdGreenSlices[] = {
    {16u, 2u, 9u, 61513u, 24u, 61582u, 7u, 1u, 2400u, 1814u, 1199u, 1553u, 488u, 2414u, 8572u, 1388u, 0u},
    {16u, 3u, 9u, 61516u, 24u, 61582u, 7u, 1u, 3391u, 2550u, 1793u, 2297u, 786u, 3454u, 8222u, 1354u, 0u},
    {16u, 4u, 9u, 61519u, 24u, 61582u, 7u, 1u, 4181u, 3126u, 2229u, 2833u, 955u, 4265u, 8286u, 1388u, 0u},
    {16u, 5u, 9u, 61522u, 24u, 61582u, 7u, 1u, 4354u, 3253u, 2394u, 3021u, 1011u, 4476u, 8316u, 1423u, 0u},
    {16u, 6u, 9u, 61525u, 24u, 61582u, 7u, 1u, 3785u, 2841u, 2170u, 2708u, 899u, 3876u, 8350u, 1458u, 0u},
    {16u, 7u, 9u, 61528u, 24u, 61582u, 7u, 1u, 2823u, 2119u, 1667u, 2065u, 709u, 2895u, 8208u, 1458u, 0u},
    {16u, 8u, 9u, 61531u, 24u, 61582u, 7u, 1u, 1729u, 1309u, 1048u, 1280u, 393u, 1754u, 8662u, 1527u, 0u},
    {16u, 9u, 9u, 61534u, 24u, 61582u, 7u, 1u, 831u, 634u, 527u, 631u, 207u, 806u, 8399u, 1562u, 0u},
};

const tg_sensor_slice_t kStdTurningSlices[] = {
    {15u, 1u, 9u, 13362u, 24u, 13434u, 4u, 1u, 1239u, 903u, 415u, 707u, 170u, 1297u, 9494u, 937u, 0u},
    {15u, 2u, 9u, 13365u, 24u, 13434u, 4u, 1u, 1629u, 1179u, 534u, 961u, 198u, 1745u, 9924u, 902u, 0u},
    {15u, 3u, 9u, 13368u, 24u, 13434u, 4u, 1u, 1813u, 1313u, 585u, 1107u, 208u, 1918u, 10151u, 868u, 0u},
    {15u, 4u, 9u, 13371u, 24u, 13434u, 4u, 1u, 1684u, 1215u, 549u, 1069u, 189u, 1771u, 10289u, 833u, 0u},
    {15u, 5u, 9u, 13374u, 24u, 13434u, 4u, 1u, 1296u, 944u, 428u, 859u, 165u, 1359u, 10098u, 763u, 0u},
    {15u, 6u, 9u, 13377u, 24u, 13434u, 4u, 1u, 830u, 623u, 290u, 582u, 137u, 834u, 9557u, 694u, 4u},
    {15u, 7u, 9u, 13380u, 24u, 13434u, 4u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {15u, 8u, 9u, 13383u, 24u, 13434u, 4u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {15u, 9u, 9u, 13386u, 24u, 13434u, 4u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
};

const tg_sensor_slice_t kStdRedOrangeSlices[] = {
    {16u, 2u, 10u, 42550u, 27u, 42620u, 5u, 1u, 2355u, 1676u, 286u, 2122u, 129u, 2666u, 11740u, 138u, 0u},
    {16u, 3u, 10u, 42553u, 27u, 42620u, 5u, 1u, 3326u, 2369u, 494u, 3121u, 294u, 3770u, 11322u, 138u, 0u},
    {16u, 4u, 10u, 42556u, 27u, 42620u, 5u, 1u, 3985u, 2845u, 596u, 3854u, 324u, 4558u, 11449u, 138u, 0u},
    {16u, 5u, 10u, 42559u, 27u, 42620u, 5u, 1u, 4063u, 2923u, 619u, 4039u, 332u, 4654u, 11472u, 138u, 0u},
    {16u, 6u, 10u, 42562u, 27u, 42620u, 5u, 1u, 3553u, 2570u, 574u, 3620u, 328u, 4091u, 11367u, 138u, 0u},
    {16u, 7u, 10u, 42565u, 27u, 42620u, 5u, 1u, 2553u, 1855u, 420u, 2719u, 194u, 2932u, 11608u, 173u, 4u},
    {16u, 8u, 10u, 42568u, 27u, 42620u, 5u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {16u, 9u, 10u, 42571u, 27u, 42620u, 5u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {16u, 10u, 10u, 42574u, 27u, 42620u, 5u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
};

const tg_sensor_slice_t kStdFullRedSlices[] = {
    {15u, 1u, 8u, 28070u, 21u, 28140u, 3u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u},
    {15u, 2u, 8u, 28073u, 21u, 28140u, 3u, 1u, 2234u, 1544u, 160u, 2151u, 108u, 2595u, 11872u, 34u, 0u},
    {15u, 3u, 8u, 28076u, 21u, 28140u, 3u, 1u, 2683u, 1877u, 176u, 2667u, 104u, 3120u, 12012u, 34u, 0u},
    {15u, 4u, 8u, 28079u, 21u, 28140u, 3u, 1u, 2700u, 1916u, 174u, 2776u, 118u, 3140u, 11968u, 34u, 0u},
    {15u, 5u, 8u, 28082u, 21u, 28140u, 3u, 1u, 2281u, 1638u, 172u, 2421u, 118u, 2651u, 11890u, 34u, 4u},
    {15u, 6u, 8u, 28085u, 21u, 28140u, 3u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {15u, 7u, 8u, 28088u, 21u, 28140u, 3u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
    {15u, 8u, 8u, 28091u, 21u, 28140u, 3u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 4u},
};

const tg_sensor_slice_t kCherryYellowSlices[] = {
    {11u, 2u, 3u, 58849u, 6u, 0u, 2u, 512u, 668u, 512u, 305u, 746u, 122u, 809u, 10539u, 615u, 0u},
    {11u, 3u, 3u, 58852u, 6u, 0u, 2u, 512u, 335u, 285u, 219u, 421u, 127u, 349u, 8799u, 657u, 0u},
};

const tg_sensor_slice_t kCherryRedSlices[] = {
    {9u, 2u, 5u, 54603u, 12u, 54672u, 4u, 1u, 1799u, 1298u, 228u, 1583u, 179u, 2154u, 11175u, 73u, 0u},
    {9u, 3u, 5u, 54606u, 12u, 54672u, 4u, 1u, 1937u, 1403u, 228u, 1983u, 165u, 2408u, 11551u, 72u, 0u},
    {9u, 4u, 5u, 54609u, 12u, 54672u, 4u, 1u, 1291u, 963u, 203u, 1419u, 165u, 1567u, 11134u, 63u, 0u},
    {9u, 5u, 5u, 54612u, 12u, 54672u, 4u, 1u, 473u, 412u, 163u, 621u, 133u, 522u, 9901u, 129u, 0u},
};

const tg_sensor_slice_t kCherryDarkGreenSlices[] = {
    {9u, 2u, 3u, 5455u, 6u, 0u, 2u, 512u, 620u, 474u, 189u, 361u, 152u, 612u, 7294u, 371u, 0u},
    {9u, 3u, 3u, 5458u, 6u, 0u, 2u, 512u, 378u, 316u, 186u, 298u, 142u, 363u, 6595u, 592u, 0u},
};

const DemoTransit kStandardBatch[] = {
    {"Field #1: Green", kStdGreenSlices, sizeof(kStdGreenSlices) / sizeof(kStdGreenSlices[0])},
    {"Field #2: Orange", kStdTurningSlices, sizeof(kStdTurningSlices) / sizeof(kStdTurningSlices[0])},
    {"Field #3: Red-Org", kStdRedOrangeSlices, sizeof(kStdRedOrangeSlices) / sizeof(kStdRedOrangeSlices[0])},
    {"Field #4: Full Red", kStdFullRedSlices, sizeof(kStdFullRedSlices) / sizeof(kStdFullRedSlices[0])},
};

const DemoTransit kCherryBatch[] = {
    {"Cherry #1: Yellow", kCherryYellowSlices, sizeof(kCherryYellowSlices) / sizeof(kCherryYellowSlices[0])},
    {"Cherry #2: Red", kCherryRedSlices, sizeof(kCherryRedSlices) / sizeof(kCherryRedSlices[0])},
    {"Cherry #3: DarkGrn", kCherryDarkGreenSlices, sizeof(kCherryDarkGreenSlices) / sizeof(kCherryDarkGreenSlices[0])},
};

const char* grade_name(int32_t grade_id) {
    switch (grade_id) {
        case 0: return "Green (0%)";
        case 1: return "Yellow-Green (25%)";
        case 2: return "Orange-Yellow (50%)";
        case 3: return "Red-Orange (75%)";
        case 4: return "Full Red (100%)";
        case 5: return "Yellow Cherry";
        case 6: return "Red Cherry";
        case 7: return "Dark Green Spec.";
        default: return "Unknown";
    }
}

void set_valve_leds(bool eject) {
    digitalWrite(PIN_LED_KEEP, eject ? LOW : HIGH);
    digitalWrite(PIN_LED_EJECT, eject ? HIGH : LOW);
}

void render_decision_oled(const char* batch_title, const DemoTransit& item, const tg_eject_command_t& cmd) {
    g_display.clearDisplay();
    g_display.setTextSize(1);
    g_display.setTextColor(SSD1306_WHITE);

    g_display.setCursor(0, 0);
    g_display.println(batch_title);
    g_display.drawLine(0, 10, SCREEN_WIDTH - 1, 10, SSD1306_WHITE);

    g_display.setCursor(0, 14);
    g_display.println(item.label);

    g_display.setCursor(0, 24);
    g_display.println(grade_name(cmd.predicted_grade_id));

    g_display.setCursor(0, 35);
    if (cmd.ripeness_pct >= 0.0f) {
        g_display.printf("Rip: %.1f%% Conf:%d%%", cmd.ripeness_pct, static_cast<int>(cmd.confidence * 100.0f));
    } else {
        g_display.printf("Cultivar  Conf:%d%%", static_cast<int>(cmd.confidence * 100.0f));
    }

    g_display.setTextSize(2);
    g_display.setCursor(0, 48);
    g_display.println(cmd.eject_valve_open ? ">> EJECT <<" : ">> KEEP  <<");
    g_display.display();
}

void run_demo_batch(const char* batch_title, const DemoTransit* items, uint32_t count) {
    Serial.println();
    Serial.printf("=== %s ===\n", batch_title);

    for (uint32_t idx = 0; idx < count; ++idx) {
        const DemoTransit& item = items[idx];
        tg_eject_command_t cmds[2]{};
        uint32_t emitted = 0;

        const int64_t t_start = esp_timer_get_time();
        for (uint32_t s = 0; s < item.count; ++s) {
            emitted = g_sorter.push_slice(item.slices[s], cmds);
        }
        const int64_t elapsed_us = esp_timer_get_time() - t_start;

        if (emitted > 0) {
            const tg_eject_command_t& cmd = cmds[0];
            const bool eject = cmd.eject_valve_open != 0;
            set_valve_leds(eject);
            render_decision_oled(batch_title, item, cmd);

            Serial.printf(
                "[%s] -> %s | rip=%.1f | conf=%.2f | action=%s (nozzle=%d, trig=%lu) | %lld us\n",
                item.label,
                grade_name(cmd.predicted_grade_id),
                cmd.ripeness_pct,
                cmd.confidence,
                eject ? "EJECT" : "KEEP",
                static_cast<int>(cmd.nozzle_id),
                static_cast<unsigned long>(cmd.trigger_encoder_step),
                static_cast<long long>(elapsed_us)
            );
        }
        delay(2200);
    }
}

}  // namespace

void setup() {
    Serial.begin(115200);
    delay(250);

    pinMode(PIN_LED_KEEP, OUTPUT);
    pinMode(PIN_LED_EJECT, OUTPUT);
    set_valve_leds(false);

    Wire.begin(21, 22);
    if (!g_display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
        Serial.println("SSD1306 allocation failed");
    }
    g_display.clearDisplay();
    g_display.setTextSize(1);
    g_display.setTextColor(SSD1306_WHITE);
    g_display.setCursor(0, 0);
    g_display.println("TOMATO PLC C++17");
    g_display.println("Initializing SDK...");
    g_display.display();

    // Footprint verification
    Serial.println("\n=== Tomato Grading ML - ESP32 PLC SDK ===");
    Serial.printf("sizeof(tg_tree_node_t)  = %lu B\n", static_cast<unsigned long>(tg_sizeof_tree_node()));
    Serial.printf("sizeof(tg_lane_state_t) = %lu B\n", static_cast<unsigned long>(tg_sizeof_lane_state()));
    Serial.printf("sizeof(tg_engine_t)     = %lu B (32 lanes, 0 heap)\n", static_cast<unsigned long>(tg_sizeof_engine()));
    Serial.printf(
        "Standard nodes = %lu | Cherry nodes = %lu\n",
        static_cast<unsigned long>(TG_MODEL_STANDARD.total_nodes),
        static_cast<unsigned long>(TG_MODEL_CHERRY.total_nodes)
    );

    // 1000x forest inference benchmark
    float sample_features[TG_NUM_MODEL_FEATURES] = {
        1.0f, 120.0f, 18.0f, 11200.0f, 350.0f, 1.45f, 1.38f, 1.12f,
        0.52f, 0.03f, 0.31f, 0.02f, 0.25f, 0.04f, 0.42f, 115.0f, 0.28f, 1.14f
    };
    int32_t checksum = 0;
    const int64_t t_std0 = esp_timer_get_time();
    tg_run_batch_benchmark(TG_BATCH_STANDARD, sample_features, 1000u, &checksum);
    const int64_t t_std_us = esp_timer_get_time() - t_std0;

    const int64_t t_chr0 = esp_timer_get_time();
    tg_run_batch_benchmark(TG_BATCH_CHERRY, sample_features, 1000u, &checksum);
    const int64_t t_chr_us = esp_timer_get_time() - t_chr0;

    Serial.printf(
        "ESP32 Benchmark (1000x): Std=%.2f us/fruit | Cherry=%.2f us/fruit (chk=%ld)\n",
        t_std_us / 1000.0,
        t_chr_us / 1000.0,
        static_cast<long>(checksum)
    );

    auto init_recipe = tomato_plc::SortingFunctionBlock::make_standard_ripeness_recipe(70.0f, 100.0f);
    if (!g_sorter.init(init_recipe)) {
        Serial.println("PLC engine init failed!");
    }
}

void loop() {
    // Phase A: Standard Harvest Batch (>= 70% Ripeness Cutoff: Red-Orange & Full Red)
    auto std_recipe = tomato_plc::SortingFunctionBlock::make_standard_ripeness_recipe(70.0f, 100.0f);
    g_sorter.set_recipe(std_recipe);
    g_sorter.reset_lanes();
    run_demo_batch("STD CUTOFF >=70%", kStandardBatch, sizeof(kStandardBatch) / sizeof(kStandardBatch[0]));

    // Phase B: Gourmet Cherry Batch (Cultivar Color Selection: Red + Dark Green Specialty)
    auto cherry_recipe = tomato_plc::SortingFunctionBlock::make_cherry_color_recipe((1u << 6) | (1u << 7));
    g_sorter.set_recipe(cherry_recipe);
    g_sorter.reset_lanes();
    run_demo_batch("CHERRY RED+DKGRN", kCherryBatch, sizeof(kCherryBatch) / sizeof(kCherryBatch[0]));
}
