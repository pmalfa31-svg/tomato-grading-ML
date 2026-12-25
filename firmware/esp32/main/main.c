/* Test of the sorter on an ESP32 with the recorded fruits.
 *
 * 1. Self-test: all fruits pass at full speed. Every grade is compared with the Python
 *    analysis, and the time of each update is measured.
 * 2. Demonstration: the fruits pass at a visible speed. The valve LED follows the valve, and
 *    the display shows the last decision. */
#include <stdio.h>

#include "display.h"
#include "driver/gpio.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "recorded_fruits.h"
#include "sdkconfig.h"
#include "tomato_sorter.h"

#define PIN_KEEP 4
#define PIN_VALVE 5
#define PITCH 400              /* encoder counts between two fruits */
#define ENCODER_START 60000    /* the encoder overflows during the test */
#define KEEP_RIPE 0x18         /* grades 3 and 4 */
#define VALVE_DISTANCE 200

static const char *const GRADES[TG_GRADES] = {
    "Green", "Yellow-green", "Orange-yellow", "Red-orange", "Red"};

typedef struct {
    uint32_t calls;
    uint64_t cycles;
    uint32_t longest;
} timing;

static int timed_update(tg_sorter *sorter, uint16_t encoder, const tg_reading *reading,
                        tg_decision *decision, timing *t)
{
    const esp_cpu_cycle_count_t start = esp_cpu_get_cycle_count();
    const int decided = tg_sorter_update(sorter, encoder, reading, decision);
    const uint32_t cycles = (uint32_t)(esp_cpu_get_cycle_count() - start);

    t->calls++;
    t->cycles += cycles;
    if (cycles > t->longest) {
        t->longest = cycles;
    }
    return decided;
}

/* Move the belt by one count and deliver the readings of the fruit at that position. */
static int advance(tg_sorter *sorter, const recorded_fruit *fruit, int step, uint16_t encoder,
                   tg_decision *decision, timing *t)
{
    int decided = 0;
    int delivered = 0;

    for (int i = 0; i < fruit->count; ++i) {
        const recorded_reading *r = &READINGS[fruit->first + i];
        if (r->position == step) {
            const tg_reading reading = {encoder, r->ir1, r->ir2, r->green,
                                        r->red, r->blue, r->ir3, r->invalid};
            decided |= timed_update(sorter, encoder, &reading, decision, t);
            delivered = 1;
        }
    }
    if (!delivered) {
        decided = timed_update(sorter, encoder, NULL, decision, t);
    }
    return decided;
}

static bool self_test(void)
{
    const tg_recipe recipe = {KEEP_RIPE, VALVE_DISTANCE};
    tg_sorter sorter;
    tg_decision decision;
    timing t = {0};
    int decided = 0, correct = 0, valve_errors = 0;
    uint16_t encoder = ENCODER_START;

    tg_sorter_init(&sorter, recipe);
    for (int f = 0; f < RECORDED_FRUITS; ++f) {
        int open = 0;
        int expected_open = 0;
        for (int step = 0; step < PITCH; ++step, ++encoder) {
            if (advance(&sorter, &FRUITS[f], step, encoder, &decision, &t)) {
                decided++;
                correct += decision.grade == FRUITS[f].grade;
                expected_open =
                    decision.eject ? (uint16_t)(decision.valve_to - decision.valve_from) + 1 : 0;
            }
            open += sorter.valve_open;
        }
        valve_errors += open != expected_open;
        if (f % 32 == 31) {
            vTaskDelay(1); /* let the idle task run */
        }
    }
    printf("fruits: %d, decisions: %d, equal to Python: %d\n", RECORDED_FRUITS, decided, correct);
    printf("kept: %u, ejected: %u, missed: %u, valve errors: %d\n", (unsigned)sorter.kept,
           (unsigned)sorter.ejected, (unsigned)sorter.missed, valve_errors);
    printf("update: %.2f us on average, %.2f us at most (%u calls)\n",
           (double)t.cycles / t.calls / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
           (double)t.longest / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, (unsigned)t.calls);
    printf("memory: %u bytes for the sorter\n", (unsigned)sizeof sorter);
    return decided == RECORDED_FRUITS && correct == RECORDED_FRUITS && valve_errors == 0 &&
           sorter.missed == 0;
}

static void show(const tg_sorter *sorter, const tg_decision *d)
{
    char line[24];

    display_line(2, d->grade >= 0 ? GRADES[d->grade] : "Not graded");
    snprintf(line, sizeof line, "Index %.2f", (double)d->redness);
    display_line(3, line);
    display_line(4, d->eject ? "Eject" : "Keep");
    snprintf(line, sizeof line, "Kept %u", (unsigned)sorter->kept);
    display_line(6, line);
    snprintf(line, sizeof line, "Ejected %u", (unsigned)sorter->ejected);
    display_line(7, line);
}

static void demonstration(void)
{
    const tg_recipe recipe = {KEEP_RIPE, VALVE_DISTANCE};
    tg_sorter sorter;
    tg_decision decision;
    timing t = {0};
    uint16_t encoder = 0;

    tg_sorter_init(&sorter, recipe);
    for (int n = 0;; n = (n + 1) % RECORDED_FRUITS) {
        const int f = (n * 37) % RECORDED_FRUITS; /* mix the grades */
        for (int step = 0; step < PITCH; ++step, ++encoder) {
            if (advance(&sorter, &FRUITS[f], step, encoder, &decision, &t)) {
                gpio_set_level(PIN_KEEP, !decision.eject);
                show(&sorter, &decision);
                printf("%s, index %.3f: %s\n",
                       decision.grade >= 0 ? GRADES[decision.grade] : "Not graded",
                       (double)decision.redness, decision.eject ? "eject" : "keep");
            }
            gpio_set_level(PIN_VALVE, sorter.valve_open);
            if (step % 2 == 0) {
                vTaskDelay(1); /* 10 ms: about two seconds per fruit */
            }
        }
    }
}

void app_main(void)
{
    const gpio_config_t outputs = {
        .pin_bit_mask = (1ULL << PIN_KEEP) | (1ULL << PIN_VALVE),
        .mode = GPIO_MODE_OUTPUT,
    };
    bool passed;

    gpio_config(&outputs);
    if (!display_init()) {
        printf("no display found; results are printed here only\n");
    }
    display_line(0, "Tomato sorter");
    passed = self_test();
    printf("SELF-TEST %s\n", passed ? "PASSED" : "FAILED");
    display_line(1, passed ? "Test passed" : "Test FAILED");
    demonstration();
}
