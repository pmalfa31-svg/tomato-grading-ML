#include "tomato_grader.h"

#include "tomato_grader_params.h"

int32_t tg_encoder_difference(uint16_t a, uint16_t b)
{
    const uint16_t d = (uint16_t)(a - b);
    return d < 0x8000u ? (int32_t)d : (int32_t)d - 0x10000;
}

static int is_usable(const tg_reading *r)
{
    const int blank = r->ir1 <= 1u && r->ir2 <= 1u && r->green <= 1u && r->red <= 1u &&
                      r->blue <= 1u && r->ir3 <= 1u;
    return r->invalid == 0u && !blank;
}

int tg_finish(tg_fruit *fruit, tg_result *result)
{
    const tg_fruit f = *fruit;
    const tg_fruit empty = {0};
    int64_t total;
    int8_t grade = 0;

    *fruit = empty;
    if (!f.active || f.count == 0u) {
        return 0;
    }
    result->count = f.count;
    total = (int64_t)f.sum_red + (int64_t)f.sum_green -
            2 * (int64_t)TG_DARK_LEVEL * (int64_t)f.count;
    if (total <= 0) {
        result->grade = -1;
        result->redness = 0.0f;
        return 1;
    }
    result->redness = (float)((int64_t)f.sum_red - (int64_t)f.sum_green) / (float)total;
    while (grade < TG_THRESHOLD_COUNT && result->redness >= TG_THRESHOLDS[grade]) {
        ++grade;
    }
    result->grade = grade;
    return 1;
}

int tg_push(tg_fruit *fruit, const tg_reading *reading, tg_result *result)
{
    int completed = 0;

    if (fruit->active) {
        const int32_t after = tg_encoder_difference(reading->encoder, fruit->high);
        const int32_t before = tg_encoder_difference(fruit->low, reading->encoder);
        if (after > TG_FRUIT_GAP || before > TG_FRUIT_GAP) {
            completed = tg_finish(fruit, result);
        } else {
            if (after > 0) {
                fruit->high = reading->encoder;
            }
            if (before > 0) {
                fruit->low = reading->encoder;
            }
        }
    }
    if (!fruit->active) {
        fruit->active = 1u;
        fruit->low = reading->encoder;
        fruit->high = reading->encoder;
    }
    /* The limit keeps the sums within 32 bits, here and in the PLC version. */
    if (is_usable(reading) && fruit->count < TG_MAX_READINGS) {
        fruit->sum_red += reading->red;
        fruit->sum_green += reading->green;
        fruit->count = (uint16_t)(fruit->count + 1u);
    }
    return completed;
}
