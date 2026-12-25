#include "tomato_sorter.h"

#include <stddef.h>

#include "tomato_grader_params.h"

void tg_sorter_init(tg_sorter *sorter, tg_recipe recipe)
{
    const tg_sorter empty = {0};
    *sorter = empty;
    sorter->recipe = recipe;
}

static void decide(tg_sorter *s, uint16_t encoder, tg_decision *d)
{
    tg_result result = {-1, 0.0f, 0u};
    const uint16_t low = s->fruit.low;
    const uint16_t high = s->fruit.high;

    (void)tg_finish(&s->fruit, &result);
    d->grade = result.grade;
    d->redness = result.redness;
    d->count = result.count;
    d->valve_from = (uint16_t)(low + s->recipe.valve_distance);
    d->valve_to = (uint16_t)(high + s->recipe.valve_distance);
    /* A fruit that cannot be graded is ejected. */
    d->eject = (uint8_t)(result.grade < 0 ||
                         ((s->recipe.keep_mask >> (unsigned)result.grade) & 1u) == 0u);
    if (d->eject == 0u) {
        s->kept++;
    } else if (s->queued < TG_QUEUE && tg_encoder_difference(d->valve_from, encoder) >= 0) {
        s->queue_from[s->queued] = d->valve_from;
        s->queue_to[s->queued] = d->valve_to;
        s->queued++;
        s->ejected++;
    } else {
        s->missed++;
    }
}

static void update_valve(tg_sorter *s, uint16_t encoder)
{
    uint8_t i;

    s->valve_open = 0u;
    if (s->queued > 0u && tg_encoder_difference(encoder, s->queue_to[0]) > 0) {
        s->queued--;
        for (i = 0u; i < s->queued; ++i) {
            s->queue_from[i] = s->queue_from[i + 1u];
            s->queue_to[i] = s->queue_to[i + 1u];
        }
    }
    if (s->queued > 0u && tg_encoder_difference(encoder, s->queue_from[0]) >= 0) {
        s->valve_open = 1u;
    }
}

int tg_sorter_update(tg_sorter *sorter, uint16_t encoder, const tg_reading *reading,
                     tg_decision *decision)
{
    int decided = 0;
    tg_result unused;

    if (sorter->fruit.active &&
        tg_encoder_difference(encoder, sorter->fruit.high) > TG_END_GAP) {
        decide(sorter, encoder, decision);
        decided = 1;
    }
    if (reading != NULL) {
        (void)tg_push(&sorter->fruit, reading, &unused);
    }
    update_valve(sorter, encoder);
    return decided;
}
