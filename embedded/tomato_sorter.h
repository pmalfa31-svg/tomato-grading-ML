/* Sorting logic around the grader: accepted grades, valve timing and counters.
 * plc/TomatoSorter.st implements the same behaviour for a PLC. */
#ifndef TOMATO_SORTER_H
#define TOMATO_SORTER_H

#include "tomato_grader.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TG_GRADES 5
#define TG_QUEUE 8

typedef struct {
    uint8_t keep_mask;       /* bit g is set if grade g stays on the belt */
    uint16_t valve_distance; /* encoder counts from the sensor to the valve */
} tg_recipe;

typedef struct {
    int8_t grade;        /* 0 to 4; -1 if the fruit could not be graded */
    float redness;
    uint16_t count;      /* usable readings */
    uint8_t eject;       /* 1 = remove from the belt */
    uint16_t valve_from; /* encoder interval in which the fruit is at the valve */
    uint16_t valve_to;
} tg_decision;

typedef struct {
    tg_recipe recipe;
    tg_fruit fruit;
    uint16_t queue_from[TG_QUEUE];
    uint16_t queue_to[TG_QUEUE];
    uint8_t queued;
    uint8_t valve_open;
    uint32_t kept;
    uint32_t ejected;
    uint32_t missed; /* fruits that should have been ejected but could not be */
} tg_sorter;

void tg_sorter_init(tg_sorter *sorter, tg_recipe recipe);

/* Call at every encoder step, and once for every reading taken at that step. `reading` is
 * NULL if there is none. Updates `valve_open`. Returns 1 and fills `decision` when a fruit
 * has left the sensor. */
int tg_sorter_update(tg_sorter *sorter, uint16_t encoder, const tg_reading *reading,
                     tg_decision *decision);

#ifdef __cplusplus
}
#endif

#endif
