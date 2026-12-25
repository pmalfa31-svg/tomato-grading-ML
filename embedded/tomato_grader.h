/* Streaming ripeness grader: one index, four thresholds, integer accumulation.
 * C99, no dynamic memory, no global state. */
#ifndef TOMATO_GRADER_H
#define TOMATO_GRADER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One sensor reading. Field names follow data/columns.csv. */
typedef struct {
    uint16_t encoder;
    uint16_t ir1, ir2, green, red, blue, ir3;
    uint8_t invalid; /* 0 = accepted by the sensor */
} tg_reading;

/* The fruit currently under the sensor. Zero-initialise before use. */
typedef struct {
    uint32_t sum_red;
    uint32_t sum_green;
    uint16_t count;   /* usable readings */
    uint16_t low;     /* first encoder position reached by the fruit */
    uint16_t high;    /* last encoder position reached by the fruit */
    uint8_t active;
} tg_fruit;

typedef struct {
    int8_t grade;     /* 0 (green) to 4 (red); -1 if the index is undefined */
    float redness;    /* index used for the decision */
    uint16_t count;   /* usable readings behind the decision */
} tg_result;

/* Signed distance a - b on the 16-bit encoder circle. */
int32_t tg_encoder_difference(uint16_t a, uint16_t b);

/* Add one reading from any lane. Returns 1 and fills `result` when the reading belongs to a
 * new fruit, which completes the previous one; returns 0 otherwise. */
int tg_push(tg_fruit *fruit, const tg_reading *reading, tg_result *result);

/* Complete the current fruit. Returns 0 if it has no usable reading. */
int tg_finish(tg_fruit *fruit, tg_result *result);

#ifdef __cplusplus
}
#endif

#endif
