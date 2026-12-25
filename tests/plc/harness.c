/* Runs the TomatoSorter block, compiled from Structured Text by matiec, on lines of
 * "encoder has_reading ir1 ir2 green red blue ir3 invalid" read from the standard input.
 * Arguments: valve distance, then one 0/1 flag for each of the five grades. */
#include <stdio.h>
#include <stdlib.h>

#include "iec_std_lib.h"
#include "accessor.h"

TIME __CURRENT_TIME;
BOOL __DEBUG;

#include "POUS.h"
#include "POUS.c"

int main(int argc, char **argv)
{
    static TOMATOSORTER_data__ block;
    unsigned v[9];

    if (argc != 7) {
        return 2;
    }
    TOMATOSORTER_init__(&block, 0);
    __SET_VAR(block., VALVEDISTANCE, , (UINT)atoi(argv[1]));
    for (int g = 0; g < 5; ++g) {
        __SET_VAR(block., KEEP.value.table[g], , (BOOL)atoi(argv[2 + g]));
    }
    while (scanf("%u %u %u %u %u %u %u %u %u", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7,
                 v + 8) == 9) {
        __SET_VAR(block., ENCODER, , (UINT)v[0]);
        __SET_VAR(block., HASREADING, , (BOOL)v[1]);
        __SET_VAR(block., IR1, , (UINT)v[2]);
        __SET_VAR(block., IR2, , (UINT)v[3]);
        __SET_VAR(block., GREEN, , (UINT)v[4]);
        __SET_VAR(block., RED, , (UINT)v[5]);
        __SET_VAR(block., BLUE, , (UINT)v[6]);
        __SET_VAR(block., IR3, , (UINT)v[7]);
        __SET_VAR(block., INVALID, , (USINT)v[8]);
        TOMATOSORTER_body__(&block);
        printf("%d %d %d %.9g %d %u %u %u\n", __GET_VAR(block.VALVEOPEN),
               __GET_VAR(block.DECIDED), __GET_VAR(block.GRADE),
               (double)__GET_VAR(block.REDNESS), __GET_VAR(block.EJECT),
               (unsigned)__GET_VAR(block.KEPT), (unsigned)__GET_VAR(block.EJECTED),
               (unsigned)__GET_VAR(block.MISSED));
    }
    return 0;
}
