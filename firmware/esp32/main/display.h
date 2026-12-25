/* Text output on a 128x64 SSD1306 display: 8 lines of 16 characters. */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stdbool.h>

/* Returns false if no display answers; the other functions then do nothing. */
bool display_init(void);
void display_line(int line, const char *text);

#endif
