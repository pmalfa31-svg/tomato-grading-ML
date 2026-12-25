#include "display.h"

#include <stdint.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "font8x8.h"

#define PIN_SDA 21
#define PIN_SCL 22
#define ADDRESS 0x3C
#define COLUMNS 16
#define LINES 8
#define TIMEOUT_MS 100

static i2c_master_dev_handle_t device;

bool display_init(void)
{
    static const uint8_t setup[] = {
        0x00,                   /* the following bytes are commands */
        0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x02,
        0xA1, 0xC8, 0xDA, 0x12, 0x81, 0x7F, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF};
    const i2c_master_bus_config_t bus_config = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = PIN_SDA,
        .scl_io_num = PIN_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    const i2c_device_config_t device_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = ADDRESS,
        .scl_speed_hz = 400000,
    };
    i2c_master_bus_handle_t bus;

    if (i2c_new_master_bus(&bus_config, &bus) != ESP_OK ||
        i2c_master_probe(bus, ADDRESS, TIMEOUT_MS) != ESP_OK ||
        i2c_master_bus_add_device(bus, &device_config, &device) != ESP_OK) {
        device = NULL;
        return false;
    }
    if (i2c_master_transmit(device, setup, sizeof setup, TIMEOUT_MS) != ESP_OK) {
        device = NULL;
        return false;
    }
    for (int line = 0; line < LINES; ++line) {
        display_line(line, "");
    }
    return true;
}

void display_line(int line, const char *text)
{
    uint8_t pixels[1 + COLUMNS * 8] = {0x40}; /* the following bytes are pixels */
    const uint8_t position[] = {0x00, (uint8_t)(0xB0 | line), 0x00, 0x10};
    const size_t length = strnlen(text, COLUMNS);

    if (device == NULL || line < 0 || line >= LINES) {
        return;
    }
    for (size_t c = 0; c < length; ++c) {
        const unsigned char code = (unsigned char)text[c];
        const uint8_t *glyph = FONT8X8[code >= 32 && code < 127 ? code - 32 : 0];
        for (size_t x = 0; x < 8; ++x) {
            for (size_t y = 0; y < 8; ++y) {
                if ((glyph[y] >> x) & 1) {
                    pixels[1 + c * 8 + x] |= (uint8_t)(1u << y);
                }
            }
        }
    }
    (void)i2c_master_transmit(device, position, sizeof position, TIMEOUT_MS);
    (void)i2c_master_transmit(device, pixels, sizeof pixels, TIMEOUT_MS);
}
