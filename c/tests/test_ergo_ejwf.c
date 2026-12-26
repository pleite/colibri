#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/formats/ejwf_v1.h"

static void put_le16(uint8_t *p, uint16_t x) {
    p[0] = (uint8_t)x; p[1] = (uint8_t)(x >> 8);
}
static void put_le32(uint8_t *p, uint32_t x) {
    p[0] = (uint8_t)x; p[1] = (uint8_t)(x >> 8);
    p[2] = (uint8_t)(x >> 16); p[3] = (uint8_t)(x >> 24);
}
static void put_le64(uint8_t *p, uint64_t x) {
    put_le32(p, (uint32_t)x); put_le32(p + 4, (uint32_t)(x >> 32));
}
static void make_file(uint8_t *file, int bad_crc, int nonfinite) {
    enum { H = 4, I = 3, R = 2, A_BYTES = H * R * 2, B_BYTES = R * I * 2 };
    memset(file, 0, ERGO_EJWF_HEADER_BYTES + 2 * A_BYTES + B_BYTES);
    memcpy(file, ERGO_EJWF_MAGIC, 4);
    put_le16(file + 4, ERGO_EJWF_VERSION);
    put_le16(file + 6, ERGO_EJWF_HEADER_BYTES);
    put_le32(file + 8, 1);
    put_le32(file + 12, 42);
    put_le32(file + 16, H);
    put_le32(file + 20, I);
    put_le32(file + 24, R);
    put_le32(file + 28, ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE);
    put_le32(file + 32, ERGO_EJWF_DTYPE_BF16);
    put_le64(file + 40, A_BYTES);
    put_le64(file + 48, A_BYTES);
    put_le64(file + 56, B_BYTES);
    memset(file + 72, 0x11, 32);
    memset(file + 104, 0x22, 32);
    uint8_t *payload = file + ERGO_EJWF_HEADER_BYTES;
    for (size_t i = 0; i < 2 * A_BYTES + B_BYTES; i += 2)
        put_le16(payload + i, 0x3f80); /* BF16 1.0 */
    if (nonfinite) put_le16(payload, 0x7f80);
    uint32_t crc = ergo_ejwf_v1_crc32(payload, 2 * A_BYTES + B_BYTES);
    put_le32(file + 64, bad_crc ? crc ^ 1u : crc);
}

int main(void) {
    enum { H = 4, I = 3, R = 2, A_BYTES = H * R * 2, B_BYTES = R * I * 2 };
    uint8_t file[ERGO_EJWF_HEADER_BYTES + 2 * A_BYTES + B_BYTES];
    uint8_t config_hash[32], index_hash[32];
    memset(config_hash, 0x11, sizeof(config_hash));
    memset(index_hash, 0x22, sizeof(index_hash));
    ergo_ejwf_view_t view;

    make_file(file, 0, 0);
    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file), 1, 42,
                config_hash, index_hash, &view) == 0);
    assert(view.header.hidden == H && view.header.intermediate == I &&
           view.header.rank == R && view.file_size == sizeof(file));
    assert(view.a_up_bf16[0] == 0x3f80 && view.a_down_t_bf16[0] == 0x3f80 &&
           view.b_shared_bf16[0] == 0x3f80);

    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file), 2, 42,
                config_hash, index_hash, &view) != 0);
    memset(config_hash, 0x33, sizeof(config_hash));
    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file), 1, 42,
                config_hash, index_hash, &view) != 0);
    memset(config_hash, 0x11, sizeof(config_hash));
    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file) - 1, 1, 42,
                config_hash, index_hash, &view) != 0);

    make_file(file, 1, 0);
    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file), 1, 42,
                config_hash, index_hash, &view) != 0);
    make_file(file, 0, 1);
    assert(ergo_ejwf_v1_validate_buffer(file, sizeof(file), 1, 42,
                config_hash, index_hash, &view) != 0);
    puts("EJWF v1 buffer validation tests passed");
    return 0;
}
