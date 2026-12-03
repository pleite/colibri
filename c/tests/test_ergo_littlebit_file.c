#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../ergo_littlebit_file.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static void put_le16(uint8_t *p, uint16_t x) {
    p[0] = (uint8_t)x; p[1] = (uint8_t)(x >> 8);
}
static void put_le32(uint8_t *p, uint32_t x) {
    p[0] = (uint8_t)x; p[1] = (uint8_t)(x >> 8); p[2] = (uint8_t)(x >> 16); p[3] = (uint8_t)(x >> 24);
}
static void put_le64(uint8_t *p, uint64_t x) {
    put_le32(p, (uint32_t)x); put_le32(p + 4, (uint32_t)(x >> 32));
}
static void set_bit(uint8_t *bits, size_t stride, size_t row, size_t col, int value) {
    const size_t index = row * stride + (col >> 3);
    const uint8_t mask = (uint8_t)(1u << (col & 7u));
    if (value) bits[index] |= mask; else bits[index] &= (uint8_t)~mask;
}
static float sign_at(const uint8_t *bits, size_t stride, size_t row, size_t col) {
    return ((bits[row * stride + (col >> 3)] >> (col & 7u)) & 1u) ? -1.0f : 1.0f;
}

static int write_fixture(const char *path, int corrupt_crc, int append_tail, int bad_padding, int bad_scale) {
    enum { INPUT = 5, OUTPUT = 4, RANK = 3, U_BYTES = INPUT, V_BYTES = RANK, SCALE_BYTES = 24 };
    uint8_t payload[U_BYTES + V_BYTES + SCALE_BYTES] = {0};
    const int u_negative[INPUT][RANK] = {
        {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}
    };
    const int v_negative[RANK][OUTPUT] = {
        {0, 1, 0, 1}, {1, 0, 1, 0}, {0, 0, 1, 1}
    };
    for (size_t i = 0; i < INPUT; ++i)
        for (size_t k = 0; k < RANK; ++k)
            set_bit(payload, 1, i, k, u_negative[i][k]);
    for (size_t k = 0; k < RANK; ++k)
        for (size_t o = 0; o < OUTPUT; ++o)
            set_bit(payload + U_BYTES, 1, k, o, v_negative[k][o]);
    const uint16_t scales[INPUT + RANK + OUTPUT] = {
        0x3800, 0x3c00, 0x3e00, 0x3400, 0x4000,
        0x3d00, 0x3a00, 0x4000,
        0x3c00, 0x3800, 0x4000, 0x3400
    };
    size_t off = U_BYTES + V_BYTES;
    for (size_t i = 0; i < sizeof(scales) / sizeof(scales[0]); ++i, off += 2)
        put_le16(payload + off, scales[i]);
    if (bad_padding) payload[0] |= 0x80u;
    if (bad_scale) put_le16(payload + U_BYTES + V_BYTES, 0x7e00u);

    uint32_t crc = 0xffffffffu;
    crc = ergo_littlebit_crc32_update(crc, payload, sizeof(payload));
    crc ^= 0xffffffffu;
    if (corrupt_crc) crc ^= 1u;
    uint8_t header[ERGO_LITTLEBIT_FILE_HEADER_BYTES] = {0};
    memcpy(header, "ELBB", 4);
    put_le16(header + 4, 1);
    put_le16(header + 6, ERGO_LITTLEBIT_FILE_HEADER_BYTES);
    put_le32(header + 8, INPUT);
    put_le32(header + 12, OUTPUT);
    put_le32(header + 16, RANK);
    put_le32(header + 20, 0);
    put_le64(header + 24, U_BYTES);
    put_le64(header + 32, V_BYTES);
    put_le64(header + 40, SCALE_BYTES);
    put_le32(header + 48, crc);

    FILE *stream = fopen(path, "wb");
    if (!stream) return 0;
    int ok = fwrite(header, 1, sizeof(header), stream) == sizeof(header) &&
             fwrite(payload, 1, sizeof(payload), stream) == sizeof(payload);
    if (append_tail) ok = ok && fputc(0x55, stream) != EOF;
    if (fclose(stream) != 0) ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2) {
        ergo_littlebit_file loaded;
        if (!ergo_littlebit_file_load(argv[1], &loaded)) {
            fprintf(stderr, "invalid LittleBit .elbb file: %s\n", argv[1]);
            return 1;
        }
        printf("loaded .elbb input=%d output=%d rank=%d\n",
               loaded.input_width, loaded.output_width, loaded.rank);
        ergo_littlebit_file_free(&loaded);
        return 0;
    }
    if (argc != 1) {
        fprintf(stderr, "usage: %s [candidate.elbb]\n", argv[0]);
        return 2;
    }
    enum { ROWS = 2, INPUT = 5, OUTPUT = 4, RANK = 3 };
    char path[] = "tests/.ergo-littlebit-file-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    close(fd);
    CHECK(write_fixture(path, 0, 0, 0, 0));

    ergo_littlebit_file loaded;
    CHECK(ergo_littlebit_file_load(path, &loaded));
    CHECK(loaded.input_width == INPUT && loaded.output_width == OUTPUT && loaded.rank == RANK);
    CHECK(loaded.u_bytes == INPUT && loaded.v_bytes == RANK);

    const float x[ROWS * INPUT] = {
        0.5f, -1.0f, 2.0f, 0.25f, -0.75f,
        -0.2f, 1.5f, -0.5f, 3.0f, 0.125f
    };
    float got[ROWS * OUTPUT] = {0};
    float expected[ROWS * OUTPUT] = {0};
    CHECK(ergo_littlebit_matmul(x, ROWS * INPUT, ROWS, INPUT, OUTPUT, RANK,
        loaded.u_bits, loaded.u_bytes, loaded.v_bits, loaded.v_bytes,
        loaded.scale_out, INPUT, loaded.scale_rank, RANK, loaded.scale_in, OUTPUT,
        got, ROWS * OUTPUT));
    for (size_t row = 0; row < ROWS; ++row)
        for (size_t o = 0; o < OUTPUT; ++o) {
            float sum = 0.0f;
            for (size_t i = 0; i < INPUT; ++i) {
                float w = 0.0f;
                for (size_t k = 0; k < RANK; ++k)
                    w += sign_at(loaded.u_bits, 1, i, k) * loaded.scale_out[i] *
                         sign_at(loaded.v_bits, 1, k, o) * loaded.scale_rank[k];
                sum += x[row * INPUT + i] * w * loaded.scale_in[o];
            }
            expected[row * OUTPUT + o] = sum;
        }
    for (size_t i = 0; i < ROWS * OUTPUT; ++i)
        CHECK(fabsf(got[i] - expected[i]) < 1e-5f);
    ergo_littlebit_file_free(&loaded);
    CHECK(loaded.u_bits == NULL && loaded.scale_out == NULL);

    CHECK(write_fixture(path, 1, 0, 0, 0));
    CHECK(!ergo_littlebit_file_load(path, &loaded));
    CHECK(write_fixture(path, 0, 1, 0, 0));
    CHECK(!ergo_littlebit_file_load(path, &loaded));
    CHECK(write_fixture(path, 0, 0, 1, 0));
    CHECK(!ergo_littlebit_file_load(path, &loaded));
    CHECK(write_fixture(path, 0, 0, 0, 1));
    CHECK(!ergo_littlebit_file_load(path, &loaded));
    unlink(path);
    puts("Ergo LittleBit Colibri .elbb loader and factor-space oracle: ok");
    return 0;
}
