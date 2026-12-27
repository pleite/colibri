#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../ergo_littlebit.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static void set_bit(uint8_t *bits, size_t stride, size_t row, size_t col, int value) {
    const size_t index = row * stride + (col >> 3);
    const uint8_t mask = (uint8_t)(1u << (col & 7u));
    if (value) bits[index] |= mask;
    else bits[index] &= (uint8_t)~mask;
}

static float sign_at(const uint8_t *bits, size_t stride, size_t row, size_t col) {
    return ((bits[row * stride + (col >> 3)] >> (col & 7u)) & 1u) ? -1.0f : 1.0f;
}

int main(void) {
    enum { ROWS = 2, INPUT = 5, RANK = 3, OUTPUT = 4 };
    const size_t u_stride = (RANK + 7u) / 8u;
    const size_t v_stride = (OUTPUT + 7u) / 8u;
    uint8_t u_bits[INPUT] = {0};
    uint8_t v_bits[RANK] = {0};
    const int u_negative[INPUT][RANK] = {
        {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}
    };
    const int v_negative[RANK][OUTPUT] = {
        {0, 1, 0, 1}, {1, 0, 1, 0}, {0, 0, 1, 1}
    };
    for (size_t i = 0; i < INPUT; ++i)
        for (size_t k = 0; k < RANK; ++k)
            set_bit(u_bits, u_stride, i, k, u_negative[i][k]);
    for (size_t k = 0; k < RANK; ++k)
        for (size_t o = 0; o < OUTPUT; ++o)
            set_bit(v_bits, v_stride, k, o, v_negative[k][o]);

    const float x[ROWS * INPUT] = {
        0.5f, -1.0f, 2.0f, 0.25f, -0.75f,
        -0.2f, 1.5f, -0.5f, 3.0f, 0.125f
    };
    const float scale_out[INPUT] = {0.5f, 1.0f, 1.5f, 0.25f, 2.0f};
    const float scale_rank[RANK] = {1.25f, 0.75f, 2.0f};
    const float scale_in[OUTPUT] = {1.0f, 0.5f, 2.0f, 0.25f};
    float got[ROWS * OUTPUT] = {0};
    float expected[ROWS * OUTPUT] = {0};

    /* Independent dense reconstruction oracle: Y = X @ ((U*Sout) @ (V*Srank) * Sin). */
    for (size_t row = 0; row < ROWS; ++row) {
        for (size_t o = 0; o < OUTPUT; ++o) {
            float sum = 0.0f;
            for (size_t i = 0; i < INPUT; ++i) {
                float w = 0.0f;
                for (size_t k = 0; k < RANK; ++k) {
                    w += sign_at(u_bits, u_stride, i, k) * scale_out[i] *
                         sign_at(v_bits, v_stride, k, o) * scale_rank[k];
                }
                w *= scale_in[o];
                sum += x[row * INPUT + i] * w;
            }
            expected[row * OUTPUT + o] = sum;
        }
    }

    CHECK(ergo_littlebit_matmul(
        x, ROWS * INPUT, ROWS, INPUT, OUTPUT, RANK,
        u_bits, sizeof(u_bits), v_bits, sizeof(v_bits),
        scale_out, INPUT, scale_rank, RANK, scale_in, OUTPUT,
        got, ROWS * OUTPUT));
    for (size_t i = 0; i < ROWS * OUTPUT; ++i)
        CHECK(fabsf(got[i] - expected[i]) < 1e-5f);

    CHECK(!ergo_littlebit_matmul(
        x, ROWS * INPUT - 1, ROWS, INPUT, OUTPUT, RANK,
        u_bits, sizeof(u_bits), v_bits, sizeof(v_bits),
        scale_out, INPUT, scale_rank, RANK, scale_in, OUTPUT,
        got, ROWS * OUTPUT));
    CHECK(!ergo_littlebit_matmul(
        x, ROWS * INPUT, ROWS, INPUT, OUTPUT, RANK,
        u_bits, sizeof(u_bits) - 1, v_bits, sizeof(v_bits),
        scale_out, INPUT, scale_rank, RANK, scale_in, OUTPUT,
        got, ROWS * OUTPUT));
    CHECK(!ergo_littlebit_matmul(
        x, ROWS * INPUT, ROWS, INPUT, OUTPUT, RANK,
        u_bits, sizeof(u_bits), v_bits, sizeof(v_bits),
        scale_out, INPUT, scale_rank, RANK, scale_in, OUTPUT - 1,
        got, ROWS * OUTPUT));

    puts("Ergo LittleBit factor-space CPU reference fixture: ok");
    return 0;
}
