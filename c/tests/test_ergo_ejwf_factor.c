#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/formats/ejwf_factor_cpu.h"

static uint16_t pack_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static float unpack_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void check_close(float actual, double expected) {
    double error = fabs((double)actual - expected);
    double limit = 1e-6 * fmax(1.0, fabs(expected));
    assert(error <= limit);
}

int main(void) {
    enum { ROWS = 2, HIDDEN = 3, INTERMEDIATE = 4, RANK = 2 };
    const float a_up_values[HIDDEN * RANK] = {
        1.0f, 0.5f, -0.5f, 1.5f, 1.0f, -1.0f
    };
    const float b_values[RANK * INTERMEDIATE] = {
        1.0f, 0.5f, -1.0f, 0.25f,
        -0.5f, 1.0f, 0.5f, -1.0f
    };
    const float a_down_t_values[HIDDEN * RANK] = {
        1.0f, -0.5f, 0.5f, 1.0f, -1.0f, 0.25f
    };
    const float inputs[ROWS * HIDDEN] = {
        1.0f, 0.5f, -0.5f,
        -1.0f, 0.25f, 1.5f
    };
    uint16_t a_up[HIDDEN * RANK], b[RANK * INTERMEDIATE];
    uint16_t a_down_t[HIDDEN * RANK];
    for (size_t i = 0; i < HIDDEN * RANK; ++i) {
        a_up[i] = pack_bf16(a_up_values[i]);
        a_down_t[i] = pack_bf16(a_down_t_values[i]);
    }
    for (size_t i = 0; i < RANK * INTERMEDIATE; ++i)
        b[i] = pack_bf16(b_values[i]);

    ergo_ejwf_view_t view;
    memset(&view, 0, sizeof(view));
    view.header.hidden = HIDDEN;
    view.header.intermediate = INTERMEDIATE;
    view.header.rank = RANK;
    view.a_up_bf16 = a_up;
    view.a_down_t_bf16 = a_down_t;
    view.b_shared_bf16 = b;

    float actual_mid[ROWS * INTERMEDIATE];
    float actual_out[ROWS * HIDDEN];
    float rank_scratch[RANK];
    assert(ergo_ejwf_factor_forward(inputs, ROWS, &view,
            actual_mid, ROWS * INTERMEDIATE,
            actual_out, ROWS * HIDDEN,
            rank_scratch, RANK) == 0);

    /* Independent dense oracle: explicitly form both effective matrices. */
    double dense_up[HIDDEN * INTERMEDIATE];
    double dense_down[INTERMEDIATE * HIDDEN];
    for (size_t h = 0; h < HIDDEN; ++h) {
        for (size_t i = 0; i < INTERMEDIATE; ++i) {
            double sum = 0.0;
            for (size_t k = 0; k < RANK; ++k)
                sum += (double)unpack_bf16(a_up[h * RANK + k]) *
                       unpack_bf16(b[k * INTERMEDIATE + i]);
            dense_up[h * INTERMEDIATE + i] = sum;
        }
    }
    for (size_t i = 0; i < INTERMEDIATE; ++i) {
        for (size_t h = 0; h < HIDDEN; ++h) {
            double sum = 0.0;
            for (size_t k = 0; k < RANK; ++k)
                sum += (double)unpack_bf16(b[k * INTERMEDIATE + i]) *
                       unpack_bf16(a_down_t[h * RANK + k]);
            dense_down[i * HIDDEN + h] = sum;
        }
    }

    for (size_t row = 0; row < ROWS; ++row) {
        double expected_mid[INTERMEDIATE];
        for (size_t i = 0; i < INTERMEDIATE; ++i) {
            double sum = 0.0;
            for (size_t h = 0; h < HIDDEN; ++h)
                sum += (double)inputs[row * HIDDEN + h] * dense_up[h * INTERMEDIATE + i];
            expected_mid[i] = sum > 0.0 ? sum * sum : 0.0;
            check_close(actual_mid[row * INTERMEDIATE + i], expected_mid[i]);
        }
        for (size_t h = 0; h < HIDDEN; ++h) {
            double sum = 0.0;
            for (size_t i = 0; i < INTERMEDIATE; ++i)
                sum += expected_mid[i] * dense_down[i * HIDDEN + h];
            check_close(actual_out[row * HIDDEN + h], sum);
        }
    }

    assert(ergo_ejwf_factor_forward(inputs, 0, &view,
            actual_mid, ROWS * INTERMEDIATE, actual_out, ROWS * HIDDEN,
            rank_scratch, RANK) != 0);
    assert(ergo_ejwf_factor_forward(inputs, ROWS, &view,
            actual_mid, ROWS * INTERMEDIATE - 1, actual_out, ROWS * HIDDEN,
            rank_scratch, RANK) != 0);
    assert(ergo_ejwf_factor_forward(inputs, ROWS, &view,
            actual_mid, ROWS * INTERMEDIATE, actual_out, ROWS * HIDDEN - 1,
            rank_scratch, RANK) != 0);
    assert(ergo_ejwf_factor_forward(inputs, ROWS, &view,
            actual_mid, ROWS * INTERMEDIATE, actual_out, ROWS * HIDDEN,
            rank_scratch, RANK - 1) != 0);
    ergo_ejwf_view_t invalid = view;
    invalid.header.rank = 0;
    assert(ergo_ejwf_factor_forward(inputs, ROWS, &invalid,
            actual_mid, ROWS * INTERMEDIATE, actual_out, ROWS * HIDDEN,
            rank_scratch, RANK) != 0);

    puts("EJWF factor operator matches independent tiny dense oracle");
    return 0;
}
