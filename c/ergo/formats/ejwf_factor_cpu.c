#include "ejwf_factor_cpu.h"
#include "../../ergo_math.h"
#include <stdint.h>
#include <stddef.h>

static int checked_product(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0 && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

int ergo_ejwf_factor_forward(const float *inputs, size_t rows,
                             const ergo_ejwf_view_t *view,
                             float *mid, size_t mid_capacity,
                             float *outputs, size_t output_capacity,
                             float *rank_scratch, size_t scratch_capacity) {
    if (!inputs || !view || !mid || !outputs || !rank_scratch || rows == 0 ||
        !view->a_up_bf16 || !view->a_down_t_bf16 || !view->b_shared_bf16 ||
        view->header.hidden == 0 || view->header.intermediate == 0 ||
        view->header.rank == 0) return -1;

    size_t hidden = (size_t)view->header.hidden;
    size_t intermediate = (size_t)view->header.intermediate;
    size_t rank = (size_t)view->header.rank;
    size_t mid_needed, output_needed;
    if (!checked_product(rows, intermediate, &mid_needed) ||
        !checked_product(rows, hidden, &output_needed) ||
        mid_capacity < mid_needed || output_capacity < output_needed ||
        scratch_capacity < rank) return -1;

    for (size_t row = 0; row < rows; ++row) {
        const float *x = inputs + row * hidden;
        float *row_mid = mid + row * intermediate;
        float *row_out = outputs + row * hidden;

        /* Up projection: X @ A_up @ B_shared, with A_up [H,R], B [R,I]. */
        for (size_t k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (size_t h = 0; h < hidden; ++h)
                acc += (double)x[h] * ergo_math_bf16_to_f32(
                    view->a_up_bf16[h * rank + k]);
            rank_scratch[k] = (float)acc;
        }
        for (size_t i = 0; i < intermediate; ++i) {
            double acc = 0.0;
            for (size_t k = 0; k < rank; ++k)
                acc += (double)rank_scratch[k] * ergo_math_bf16_to_f32(
                    view->b_shared_bf16[k * intermediate + i]);
            float value = (float)acc;
            row_mid[i] = value > 0.0f ? value * value : 0.0f;
        }

        /* Down projection: M @ B_shared.T @ A_downT.T, A_downT [H,R]. */
        for (size_t k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (size_t i = 0; i < intermediate; ++i)
                acc += (double)row_mid[i] * ergo_math_bf16_to_f32(
                    view->b_shared_bf16[k * intermediate + i]);
            rank_scratch[k] = (float)acc;
        }
        for (size_t h = 0; h < hidden; ++h) {
            double acc = 0.0;
            for (size_t k = 0; k < rank; ++k)
                acc += (double)rank_scratch[k] * ergo_math_bf16_to_f32(
                    view->a_down_t_bf16[h * rank + k]);
            row_out[h] = (float)acc;
        }
    }
    return 0;
}
