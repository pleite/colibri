#ifndef ERGO_EJWF_FACTOR_CPU_H
#define ERGO_EJWF_FACTOR_CPU_H

#include <stddef.h>
#include "ejwf_v1.h"

/* Evaluate one EJWF v1 expert MLP operator on [rows, hidden] FP32 inputs.
 * `mid` and `outputs` are caller-owned row-major buffers; `rank_scratch`
 * must hold at least header.rank FP32 values. `view` must come from a
 * successfully validated EJWF buffer/file. The caller retains all buffers. */
int ergo_ejwf_factor_forward(const float *inputs, size_t rows,
                             const ergo_ejwf_view_t *view,
                             float *mid, size_t mid_capacity,
                             float *outputs, size_t output_capacity,
                             float *rank_scratch, size_t scratch_capacity);

#endif
