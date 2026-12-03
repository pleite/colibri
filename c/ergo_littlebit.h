#ifndef ERGO_LITTLEBIT_H
#define ERGO_LITTLEBIT_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * CPU reference operator for ergo-littlebit-expert-v1.
 *
 * Matrix orientation follows Ergo's source forward: W is [input, output],
 * and output = X @ W. U_bits is [input, rank], V_bits is [rank, output].
 * Bits are row-major, least-significant-bit first; 0 means +1, 1 means -1.
 * Scales have lengths input, rank, and output respectively and are already
 * converted from serialized FP16 to float by the caller.
 *
 * This evaluates the two factor-space products directly. It never constructs
 * the dense [input, output] matrix. Temporary storage is one rank-sized row
 * per active CPU worker.
 * Returns 1 on success, 0 for invalid arguments, insufficient buffers, or OOM.
 */
static inline int ergo_littlebit_size_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0 && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static inline float ergo_littlebit_sign(const uint8_t *bits, size_t row_stride,
                                        size_t row, size_t col) {
    const size_t byte_index = row * row_stride + (col >> 3);
    const unsigned bit = (unsigned)((bits[byte_index] >> (col & 7u)) & 1u);
    return 1.0f - 2.0f * (float)bit;
}

static inline void ergo_littlebit_matmul_row(
    const float *x_row, size_t in, size_t out, size_t r,
    size_t u_stride, size_t v_stride,
    const uint8_t *u_bits, const uint8_t *v_bits,
    const float *scale_out, const float *scale_rank, const float *scale_in,
    float *workspace, float *y_row) {
    for (size_t k = 0; k < r; ++k) {
        float acc = 0.0f;
        for (size_t i = 0; i < in; ++i) {
            acc += x_row[i] * scale_out[i] *
                   ergo_littlebit_sign(u_bits, u_stride, i, k);
        }
        workspace[k] = acc * scale_rank[k];
    }

    for (size_t o = 0; o < out; ++o) {
        float acc = 0.0f;
        for (size_t k = 0; k < r; ++k) {
            acc += workspace[k] *
                   ergo_littlebit_sign(v_bits, v_stride, k, o);
        }
        y_row[o] = acc * scale_in[o];
    }
}

static inline int ergo_littlebit_matmul(
    const float *x, size_t x_count, int rows, int input_width,
    int output_width, int rank,
    const uint8_t *u_bits, size_t u_bytes,
    const uint8_t *v_bits, size_t v_bytes,
    const float *scale_out, size_t scale_out_count,
    const float *scale_rank, size_t scale_rank_count,
    const float *scale_in, size_t scale_in_count,
    float *y, size_t y_count) {
    if (!x || !u_bits || !v_bits || !scale_out || !scale_rank ||
        !scale_in || !y || rows <= 0 || input_width <= 0 ||
        output_width <= 0 || rank <= 0) return 0;

    const size_t s = (size_t)rows;
    const size_t in = (size_t)input_width;
    const size_t out = (size_t)output_width;
    const size_t r = (size_t)rank;
    const size_t u_stride = (r + 7u) / 8u;
    const size_t v_stride = (out + 7u) / 8u;
    size_t need_x, need_y, need_u, need_v;
    if (!ergo_littlebit_size_mul(s, in, &need_x) ||
        !ergo_littlebit_size_mul(s, out, &need_y) ||
        !ergo_littlebit_size_mul(in, u_stride, &need_u) ||
        !ergo_littlebit_size_mul(r, v_stride, &need_v)) return 0;
    if (x_count < need_x || y_count < need_y ||
        u_bytes < need_u || v_bytes < need_v ||
        scale_out_count < in || scale_rank_count < r || scale_in_count < out) return 0;

    size_t workspace_bytes;
    if (!ergo_littlebit_size_mul(r, sizeof(float), &workspace_bytes)) return 0;
#ifdef _OPENMP
    int workspace_ok = 1;
#pragma omp parallel if(rows > 1) shared(workspace_ok)
    {
        float *workspace = (float *)malloc(workspace_bytes);
        if (!workspace) {
#pragma omp atomic write
            workspace_ok = 0;
        }
#pragma omp barrier
        if (workspace_ok) {
#pragma omp for schedule(static)
            for (int row = 0; row < rows; ++row) {
                ergo_littlebit_matmul_row(
                    x + (size_t)row * in, in, out, r,
                    u_stride, v_stride, u_bits, v_bits, scale_out,
                    scale_rank, scale_in, workspace,
                    y + (size_t)row * out);
            }
        }
        free(workspace);
    }
    if (!workspace_ok) return 0;
#else
    float *workspace = (float *)malloc(workspace_bytes);
    if (!workspace) return 0;
    for (int row = 0; row < rows; ++row) {
        ergo_littlebit_matmul_row(
            x + (size_t)row * in, in, out, r,
            u_stride, v_stride, u_bits, v_bits, scale_out,
            scale_rank, scale_in, workspace, y + (size_t)row * out);
    }
    free(workspace);
#endif
    return 1;
}

#endif
