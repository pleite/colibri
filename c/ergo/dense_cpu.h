#ifndef ERGO_DENSE_CPU_H
#define ERGO_DENSE_CPU_H

#include <stddef.h>
#include <stdint.h>
#include "compute_backend.h"

#define ERGO_DENSE_MAX_ROWS 64

typedef struct {
    size_t hidden;
    size_t intermediate;
    float rms_norm_eps;
} ergo_dense_ffn_shape_t;

typedef struct {
    int layer_id;
    const float *pre_ffn_norm_scale_f32;       /* [hidden] */
    const uint16_t *up_weight_bf16;            /* output-major [intermediate, hidden] */
    size_t up_weight_elements;
    uint8_t up_device_cached;
    const uint16_t *down_weight_bf16;          /* output-major [hidden, intermediate] */
    size_t down_weight_elements;
    uint8_t down_device_cached;
    const float *post_ffn_norm_scale_f32;      /* [hidden] */
    const float *post_ffn_residual_scale_f32;  /* [hidden] */
    uint8_t small_weights_validated;
} ergo_dense_ffn_weights_t;

/* Dense Ergo MLP branch from post-attention F32 residual through the
 * pre/post RMSNorms, BF16 projections, ReLU², and learned residual gate. */
int ergo_dense_ffn_forward(const ergo_dense_ffn_shape_t *shape,
                           const ergo_dense_ffn_weights_t *weights,
                           const float *residual_f32,
                           size_t rows,
                           float *output_f32,
                           size_t output_capacity);
int ergo_dense_ffn_forward_with_backend(
    const ergo_dense_ffn_shape_t *shape, const ergo_dense_ffn_weights_t *weights,
    const float *residual_f32, size_t rows, float *output_f32,
    size_t output_capacity, const ergo_compute_backend_t *backend);

#endif
