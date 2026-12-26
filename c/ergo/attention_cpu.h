#ifndef ERGO_ATTENTION_CPU_H
#define ERGO_ATTENTION_CPU_H

#include <stddef.h>
#include <stdint.h>
#include "compute_backend.h"
#include "kv_cache.h"

typedef struct {
    size_t hidden;
    size_t query_heads;
    size_t kv_heads;
    size_t head_dim;
    size_t sliding_window; /* 0 means full attention */
    double rope_theta;
    float rms_norm_eps;
    int use_rope;
} ergo_attention_shape_t;

typedef struct {
    int layer_id;
    const float *input_norm_scale_f32;       /* [hidden] */
    const uint16_t *qkv_weight_bf16;         /* output-major [qkv_width, hidden] */
    size_t qkv_weight_elements;
    uint8_t qkv_device_cached;
    const float *q_norm_scale_f32;           /* [head_dim] */
    const float *k_norm_scale_f32;           /* [head_dim] */
    const uint16_t *output_weight_bf16;      /* output-major [hidden, hidden] */
    size_t output_weight_elements;
    uint8_t output_device_cached;
    uint8_t small_weights_validated;
    const float *post_norm_scale_f32;        /* [hidden] */
    const float *residual_gate_scale_f32;    /* [hidden] */
} ergo_attention_weights_t;

typedef struct {
    uint16_t *qkv_bf16;           /* optional [rows, qkv_width] after fused projection */
    size_t qkv_capacity;
    uint16_t *query_bf16;         /* optional [rows, query_heads * head_dim] after Q norm/RoPE */
    size_t query_capacity;
    uint16_t *key_bf16;           /* optional [rows, kv_heads * head_dim] after K norm/RoPE */
    size_t key_capacity;
    uint16_t *value_bf16;         /* optional [rows, kv_heads * head_dim] */
    size_t value_capacity;
    uint16_t *attention_probabilities_bf16; /* optional [rows, query_heads, cache_capacity] */
    size_t attention_probabilities_capacity;
    uint16_t *context_bf16;       /* optional [rows, hidden] before output projection */
    size_t context_capacity;
    uint16_t *projected_bf16;     /* optional [rows, hidden] after output projection */
    size_t projected_capacity;
} ergo_attention_trace_t;

/* Process rows in order, updating this layer's KV state token by token.
 * position_ids drive RoPE; cache_position_ids are strictly increasing cache/mask
 * positions and may differ for padded batches. token_valid is optional; a zero
 * masks that key while its cache position still advances. Input/output use F32
 * residual-stream values; branch projections/cache are BF16.
 * On an execution-time failure, discard the cache; earlier rows may already be committed. */
int ergo_attention_forward(const ergo_attention_shape_t *shape,
                           const ergo_attention_weights_t *weights,
                           const float *residual_f32,
                           const uint64_t *position_ids,
                           const uint64_t *cache_position_ids,
                           const uint8_t *token_valid,
                           size_t rows,
                           ergo_kv_cache_t *cache,
                           float *output_f32,
                           size_t output_capacity);

/* Diagnostic variant; traces are optional and capacity checked. */
int ergo_attention_forward_traced(const ergo_attention_shape_t *shape,
                                  const ergo_attention_weights_t *weights,
                                  const float *residual_f32,
                                  const uint64_t *position_ids,
                                  const uint64_t *cache_position_ids,
                                  const uint8_t *token_valid,
                                  size_t rows,
                                  ergo_kv_cache_t *cache,
                                  float *output_f32,
                                  size_t output_capacity,
                                  ergo_attention_trace_t *trace);

int ergo_attention_forward_with_backend(const ergo_attention_shape_t *shape,
                                        const ergo_attention_weights_t *weights,
                                        const float *residual_f32,
                                        const uint64_t *position_ids,
                                        const uint64_t *cache_position_ids,
                                        const uint8_t *token_valid,
                                        size_t rows, ergo_kv_cache_t *cache,
                                        float *output_f32, size_t output_capacity,
                                        const ergo_compute_backend_t *backend);
int ergo_attention_forward_traced_with_backend(
    const ergo_attention_shape_t *shape, const ergo_attention_weights_t *weights,
    const float *residual_f32, const uint64_t *position_ids,
    const uint64_t *cache_position_ids, const uint8_t *token_valid,
    size_t rows, ergo_kv_cache_t *cache, float *output_f32,
    size_t output_capacity, ergo_attention_trace_t *trace,
    const ergo_compute_backend_t *backend);

#endif
