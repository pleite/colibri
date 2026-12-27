#ifndef ERGO_LAYER_CPU_H
#define ERGO_LAYER_CPU_H

#include <stddef.h>
#include <stdint.h>
#include "attention_cpu.h"
#include "dense_cpu.h"
#include "moe_cpu.h"

typedef enum {
    ERGO_DECODER_MLP_DENSE = 0,
    ERGO_DECODER_MLP_MOE = 1
} ergo_decoder_mlp_type_t;

/* Dispatch one checkpoint decoder layer: attention first, then dense MLP for
 * layer 0 or sparse MoE for layers 1-63. The caller supplies layer-specific
 * weights, attention mode, and KV cache selected from the resolved config.
 * Pass RoPE position IDs separately from monotonically increasing cache positions.
 * If the MLP fails after attention updated KV, discard that cache before retrying. */
int ergo_decoder_layer_forward(
    const ergo_attention_shape_t *attention_shape,
    const ergo_attention_weights_t *attention_weights,
    ergo_decoder_mlp_type_t mlp_type,
    int layer_id,
    const ergo_dense_ffn_shape_t *dense_shape,
    const ergo_dense_ffn_weights_t *dense_weights,
    const ergo_moe_shape_t *moe_shape,
    const ergo_moe_layer_weights_t *moe_layer,
    const float *residual_f32,
    const uint64_t *position_ids,
    const uint64_t *cache_position_ids,
    const uint8_t *token_valid,
    size_t rows,
    ergo_kv_cache_t *kv_cache,
    ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert,
    void *provider_user,
    float *output_f32,
    size_t output_capacity,
    ergo_moe_trace_t *moe_trace);
int ergo_decoder_layer_forward_with_backend(
    const ergo_attention_shape_t *attention_shape,
    const ergo_attention_weights_t *attention_weights,
    ergo_decoder_mlp_type_t mlp_type, int layer_id,
    const ergo_dense_ffn_shape_t *dense_shape,
    const ergo_dense_ffn_weights_t *dense_weights,
    const ergo_moe_shape_t *moe_shape,
    const ergo_moe_layer_weights_t *moe_layer,
    const float *residual_f32, const uint64_t *position_ids,
    const uint64_t *cache_position_ids, const uint8_t *token_valid,
    size_t rows, ergo_kv_cache_t *kv_cache,
    ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *moe_trace,
    const ergo_compute_backend_t *backend);

/* Convenience sparse-only entry point. */
int ergo_sparse_decoder_layer_forward(
    const ergo_attention_shape_t *attention_shape,
    const ergo_attention_weights_t *attention_weights,
    const ergo_moe_shape_t *moe_shape,
    const ergo_moe_layer_weights_t *moe_layer,
    const float *residual_f32,
    const uint64_t *position_ids,
    const uint64_t *cache_position_ids,
    const uint8_t *token_valid,
    size_t rows,
    ergo_kv_cache_t *kv_cache,
    ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert,
    void *provider_user,
    float *output_f32,
    size_t output_capacity,
    ergo_moe_trace_t *moe_trace);

#endif
