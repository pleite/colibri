#define _POSIX_C_SOURCE 200809L
#include "layer_cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int verbose_progress_enabled(void) {
    const char *value = getenv("ERGO_VERBOSE_PROGRESS");
    return value && value[0] && strcmp(value, "0") != 0;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

int ergo_decoder_layer_forward_with_backend(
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
    ergo_moe_trace_t *moe_trace,
    const ergo_compute_backend_t *backend) {
    size_t elements, bytes, hidden;
    if (!attention_shape || !attention_weights || !residual_f32 ||
        !position_ids || !cache_position_ids || !kv_cache || !output_f32 || rows == 0 ||
        !checked_mul(rows, attention_shape->hidden, &elements) ||
        output_capacity < elements ||
        !checked_mul(elements, sizeof(float), &bytes)) return -1;

    if (mlp_type == ERGO_DECODER_MLP_DENSE) {
        if (layer_id != 0 || !dense_shape || !dense_weights ||
            moe_shape || moe_layer || load_expert || release_expert || moe_trace ||
            dense_shape->hidden != attention_shape->hidden ||
            dense_shape->rms_norm_eps != attention_shape->rms_norm_eps) return -1;
        hidden = dense_shape->hidden;
    } else if (mlp_type == ERGO_DECODER_MLP_MOE) {
        if (layer_id < 1 || layer_id >= 64 || dense_shape || dense_weights ||
            !moe_shape || !moe_layer || !load_expert || !release_expert ||
            moe_layer->layer_id != layer_id ||
            moe_shape->hidden != attention_shape->hidden ||
            moe_shape->rms_norm_eps != attention_shape->rms_norm_eps) return -1;
        hidden = moe_shape->hidden;
    } else {
        return -1;
    }

    if (hidden != attention_shape->hidden) return -1;
    ergo_attention_weights_t bound_attention = *attention_weights;
    bound_attention.layer_id = layer_id;
    ergo_dense_ffn_weights_t bound_dense;
    if (dense_weights) {
        bound_dense = *dense_weights;
        bound_dense.layer_id = layer_id;
    }
    float *after_attention = malloc(bytes);
    if (!after_attention) return -1;
    uint64_t attention_start = monotonic_ns();
    int result = ergo_attention_forward_with_backend(attention_shape,
            &bound_attention, residual_f32, position_ids, cache_position_ids,
            token_valid, rows, kv_cache, after_attention, elements, backend);
    uint64_t attention_end = monotonic_ns();
    uint64_t ffn_start = attention_end, ffn_end = attention_end;
    if (result == 0) {
        ffn_start = monotonic_ns();
        if (mlp_type == ERGO_DECODER_MLP_DENSE)
            result = ergo_dense_ffn_forward_with_backend(dense_shape,
                    &bound_dense, after_attention, rows, output_f32,
                    output_capacity, backend);
        else
            result = ergo_moe_forward_with_backend(moe_shape, moe_layer,
                    after_attention, rows, load_expert, release_expert,
                    provider_user, output_f32, output_capacity, moe_trace,
                    backend);
        ffn_end = monotonic_ns();
    }
    if (verbose_progress_enabled() &&
        (rows > 1 || (position_ids[0] % 16u) == 0)) {
        uint64_t attention_ns = attention_end >= attention_start
            ? attention_end - attention_start : 0;
        uint64_t ffn_ns = ffn_end >= ffn_start ? ffn_end - ffn_start : 0;
        fprintf(stderr,
                "[ergo-stage] layer=%d position=%llu rows=%zu attention_ms=%.3f ffn_ms=%.3f status=%s\n",
                layer_id, (unsigned long long)position_ids[0], rows,
                (double)attention_ns / 1e6, (double)ffn_ns / 1e6,
                result == 0 ? "ok" : "failed");
        fflush(stderr);
    }
    free(after_attention);
    return result;
}

int ergo_decoder_layer_forward(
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
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *moe_trace) {
    return ergo_decoder_layer_forward_with_backend(attention_shape,
            attention_weights, mlp_type, layer_id, dense_shape, dense_weights,
            moe_shape, moe_layer, residual_f32, position_ids,
            cache_position_ids, token_valid, rows, kv_cache, load_expert,
            release_expert, provider_user, output_f32, output_capacity,
            moe_trace, NULL);
}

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
    ergo_moe_trace_t *moe_trace) {
    if (!moe_layer) return -1;
    return ergo_decoder_layer_forward(attention_shape, attention_weights,
            ERGO_DECODER_MLP_MOE, moe_layer->layer_id, NULL, NULL,
            moe_shape, moe_layer, residual_f32, position_ids,
            cache_position_ids, token_valid,
            rows, kv_cache, load_expert, release_expert, provider_user,
            output_f32, output_capacity, moe_trace);
}
