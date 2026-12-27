#include "attention_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ERGO_ATTENTION_MAX_ROWS 64

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int finite_f32(const float *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

static int finite_bf16(const uint16_t *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if ((values[i] & 0x7f80u) == 0x7f80u) return 0;
    return 1;
}

static float sigmoid_f32(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    float exp_value = expf(value);
    return exp_value / (1.0f + exp_value);
}

static float softplus_f32(float value) {
    return fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
}

static void rms_norm_f32_to_bf16(const float *input, const float *scale,
                                 size_t width, float eps, uint16_t *output) {
    float sum_sq = 0.0f;
    for (size_t i = 0; i < width; ++i) sum_sq += input[i] * input[i];
    float inv = 1.0f / sqrtf(sum_sq / (float)width + eps);
    for (size_t i = 0; i < width; ++i)
        output[i] = f32_to_bf16((input[i] * inv) * scale[i]);
}

static void rms_norm_bf16_to_bf16(uint16_t *values, const float *scale,
                                  size_t width, float eps) {
    float sum_sq = 0.0f;
    for (size_t i = 0; i < width; ++i) {
        float value = bf16_to_f32(values[i]);
        sum_sq += value * value;
    }
    float inv = 1.0f / sqrtf(sum_sq / (float)width + eps);
    for (size_t i = 0; i < width; ++i)
        values[i] = f32_to_bf16((bf16_to_f32(values[i]) * inv) * scale[i]);
}

static int linear_bf16_outmajor(const ergo_compute_backend_t *backend,
                                const ergo_compute_weight_key_t *key,
                                const uint16_t *input, size_t rows,
                                size_t input_width, const uint16_t *weights,
                                size_t output_width, uint16_t *output) {
    if (backend && backend->bf16_linear)
        return backend->bf16_linear(backend->user, key, input, rows, input_width,
                weights, output_width, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, output);
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float acc = 0.0f;
            for (size_t in = 0; in < input_width; ++in)
                acc += bf16_to_f32(input[row * input_width + in]) *
                       bf16_to_f32(weights[out * input_width + in]);
            output[row * output_width + out] = f32_to_bf16(acc);
        }
    return 0;
}

static void rope_head(uint16_t *values, uint64_t position,
                      size_t head_dim, double theta) {
    for (size_t even = 0; even < head_dim; even += 2) {
        /* Transformers builds inv_freq in FP32, then multiplies positions
         * after promoting the stored frequencies to FP64. */
        float exponent = (float)even / (float)head_dim;
        float inv_freq_f32 = 1.0f / powf((float)theta, exponent);
        double angle = (double)position * (double)inv_freq_f32;
        /* ErgoRotaryEmbedding keeps cos/sin in FP32; only the rotated Q/K
         * values are rounded back to BF16. */
        float cos_value = (float)cos(angle);
        float sin_value = (float)sin(angle);
        float x0 = bf16_to_f32(values[even]);
        float x1 = bf16_to_f32(values[even + 1]);
        values[even] = f32_to_bf16(x0 * cos_value - x1 * sin_value);
        values[even + 1] = f32_to_bf16(x1 * cos_value + x0 * sin_value);
    }
}

static int validate(const ergo_attention_shape_t *s,
                    const ergo_attention_weights_t *w,
                    const ergo_kv_cache_t *cache, size_t rows,
                    const ergo_compute_backend_t *backend) {
    size_t hidden_from_heads, qkv_width, qkv_elements, output_elements;
    if (!s || !w || !cache || rows == 0 || rows > ERGO_ATTENTION_MAX_ROWS ||
        s->hidden == 0 || s->query_heads == 0 || s->kv_heads == 0 ||
        s->head_dim == 0 || s->query_heads % s->kv_heads != 0 ||
        s->kv_heads > SIZE_MAX / 2 ||
        s->query_heads > SIZE_MAX - 2 * s->kv_heads ||
        !checked_mul(s->query_heads, s->head_dim, &hidden_from_heads) ||
        hidden_from_heads != s->hidden ||
        (s->use_rope != 0 && s->use_rope != 1) ||
        (s->head_dim % 2 != 0 && s->use_rope) ||
        !(s->rms_norm_eps > 0.0f) || !isfinite(s->rms_norm_eps) ||
        (s->use_rope && (!(s->rope_theta > 1.0) || !isfinite(s->rope_theta))) ||
        ((s->sliding_window != 0) != (cache->sliding != 0)) ||
        (s->sliding_window && cache->capacity != s->sliding_window) ||
        cache->count > cache->capacity || cache->capacity == 0 ||
        cache->start >= cache->capacity ||
        cache->kv_heads != s->kv_heads || cache->head_dim != s->head_dim ||
        !cache->positions || !cache->valid || !cache->keys_bf16 || !cache->values_bf16)
        return 0;
    if (!checked_mul(s->query_heads + 2 * s->kv_heads, s->head_dim, &qkv_width) ||
        !checked_mul(qkv_width, s->hidden, &qkv_elements) ||
        !checked_mul(s->hidden, s->hidden, &output_elements) ||
        w->qkv_weight_elements != qkv_elements ||
        w->output_weight_elements != output_elements ||
        !w->input_norm_scale_f32 ||
        (!w->qkv_weight_bf16 && !w->qkv_device_cached) ||
        !w->q_norm_scale_f32 || !w->k_norm_scale_f32 ||
        (!w->output_weight_bf16 && !w->output_device_cached) ||
        !w->post_norm_scale_f32 ||
        !w->residual_gate_scale_f32 ||
        ((w->qkv_device_cached || w->output_device_cached) &&
         (!backend || !backend->bf16_linear)) ||
        (w->qkv_weight_bf16 &&
         !finite_bf16(w->qkv_weight_bf16, qkv_elements)) ||
        (w->output_weight_bf16 &&
         !finite_bf16(w->output_weight_bf16, output_elements)) ||
        (!w->small_weights_validated &&
         (!finite_f32(w->input_norm_scale_f32, s->hidden) ||
          !finite_f32(w->q_norm_scale_f32, s->head_dim) ||
          !finite_f32(w->k_norm_scale_f32, s->head_dim) ||
          !finite_f32(w->post_norm_scale_f32, s->hidden) ||
          !finite_f32(w->residual_gate_scale_f32, s->hidden)))) return 0;
    return 1;
}

static int ergo_attention_forward_impl(const ergo_attention_shape_t *shape,
                                       const ergo_attention_weights_t *weights,
                                       const float *residual_f32,
                                       const uint64_t *position_ids,
                                       const uint64_t *cache_position_ids,
                                       const uint8_t *token_valid,
                                       size_t rows,
                                       ergo_kv_cache_t *cache,
                                       float *output_f32,
                                       size_t output_capacity,
                                       ergo_attention_trace_t *trace,
                                       const ergo_compute_backend_t *backend) {
    size_t output_elements, qkv_width, qkv_elements, q_width, kv_width, cache_row_width;
    size_t input_bytes, qkv_bytes, q_bytes, kv_bytes, context_bytes, score_bytes;
    size_t probability_bytes, probability_trace_count;
    if (!shape || !weights || !residual_f32 || !position_ids ||
        !cache_position_ids || !cache ||
        !output_f32 || !validate(shape, weights, cache, rows, backend) ||
        !checked_mul(rows, shape->hidden, &output_elements) ||
        output_capacity < output_elements ||
        (trace && ((trace->context_bf16 && trace->context_capacity < output_elements) ||
                   (trace->projected_bf16 && trace->projected_capacity < output_elements))) ||
        !checked_mul(shape->query_heads + 2 * shape->kv_heads,
                     shape->head_dim, &qkv_width) ||
        !checked_mul(rows, qkv_width, &qkv_elements) ||
        !checked_mul(shape->query_heads, shape->head_dim, &q_width) ||
        !checked_mul(shape->kv_heads, shape->head_dim, &kv_width) ||
        !checked_mul(cache->kv_heads, cache->head_dim, &cache_row_width) ||
        !checked_mul(output_elements, sizeof(uint16_t), &input_bytes) ||
        !checked_mul(qkv_elements, sizeof(uint16_t), &qkv_bytes) ||
        !checked_mul(q_width, sizeof(uint16_t), &q_bytes) ||
        !checked_mul(kv_width, sizeof(uint16_t), &kv_bytes) ||
        !checked_mul(output_elements, sizeof(uint16_t), &context_bytes) ||
        !checked_mul(cache->capacity, sizeof(float), &score_bytes) ||
        !checked_mul(cache->capacity, sizeof(uint16_t), &probability_bytes)) return -1;

    size_t qkv_trace_count, query_trace_count, kv_trace_count;
    if (!checked_mul(rows, qkv_width, &qkv_trace_count) ||
        !checked_mul(rows, q_width, &query_trace_count) ||
        !checked_mul(rows, kv_width, &kv_trace_count) ||
        !checked_mul(shape->query_heads, cache->capacity, &probability_trace_count) ||
        !checked_mul(rows, probability_trace_count, &probability_trace_count) ||
        (trace && ((trace->qkv_bf16 && trace->qkv_capacity < qkv_trace_count) ||
                   (trace->query_bf16 && trace->query_capacity < query_trace_count) ||
                   (trace->key_bf16 && trace->key_capacity < kv_trace_count) ||
                   (trace->value_bf16 && trace->value_capacity < kv_trace_count) ||
                   (trace->attention_probabilities_bf16 &&
                    trace->attention_probabilities_capacity < probability_trace_count)))) return -1;

    if (!cache->sliding && rows > cache->capacity - cache->count) return -1;
    uint64_t previous = cache->last_position;
    int has_previous = cache->has_last_position;
    for (size_t r = 0; r < rows; ++r) {
        if ((token_valid && token_valid[r] > 1) ||
            (has_previous && cache_position_ids[r] <= previous)) return -1;
        previous = cache_position_ids[r];
        has_previous = 1;
    }
    if (!finite_f32(residual_f32, output_elements)) return -1;

    uint16_t *input_bf16 = malloc(input_bytes);
    uint16_t *qkv = malloc(qkv_bytes);
    uint16_t *q = malloc(q_bytes);
    uint16_t *k = malloc(kv_bytes);
    uint16_t *v = malloc(kv_bytes);
    uint16_t *context = malloc(context_bytes);
    uint16_t *projected = malloc(input_bytes);
    float *scores = malloc(score_bytes);
    uint16_t *probabilities = malloc(probability_bytes);
    if (!input_bf16 || !qkv || !q || !k || !v || !context || !projected ||
        !scores || !probabilities) {
        free(input_bf16); free(qkv); free(q); free(k); free(v);
        free(context); free(projected); free(scores); free(probabilities);
        return -1;
    }

    int result = -1;
    const float attention_scale = 1.0f / sqrtf((float)shape->head_dim);
    const size_t groups = shape->query_heads / shape->kv_heads;
    const ergo_compute_weight_key_t qkv_key = {
        .layer_id = weights->layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_ATTN_QKV,
    };
    const ergo_compute_weight_key_t output_key = {
        .layer_id = weights->layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_ATTN_OUT,
    };
    for (size_t row = 0; row < rows; ++row)
        rms_norm_f32_to_bf16(residual_f32 + row * shape->hidden,
                weights->input_norm_scale_f32, shape->hidden,
                shape->rms_norm_eps, input_bf16 + row * shape->hidden);
    if (linear_bf16_outmajor(backend, &qkv_key, input_bf16, rows, shape->hidden,
            weights->qkv_weight_bf16, qkv_width, qkv) != 0 ||
        !finite_bf16(qkv, qkv_elements)) goto cleanup;
    if (trace && trace->qkv_bf16)
        memcpy(trace->qkv_bf16, qkv, qkv_bytes);

    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *qkv_row = qkv + row * qkv_width;
        memcpy(q, qkv_row, q_width * sizeof(uint16_t));
        memcpy(k, qkv_row + q_width, kv_width * sizeof(uint16_t));
        memcpy(v, qkv_row + q_width + kv_width, kv_width * sizeof(uint16_t));
        for (size_t head = 0; head < shape->query_heads; ++head)
            rms_norm_bf16_to_bf16(q + head * shape->head_dim,
                    weights->q_norm_scale_f32, shape->head_dim,
                    shape->rms_norm_eps);
        for (size_t head = 0; head < shape->kv_heads; ++head)
            rms_norm_bf16_to_bf16(k + head * shape->head_dim,
                    weights->k_norm_scale_f32, shape->head_dim,
                    shape->rms_norm_eps);
        if (shape->use_rope) {
            for (size_t head = 0; head < shape->query_heads; ++head)
                rope_head(q + head * shape->head_dim, position_ids[row],
                          shape->head_dim, shape->rope_theta);
            for (size_t head = 0; head < shape->kv_heads; ++head)
                rope_head(k + head * shape->head_dim, position_ids[row],
                          shape->head_dim, shape->rope_theta);
        }
        if (!finite_bf16(q, q_width) || !finite_bf16(k, kv_width) ||
            !finite_bf16(v, kv_width)) goto cleanup;
        if (trace && trace->query_bf16)
            memcpy(trace->query_bf16 + row * q_width, q, q_bytes);
        if (trace && trace->key_bf16)
            memcpy(trace->key_bf16 + row * kv_width, k, kv_bytes);
        if (trace && trace->value_bf16)
            memcpy(trace->value_bf16 + row * kv_width, v, kv_bytes);
        if (ergo_kv_cache_append_masked(cache, cache_position_ids[row], k, v,
                token_valid ? token_valid[row] : 1) != 0) goto cleanup;

        for (size_t q_head = 0; q_head < shape->query_heads; ++q_head) {
            size_t kv_head = q_head / groups;
            float max_score = -INFINITY;
            size_t allowed = 0;
            memset(probabilities, 0, probability_bytes);
            for (size_t entry = 0; entry < cache->count; ++entry) {
                size_t physical = (cache->start + entry) % cache->capacity;
                uint64_t key_position = cache->positions[physical];
                int in_window = !shape->sliding_window ||
                    (cache_position_ids[row] >= key_position &&
                     cache_position_ids[row] - key_position < shape->sliding_window);
                if (!cache->valid[physical] || key_position > cache_position_ids[row] || !in_window) {
                    scores[entry] = -INFINITY;
                    continue;
                }
                const uint16_t *key = cache->keys_bf16 + physical * cache_row_width +
                                      kv_head * shape->head_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < shape->head_dim; ++d)
                    dot += bf16_to_f32(q[q_head * shape->head_dim + d]) *
                           bf16_to_f32(key[d]);
                /* HF eager attention's BF16 matmul result is rounded before
                 * the BF16 scaled-score multiply. Preserve both boundaries. */
                float dot_bf16 = bf16_to_f32(f32_to_bf16(dot));
                scores[entry] = bf16_to_f32(
                        f32_to_bf16(dot_bf16 * attention_scale));
                if (!isfinite(scores[entry])) goto cleanup;
                if (scores[entry] > max_score) max_score = scores[entry];
                allowed++;
            }
            if (allowed) {
                float denominator = 0.0f;
                for (size_t entry = 0; entry < cache->count; ++entry)
                    if (isfinite(scores[entry]))
                        denominator += expf(scores[entry] - max_score);
                if (!(denominator > 0.0f) || !isfinite(denominator)) goto cleanup;
                for (size_t entry = 0; entry < cache->count; ++entry)
                    if (isfinite(scores[entry]))
                        probabilities[entry] = f32_to_bf16(
                                expf(scores[entry] - max_score) / denominator);
            }
            if (trace && trace->attention_probabilities_bf16) {
                size_t offset = (row * shape->query_heads + q_head) * cache->capacity;
                memcpy(trace->attention_probabilities_bf16 + offset,
                       probabilities, probability_bytes);
            }
            for (size_t d = 0; d < shape->head_dim; ++d) {
                float context_value = 0.0f;
                for (size_t entry = 0; entry < cache->count; ++entry) {
                    if (probabilities[entry] == 0) continue;
                    size_t physical = (cache->start + entry) % cache->capacity;
                    const uint16_t *value = cache->values_bf16 + physical * cache_row_width +
                                            kv_head * shape->head_dim;
                    context_value += bf16_to_f32(probabilities[entry]) * bf16_to_f32(value[d]);
                }
                context[row * shape->hidden + q_head * shape->head_dim + d] =
                    f32_to_bf16(context_value);
            }
        }
        if (!finite_bf16(context + row * shape->hidden, shape->hidden)) goto cleanup;
        if (trace && trace->context_bf16)
            memcpy(trace->context_bf16 + row * shape->hidden,
                   context + row * shape->hidden,
                   shape->hidden * sizeof(uint16_t));
    }

    if (linear_bf16_outmajor(backend, &output_key, context, rows, shape->hidden,
            weights->output_weight_bf16, shape->hidden, projected) != 0 ||
        !finite_bf16(projected, output_elements)) goto cleanup;
    if (trace && trace->projected_bf16)
        memcpy(trace->projected_bf16, projected, input_bytes);
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *projected_row = projected + row * shape->hidden;
        float sum_sq = 0.0f;
        for (size_t h = 0; h < shape->hidden; ++h) {
            float value = bf16_to_f32(projected_row[h]);
            sum_sq += value * value;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)shape->hidden + shape->rms_norm_eps);
        for (size_t h = 0; h < shape->hidden; ++h) {
            float normalized = (bf16_to_f32(projected_row[h]) * inv) *
                               weights->post_norm_scale_f32[h];
            float gate = sigmoid_f32(weights->residual_gate_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                    expf(-0.5f * softplus_f32(weights->residual_gate_scale_f32[h]));
            float result_value = gate * normalized +
                    residual_gate * residual_f32[row * shape->hidden + h];
            if (!isfinite(result_value)) goto cleanup;
            output_f32[row * shape->hidden + h] = result_value;
        }
    }
    result = 0;

cleanup:
    free(input_bf16); free(qkv); free(q); free(k); free(v);
    free(context); free(projected); free(scores); free(probabilities);
    return result;
}

int ergo_attention_forward(const ergo_attention_shape_t *shape,
                           const ergo_attention_weights_t *weights,
                           const float *residual_f32,
                           const uint64_t *position_ids,
                           const uint64_t *cache_position_ids,
                           const uint8_t *token_valid,
                           size_t rows,
                           ergo_kv_cache_t *cache,
                           float *output_f32,
                           size_t output_capacity) {
    return ergo_attention_forward_with_backend(shape, weights, residual_f32,
            position_ids, cache_position_ids, token_valid, rows, cache,
            output_f32, output_capacity, NULL);
}

int ergo_attention_forward_with_backend(
    const ergo_attention_shape_t *shape, const ergo_attention_weights_t *weights,
    const float *residual_f32, const uint64_t *position_ids,
    const uint64_t *cache_position_ids, const uint8_t *token_valid,
    size_t rows, ergo_kv_cache_t *cache, float *output_f32,
    size_t output_capacity, const ergo_compute_backend_t *backend) {
    return ergo_attention_forward_impl(shape, weights, residual_f32,
            position_ids, cache_position_ids, token_valid, rows, cache, output_f32,
            output_capacity, NULL, backend);
}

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
                                  ergo_attention_trace_t *trace) {
    return ergo_attention_forward_traced_with_backend(shape, weights,
            residual_f32, position_ids, cache_position_ids, token_valid, rows,
            cache, output_f32, output_capacity, trace, NULL);
}

int ergo_attention_forward_traced_with_backend(
    const ergo_attention_shape_t *shape, const ergo_attention_weights_t *weights,
    const float *residual_f32, const uint64_t *position_ids,
    const uint64_t *cache_position_ids, const uint8_t *token_valid,
    size_t rows, ergo_kv_cache_t *cache, float *output_f32,
    size_t output_capacity, ergo_attention_trace_t *trace,
    const ergo_compute_backend_t *backend) {
    return ergo_attention_forward_impl(shape, weights, residual_f32,
            position_ids, cache_position_ids, token_valid, rows, cache, output_f32,
            output_capacity, trace, backend);
}
