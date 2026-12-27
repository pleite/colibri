#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/attention_cpu.h"

enum { H = 4, QH = 2, KVH = 1, D = 2, QKV = (QH + 2 * KVH) * D, T = 3 };

typedef struct {
    uint16_t k[8][KVH * D];
    uint16_t v[8][KVH * D];
    uint64_t pos[8];
    uint8_t valid[8];
    size_t count;
    size_t capacity;
    int sliding;
} ref_cache_t;

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float sigmoid_ref(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    float exp_value = expf(value);
    return exp_value / (1.0f + exp_value);
}

static float softplus_ref(float value) {
    return fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
}

static void norm_f32_to_bf16(const float *x, const float *scale,
                             size_t n, float eps, uint16_t *y) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += x[i] * x[i];
    float inv = 1.0f / sqrtf(sum / (float)n + eps);
    for (size_t i = 0; i < n; ++i) y[i] = to_bf16((x[i] * inv) * scale[i]);
}

static void norm_bf16_to_bf16(const uint16_t *x, const float *scale,
                              size_t n, float eps, uint16_t *y) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float value = from_bf16(x[i]);
        sum += value * value;
    }
    float inv = 1.0f / sqrtf(sum / (float)n + eps);
    for (size_t i = 0; i < n; ++i)
        y[i] = to_bf16((from_bf16(x[i]) * inv) * scale[i]);
}

static void linear_outmajor(const uint16_t *x, size_t in,
                            const uint16_t *w, size_t out,
                            uint16_t *y) {
    for (size_t j = 0; j < out; ++j) {
        float sum = 0.0f;
        for (size_t i = 0; i < in; ++i)
            sum += from_bf16(x[i]) * from_bf16(w[j * in + i]);
        y[j] = to_bf16(sum);
    }
}

typedef struct {
    size_t calls;
    size_t multirow_calls;
    size_t max_rows;
} linear_backend_stats_t;

static int mock_bf16_linear(void *user, const ergo_compute_weight_key_t *key,
                            const uint16_t *input, size_t rows,
                            size_t input_width, const uint16_t *weights,
                            size_t output_width, int layout, uint16_t *output) {
    linear_backend_stats_t *stats = user;
    if (!key || !input || !weights || !output || rows == 0 ||
        layout != ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) return -1;
    stats->calls++;
    if (rows > 1) stats->multirow_calls++;
    if (rows > stats->max_rows) stats->max_rows = rows;
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float sum = 0.0f;
            for (size_t in = 0; in < input_width; ++in)
                sum += from_bf16(input[row * input_width + in]) *
                       from_bf16(weights[out * input_width + in]);
            output[row * output_width + out] = to_bf16(sum);
        }
    return 0;
}

static void rope_pair(uint16_t *x, uint64_t position, double theta) {
    for (size_t even = 0; even < D; even += 2) {
        float exponent = (float)even / (float)D;
        float inv_f32 = 1.0f / powf((float)theta, exponent);
        double angle = (double)position * (double)inv_f32;
        float cosine = (float)cos(angle);
        float sine = (float)sin(angle);
        float a = from_bf16(x[even]);
        float b = from_bf16(x[even + 1]);
        x[even] = to_bf16(a * cosine - b * sine);
        x[even + 1] = to_bf16(b * cosine + a * sine);
    }
}

static void append_ref(ref_cache_t *cache, uint64_t pos, const uint16_t *k,
                       const uint16_t *v, uint8_t valid) {
    if (cache->count == cache->capacity) {
        assert(cache->sliding);
        memmove(cache->k, cache->k + 1, (cache->count - 1) * sizeof(cache->k[0]));
        memmove(cache->v, cache->v + 1, (cache->count - 1) * sizeof(cache->v[0]));
        memmove(cache->pos, cache->pos + 1, (cache->count - 1) * sizeof(cache->pos[0]));
        memmove(cache->valid, cache->valid + 1, (cache->count - 1) * sizeof(cache->valid[0]));
        cache->count--;
    }
    memcpy(cache->k[cache->count], k, sizeof(cache->k[0]));
    memcpy(cache->v[cache->count], v, sizeof(cache->v[0]));
    cache->pos[cache->count] = pos;
    cache->valid[cache->count] = valid;
    cache->count++;
}

static void reference_attention(const ergo_attention_shape_t *s,
                                const ergo_attention_weights_t *w,
                                const float *residual, const uint64_t *positions,
                                const uint64_t *cache_positions,
                                const uint8_t *valid_rows, size_t rows,
                                ref_cache_t *cache, float *output) {
    const float scaling = 1.0f / sqrtf((float)D);
    for (size_t row = 0; row < rows; ++row) {
        uint16_t x[H], qkv[QKV], q[QH * D], k[KVH * D], v[KVH * D];
        uint16_t context[QH * D], projected[H];
        norm_f32_to_bf16(residual + row * H, w->input_norm_scale_f32,
                         H, s->rms_norm_eps, x);
        linear_outmajor(x, H, w->qkv_weight_bf16, QKV, qkv);
        memcpy(q, qkv, sizeof(q));
        memcpy(k, qkv + QH * D, sizeof(k));
        memcpy(v, qkv + QH * D + KVH * D, sizeof(v));
        for (size_t h = 0; h < QH; ++h)
            norm_bf16_to_bf16(q + h * D, w->q_norm_scale_f32, D,
                              s->rms_norm_eps, q + h * D);
        for (size_t h = 0; h < KVH; ++h)
            norm_bf16_to_bf16(k + h * D, w->k_norm_scale_f32, D,
                              s->rms_norm_eps, k + h * D);
        if (s->use_rope) {
            for (size_t h = 0; h < QH; ++h) rope_pair(q + h * D, positions[row], s->rope_theta);
            for (size_t h = 0; h < KVH; ++h) rope_pair(k + h * D, positions[row], s->rope_theta);
        }
        append_ref(cache, cache_positions[row], k, v, valid_rows ? valid_rows[row] : 1);

        for (size_t qh = 0; qh < QH; ++qh) {
            size_t kvh = qh / (QH / KVH);
            float scores[8], max_score = -INFINITY;
            size_t allowed = 0;
            for (size_t j = 0; j < cache->count; ++j) {
                int in_window = !s->sliding_window ||
                    (cache_positions[row] >= cache->pos[j] &&
                     cache_positions[row] - cache->pos[j] < s->sliding_window);
                if (!cache->valid[j] || cache->pos[j] > cache_positions[row] || !in_window) {
                    scores[j] = -INFINITY;
                    continue;
                }
                float dot = 0.0f;
                for (size_t d = 0; d < D; ++d)
                    dot += from_bf16(q[qh * D + d]) * from_bf16(cache->k[j][kvh * D + d]);
                float dot_bf16 = from_bf16(to_bf16(dot));
                scores[j] = from_bf16(to_bf16(dot_bf16 * scaling));
                if (scores[j] > max_score) max_score = scores[j];
                allowed++;
            }
            for (size_t d = 0; d < D; ++d) {
                float sum = 0.0f;
                if (allowed) {
                    float denom = 0.0f;
                    for (size_t j = 0; j < cache->count; ++j)
                        if (isfinite(scores[j])) denom += expf(scores[j] - max_score);
                    for (size_t j = 0; j < cache->count; ++j) if (isfinite(scores[j])) {
                        float p = expf(scores[j] - max_score) / denom;
                        sum += from_bf16(to_bf16(p)) *
                               from_bf16(cache->v[j][kvh * D + d]);
                    }
                }
                context[qh * D + d] = to_bf16(sum);
            }
        }
        linear_outmajor(context, QH * D, w->output_weight_bf16, H, projected);
        float sum_sq = 0.0f;
        for (size_t h = 0; h < H; ++h) {
            float value = from_bf16(projected[h]);
            sum_sq += value * value;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)H + s->rms_norm_eps);
        for (size_t h = 0; h < H; ++h) {
            float normalized = (from_bf16(projected[h]) * inv) *
                               w->post_norm_scale_f32[h];
            float gate = sigmoid_ref(w->residual_gate_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                expf(-0.5f * softplus_ref(w->residual_gate_scale_f32[h]));
            output[row * H + h] = gate * normalized +
                                  residual_gate * residual[row * H + h];
        }
    }
}

static void fill_weights(uint16_t *qkv, uint16_t *out) {
    for (size_t i = 0; i < QKV * H; ++i)
        qkv[i] = to_bf16((float)((int)(i * 3 % 9) - 4) * 0.125f);
    for (size_t i = 0; i < H * H; ++i)
        out[i] = to_bf16((float)((int)(i * 5 % 7) - 3) * 0.25f);
}

int main(void) {
    uint16_t qkv_weight[QKV * H], output_weight[H * H];
    fill_weights(qkv_weight, output_weight);
    const float input_norm[H] = {1.0f, 0.75f, 1.25f, 0.5f};
    const float q_norm[D] = {1.0f, 0.8f};
    const float k_norm[D] = {0.7f, 1.1f};
    const float post_norm[H] = {1.0f, 0.5f, 1.2f, 0.9f};
    const float gate[H] = {0.0f, -0.5f, 0.25f, 0.75f};
    const float residual[T * H] = {
        0.5f, -0.25f, 1.0f, 0.75f,
        -0.5f, 0.75f, 0.25f, -1.0f,
        1.25f, -0.5f, -0.75f, 0.25f
    };
    const uint64_t positions[T] = {0, 1, 2};
    const uint8_t valid[T] = {1, 0, 1};
    ergo_attention_weights_t weights = {
        .input_norm_scale_f32 = input_norm,
        .qkv_weight_bf16 = qkv_weight, .qkv_weight_elements = QKV * H,
        .q_norm_scale_f32 = q_norm, .k_norm_scale_f32 = k_norm,
        .output_weight_bf16 = output_weight, .output_weight_elements = H * H,
        .post_norm_scale_f32 = post_norm,
        .residual_gate_scale_f32 = gate
    };

    ergo_attention_shape_t modes[2] = {
        {.hidden=H, .query_heads=QH, .kv_heads=KVH, .head_dim=D,
         .sliding_window=0, .rope_theta=10000.0, .rms_norm_eps=1e-12f, .use_rope=0},
        {.hidden=H, .query_heads=QH, .kv_heads=KVH, .head_dim=D,
         .sliding_window=2, .rope_theta=10000.0, .rms_norm_eps=1e-12f, .use_rope=1}
    };

    for (size_t mode = 0; mode < 2; ++mode) {
        ergo_attention_shape_t shape = modes[mode];
        ergo_kv_cache_t cache;
        size_t global_capacity = shape.sliding_window ? 0 : 4;
        assert(ergo_kv_cache_init(&cache, KVH, D, global_capacity,
                                  shape.sliding_window) == 0);
        float actual[T * H], expected[T * H];
        ref_cache_t reference_cache = {0};
        reference_cache.capacity = shape.sliding_window ? shape.sliding_window : 4;
        reference_cache.sliding = shape.sliding_window != 0;
        reference_attention(&shape, &weights, residual, positions, positions, valid, T,
                           &reference_cache, expected);
        assert(ergo_attention_forward(&shape, &weights, residual, positions, positions, valid,
                T, &cache, actual, T * H) == 0);
        for (size_t i = 0; i < T * H; ++i)
            assert(fabsf(actual[i] - expected[i]) < 1e-6f);

        linear_backend_stats_t linear_stats = {0};
        ergo_compute_backend_t compute_backend = {
            .user = &linear_stats,
            .bf16_linear = mock_bf16_linear,
        };
        ergo_kv_cache_t backend_cache;
        assert(ergo_kv_cache_init(&backend_cache, KVH, D, global_capacity,
                                  shape.sliding_window) == 0);
        float backend_output[T * H];
        assert(ergo_attention_forward_with_backend(&shape, &weights, residual,
                positions, positions, valid, T, &backend_cache, backend_output,
                T * H, &compute_backend) == 0);
        assert(memcmp(actual, backend_output, sizeof(actual)) == 0);
        assert(linear_stats.calls == 2 && linear_stats.multirow_calls == 2 &&
               linear_stats.max_rows == T);
        assert(backend_cache.count == cache.count);
        for (size_t i = 0; i < cache.count; ++i) {
            uint16_t cpu_k[KVH * D], cpu_v[KVH * D];
            uint16_t backend_k[KVH * D], backend_v[KVH * D];
            uint64_t cpu_pos, backend_pos;
            uint8_t cpu_valid, backend_valid;
            assert(ergo_kv_cache_get(&cache, i, &cpu_pos, &cpu_valid,
                    cpu_k, cpu_v) == 0);
            assert(ergo_kv_cache_get(&backend_cache, i, &backend_pos,
                    &backend_valid, backend_k, backend_v) == 0);
            assert(cpu_pos == backend_pos && cpu_valid == backend_valid);
            assert(memcmp(cpu_k, backend_k, sizeof(cpu_k)) == 0);
            assert(memcmp(cpu_v, backend_v, sizeof(cpu_v)) == 0);
        }
        ergo_kv_cache_free(&backend_cache);

        ergo_kv_cache_t traced_cache;
        assert(ergo_kv_cache_init(&traced_cache, KVH, D, global_capacity,
                                  shape.sliding_window) == 0);
        float traced_output[T * H];
        uint16_t traced_qkv[T * QKV], traced_q[T * QH * D];
        uint16_t traced_k[T * KVH * D], traced_v[T * KVH * D];
        uint16_t traced_context[T * H], traced_projected[T * H];
        uint16_t traced_probabilities[T * QH * 4];
        size_t trace_cache_capacity = shape.sliding_window ? shape.sliding_window : 4;
        ergo_attention_trace_t trace = {
            .qkv_bf16 = traced_qkv, .qkv_capacity = T * QKV,
            .query_bf16 = traced_q, .query_capacity = T * QH * D,
            .key_bf16 = traced_k, .key_capacity = T * KVH * D,
            .value_bf16 = traced_v, .value_capacity = T * KVH * D,
            .attention_probabilities_bf16 = traced_probabilities,
            .attention_probabilities_capacity = T * QH * trace_cache_capacity,
            .context_bf16 = traced_context, .context_capacity = T * H,
            .projected_bf16 = traced_projected, .projected_capacity = T * H
        };
        assert(ergo_attention_forward_traced(&shape, &weights, residual,
                positions, positions, valid, T, &traced_cache, traced_output, T * H,
                &trace) == 0);
        assert(memcmp(actual, traced_output, sizeof(actual)) == 0);
        for (size_t i = 0; i < T * H; ++i) {
            assert((traced_context[i] & 0x7f80u) != 0x7f80u);
            assert((traced_projected[i] & 0x7f80u) != 0x7f80u);
        }
        for (size_t i = 0; i < T * QKV; ++i)
            assert((traced_qkv[i] & 0x7f80u) != 0x7f80u);
        for (size_t i = 0; i < T * QH * D; ++i)
            assert((traced_q[i] & 0x7f80u) != 0x7f80u);
        for (size_t i = 0; i < T * KVH * D; ++i) {
            assert((traced_k[i] & 0x7f80u) != 0x7f80u);
            assert((traced_v[i] & 0x7f80u) != 0x7f80u);
        }
        for (size_t row = 0; row < T; ++row)
            for (size_t head = 0; head < QH; ++head) {
                float probability_sum = 0.0f;
                size_t base = (row * QH + head) * trace_cache_capacity;
                for (size_t entry = 0; entry < trace_cache_capacity; ++entry)
                    probability_sum += from_bf16(traced_probabilities[base + entry]);
                assert(fabsf(probability_sum - 1.0f) < 0.02f);
            }
        ergo_kv_cache_free(&traced_cache);
        assert(cache.count == reference_cache.count);
        for (size_t i = 0; i < cache.count; ++i) {
            uint16_t got_k[KVH * D], got_v[KVH * D];
            uint64_t pos;
            uint8_t is_valid;
            assert(ergo_kv_cache_get(&cache, i, &pos, &is_valid, got_k, got_v) == 0);
            assert(pos == reference_cache.pos[i] && is_valid == reference_cache.valid[i]);
            assert(memcmp(got_k, reference_cache.k[i], sizeof(got_k)) == 0);
            assert(memcmp(got_v, reference_cache.v[i], sizeof(got_v)) == 0);
        }
        ergo_kv_cache_free(&cache);
    }

    ergo_kv_cache_t rejected_cache;
    assert(ergo_kv_cache_init(&rejected_cache, KVH, D, 4, 0) == 0);
    float rejected_output[T * H];
    const uint8_t bad_valid[T] = {1, 2, 1};
    assert(ergo_attention_forward(&modes[0], &weights, residual, positions,
            positions, bad_valid, T, &rejected_cache, rejected_output, T * H) != 0);
    assert(rejected_cache.count == 0);
    const uint64_t bad_cache_positions[T] = {0, 2, 1};
    assert(ergo_attention_forward(&modes[0], &weights, residual, positions,
            bad_cache_positions, valid, T, &rejected_cache, rejected_output, T * H) != 0);
    assert(rejected_cache.count == 0);
    assert(ergo_attention_forward(&modes[0], &weights, residual, positions,
            positions, valid, T, &rejected_cache, rejected_output, T * H - 1) != 0);
    assert(rejected_cache.count == 0);
    uint16_t short_trace_buffer[T * H];
    uint16_t short_probability_buffer[T * QH * 4];
    ergo_attention_trace_t short_trace = {
        .attention_probabilities_bf16 = short_probability_buffer,
        .attention_probabilities_capacity = T * QH * 4 - 1,
        .context_bf16 = NULL, .context_capacity = T * H - 1,
        .projected_bf16 = short_trace_buffer,
        .projected_capacity = T * H - 1
    };
    assert(ergo_attention_forward_traced(&modes[0], &weights, residual,
            positions, positions, valid, T, &rejected_cache, rejected_output, T * H,
            &short_trace) != 0);
    assert(rejected_cache.count == 0);
    ergo_kv_cache_free(&rejected_cache);

    /* RoPE positions may repeat for padding while cache positions remain ordered. */
    const uint64_t padded_position_ids[T] = {0, 0, 1};
    const uint64_t padded_cache_positions[T] = {0, 1, 2};
    const uint8_t padded_valid[T] = {0, 1, 1};
    ergo_attention_shape_t padded_shape = modes[1];
    ergo_kv_cache_t padded_cache;
    assert(ergo_kv_cache_init(&padded_cache, KVH, D, 0,
                              padded_shape.sliding_window) == 0);
    ref_cache_t padded_reference = {0};
    padded_reference.capacity = padded_shape.sliding_window;
    padded_reference.sliding = 1;
    float padded_expected[T * H], padded_actual[T * H];
    reference_attention(&padded_shape, &weights, residual, padded_position_ids,
            padded_cache_positions, padded_valid, T, &padded_reference,
            padded_expected);
    assert(ergo_attention_forward(&padded_shape, &weights, residual,
            padded_position_ids, padded_cache_positions, padded_valid, T,
            &padded_cache, padded_actual, T * H) == 0);
    for (size_t i = 0; i < T * H; ++i)
        assert(fabsf(padded_actual[i] - padded_expected[i]) < 1e-6f);
    assert(padded_cache.count == 2);
    for (size_t i = 0; i < 2; ++i) {
        uint16_t got_k[KVH * D], got_v[KVH * D];
        uint64_t stored_position;
        uint8_t stored_valid;
        assert(ergo_kv_cache_get(&padded_cache, i, &stored_position,
                &stored_valid, got_k, got_v) == 0);
        assert(stored_position == padded_cache_positions[i + 1]);
        assert(stored_valid == 1);
    }
    ergo_kv_cache_free(&padded_cache);

    /* Prefill split from one-token decode must reproduce the same outputs. */
    ergo_attention_shape_t sliding = modes[1];
    ergo_kv_cache_t split_cache;
    assert(ergo_kv_cache_init(&split_cache, KVH, D, 0, sliding.sliding_window) == 0);
    float first_two[2 * H], last[H], whole[T * H];
    assert(ergo_attention_forward(&sliding, &weights, residual, positions, positions, valid,
            2, &split_cache, first_two, 2 * H) == 0);
    assert(ergo_attention_forward(&sliding, &weights, residual + 2 * H, positions + 2,
            positions + 2, valid + 2, 1, &split_cache, last, H) == 0);
    ergo_kv_cache_t whole_cache;
    assert(ergo_kv_cache_init(&whole_cache, KVH, D, 0, sliding.sliding_window) == 0);
    assert(ergo_attention_forward(&sliding, &weights, residual, positions, positions, valid,
            T, &whole_cache, whole, T * H) == 0);
    assert(memcmp(first_two, whole, sizeof(first_two)) == 0);
    assert(memcmp(last, whole + 2 * H, sizeof(last)) == 0);
    ergo_kv_cache_free(&split_cache);
    ergo_kv_cache_free(&whole_cache);

    puts("Ergo attention GQA/RoPE/mask/KV fixtures passed");
    return 0;
}
