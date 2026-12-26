#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/attention_cpu.h"
#include "../ergo/dense_cpu.h"
#include "../ergo/layer_cpu.h"

enum { H = 2, I = 3, ROWS = 2 };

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
    float e = expf(value);
    return e / (1.0f + e);
}

static float softplus_ref(float value) {
    return fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
}

static void linear_ref(const uint16_t *input, size_t in,
                       const uint16_t *weights, size_t out,
                       uint16_t *output) {
    for (size_t j = 0; j < out; ++j) {
        float sum = 0.0f;
        for (size_t i = 0; i < in; ++i)
            sum += from_bf16(input[i]) * from_bf16(weights[j * in + i]);
        output[j] = to_bf16(sum);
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

static void reference(const ergo_dense_ffn_shape_t *shape,
                      const ergo_dense_ffn_weights_t *weights,
                      const float *residual, size_t rows, float *output) {
    for (size_t r = 0; r < rows; ++r) {
        uint16_t normalized[H], mid[I], branch[H];
        float sum_sq = 0.0f;
        for (size_t h = 0; h < H; ++h)
            sum_sq += residual[r * H + h] * residual[r * H + h];
        float inv = 1.0f / sqrtf(sum_sq / (float)H + shape->rms_norm_eps);
        for (size_t h = 0; h < H; ++h)
            normalized[h] = to_bf16((residual[r * H + h] * inv) *
                                    weights->pre_ffn_norm_scale_f32[h]);
        linear_ref(normalized, H, weights->up_weight_bf16, I, mid);
        for (size_t i = 0; i < I; ++i) {
            float value = from_bf16(mid[i]);
            mid[i] = to_bf16(value > 0.0f ? value * value : 0.0f);
        }
        linear_ref(mid, I, weights->down_weight_bf16, H, branch);
        sum_sq = 0.0f;
        for (size_t h = 0; h < H; ++h) {
            float value = from_bf16(branch[h]);
            sum_sq += value * value;
        }
        inv = 1.0f / sqrtf(sum_sq / (float)H + shape->rms_norm_eps);
        for (size_t h = 0; h < H; ++h) {
            float normalized_branch = (from_bf16(branch[h]) * inv) *
                                     weights->post_ffn_norm_scale_f32[h];
            float gate = sigmoid_ref(weights->post_ffn_residual_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                expf(-0.5f * softplus_ref(weights->post_ffn_residual_scale_f32[h]));
            output[r * H + h] = gate * normalized_branch +
                                 residual_gate * residual[r * H + h];
        }
    }
}

int main(void) {
    const uint16_t up[H * I] = {
        0x3f80, 0xbf00,
        0x3f00, 0x3f80,
        0xbe80, 0x3f40
    };
    const uint16_t down[I * H] = {
        0x3f80, 0xbf00,
        0x3e80, 0x3f20,
        0xbf40, 0x3f00
    };
    const float pre[H] = {1.0f, 0.75f};
    const float post[H] = {1.2f, 0.6f};
    const float gate[H] = {0.25f, -0.5f};
    const float residual[ROWS * H] = {0.5f, -1.25f, 1.5f, 0.25f};
    ergo_dense_ffn_shape_t shape = {
        .hidden = H, .intermediate = I, .rms_norm_eps = 1e-12f
    };
    ergo_dense_ffn_weights_t weights = {
        .pre_ffn_norm_scale_f32 = pre,
        .up_weight_bf16 = up, .up_weight_elements = H * I,
        .down_weight_bf16 = down, .down_weight_elements = I * H,
        .post_ffn_norm_scale_f32 = post,
        .post_ffn_residual_scale_f32 = gate
    };
    float actual[ROWS * H], expected[ROWS * H];
    assert(ergo_dense_ffn_forward(&shape, &weights, residual, ROWS,
            actual, ROWS * H) == 0);
    reference(&shape, &weights, residual, ROWS, expected);
    for (size_t i = 0; i < ROWS * H; ++i)
        assert(fabsf(actual[i] - expected[i]) < 1e-6f);
    linear_backend_stats_t linear_stats = {0};
    ergo_compute_backend_t compute_backend = {
        .user = &linear_stats,
        .bf16_linear = mock_bf16_linear,
    };
    float backend_actual[ROWS * H];
    assert(ergo_dense_ffn_forward_with_backend(&shape, &weights, residual,
            ROWS, backend_actual, ROWS * H, &compute_backend) == 0);
    assert(memcmp(actual, backend_actual, sizeof(actual)) == 0);
    assert(linear_stats.calls == 2 && linear_stats.multirow_calls == 2 &&
           linear_stats.max_rows == ROWS);

    uint16_t attention_qkv[3 * H * H], attention_out[H * H];
    for (size_t i = 0; i < 3 * H * H; ++i)
        attention_qkv[i] = to_bf16((float)((int)(i % 5) - 2) * 0.125f);
    for (size_t i = 0; i < H * H; ++i)
        attention_out[i] = to_bf16((float)((int)(i % 7) - 3) * 0.125f);
    const float attention_norm[H] = {0.8f, 1.1f};
    const float head_norm[H] = {1.0f, 0.75f};
    const float attention_post[H] = {1.2f, 0.9f};
    const float attention_gate[H] = {0.1f, -0.3f};
    ergo_attention_shape_t attention_shape = {
        .hidden = H, .query_heads = 1, .kv_heads = 1, .head_dim = H,
        .sliding_window = 0, .rope_theta = 10000.0,
        .rms_norm_eps = shape.rms_norm_eps, .use_rope = 0
    };
    ergo_attention_weights_t attention_weights = {
        .input_norm_scale_f32 = attention_norm,
        .qkv_weight_bf16 = attention_qkv,
        .qkv_weight_elements = 3 * H * H,
        .q_norm_scale_f32 = head_norm, .k_norm_scale_f32 = head_norm,
        .output_weight_bf16 = attention_out,
        .output_weight_elements = H * H,
        .post_norm_scale_f32 = attention_post,
        .residual_gate_scale_f32 = attention_gate
    };
    const uint64_t positions[ROWS] = {0, 1};
    const uint8_t valid[ROWS] = {1, 1};
    ergo_kv_cache_t expected_cache, actual_cache;
    assert(ergo_kv_cache_init(&expected_cache, 1, H, ROWS, 0) == 0);
    assert(ergo_kv_cache_init(&actual_cache, 1, H, ROWS, 0) == 0);
    float after_attention[ROWS * H], expected_layer[ROWS * H];
    assert(ergo_attention_forward(&attention_shape, &attention_weights,
            residual, positions, positions, valid, ROWS, &expected_cache,
            after_attention, ROWS * H) == 0);
    assert(ergo_dense_ffn_forward(&shape, &weights, after_attention, ROWS,
            expected_layer, ROWS * H) == 0);
    assert(ergo_decoder_layer_forward(&attention_shape, &attention_weights,
            ERGO_DECODER_MLP_DENSE, 0, &shape, &weights, NULL, NULL,
            residual, positions, positions, valid, ROWS, &actual_cache,
            NULL, NULL, NULL, actual, ROWS * H, NULL) == 0);
    assert(memcmp(expected_layer, actual, sizeof(actual)) == 0);
    assert(expected_cache.count == actual_cache.count);
    for (size_t i = 0; i < ROWS; ++i) {
        uint16_t expected_k[H], expected_v[H], actual_k[H], actual_v[H];
        uint64_t expected_pos, actual_pos;
        uint8_t expected_valid, actual_valid;
        assert(ergo_kv_cache_get(&expected_cache, i, &expected_pos,
                &expected_valid, expected_k, expected_v) == 0);
        assert(ergo_kv_cache_get(&actual_cache, i, &actual_pos,
                &actual_valid, actual_k, actual_v) == 0);
        assert(expected_pos == actual_pos && expected_valid == actual_valid);
        assert(memcmp(expected_k, actual_k, sizeof(actual_k)) == 0);
        assert(memcmp(expected_v, actual_v, sizeof(actual_v)) == 0);
    }
    ergo_kv_cache_free(&expected_cache);
    ergo_kv_cache_free(&actual_cache);

    assert(ergo_dense_ffn_forward(&shape, &weights, residual, ROWS,
            actual, ROWS * H - 1) != 0);
    ergo_dense_ffn_shape_t bad_shape = shape;
    bad_shape.hidden = 0;
    assert(ergo_dense_ffn_forward(&bad_shape, &weights, residual, ROWS,
            actual, ROWS * H) != 0);
    ergo_kv_cache_t rejected_cache;
    assert(ergo_kv_cache_init(&rejected_cache, 1, H, ROWS, 0) == 0);
    assert(ergo_decoder_layer_forward(&attention_shape, &attention_weights,
            ERGO_DECODER_MLP_DENSE, 1, &shape, &weights, NULL, NULL,
            residual, positions, positions, valid, ROWS, &rejected_cache,
            NULL, NULL, NULL, actual, ROWS * H, NULL) != 0);
    assert(rejected_cache.count == 0);
    ergo_kv_cache_free(&rejected_cache);

    puts("Ergo dense FFN and decoder dispatcher match independent tiny reference");
    return 0;
}
