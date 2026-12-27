#include "dense_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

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
    float e = expf(value);
    return e / (1.0f + e);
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
            float sum = 0.0f;
            for (size_t in = 0; in < input_width; ++in)
                sum += bf16_to_f32(input[row * input_width + in]) *
                       bf16_to_f32(weights[out * input_width + in]);
            output[row * output_width + out] = f32_to_bf16(sum);
        }
    return 0;
}

static void relu2_bf16(uint16_t *values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        float value = bf16_to_f32(values[i]);
        values[i] = f32_to_bf16(value > 0.0f ? value * value : 0.0f);
    }
}

int ergo_dense_ffn_forward_with_backend(const ergo_dense_ffn_shape_t *shape,
                                        const ergo_dense_ffn_weights_t *weights,
                                        const float *residual_f32,
                                        size_t rows,
                                        float *output_f32,
                                        size_t output_capacity,
                                        const ergo_compute_backend_t *backend) {
    size_t input_count, intermediate_count, up_count, down_count, output_bytes;
    size_t input_bytes, intermediate_bytes;
    if (!shape || !weights || !residual_f32 || !output_f32 ||
        rows == 0 || rows > ERGO_DENSE_MAX_ROWS ||
        shape->hidden == 0 || shape->intermediate == 0 ||
        !(shape->rms_norm_eps > 0.0f) || !isfinite(shape->rms_norm_eps) ||
        !checked_mul(rows, shape->hidden, &input_count) ||
        !checked_mul(rows, shape->intermediate, &intermediate_count) ||
        !checked_mul(shape->hidden, shape->intermediate, &up_count) ||
        !checked_mul(shape->intermediate, shape->hidden, &down_count) ||
        !checked_mul(input_count, sizeof(float), &output_bytes) ||
        !checked_mul(input_count, sizeof(uint16_t), &input_bytes) ||
        !checked_mul(intermediate_count, sizeof(uint16_t), &intermediate_bytes) ||
        input_count > output_capacity ||
        weights->up_weight_elements != up_count ||
        weights->down_weight_elements != down_count ||
        !weights->pre_ffn_norm_scale_f32 ||
        (!weights->up_weight_bf16 && !weights->up_device_cached) ||
        (!weights->down_weight_bf16 && !weights->down_device_cached) ||
        !weights->post_ffn_norm_scale_f32 ||
        !weights->post_ffn_residual_scale_f32 ||
        ((weights->up_device_cached || weights->down_device_cached) &&
         (!backend || !backend->bf16_linear)) ||
        !finite_f32(residual_f32, input_count) ||
        (weights->up_weight_bf16 &&
         !finite_bf16(weights->up_weight_bf16, up_count)) ||
        (weights->down_weight_bf16 &&
         !finite_bf16(weights->down_weight_bf16, down_count)) ||
        (!weights->small_weights_validated &&
         (!finite_f32(weights->pre_ffn_norm_scale_f32, shape->hidden) ||
          !finite_f32(weights->post_ffn_norm_scale_f32, shape->hidden) ||
          !finite_f32(weights->post_ffn_residual_scale_f32, shape->hidden)))) return -1;
    (void)output_bytes;

    uint16_t *normalized = malloc(input_bytes);
    uint16_t *intermediate = malloc(intermediate_bytes);
    uint16_t *branch = malloc(input_bytes);
    if (!normalized || !intermediate || !branch) {
        free(normalized); free(intermediate); free(branch);
        return -1;
    }

    int result = -1;
    const ergo_compute_weight_key_t up_key = {
        .layer_id = weights->layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_DENSE_UP,
    };
    const ergo_compute_weight_key_t down_key = {
        .layer_id = weights->layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_DENSE_DOWN,
    };
    for (size_t row = 0; row < rows; ++row)
        rms_norm_f32_to_bf16(residual_f32 + row * shape->hidden,
                weights->pre_ffn_norm_scale_f32, shape->hidden,
                shape->rms_norm_eps, normalized + row * shape->hidden);
    if (linear_bf16_outmajor(backend, &up_key, normalized, rows, shape->hidden,
            weights->up_weight_bf16, shape->intermediate, intermediate) != 0)
        goto cleanup;
    if (!finite_bf16(intermediate, intermediate_count)) goto cleanup;
    relu2_bf16(intermediate, intermediate_count);
    if (!finite_bf16(intermediate, intermediate_count)) goto cleanup;
    if (linear_bf16_outmajor(backend, &down_key, intermediate, rows,
            shape->intermediate, weights->down_weight_bf16,
            shape->hidden, branch) != 0) goto cleanup;
    if (!finite_bf16(branch, input_count)) goto cleanup;

    for (size_t row = 0; row < rows; ++row) {
        const float *residual = residual_f32 + row * shape->hidden;
        const uint16_t *branch_row = branch + row * shape->hidden;
        float sum_sq = 0.0f;
        for (size_t h = 0; h < shape->hidden; ++h) {
            float value = bf16_to_f32(branch_row[h]);
            sum_sq += value * value;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)shape->hidden + shape->rms_norm_eps);
        for (size_t h = 0; h < shape->hidden; ++h) {
            float normalized_branch = (bf16_to_f32(branch_row[h]) * inv) *
                                      weights->post_ffn_norm_scale_f32[h];
            float gate = sigmoid_f32(weights->post_ffn_residual_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                    expf(-0.5f * softplus_f32(weights->post_ffn_residual_scale_f32[h]));
            float value = gate * normalized_branch + residual_gate * residual[h];
            if (!isfinite(value)) goto cleanup;
            output_f32[row * shape->hidden + h] = value;
        }
    }
    result = 0;

cleanup:
    free(normalized); free(intermediate); free(branch);
    return result;
}

int ergo_dense_ffn_forward(const ergo_dense_ffn_shape_t *shape,
                           const ergo_dense_ffn_weights_t *weights,
                           const float *residual_f32, size_t rows,
                           float *output_f32, size_t output_capacity) {
    return ergo_dense_ffn_forward_with_backend(shape, weights, residual_f32,
            rows, output_f32, output_capacity, NULL);
}
