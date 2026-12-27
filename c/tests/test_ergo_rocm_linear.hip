#include "../ergo/rocm_linear.h"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_bf16(float value) {
    union { uint32_t u; float f; } cvt;
    cvt.f = value;
    cvt.u += 0x7fffu + ((cvt.u >> 16) & 1u);
    return (uint16_t)(cvt.u >> 16);
}

static float bf16_to_f32(uint16_t value) {
    union { uint32_t u; float f; } cvt;
    cvt.u = (uint32_t)value << 16;
    return cvt.f;
}

static int run_linear(ergo_compute_backend_t *api, int layout) {
    constexpr size_t rows = 2, input_width = 3, output_width = 4;
    uint16_t input[rows * input_width];
    uint16_t output_major[output_width * input_width];
    uint16_t input_major[output_width * input_width];
    for (size_t i = 0; i < rows * input_width; ++i) {
        int value = (int)(i % 13) - 6;
        input[i] = f32_to_bf16((float)value * 0.125f);
    }
    for (size_t out = 0; out < output_width; ++out)
        for (size_t in = 0; in < input_width; ++in) {
            int value = (int)((out * 3 + in * 5) % 17) - 8;
            uint16_t weight = f32_to_bf16((float)value * 0.0625f);
            output_major[out * input_width + in] = weight;
            input_major[in * output_width + out] = weight;
        }
    const uint16_t *weights = layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
        ? output_major : input_major;
    const ergo_compute_weight_key_t key = {
        .layer_id = 1,
        .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_ATTN_QKV,
    };
    uint16_t actual[rows * output_width] = {0};
    uint16_t expected[rows * output_width] = {0};
    if (!api->bf16_linear || api->bf16_linear(api->user, &key, input, rows,
            input_width, weights, output_width, layout, actual) != 0) return 1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float sum = 0.0f;
            for (size_t in = 0; in < input_width; ++in) {
                size_t wi = layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
                    ? out * input_width + in : in * output_width + out;
                sum += bf16_to_f32(input[row * input_width + in]) *
                       bf16_to_f32(weights[wi]);
            }
            expected[row * output_width + out] = f32_to_bf16(sum);
        }
    for (size_t i = 0; i < rows * output_width; ++i)
        if (actual[i] != expected[i] || !isfinite(bf16_to_f32(actual[i]))) {
            fprintf(stderr, "BF16 linear mismatch layout=%d index=%zu actual=%04x expected=%04x\n",
                    layout, i, actual[i], expected[i]);
            return 2;
        }
    return 0;
}

static int run_tiled_linear(ergo_compute_backend_t *api, int layout) {
    constexpr size_t rows = 19, input_width = 35, output_width = 21;
    uint16_t input[rows * input_width];
    uint16_t output_major[output_width * input_width];
    uint16_t input_major[output_width * input_width];
    for (size_t i = 0; i < rows * input_width; ++i) {
        int value = (int)(i % 13) - 6;
        input[i] = f32_to_bf16((float)value * 0.125f);
    }
    for (size_t out = 0; out < output_width; ++out)
        for (size_t in = 0; in < input_width; ++in) {
            int value = (int)((out * 3 + in * 5) % 17) - 8;
            uint16_t weight = f32_to_bf16((float)value * 0.0625f);
            output_major[out * input_width + in] = weight;
            input_major[in * output_width + out] = weight;
        }
    const uint16_t *weights = layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
        ? output_major : input_major;
    const ergo_compute_weight_key_t key = {
        .layer_id = 1,
        .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_ATTN_QKV,
    };
    uint16_t actual[rows * output_width] = {0};
    uint16_t expected[rows * output_width] = {0};
    if (!api->bf16_linear || api->bf16_linear(api->user, &key, input, rows,
            input_width, weights, output_width, layout, actual) != 0) return 1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float sum = 0.0f;
            for (size_t in = 0; in < input_width; ++in) {
                size_t wi = layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
                    ? out * input_width + in : in * output_width + out;
                sum += bf16_to_f32(input[row * input_width + in]) *
                       bf16_to_f32(weights[wi]);
            }
            expected[row * output_width + out] = f32_to_bf16(sum);
        }
    for (size_t i = 0; i < rows * output_width; ++i)
        if (actual[i] != expected[i] || !isfinite(bf16_to_f32(actual[i]))) {
            fprintf(stderr, "Tiled BF16 linear mismatch layout=%d index=%zu actual=%04x expected=%04x\n",
                    layout, i, actual[i], expected[i]);
            return 2;
        }
    return 0;
}

static int run_cache_key(ergo_compute_backend_t *api, int32_t expert_id) {
    const uint16_t input = 0x3f80;
    const uint16_t weight = 0x3f80;
    uint16_t output = 0;
    const ergo_compute_weight_key_t key = {
        .layer_id = 1,
        .expert_id = expert_id,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    return api->bf16_linear &&
           api->bf16_linear(api->user, &key, &input, 1, 1, &weight, 1,
               ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &output) == 0 ? 0 : -1;
}

static int reference_ejwf(const ergo_ejwf_view_t *view, const float *input,
                          size_t rows, float *output);

static int run_cache_key_lazy(ergo_compute_backend_t *api, int32_t expert_id) {
    const uint16_t input = 0x3f80;
    uint16_t output = 0;
    const ergo_compute_weight_key_t key = {
        .layer_id = 1,
        .expert_id = expert_id,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    if (!api->bf16_weight_cache_pin || !api->bf16_weight_cache_unpin ||
        api->bf16_weight_cache_pin(api->user, &key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 1) return -1;
    int rc = api->bf16_linear(api->user, &key, &input, 1, 1, NULL, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &output);
    int unpin_rc = api->bf16_weight_cache_unpin(api->user, &key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR);
    return rc == 0 && unpin_rc == 0 && output == 0x3f80 ? 0 : -1;
}

static int run_ejwf_cached(ergo_compute_backend_t *api,
                           const ergo_ejwf_view_t *view,
                           const float *input, size_t rows) {
    float expected[6], actual[6];
    uint16_t input_bf16[6];
    if (rows != 2 || reference_ejwf(view, input, rows, expected) != 0 ||
        !api->ejwf_factor_cache_pin || !api->ejwf_factor_cache_unpin ||
        !api->ejwf_factor_forward ||
        api->ejwf_factor_cache_pin(api->user, &view->header) != 1) return -1;
    for (size_t i = 0; i < rows * view->header.hidden; ++i)
        input_bf16[i] = f32_to_bf16(input[i]);
    ergo_ejwf_view_t header_only = *view;
    header_only.a_up_bf16 = NULL;
    header_only.a_down_t_bf16 = NULL;
    header_only.b_shared_bf16 = NULL;
    int rc = api->ejwf_factor_forward(api->user, &header_only, input_bf16, rows,
            actual, rows * view->header.hidden);
    int unpin_rc = api->ejwf_factor_cache_unpin(api->user, &view->header);
    if (rc != 0 || unpin_rc != 0) return -1;
    for (size_t i = 0; i < rows * view->header.hidden; ++i)
        if (!isfinite(actual[i]) || actual[i] != expected[i]) return -1;
    return 0;
}

static int reference_ejwf(const ergo_ejwf_view_t *view, const float *input,
                          size_t rows, float *output) {
    size_t hidden = view->header.hidden;
    size_t intermediate = view->header.intermediate;
    size_t rank = view->header.rank;
    for (size_t row = 0; row < rows; ++row) {
        float low[8], mid[32], down[8];
        if (rank > 8 || intermediate > 32) return -1;
        for (size_t k = 0; k < rank; ++k) {
            float sum = 0.0f;
            for (size_t h = 0; h < hidden; ++h)
                sum += input[row * hidden + h] *
                       bf16_to_f32(view->a_up_bf16[h * rank + k]);
            low[k] = sum;
        }
        for (size_t i = 0; i < intermediate; ++i) {
            float sum = 0.0f;
            for (size_t k = 0; k < rank; ++k)
                sum += low[k] * bf16_to_f32(view->b_shared_bf16[k * intermediate + i]);
            mid[i] = sum > 0.0f ? sum * sum : 0.0f;
        }
        for (size_t k = 0; k < rank; ++k) {
            float sum = 0.0f;
            for (size_t i = 0; i < intermediate; ++i)
                sum += mid[i] * bf16_to_f32(view->b_shared_bf16[k * intermediate + i]);
            down[k] = sum;
        }
        for (size_t h = 0; h < hidden; ++h) {
            float sum = 0.0f;
            for (size_t k = 0; k < rank; ++k)
                sum += down[k] * bf16_to_f32(view->a_down_t_bf16[h * rank + k]);
            output[row * hidden + h] = sum;
        }
    }
    return 0;
}

static void fill_ejwf_view(ergo_ejwf_view_t *view, uint32_t expert_id,
                           uint32_t crc32, const uint16_t *a_up,
                           const uint16_t *a_down, const uint16_t *b_shared) {
    memset(view, 0, sizeof(*view));
    view->header.version = ERGO_EJWF_VERSION;
    view->header.layer = 1;
    view->header.expert_id = expert_id;
    view->header.hidden = 3;
    view->header.intermediate = 4;
    view->header.rank = 2;
    view->header.method = ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE;
    view->header.dtype = ERGO_EJWF_DTYPE_BF16;
    view->header.a_up_bytes = 3 * 2 * sizeof(uint16_t);
    view->header.a_down_t_bytes = 3 * 2 * sizeof(uint16_t);
    view->header.b_shared_bytes = 2 * 4 * sizeof(uint16_t);
    view->header.crc32 = crc32;
    view->a_up_bf16 = a_up;
    view->a_down_t_bf16 = a_down;
    view->b_shared_bf16 = b_shared;
}

static int run_ejwf(ergo_compute_backend_t *api, const ergo_ejwf_view_t *view,
                    const float *input, size_t rows) {
    if (rows != 2) return -1;
    float actual[6];
    float expected[6];
    uint16_t input_bf16[6];
    if (reference_ejwf(view, input, rows, expected) != 0 ||
        !api->ejwf_factor_forward) return 1;
    for (size_t i = 0; i < rows * view->header.hidden; ++i)
        input_bf16[i] = f32_to_bf16(input[i]);
    if (api->ejwf_factor_forward(api->user, view, input_bf16, rows,
                actual, rows * 3) != 0) return 1;
    for (size_t i = 0; i < rows * 3; ++i) {
        if (!isfinite(actual[i]) || actual[i] != expected[i]) {
            fprintf(stderr, "EJWF GPU mismatch index=%zu actual=%.9g expected=%.9g\n",
                    i, actual[i], expected[i]);
            return 2;
        }
    }
    return 0;
}

#ifdef ERGO_ROCM_TEST_HOOKS
static float output_head_reference(const float *input, size_t hidden,
                                   const uint16_t *weights, size_t vocab,
                                   int64_t target, uint32_t *top1_id,
                                   float *top1_logit, float *target_logit,
                                   float *logsumexp, uint8_t *target_valid) {
    float best = -INFINITY;
    uint32_t best_id = 0;
    double exp_sum = 0.0;
    int found_target = 0;
    for (size_t v = 0; v < vocab; ++v) {
        float value = 0.0f;
        for (size_t h = 0; h < hidden; ++h)
            value += input[h] * bf16_to_f32(weights[v * hidden + h]);
        if (value > best) {
            if (isfinite(best)) exp_sum = exp_sum * exp((double)best - value) + 1.0;
            else exp_sum = 1.0;
            best = value;
            best_id = (uint32_t)v;
        } else {
            exp_sum += exp((double)value - best);
        }
        if (target >= 0 && (size_t)target == v) {
            *target_logit = value;
            found_target = 1;
        }
    }
    *top1_id = best_id;
    *top1_logit = best;
    *logsumexp = (float)((double)best + log(exp_sum));
    *target_valid = (uint8_t)found_target;
    if (!found_target) *target_logit = 0.0f;
    return *logsumexp;
}

typedef struct {
    const uint16_t *weights;
    size_t hidden;
    size_t vocab;
    size_t calls;
} output_weight_reader_ctx_t;

static int read_output_weight_chunk(void *opaque, size_t first_vocab,
                                    size_t chunk_rows, uint16_t *destination,
                                    size_t capacity_elements) {
    output_weight_reader_ctx_t *ctx = (output_weight_reader_ctx_t *)opaque;
    if (!ctx || !destination || ctx->hidden == 0 || first_vocab > ctx->vocab ||
        chunk_rows > ctx->vocab - first_vocab ||
        chunk_rows > SIZE_MAX / ctx->hidden ||
        capacity_elements < chunk_rows * ctx->hidden) return -1;
    memcpy(destination, ctx->weights + first_vocab * ctx->hidden,
           chunk_rows * ctx->hidden * sizeof(uint16_t));
    ctx->calls++;
    return 0;
}

static int test_output_logits(const uint8_t config_sha256[32],
                              const uint8_t index_sha256[32]) {
    constexpr size_t rows = 19, hidden = 5, vocab = 7;
    uint16_t weights[vocab * hidden];
    uint16_t churn_weights[hidden * hidden];
    uint16_t churn_input[hidden], churn_output[hidden];
    float inputs[rows * hidden], top1[rows], target[rows], lse[rows];
    uint32_t ids[rows], expected_ids[rows];
    uint8_t valid[rows], expected_valid[rows];
    float expected_top1[rows], expected_target[rows], expected_lse[rows];
    int64_t targets[rows] = {1, 6, -1};
    for (size_t h = 0; h < hidden; ++h) {
        weights[h] = f32_to_bf16(0.75f);
        weights[hidden + h] = weights[h];
    }
    for (size_t v = 2; v < vocab; ++v)
        for (size_t h = 0; h < hidden; ++h)
            weights[v * hidden + h] = f32_to_bf16(
                (float)((int)((v * 5 + h * 3) % 9) - 6) * 0.0625f);
    for (size_t i = 0; i < hidden * hidden; ++i)
        churn_weights[i] = f32_to_bf16((float)(i + 1) * 0.03125f);
    for (size_t i = 0; i < hidden; ++i)
        churn_input[i] = f32_to_bf16((float)(i + 1) * 0.125f);
    for (size_t i = 0; i < rows * hidden; ++i)
        inputs[i] = 0.125123f + (float)(i % hidden) * 0.031117f +
                    (float)(i / hidden) * 0.017213f;
    for (size_t row = 0; row < rows; ++row)
        output_head_reference(inputs + row * hidden, hidden, weights, vocab,
                targets[row], &expected_ids[row], &expected_top1[row],
                &expected_target[row], &expected_lse[row], &expected_valid[row]);

    output_weight_reader_ctx_t reader = {
        .weights = weights, .hidden = hidden, .vocab = vocab, .calls = 0,
    };
    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
            sizeof(weights) + 2 * sizeof(churn_weights),
            config_sha256, index_sha256);
    if (!backend) return -1;
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    const ergo_compute_weight_key_t key = {
        .layer_id = 0, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_OUTPUT_HEAD,
    };
    int rc = api.bf16_output_logits
        ? api.bf16_output_logits(api.user, &key, inputs, rows, hidden, vocab,
            read_output_weight_chunk, &reader, targets, ids, top1, target, lse, valid)
        : -1;
    if (rc != 0 || reader.calls == 0) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
    for (size_t row = 0; row < rows; ++row)
        if (ids[row] != expected_ids[row] ||
            fabsf(top1[row] - expected_top1[row]) > 1e-6f ||
            fabsf(target[row] - expected_target[row]) > 1e-6f ||
            fabsf(lse[row] - expected_lse[row]) > 2e-6f ||
            valid[row] != expected_valid[row]) {
            ergo_rocm_backend_destroy(backend);
            return 2;
        }
    ergo_compute_backend_stats_t stats;
    size_t initial_reader_calls = reader.calls;
    for (size_t i = 0; i < rows * hidden; ++i) inputs[i] += 0.00637f;
    for (size_t row = 0; row < rows; ++row)
        output_head_reference(inputs + row * hidden, hidden, weights, vocab,
                targets[row], &expected_ids[row], &expected_top1[row],
                &expected_target[row], &expected_lse[row], &expected_valid[row]);
    if (api.bf16_output_logits(api.user, &key, inputs, rows, hidden, vocab,
            read_output_weight_chunk, &reader, targets, ids, top1, target, lse, valid) != 0 ||
        reader.calls != initial_reader_calls ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.output_head_uploads != 1 ||
        stats.output_head_upload_bytes != sizeof(weights) ||
        stats.output_head_cache_hits != 1 ||
        stats.output_head_gemm_launches != 4 ||
        stats.output_head_reduce_launches != 4 ||
        stats.output_head_input_upload_bytes !=
            2 * rows * hidden * sizeof(float) ||
        stats.output_head_result_download_bytes == 0) {
        ergo_rocm_backend_destroy(backend);
        return 3;
    }
    for (size_t row = 0; row < rows; ++row)
        if (ids[row] != expected_ids[row] ||
            fabsf(top1[row] - expected_top1[row]) > 1e-6f ||
            fabsf(target[row] - expected_target[row]) > 1e-6f ||
            fabsf(lse[row] - expected_lse[row]) > 2e-6f ||
            valid[row] != expected_valid[row]) {
            ergo_rocm_backend_destroy(backend);
            return 4;
        }
    ergo_compute_weight_key_t churn_key = {
        .layer_id = 1, .expert_id = 0,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    for (int layer = 1; layer <= 3; ++layer) {
        churn_key.layer_id = layer;
        if (api.bf16_linear(api.user, &churn_key, churn_input, 1, hidden,
                churn_weights, hidden, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR,
                churn_output) != 0) {
            ergo_rocm_backend_destroy(backend);
            return 5;
        }
    }
    if (api.bf16_output_logits(api.user, &key, inputs, rows, hidden, vocab,
            read_output_weight_chunk, &reader, targets, ids, top1, target, lse, valid) != 0 ||
        reader.calls != initial_reader_calls ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.output_head_uploads != 1 || stats.output_head_cache_hits != 2) {
        ergo_rocm_backend_destroy(backend);
        return 6;
    }
    ergo_rocm_backend_destroy(backend);
    printf("ROCm FP32 output-head logits passed rows=%zu hidden=%zu vocab=%zu cache_hits=%llu uploads=%llu weight_bytes=%llu gemm=%llu reduce=%llu input_bytes=%llu result_bytes=%llu\n",
           rows, hidden, vocab,
           (unsigned long long)stats.output_head_cache_hits,
           (unsigned long long)stats.output_head_uploads,
           (unsigned long long)stats.output_head_upload_bytes,
           (unsigned long long)stats.output_head_gemm_launches,
           (unsigned long long)stats.output_head_reduce_launches,
           (unsigned long long)stats.output_head_input_upload_bytes,
           (unsigned long long)stats.output_head_result_download_bytes);
    return 0;
}

__device__ static float scalar_ref_bf16_to_f32(uint16_t value) {
    union { uint32_t u; float f; } cvt;
    cvt.u = (uint32_t)value << 16;
    return cvt.f;
}

__device__ static uint16_t scalar_ref_f32_to_bf16(float value) {
    union { uint32_t u; float f; } cvt;
    cvt.f = value;
    cvt.u += 0x7fffu + ((cvt.u >> 16) & 1u);
    return (uint16_t)(cvt.u >> 16);
}

__global__ static void scalar_linear_reference_kernel(
    const uint16_t *input, const uint16_t *weights, uint16_t *output,
    size_t rows, size_t input_width, size_t output_width, int weight_layout) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t count = rows * output_width;
    if (index >= count) return;
    size_t row = index / output_width;
    size_t out = index % output_width;
    float sum = 0.0f;
    for (size_t k = 0; k < input_width; ++k) {
        size_t wi = weight_layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
            ? out * input_width + k : k * output_width + out;
        sum += scalar_ref_bf16_to_f32(input[row * input_width + k]) *
               scalar_ref_bf16_to_f32(weights[wi]);
    }
    output[index] = scalar_ref_f32_to_bf16(sum);
}

static int benchmark_tiled_vs_scalar(size_t rows) {
    constexpr size_t input_width = 1024, output_width = 512;
    constexpr int repetitions = 8;
    constexpr int layout = ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR;
    const size_t input_count = rows * input_width;
    const size_t weight_count = input_width * output_width;
    const size_t output_count = rows * output_width;
    const size_t input_bytes = input_count * sizeof(uint16_t);
    const size_t weight_bytes = weight_count * sizeof(uint16_t);
    const size_t output_bytes = output_count * sizeof(uint16_t);
    uint16_t *host_input = (uint16_t *)malloc(input_bytes);
    uint16_t *host_weights = (uint16_t *)malloc(weight_bytes);
    uint16_t *scalar_output = (uint16_t *)malloc(output_bytes);
    uint16_t *tiled_output = (uint16_t *)malloc(output_bytes);
    uint16_t *device_input = NULL, *device_weights = NULL, *device_output = NULL;
    hipEvent_t start = NULL, stop = NULL;
    dim3 scalar_block(256);
    dim3 scalar_grid(1);
    float scalar_ms = 0.0f, tiled_ms = 0.0f;
    int result = -1;
    if (!host_input || !host_weights || !scalar_output || !tiled_output ||
        hipSetDevice(0) != hipSuccess ||
        hipMalloc((void **)&device_input, input_bytes) != hipSuccess ||
        hipMalloc((void **)&device_weights, weight_bytes) != hipSuccess ||
        hipMalloc((void **)&device_output, output_bytes) != hipSuccess)
        goto cleanup;
    for (size_t i = 0; i < input_count; ++i)
        host_input[i] = f32_to_bf16((float)((int)(i % 19) - 9) * 0.03125f);
    for (size_t i = 0; i < weight_count; ++i)
        host_weights[i] = f32_to_bf16((float)((int)(i % 23) - 11) * 0.015625f);
    if (hipMemcpy(device_input, host_input, input_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(device_weights, host_weights, weight_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipEventCreate(&start) != hipSuccess || hipEventCreate(&stop) != hipSuccess)
        goto cleanup;
    scalar_grid = dim3((unsigned int)((output_count + 255) / 256));
    hipLaunchKernelGGL(scalar_linear_reference_kernel, scalar_grid, scalar_block,
            0, 0, device_input, device_weights, device_output, rows, input_width,
            output_width, layout);
    if (hipGetLastError() != hipSuccess ||
        ergo_rocm_backend_test_launch_tiled_linear(device_input, device_weights,
            device_output, rows, input_width, output_width, layout) != 0 ||
        hipDeviceSynchronize() != hipSuccess) goto cleanup;

    hipLaunchKernelGGL(scalar_linear_reference_kernel, scalar_grid, scalar_block,
            0, 0, device_input, device_weights, device_output, rows, input_width,
            output_width, layout);
    if (hipMemcpy(scalar_output, device_output, output_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        ergo_rocm_backend_test_launch_tiled_linear(device_input, device_weights,
            device_output, rows, input_width, output_width, layout) != 0 ||
        hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(tiled_output, device_output, output_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        memcmp(scalar_output, tiled_output, output_bytes) != 0) goto cleanup;

    if (hipEventRecord(start) != hipSuccess) goto cleanup;
    for (int i = 0; i < repetitions; ++i) {
        hipLaunchKernelGGL(scalar_linear_reference_kernel, scalar_grid, scalar_block,
                0, 0, device_input, device_weights, device_output, rows,
                input_width, output_width, layout);
        if (hipGetLastError() != hipSuccess) goto cleanup;
    }
    if (hipEventRecord(stop) != hipSuccess || hipEventSynchronize(stop) != hipSuccess ||
        hipEventElapsedTime(&scalar_ms, start, stop) != hipSuccess) goto cleanup;

    if (hipEventRecord(start) != hipSuccess) goto cleanup;
    for (int i = 0; i < repetitions; ++i)
        if (ergo_rocm_backend_test_launch_tiled_linear(device_input, device_weights,
                device_output, rows, input_width, output_width, layout) != 0)
            goto cleanup;
    if (hipEventRecord(stop) != hipSuccess || hipEventSynchronize(stop) != hipSuccess ||
        hipEventElapsedTime(&tiled_ms, start, stop) != hipSuccess) goto cleanup;
    printf("ROCm kernel-only GEMM benchmark rows=%zu K=%zu N=%zu reps=%d scalar_ms=%.4f tiled_ms=%.4f\n",
           rows, input_width, output_width, repetitions,
           scalar_ms / repetitions, tiled_ms / repetitions);
    result = 0;
cleanup:
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    if (device_input) (void)hipFree(device_input);
    if (device_weights) (void)hipFree(device_weights);
    if (device_output) (void)hipFree(device_output);
    free(host_input);
    free(host_weights);
    free(scalar_output);
    free(tiled_output);
    return result;
}

static int test_lru_capacity(const uint8_t config_sha256[32],
                             const uint8_t index_sha256[32]) {
    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
        (size_t)-1, config_sha256, index_sha256);
    ergo_compute_backend_stats_t stats;
    if (!backend || ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.max_entries <= 128) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    for (int32_t expert = 0; expert < 129; ++expert) {
        if (run_cache_key(&api, expert) != 0) {
            ergo_rocm_backend_destroy(backend);
            return 2;
        }
    }
    if (ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 129 || stats.max_entries <= 128 ||
        stats.bf16_evictions != 0 ||
        stats.device_bytes_current != stats.current_bytes + stats.scratch_bytes +
            stats.transient_bytes_current) {
        ergo_rocm_backend_destroy(backend);
        return 3;
    }
    uint64_t hits_before_lookup = stats.bf16_hits;
    if (run_cache_key(&api, 0) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.bf16_hits != hits_before_lookup + 1 || stats.entries != 129 ||
        run_cache_key_lazy(&api, 0) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 4;
    }
    if (run_tiled_linear(&api, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 0 ||
        run_tiled_linear(&api, ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 10;
    }
    printf("ROCm tiled BF16 linear oracle passed rows=19 input_width=35 output_width=21 layouts=2\n");
    ergo_rocm_backend_destroy(backend);

    backend = ergo_rocm_backend_create((size_t)-1, config_sha256, index_sha256);
    if (!backend || ergo_rocm_backend_test_set_entry_limit(backend, 3) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 5;
    }
    api = ergo_rocm_backend_interface(backend);
    for (int32_t expert = 0; expert < 3; ++expert)
        if (run_cache_key(&api, expert) != 0) {
            ergo_rocm_backend_destroy(backend);
            return 6;
        }
    ergo_compute_weight_key_t pin_key = {
        .layer_id = 1,
        .expert_id = 0,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    if (api.bf16_weight_cache_pin(api.user, &pin_key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 1 ||
        run_cache_key(&api, 3) != 0 || run_cache_key_lazy(&api, 0) != 0 ||
        api.bf16_weight_cache_unpin(api.user, &pin_key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 3 || stats.max_entries != 3 || stats.bf16_evictions != 1) {
        ergo_rocm_backend_destroy(backend);
        return 7;
    }
    uint64_t hits_before = stats.bf16_hits;
    uint64_t misses_before = stats.bf16_misses;
    if (run_cache_key(&api, 0) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.bf16_hits != hits_before + 1) {
        ergo_rocm_backend_destroy(backend);
        return 8;
    }
    misses_before = stats.bf16_misses;
    if (run_cache_key(&api, 1) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.bf16_misses != misses_before + 1 || stats.bf16_evictions != 2 ||
        stats.entries != 3) {
        ergo_rocm_backend_destroy(backend);
        return 9;
    }
    printf("ROCm hash lookup retained %zu entries; bounded LFU+LRU order passed at 3 entries\n",
           (size_t)129);
    ergo_rocm_backend_destroy(backend);

    backend = ergo_rocm_backend_create((size_t)-1, config_sha256, index_sha256);
    if (!backend || ergo_rocm_backend_test_set_entry_limit(backend, 3) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 11;
    }
    api = ergo_rocm_backend_interface(backend);
    for (int32_t expert = 0; expert < 3; ++expert)
        if (run_cache_key(&api, expert) != 0) {
            ergo_rocm_backend_destroy(backend);
            return 12;
        }
    for (int i = 0; i < 4; ++i)
        if (run_cache_key(&api, 0) != 0) {
            ergo_rocm_backend_destroy(backend);
            return 13;
        }
    if (run_cache_key(&api, 1) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 13;
    }
    uint32_t hot_frequency = 0, cold_frequency = 1;
    const ergo_compute_weight_key_t hot_key = {
        .layer_id = 1, .expert_id = 0,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    const ergo_compute_weight_key_t cold_key = {
        .layer_id = 1, .expert_id = 2,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    if (ergo_rocm_backend_test_cache_hit_frequency(backend, &hot_key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &hot_frequency) != 1 ||
        ergo_rocm_backend_test_cache_hit_frequency(backend, &cold_key, 1, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &cold_frequency) != 1 ||
        hot_frequency <= cold_frequency || run_cache_key(&api, 3) != 0 ||
        run_cache_key_lazy(&api, 0) != 0 || run_cache_key_lazy(&api, 1) != 0 ||
        run_cache_key_lazy(&api, 2) == 0 || run_cache_key_lazy(&api, 3) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 14;
    }
    puts("ROCm expert cache retained the higher-hit entry and evicted the older least-used entry");
    ergo_rocm_backend_destroy(backend);
    return 0;
}

static int test_static_cache_pin(const uint8_t config_sha256[32],
                                const uint8_t index_sha256[32]) {
    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
        (size_t)-1, config_sha256, index_sha256);
    ergo_compute_backend_stats_t stats;
    if (!backend || ergo_rocm_backend_test_set_entry_limit(backend, 2) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    const uint16_t input = 0x3f80, weight = 0x3f80;
    uint16_t output = 0;
    const ergo_compute_weight_key_t static_key = {
        .layer_id = 0, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_ATTN_QKV,
    };
    if (!api.bf16_linear || api.bf16_linear(api.user, &static_key,
            &input, 1, 1, &weight, 1, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR,
            &output) != 0 || output != input ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.persistent_cache_bytes != sizeof(weight) ||
        stats.persistent_cache_entries != 1) {
        ergo_rocm_backend_destroy(backend);
        return 2;
    }
    if (run_cache_key(&api, 0) != 0 || run_cache_key(&api, 1) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 2 || stats.bf16_evictions != 1 ||
        stats.persistent_cache_bytes != sizeof(weight) ||
        stats.persistent_cache_entries != 1) {
        ergo_rocm_backend_destroy(backend);
        return 3;
    }
    uint64_t uploads_before = stats.bf16_weight_upload_calls;
    uint64_t hits_before = stats.bf16_hits;
    output = 0;
    if (api.bf16_linear(api.user, &static_key, &input, 1, 1, NULL, 1,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &output) != 0 || output != input ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.bf16_weight_upload_calls != uploads_before ||
        stats.bf16_hits != hits_before + 1 ||
        stats.persistent_cache_bytes != sizeof(weight) ||
        stats.persistent_cache_entries != 1) {
        ergo_rocm_backend_destroy(backend);
        return 4;
    }
    ergo_rocm_backend_destroy(backend);

    backend = ergo_rocm_backend_create(1, config_sha256, index_sha256);
    if (!backend) return 5;
    api = ergo_rocm_backend_interface(backend);
    output = 0;
    int failed_closed = api.bf16_linear(api.user, &static_key, &input, 1, 1,
        &weight, 1, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &output) != 0 &&
        ergo_rocm_backend_get_stats(backend, &stats) == 0 &&
        stats.current_bytes == 0 && stats.persistent_cache_bytes == 0 &&
        stats.transient_uploads == 0;
    ergo_rocm_backend_destroy(backend);
    if (!failed_closed) return 6;
    puts("ROCm static BF16 pin survived LRU churn and failed closed over budget");
    return 0;
}
#endif

static const float test_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static void test_set_nibble(uint8_t *packed, size_t index, uint8_t code) {
    size_t byte_index = index / 2;
    unsigned shift = (unsigned)(index & 1u) * 4u;
    packed[byte_index] = (uint8_t)((packed[byte_index] & ~(0x0fu << shift)) |
                                   ((code & 0x0fu) << shift));
}

static void test_decode_matrix(const uint8_t *packed, const uint8_t *scales,
                               size_t rows, size_t columns, int transpose,
                               uint16_t *output) {
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column) {
            size_t packed_index = row * (columns / 2) + column / 2;
            unsigned shift = (unsigned)(column & 1u) * 4u;
            uint8_t code = (uint8_t)((packed[packed_index] >> shift) & 15u);
            uint8_t scale_byte = scales[row * (columns / 32) + column / 32];
            float scale = ldexpf(1.0f, (int)scale_byte - 127);
            size_t output_index = transpose ? column * rows + row
                                            : row * columns + column;
            output[output_index] = f32_to_bf16(test_e2m1[code] * scale);
        }
}

static void fill_test_mxfp4_view(ergo_ejwf_mxfp4_view_t *view,
                                 uint8_t payload[2176], uint32_t expert_id) {
    constexpr size_t hidden = 32, intermediate = 64, rank = 32;
    constexpr size_t up_packed_bytes = hidden * rank / 2;
    constexpr size_t up_scale_bytes = hidden * rank / 32;
    constexpr size_t shared_packed_bytes = rank * intermediate / 2;
    constexpr size_t shared_scale_bytes = rank * intermediate / 32;
    constexpr size_t down_packed_bytes = rank * hidden / 2;
    constexpr size_t down_scale_bytes = rank * hidden / 32;
    memset(payload, 0, 2176);
    uint8_t *up = payload;
    uint8_t *up_scale = up + up_packed_bytes;
    uint8_t *shared = up_scale + up_scale_bytes;
    uint8_t *shared_scale = shared + shared_packed_bytes;
    uint8_t *down = shared_scale + shared_scale_bytes;
    uint8_t *down_scale = down + down_packed_bytes;
    for (size_t i = 0; i < hidden * rank; ++i) {
        test_set_nibble(up, i, (uint8_t)((i + expert_id) % 16));
        test_set_nibble(down, i, (uint8_t)((i + 8 + expert_id) % 16));
    }
    for (size_t i = 0; i < rank * intermediate; ++i)
        test_set_nibble(shared, i, (uint8_t)((i + 3 + expert_id) % 16));
    memset(up_scale, 127, up_scale_bytes);
    memset(shared_scale, 127, shared_scale_bytes);
    memset(down_scale, 127, down_scale_bytes);
    up_scale[0] = 128;
    shared_scale[0] = 126;
    down_scale[0] = 128;
    memset(view, 0, sizeof(*view));
    view->header.version = ERGO_EJWF_MXFP4_VERSION;
    view->header.dtype = ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0;
    view->header.method = ERGO_EJWF_MXFP4_METHOD_RELU2;
    view->header.layer = 1;
    view->header.expert_id = expert_id;
    view->header.hidden = hidden;
    view->header.intermediate = intermediate;
    view->header.rank = rank;
    view->header.payload_bytes = 2176;
    memset(view->header.manifest_sha256, 0xa5, 32);
    memset(view->header.layer_sha256, (int)(0x40 + expert_id), 32);
    view->packed_data = payload;
    view->packed_bytes = 2176;
}

static void test_set_mxfp4_block(uint8_t *packed, size_t columns,
                                 size_t row, size_t block_column,
                                 uint8_t code) {
    for (size_t i = 0; i < ERGO_EJWF_MXFP4_BLOCK_VALUES; ++i)
        test_set_nibble(packed,
            row * columns + block_column * ERGO_EJWF_MXFP4_BLOCK_VALUES + i,
            code);
}

static int test_mxfp4_gpu_decode_oracle(
    ergo_rocm_backend_t *backend, const uint8_t config_sha256[32],
    const uint8_t index_sha256[32]) {
    constexpr size_t hidden = 32, intermediate = 64, rank = 32;
    constexpr size_t hidden_rank = hidden * rank;
    constexpr size_t rank_intermediate = rank * intermediate;
    constexpr size_t packed_up_bytes = hidden_rank / 2;
    constexpr size_t up_scale_bytes = hidden_rank / 32;
    constexpr size_t packed_shared_bytes = rank_intermediate / 2;
    constexpr size_t shared_scale_bytes = rank_intermediate / 32;
    constexpr size_t packed_down_bytes = hidden_rank / 2;
    constexpr size_t packed_bytes = 2176;
    const uint8_t scales[] = {0, 126, 127, 128, 254};
    uint8_t payload[packed_bytes], invalid_payload[packed_bytes];
    ergo_ejwf_mxfp4_view_t view;
    fill_test_mxfp4_view(&view, payload, 23);
    memcpy(view.header.config_sha256, config_sha256, 32);
    memcpy(view.header.index_sha256, index_sha256, 32);

    uint8_t *up_scale = payload + packed_up_bytes;
    uint8_t *shared = up_scale + up_scale_bytes;
    uint8_t *shared_scale = shared + packed_shared_bytes;
    uint8_t *down = shared_scale + shared_scale_bytes;
    uint8_t *down_scale = down + packed_down_bytes;
    for (size_t row = 0; row < hidden; ++row) {
        up_scale[row] = scales[row % (sizeof(scales) / sizeof(scales[0]))];
        down_scale[row] = scales[row % (sizeof(scales) / sizeof(scales[0]))];
        if (up_scale[row] == 0)
            test_set_mxfp4_block(payload, rank, row, 0, 7);
        else if (up_scale[row] == 254)
            test_set_mxfp4_block(payload, rank, row, 0, 1);
        if (down_scale[row] == 0)
            test_set_mxfp4_block(down, hidden, row, 0, 7);
        else if (down_scale[row] == 254)
            test_set_mxfp4_block(down, hidden, row, 0, 1);
    }
    for (size_t block = 0; block < shared_scale_bytes; ++block) {
        shared_scale[block] = scales[block % (sizeof(scales) / sizeof(scales[0]))];
        if (shared_scale[block] == 0)
            test_set_mxfp4_block(shared, intermediate, block / 2,
                block % 2, 7);
        else if (shared_scale[block] == 254)
            test_set_mxfp4_block(shared, intermediate, block / 2,
                block % 2, 1);
    }
    view.header.payload_crc32 = ergo_ejwf_mxfp4_crc32(payload, sizeof(payload));
    view.header.payload_crc_valid = 1;

    uint16_t expected_up[hidden_rank], actual_up[hidden_rank];
    uint16_t expected_shared[rank_intermediate], actual_shared[rank_intermediate];
    uint16_t expected_down[hidden_rank], actual_down[hidden_rank];
    if (ergo_ejwf_mxfp4_decode_reference(&view, expected_up, expected_shared,
            expected_down) != 0) {
        fprintf(stderr, "EJWF-MXFP4 CPU decode edge reference failed\n");
        return -1;
    }
    if (ergo_rocm_backend_test_decode_mxfp4(backend, &view,
            actual_up, hidden_rank, actual_shared, rank_intermediate,
            actual_down, hidden_rank) != 0) {
        fprintf(stderr, "EJWF-MXFP4 GPU decode edge helper failed\n");
        return -1;
    }
    if (memcmp(actual_up, expected_up, sizeof(actual_up)) != 0 ||
        memcmp(actual_shared, expected_shared, sizeof(actual_shared)) != 0 ||
        memcmp(actual_down, expected_down, sizeof(actual_down)) != 0) {
        fprintf(stderr, "EJWF-MXFP4 GPU decode differs from CPU BF16 oracle\n");
        return -1;
    }

    memcpy(invalid_payload, payload, sizeof(payload));
    invalid_payload[packed_up_bytes] = 255;
    ergo_ejwf_mxfp4_view_t invalid_view = view;
    invalid_view.packed_data = invalid_payload;
    ergo_compute_backend_stats_t before, after;
    if (ergo_rocm_backend_get_stats(backend, &before) != 0 ||
        ergo_rocm_backend_test_decode_mxfp4(backend, &invalid_view,
            actual_up, hidden_rank, actual_shared, rank_intermediate,
            actual_down, hidden_rank) == 0 ||
        ergo_rocm_backend_get_stats(backend, &after) != 0 ||
        before.device_bytes_current != after.device_bytes_current ||
        before.transient_bytes_current != after.transient_bytes_current) {
        fprintf(stderr, "EJWF-MXFP4 invalid scale was not rejected before staging\n");
        return -1;
    }
    return 0;
}

static int mxfp4_reference(const ergo_ejwf_mxfp4_view_t *view,
                           const uint16_t *inputs, size_t rows,
                           float *output) {
    constexpr size_t hidden = 32, intermediate = 64, rank = 32;
    constexpr size_t up_packed_bytes = hidden * rank / 2;
    constexpr size_t up_scale_bytes = hidden * rank / 32;
    constexpr size_t shared_packed_bytes = rank * intermediate / 2;
    constexpr size_t shared_scale_bytes = rank * intermediate / 32;
    constexpr size_t down_packed_bytes = rank * hidden / 2;
    const uint8_t *up = view->packed_data;
    const uint8_t *up_scale = up + up_packed_bytes;
    const uint8_t *shared = up_scale + up_scale_bytes;
    const uint8_t *shared_scale = shared + shared_packed_bytes;
    const uint8_t *down = shared_scale + shared_scale_bytes;
    const uint8_t *down_scale = down + down_packed_bytes;
    uint16_t a_up[hidden * rank], b_shared[rank * intermediate];
    uint16_t a_down_t[hidden * rank];
    test_decode_matrix(up, up_scale, hidden, rank, 0, a_up);
    test_decode_matrix(shared, shared_scale, rank, intermediate, 0, b_shared);
    test_decode_matrix(down, down_scale, rank, hidden, 1, a_down_t);
    for (size_t row = 0; row < rows; ++row) {
        float low[rank], mid[intermediate], down_rank[rank];
        for (size_t k = 0; k < rank; ++k) {
            float sum = 0.0f;
            for (size_t h = 0; h < hidden; ++h)
                sum += bf16_to_f32(inputs[row * hidden + h]) *
                       bf16_to_f32(a_up[h * rank + k]);
            low[k] = sum;
        }
        for (size_t i = 0; i < intermediate; ++i) {
            float sum = 0.0f;
            for (size_t k = 0; k < rank; ++k)
                sum += low[k] * bf16_to_f32(b_shared[k * intermediate + i]);
            mid[i] = sum > 0.0f ? sum * sum : 0.0f;
        }
        for (size_t k = 0; k < rank; ++k) {
            float sum = 0.0f;
            for (size_t i = 0; i < intermediate; ++i)
                sum += mid[i] * bf16_to_f32(b_shared[k * intermediate + i]);
            down_rank[k] = sum;
        }
        for (size_t h = 0; h < hidden; ++h) {
            float sum = 0.0f;
            for (size_t k = 0; k < rank; ++k)
                sum += down_rank[k] * bf16_to_f32(a_down_t[h * rank + k]);
            output[row * hidden + h] = sum;
        }
    }
    return 0;
}

static int run_mxfp4_and_compare(ergo_compute_backend_t *api,
                                 const ergo_ejwf_mxfp4_view_t *view,
                                 const uint16_t *inputs, size_t rows) {
    float expected[64], actual[64];
    if (!api->ejwf_mxfp4_factor_forward ||
        mxfp4_reference(view, inputs, rows, expected) != 0 ||
        api->ejwf_mxfp4_factor_forward(api->user, view, inputs, rows,
            actual, rows * 32) != 0) return -1;
    for (size_t i = 0; i < rows * 32; ++i) {
        const uint16_t expected_bf16 = f32_to_bf16(expected[i]);
        const uint16_t actual_bf16 = f32_to_bf16(actual[i]);
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected[i]) > 1e-5f ||
            actual_bf16 != expected_bf16) {
            fprintf(stderr, "EJWF-MXFP4 GPU mismatch index=%zu actual=%.9g expected=%.9g\n",
                    i, actual[i], expected[i]);
            return -1;
        }
    }
    return 0;
}

static int run_mxfp4_header_cache_hit_compare(
    ergo_compute_backend_t *api,
    const ergo_ejwf_mxfp4_view_t *full_view,
    const ergo_ejwf_mxfp4_view_t *header_only,
    const uint16_t *inputs, size_t rows) {
    float expected[64], actual[64];
    if (!api->ejwf_mxfp4_factor_forward ||
        mxfp4_reference(full_view, inputs, rows, expected) != 0 ||
        api->ejwf_mxfp4_factor_forward(api->user, header_only, inputs, rows,
            actual, rows * 32) != 0) return -1;
    for (size_t i = 0; i < rows * 32; ++i) {
        const uint16_t expected_bf16 = f32_to_bf16(expected[i]);
        const uint16_t actual_bf16 = f32_to_bf16(actual[i]);
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected[i]) > 1e-5f ||
            actual_bf16 != expected_bf16) return -1;
    }
    return 0;
}

static int test_mxfp4_operator_cache(const uint8_t config_sha256[32],
                                     const uint8_t index_sha256[32]) {
    constexpr size_t cache_bytes = 2176;
    uint8_t payload_a[2176], payload_b[2176];
    ergo_ejwf_mxfp4_view_t view_a, view_b, header_only;
    fill_test_mxfp4_view(&view_a, payload_a, 7);
    fill_test_mxfp4_view(&view_b, payload_b, 8);
    memcpy(view_a.header.config_sha256, config_sha256, 32);
    memcpy(view_a.header.index_sha256, index_sha256, 32);
    memcpy(view_b.header.config_sha256, config_sha256, 32);
    memcpy(view_b.header.index_sha256, index_sha256, 32);
    view_a.packed_data = payload_a;
    view_a.packed_bytes = sizeof(payload_a);
    view_b.packed_data = payload_b;
    view_b.packed_bytes = sizeof(payload_b);
    uint16_t input[2 * 32];
    for (size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i)
        input[i] = f32_to_bf16((float)((int)(i % 11) - 5) * 0.125f);

    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
        cache_bytes, config_sha256, index_sha256);
    if (!backend) return -1;
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    ergo_compute_backend_stats_t stats;
    if (!api.ejwf_mxfp4_factor_cache_ready ||
        ergo_rocm_backend_test_mxfp4_peek_unchanged(
            backend, &view_a.header, 0) != 0) {
        ergo_rocm_backend_destroy(backend);
        return -7;
    }
    if (test_mxfp4_gpu_decode_oracle(backend, config_sha256,
            index_sha256) != 0) {
        ergo_rocm_backend_destroy(backend);
        return -5;
    }
    uint8_t invalid_stage_payload[2176];
    memcpy(invalid_stage_payload, payload_a, sizeof(invalid_stage_payload));
    invalid_stage_payload[32 * 32 / 2] = 255;
    ergo_ejwf_mxfp4_view_t invalid_stage_view = view_a;
    invalid_stage_view.packed_data = invalid_stage_payload;
    if (!api.ejwf_mxfp4_factor_cache_stage ||
        !api.ejwf_mxfp4_factor_cache_pin ||
        api.ejwf_mxfp4_factor_cache_stage(api.user, &invalid_stage_view) == 0 ||
        api.ejwf_mxfp4_factor_cache_pin(api.user,
            &invalid_stage_view.header) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 0 || stats.ejwf_mxfp4_packed_resident_bytes != 0) {
        ergo_rocm_backend_destroy(backend);
        return -6;
    }
    if (!api.ejwf_mxfp4_factor_cache_pin ||
        !api.ejwf_mxfp4_factor_cache_unpin ||
        api.ejwf_mxfp4_factor_cache_pin(api.user, &view_a.header) != 0 ||
        run_mxfp4_and_compare(&api, &view_a, input, 2) != 0 ||
        api.ejwf_mxfp4_factor_cache_pin(api.user, &view_a.header) != 1 ||
        ergo_rocm_backend_test_mxfp4_peek_unchanged(
            backend, &view_a.header, 1) != 0) {
        ergo_rocm_backend_destroy(backend);
        return -1;
    }
    header_only = view_a;
    header_only.packed_data = NULL;
    header_only.packed_bytes = 0;
    float pressure_output[64] = {0};
    if (run_mxfp4_header_cache_hit_compare(&api, &view_a, &header_only,
            input, 2) != 0 ||
        api.ejwf_mxfp4_factor_cache_unpin(api.user, &view_a.header) != 0 ||
        api.ejwf_mxfp4_factor_cache_pin(api.user, &view_a.header) != 1 ||
        api.ejwf_mxfp4_factor_forward(api.user, &view_b, input, 2,
            pressure_output, 64) == 0 ||
        api.ejwf_mxfp4_factor_cache_unpin(api.user, &view_a.header) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 1 || stats.current_bytes != cache_bytes ||
        stats.ejwf_mxfp4_factor_upload_calls != 1 ||
        stats.transient_bytes_current != 0) {
        ergo_rocm_backend_destroy(backend);
        return -2;
    }
    if (run_mxfp4_and_compare(&api, &view_b, input, 2) != 0 ||
        run_mxfp4_and_compare(&api, &view_a, input, 2) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.current_bytes > stats.max_bytes || stats.entries != 1 ||
        stats.ejwf_mxfp4_hits != 1 || stats.ejwf_mxfp4_misses != 4 ||
        stats.ejwf_mxfp4_evictions != 2 ||
        stats.ejwf_mxfp4_factor_upload_calls != 3 ||
        stats.ejwf_mxfp4_factor_upload_bytes != 3 * sizeof(payload_a) ||
        stats.ejwf_mxfp4_decode_launches != 0 ||
        stats.ejwf_mxfp4_forward_calls != 4 ||
        stats.ejwf_mxfp4_packed_resident_bytes != cache_bytes ||
        stats.ejwf_mxfp4_packed_resident_bytes_peak != cache_bytes ||
        stats.ejwf_mxfp4_packed_copy_launches != 0 ||
        stats.ejwf_mxfp4_packed_copy_wait_calls != 0 ||
        stats.ejwf_mxfp4_packed_projection_launches != 16 ||
        stats.ejwf_mxfp4_packed_h2d_calls != 3 ||
        stats.ejwf_mxfp4_packed_h2d_bytes != 3 * sizeof(payload_a) ||
        stats.ejwf_mxfp4_decode_wait_calls != 0 ||
        stats.ejwf_mxfp4_forward_input_copy_calls != 4 ||
        stats.ejwf_mxfp4_forward_input_copy_bytes != 4 * sizeof(input) ||
        stats.ejwf_mxfp4_forward_kernel_wait_calls != 4 ||
        stats.ejwf_mxfp4_forward_output_copy_calls != 4 ||
        stats.ejwf_mxfp4_forward_output_copy_bytes !=
            4 * 2 * 32 * sizeof(float) ||
        stats.ejwf_mxfp4_packed_h2d_ns == 0 ||
        stats.ejwf_mxfp4_decode_wait_ns != 0 ||
        stats.ejwf_mxfp4_packed_copy_wait_ns != 0 ||
        stats.ejwf_mxfp4_forward_input_copy_ns == 0 ||
        stats.ejwf_mxfp4_forward_kernel_wait_ns == 0 ||
        stats.ejwf_mxfp4_forward_output_copy_ns == 0 ||
        stats.transient_bytes_current != 0 ||
        stats.device_bytes_current != stats.current_bytes + stats.scratch_bytes) {
        ergo_rocm_backend_destroy(backend);
        return -3;
    }
    uint64_t reuse_hits = 0;
    for (size_t i = 0; i < ERGO_MXFP4_REUSE_DISTANCE_BUCKETS; ++i)
        reuse_hits += stats.ejwf_mxfp4_reuse_distance_log2[i];
    if (reuse_hits != stats.ejwf_mxfp4_hits) {
        ergo_rocm_backend_destroy(backend);
        return -4;
    }
    ergo_rocm_backend_destroy(backend);
    puts("ROCm EJWF-MXFP4 packed cache, exact operator, and lifecycle fixtures passed");
    return 0;
}

static int test_mxfp4_stage_ahead(const uint8_t config_sha256[32],
                                  const uint8_t index_sha256[32]) {
    constexpr size_t cache_bytes = 4352;
    uint8_t payload_a[2176], payload_b[2176], payload_c[2176];
    ergo_ejwf_mxfp4_view_t view_a, view_b, view_c;
    fill_test_mxfp4_view(&view_a, payload_a, 17);
    fill_test_mxfp4_view(&view_b, payload_b, 18);
    fill_test_mxfp4_view(&view_c, payload_c, 19);
    ergo_ejwf_mxfp4_view_t header_a = view_a, header_b = view_b;
    memcpy(view_a.header.config_sha256, config_sha256, 32);
    memcpy(view_a.header.index_sha256, index_sha256, 32);
    memcpy(view_b.header.config_sha256, config_sha256, 32);
    memcpy(view_b.header.index_sha256, index_sha256, 32);
    memcpy(view_c.header.config_sha256, config_sha256, 32);
    memcpy(view_c.header.index_sha256, index_sha256, 32);
    header_a.header = view_a.header;
    header_b.header = view_b.header;
    header_a.packed_data = NULL;
    header_a.packed_bytes = 0;
    header_b.packed_data = NULL;
    header_b.packed_bytes = 0;
    uint16_t input[2 * 32];
    for (size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i)
        input[i] = f32_to_bf16((float)((int)(i % 7) - 3) * 0.0625f);

    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
        cache_bytes, config_sha256, index_sha256);
    if (!backend) return -1;
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    ergo_compute_backend_stats_t stats;
    ergo_ejwf_mxfp4_view_t stage_views[2] = {view_a, view_b};
    ergo_mxfp4_stage_result_t stage_results[2] = {
        ERGO_MXFP4_STAGE_NOT_STAGED,
        ERGO_MXFP4_STAGE_NOT_STAGED,
    };
    uint8_t *mapped_payloads = NULL;
    int mapped_active = 0;
    int result = -1;
    uint64_t reuse_hits = 0;
    int integrated_gpu = 0;
    ergo_mxfp4_stage_result_t capacity_result = ERGO_MXFP4_STAGE_NOT_STAGED;
    if (!api.ejwf_mxfp4_factor_cache_stage_batch ||
        !api.ejwf_mxfp4_factor_cache_stage ||
        !api.ejwf_mxfp4_factor_cache_unpin) goto cleanup;
    if (hipDeviceGetAttribute(&integrated_gpu,
            hipDeviceAttributeIntegrated, 0) == hipSuccess && integrated_gpu &&
        !api.ejwf_mxfp4_factor_cache_stage_buffer) goto cleanup;
    if (api.ejwf_mxfp4_factor_cache_stage_buffer) {
        if (api.ejwf_mxfp4_factor_cache_stage_buffer(api.user,
                2 * sizeof(payload_a), &mapped_payloads) != 0 ||
            !mapped_payloads) goto cleanup;
        memcpy(mapped_payloads, payload_a, sizeof(payload_a));
        memcpy(mapped_payloads + sizeof(payload_a), payload_b,
               sizeof(payload_b));
        stage_views[0].packed_data = mapped_payloads;
        stage_views[1].packed_data = mapped_payloads + sizeof(payload_a);
        mapped_active = 1;
    }
    if (api.ejwf_mxfp4_factor_cache_stage_batch(api.user,
            stage_views, 2, stage_results) != 0 ||
        stage_results[0] != ERGO_MXFP4_STAGE_STAGED ||
        stage_results[1] != ERGO_MXFP4_STAGE_STAGED ||
        api.ejwf_mxfp4_factor_cache_stage_batch(api.user,
            &view_c, 1, &capacity_result) != 0 ||
        capacity_result != ERGO_MXFP4_STAGE_FAILED_CACHE ||
        run_mxfp4_header_cache_hit_compare(&api, &view_a, &header_a,
            input, 2) != 0 ||
        run_mxfp4_header_cache_hit_compare(&api, &view_b, &header_b,
            input, 2) != 0 ||
        api.ejwf_mxfp4_factor_cache_unpin(api.user, &view_a.header) != 0 ||
        api.ejwf_mxfp4_factor_cache_unpin(api.user, &view_b.header) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.entries != 2 || stats.current_bytes != cache_bytes ||
        stats.ejwf_mxfp4_misses != 3 || stats.ejwf_mxfp4_hits != 2 ||
        stats.ejwf_mxfp4_evictions != 0 ||
        stats.ejwf_mxfp4_factor_upload_calls != 2 ||
        stats.ejwf_mxfp4_decode_launches != 0 ||
        stats.ejwf_mxfp4_packed_resident_bytes != cache_bytes ||
        stats.ejwf_mxfp4_packed_resident_bytes_peak != cache_bytes ||
        stats.ejwf_mxfp4_packed_copy_launches != 1 ||
        stats.ejwf_mxfp4_packed_copy_wait_calls != 1 ||
        stats.ejwf_mxfp4_packed_projection_launches != 8 ||
        stats.ejwf_mxfp4_packed_h2d_calls != (mapped_active ? 0u : 1u) ||
        stats.ejwf_mxfp4_packed_h2d_bytes !=
            (mapped_active ? 0u : 2u * sizeof(payload_a)) ||
        stats.ejwf_mxfp4_mapped_host_stage_batches !=
            (mapped_active ? 1u : 0u) ||
        stats.ejwf_mxfp4_mapped_host_stage_experts !=
            (mapped_active ? 2u : 0u) ||
        stats.ejwf_mxfp4_mapped_host_stage_bytes !=
            (mapped_active ? 2u * sizeof(payload_a) : 0u) ||
        (mapped_active &&
            stats.ejwf_mxfp4_mapped_host_stage_capacity_bytes <
                2 * sizeof(payload_a)) ||
        stats.ejwf_mxfp4_mapped_host_stage_fallback_batches !=
            (mapped_active ? 0u : 1u) ||
        stats.ejwf_mxfp4_decode_wait_calls != 0 ||
        stats.ejwf_mxfp4_forward_input_copy_calls != 2 ||
        stats.ejwf_mxfp4_forward_input_copy_bytes != 2 * sizeof(input) ||
        stats.ejwf_mxfp4_forward_kernel_wait_calls != 2 ||
        stats.ejwf_mxfp4_forward_output_copy_calls != 2 ||
        stats.ejwf_mxfp4_forward_output_copy_bytes !=
            2 * 2 * 32 * sizeof(float) ||
        (!mapped_active && stats.ejwf_mxfp4_packed_h2d_ns == 0) ||
        stats.ejwf_mxfp4_decode_wait_calls != 0 ||
        stats.ejwf_mxfp4_decode_wait_ns != 0 ||
        stats.ejwf_mxfp4_packed_copy_wait_ns == 0 ||
        stats.transient_bytes_current != 0) goto cleanup;
    for (size_t i = 0; i < ERGO_MXFP4_REUSE_DISTANCE_BUCKETS; ++i)
        reuse_hits += stats.ejwf_mxfp4_reuse_distance_log2[i];
    if (reuse_hits != stats.ejwf_mxfp4_hits ||
        api.ejwf_mxfp4_factor_cache_stage(api.user, &view_c) != 0 ||
        api.ejwf_mxfp4_factor_cache_unpin(api.user, &view_c.header) != 0)
        goto cleanup;
    result = 0;
cleanup:
    ergo_rocm_backend_destroy(backend);
    if (result == 0)
        puts(mapped_active
            ? "ROCm unified-memory MXFP4 staging copied mapped packed payloads into cache without packed H2D"
            : "ROCm MXFP4 staging copied packed payloads through the bounded explicit-H2D fallback");
    return result;
}

int main(void) {
    uint8_t config_sha256[32] = {0};
    uint8_t index_sha256[32] = {0};
#ifdef ERGO_ROCM_TEST_HOOKS
    if (test_lru_capacity(config_sha256, index_sha256) != 0) {
        fprintf(stderr, "ROCm hash/LRU capacity fixture failed\n");
        return 9;
    }
    if (test_static_cache_pin(config_sha256, index_sha256) != 0) {
        fprintf(stderr, "ROCm persistent static-weight pin fixture failed\n");
        return 13;
    }
    if (test_output_logits(config_sha256, index_sha256) != 0) {
        fprintf(stderr, "ROCm FP32 output-head fixture failed\n");
        return 11;
    }
    if (benchmark_tiled_vs_scalar(1) != 0 ||
        benchmark_tiled_vs_scalar(16) != 0) {
        fprintf(stderr, "ROCm tiled-versus-scalar benchmark fixture failed\n");
        return 10;
    }
#endif
    ergo_rocm_backend_t *backend = ergo_rocm_backend_create(
            128, config_sha256, index_sha256);
    if (!backend) {
        fprintf(stderr, "ROCm backend creation/device discovery failed\n");
        return 2;
    }
    ergo_compute_backend_t api = ergo_rocm_backend_interface(backend);
    ergo_compute_backend_stats_t stats;
    const uint16_t a_up[6] = {0x3f00, 0x3e80, 0xbf00, 0x3f80, 0x3f40, 0xbe80};
    const uint16_t a_down[6] = {0x3f80, 0x3e80, 0xbf00, 0x3f00, 0x3f40, 0xbe80};
    const uint16_t b_shared[8] = {0x3f00, 0x3e80, 0xbf00, 0x3f40,
                                  0x3e00, 0xbf00, 0x3f00, 0x3e80};
    const float factor_input[6] = {0.5f, -0.25f, 1.0f, -1.0f, 0.75f, 0.125f};
    ergo_ejwf_view_t factor_a, factor_b, factor_c, factor_d, factor_e;
    uint16_t contiguous_factors[20];
    memcpy(contiguous_factors, a_up, sizeof(a_up));
    memcpy(contiguous_factors + 6, a_down, sizeof(a_down));
    memcpy(contiguous_factors + 12, b_shared, sizeof(b_shared));
    fill_ejwf_view(&factor_a, 3, 0x13572468u, a_up, a_down, b_shared);
    fill_ejwf_view(&factor_b, 4, 0x24681357u, a_up, a_down, b_shared);
    fill_ejwf_view(&factor_c, 5, 0x35792468u, a_up, a_down, b_shared);
    fill_ejwf_view(&factor_d, 6, 0x46813579u, a_up, a_down, b_shared);
    fill_ejwf_view(&factor_e, 7, 0x57924680u, contiguous_factors,
                   contiguous_factors + 6, contiguous_factors + 12);

    if (run_linear(&api, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.bf16_linear_calls != 1 || stats.bf16_kernel_launches != 1 ||
        stats.bf16_input_upload_bytes != 2 * 3 * sizeof(uint16_t) ||
        stats.bf16_output_download_bytes != 2 * 4 * sizeof(uint16_t) ||
        stats.bf16_weight_upload_calls != 1 ||
        stats.bf16_weight_upload_bytes != 3 * 4 * sizeof(uint16_t)) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
#ifdef ERGO_ROCM_TEST_HOOKS
    size_t normal_reserve = stats.gpu_memory_reserve_bytes;
    uint64_t hits_before_pressure = stats.bf16_hits;
    uint64_t evictions_before_pressure = stats.bf16_evictions;
    size_t bytes_before_pressure = stats.current_bytes;
    if (ergo_rocm_backend_test_set_reserve(
            backend, stats.gpu_memory_free_bytes + 1) != 0 ||
        run_linear(&api, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        ergo_rocm_backend_test_set_reserve(backend, normal_reserve) != 0 ||
        stats.bf16_hits != hits_before_pressure + 1 ||
        stats.bf16_evictions != evictions_before_pressure ||
        stats.current_bytes != bytes_before_pressure) {
        fprintf(stderr, "ROCm LRU evicted a weight on a cache hit under reserve pressure\n");
        ergo_rocm_backend_destroy(backend);
        return 6;
    }
#else
    if (run_linear(&api, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
#endif
    if (run_linear(&api, ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) ||
        run_ejwf(&api, &factor_a, factor_input, 2) ||
        run_ejwf_cached(&api, &factor_a, factor_input, 2) ||
        run_ejwf(&api, &factor_a, factor_input, 2) ||
        run_ejwf(&api, &factor_b, factor_input, 2) ||
        run_ejwf(&api, &factor_c, factor_input, 2) ||
        run_ejwf(&api, &factor_d, factor_input, 2)) {
        ergo_rocm_backend_destroy(backend);
        return 1;
    }
    ergo_compute_backend_stats_t upload_before, upload_after;
    if (ergo_rocm_backend_get_stats(backend, &upload_before) != 0 ||
        run_ejwf(&api, &factor_e, factor_input, 2) != 0 ||
        ergo_rocm_backend_get_stats(backend, &upload_after) != 0 ||
        upload_after.ejwf_factor_upload_calls !=
            upload_before.ejwf_factor_upload_calls + 1 ||
        upload_after.ejwf_factor_upload_bytes !=
            upload_before.ejwf_factor_upload_bytes + sizeof(contiguous_factors) ||
        upload_after.ejwf_input_upload_bytes !=
            upload_before.ejwf_input_upload_bytes +
                2 * factor_e.header.hidden * sizeof(uint16_t)) {
        fprintf(stderr, "ROCm contiguous EJWF factor upload fixture failed\n");
        ergo_rocm_backend_destroy(backend);
        return 10;
    }
    if (ergo_rocm_backend_get_stats(backend, &stats) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 3;
    }
    size_t eighty_percent_initial =
        (stats.gpu_memory_initial_free_bytes / 100) * 80 +
        ((stats.gpu_memory_initial_free_bytes % 100) * 80) / 100;
    if (stats.current_bytes > stats.max_bytes || stats.peak_bytes > stats.max_bytes ||
        stats.max_bytes > 128 || stats.max_bytes > eighty_percent_initial ||
        stats.device_bytes_current != stats.current_bytes + stats.scratch_bytes +
            stats.transient_bytes_current ||
        stats.device_bytes_peak < stats.device_bytes_current ||
        stats.scratch_bytes_peak < stats.scratch_bytes ||
        stats.transient_bytes_current != 0 || stats.device_free_failures != 0 ||
        stats.device_accounting_errors != 0 ||
        stats.bf16_kernel_launches != stats.bf16_linear_calls ||
        stats.ejwf_kernel_launches != 4 * stats.ejwf_forward_calls ||
        stats.gpu_memory_total_bytes == 0 ||
        stats.gpu_memory_free_bytes > stats.gpu_memory_total_bytes ||
        stats.gpu_memory_min_free_bytes > stats.gpu_memory_free_bytes ||
        stats.gpu_memory_reserve_bytes !=
            stats.gpu_memory_initial_free_bytes - eighty_percent_initial ||
        stats.bf16_hits == 0 || stats.ejwf_hits == 0 || stats.ejwf_misses < 4 ||
        stats.ejwf_evictions == 0) {
        fprintf(stderr, "ROCm cache invariant failed: used=%zu max=%zu peak=%zu free=%zu/%zu initial=%zu reserve=%zu hits=%llu/%llu evict=%llu pressure_evict=%llu\n",
                stats.current_bytes, stats.max_bytes, stats.peak_bytes,
                stats.gpu_memory_free_bytes, stats.gpu_memory_total_bytes,
                stats.gpu_memory_initial_free_bytes, stats.gpu_memory_reserve_bytes,
                (unsigned long long)stats.bf16_hits,
                (unsigned long long)stats.ejwf_hits,
                (unsigned long long)stats.ejwf_evictions,
                (unsigned long long)stats.memory_pressure_evictions);
        ergo_rocm_backend_destroy(backend);
        return 3;
    }
    printf("ROCm BF16 layouts and EJWF cache fixtures passed; cache_bytes=%zu/%zu entries=%zu/%zu device_bytes=%zu/%zu scratch=%zu/%zu transient=%zu/%zu hits=%llu/%llu evictions=%llu gpu_free=%zu/%zu initial_free=%zu reserve=%zu pressure_evictions=%llu ejwf_factor_upload_calls=%llu ejwf_factor_upload_bytes=%llu ejwf_input_upload_bytes=%llu\n",
           stats.current_bytes, stats.max_bytes,
           stats.entries, stats.max_entries,
           stats.device_bytes_current, stats.device_bytes_peak,
           stats.scratch_bytes, stats.scratch_bytes_peak,
           stats.transient_bytes_current, stats.transient_bytes_peak,
           (unsigned long long)stats.bf16_hits,
           (unsigned long long)stats.ejwf_hits,
           (unsigned long long)stats.ejwf_evictions,
           stats.gpu_memory_free_bytes, stats.gpu_memory_total_bytes,
           stats.gpu_memory_initial_free_bytes, stats.gpu_memory_reserve_bytes,
           (unsigned long long)stats.memory_pressure_evictions,
           (unsigned long long)stats.ejwf_factor_upload_calls,
           (unsigned long long)stats.ejwf_factor_upload_bytes,
           (unsigned long long)stats.ejwf_input_upload_bytes);
#ifdef ERGO_ROCM_TEST_HOOKS
    size_t bytes_before_failed_free = stats.current_bytes;
    size_t entries_before_failed_free = stats.entries;
    size_t device_before_failed_free = stats.device_bytes_current;
    uint64_t free_failures_before = stats.device_free_failures;
    if (ergo_rocm_backend_test_fail_oldest_free(backend) == 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.current_bytes != bytes_before_failed_free ||
        stats.entries != entries_before_failed_free ||
        stats.device_bytes_current != device_before_failed_free ||
        stats.device_free_failures != free_failures_before + 1 ||
        ergo_rocm_backend_test_unready_entries(backend) != 1) {
        fprintf(stderr, "ROCm failed hipFree lost cache accounting or left entry usable\n");
        ergo_rocm_backend_destroy(backend);
        return 7;
    }
    if (ergo_rocm_backend_test_free_oldest(backend) != 0 ||
        ergo_rocm_backend_get_stats(backend, &stats) != 0 ||
        stats.current_bytes >= bytes_before_failed_free ||
        stats.entries + 1 != entries_before_failed_free ||
        stats.device_bytes_current != stats.current_bytes + stats.scratch_bytes +
            stats.transient_bytes_current ||
        stats.device_free_failures != free_failures_before + 1 ||
        stats.device_accounting_errors != 0 ||
        ergo_rocm_backend_test_unready_entries(backend) != 0) {
        fprintf(stderr, "ROCm failed hipFree entry could not be retired on retry\n");
        ergo_rocm_backend_destroy(backend);
        return 8;
    }
    printf("ROCm failed-free accounting/retry fixture passed\n");
#endif
    ergo_rocm_backend_destroy(backend);

    backend = ergo_rocm_backend_create((size_t)-1, config_sha256, index_sha256);
    if (!backend || ergo_rocm_backend_get_stats(backend, &stats) != 0) {
        ergo_rocm_backend_destroy(backend);
        return 4;
    }
    eighty_percent_initial =
        (stats.gpu_memory_initial_free_bytes / 100) * 80 +
        ((stats.gpu_memory_initial_free_bytes % 100) * 80) / 100;
    if (stats.max_bytes != eighty_percent_initial ||
        stats.gpu_memory_reserve_bytes !=
            stats.gpu_memory_initial_free_bytes - eighty_percent_initial) {
        fprintf(stderr, "ROCm adaptive cache cap mismatch: max=%zu expected=%zu initial_free=%zu reserve=%zu\n",
                stats.max_bytes, eighty_percent_initial,
                stats.gpu_memory_initial_free_bytes, stats.gpu_memory_reserve_bytes);
        ergo_rocm_backend_destroy(backend);
        return 5;
    }
    printf("ROCm adaptive cache cap passed; cap=%zu (80%% of initial_free=%zu), reserve=%zu\n",
           stats.max_bytes, stats.gpu_memory_initial_free_bytes,
           stats.gpu_memory_reserve_bytes);
    ergo_rocm_backend_destroy(backend);
    if (test_mxfp4_operator_cache(config_sha256, index_sha256) != 0) {
        fprintf(stderr, "ROCm EJWF-MXFP4 operator/cache fixture failed\n");
        return 12;
    }
    if (test_mxfp4_stage_ahead(config_sha256, index_sha256) != 0) {
        fprintf(stderr, "ROCm MXFP4 route-selected stage-ahead fixture failed\n");
        return 15;
    }
    return 0;
}
