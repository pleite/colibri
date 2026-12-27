#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "rocm_linear.h"

#include <hip/hip_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t host_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t host_elapsed_ns(uint64_t start, uint64_t end) {
    return end >= start ? end - start : 0;
}

#define ERGO_ROCM_CACHE_ENTRIES 4096
#define ERGO_ROCM_CACHE_BUCKETS 8192
#define ERGO_ROCM_CACHE_BUDGET_PERCENT 80
#define ERGO_ROCM_CACHE_HIT_DECAY_INTERVAL 8192
#define ERGO_ROCM_OUTPUT_UPLOAD_ROWS 1024
#define ERGO_ROCM_OUTPUT_BATCH_ROWS 16

typedef enum { CACHE_BF16 = 1, CACHE_EJWF = 2, CACHE_EJWF_MXFP4 = 3 } cache_kind_t;

typedef struct {
    uint32_t top1_id;
    float top1_logit;
    float target_logit;
    float logsumexp;
    uint8_t target_valid;
    uint8_t valid;
} output_logits_result_t;

typedef struct {
    int kind;
    int layer_id;
    int32_t expert_id;
    int tensor_id;
    int layout;
    size_t input_width;
    size_t output_width;
    uint32_t crc32;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t rank;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    uint8_t manifest_sha256[32];
    uint8_t artifact_sha256[32];
} cache_key_t;

typedef struct {
    int valid;
    int ready;
    size_t bytes;
    void *device_data;
    cache_key_t key;
    int32_t hash_next;
    int32_t lru_prev;
    int32_t lru_next;
    int32_t free_next;
    uint32_t pin_count;
    uint32_t hit_score;
    uint64_t last_access_sequence;
    uint8_t persistent;
} cache_entry_t;

struct ergo_rocm_backend {
    int device;
    size_t max_cache_bytes;
    size_t current_cache_bytes;
    size_t peak_cache_bytes;
    size_t cache_entries;
    size_t persistent_cache_bytes;
    size_t persistent_cache_entries;
    size_t entry_limit;
    uint64_t cache_accesses;
    int32_t free_head;
    int32_t lru_head;
    int32_t lru_tail;
    int32_t hash_heads[ERGO_ROCM_CACHE_BUCKETS];
    size_t device_bytes_current;
    size_t device_bytes_peak;
    size_t scratch_bytes_peak;
    size_t transient_bytes_current;
    uint64_t bf16_hits, bf16_misses, bf16_evictions;
    uint64_t ejwf_hits, ejwf_misses, ejwf_evictions;
    uint64_t ejwf_mxfp4_hits, ejwf_mxfp4_misses, ejwf_mxfp4_evictions;
    uint64_t ejwf_mxfp4_factor_upload_calls, ejwf_mxfp4_factor_upload_bytes;
    uint64_t ejwf_mxfp4_decode_launches, ejwf_mxfp4_forward_calls;
    size_t ejwf_mxfp4_packed_resident_bytes;
    size_t ejwf_mxfp4_packed_resident_bytes_peak;
    uint64_t ejwf_mxfp4_packed_copy_launches;
    uint64_t ejwf_mxfp4_packed_copy_wait_ns;
    uint64_t ejwf_mxfp4_packed_copy_wait_calls;
    uint64_t ejwf_mxfp4_packed_projection_launches;
    size_t ejwf_mxfp4_mapped_host_stage_capacity_bytes;
    uint64_t ejwf_mxfp4_mapped_host_stage_batches;
    uint64_t ejwf_mxfp4_mapped_host_stage_experts;
    uint64_t ejwf_mxfp4_mapped_host_stage_bytes;
    uint64_t ejwf_mxfp4_mapped_host_stage_alloc_ns;
    uint64_t ejwf_mxfp4_mapped_host_stage_fallback_batches;
    uint64_t ejwf_mxfp4_packed_h2d_ns, ejwf_mxfp4_packed_h2d_calls;
    uint64_t ejwf_mxfp4_packed_h2d_bytes;
    uint64_t ejwf_mxfp4_decode_wait_ns, ejwf_mxfp4_decode_wait_calls;
    uint64_t ejwf_mxfp4_forward_input_copy_ns;
    uint64_t ejwf_mxfp4_forward_input_copy_calls;
    uint64_t ejwf_mxfp4_forward_input_copy_bytes;
    uint64_t ejwf_mxfp4_forward_kernel_wait_ns;
    uint64_t ejwf_mxfp4_forward_kernel_wait_calls;
    uint64_t ejwf_mxfp4_forward_output_copy_ns;
    uint64_t ejwf_mxfp4_forward_output_copy_calls;
    uint64_t ejwf_mxfp4_forward_output_copy_bytes;
    uint64_t ejwf_mxfp4_moe_begin_calls;
    uint64_t ejwf_mxfp4_moe_input_upload_bytes;
    uint64_t ejwf_mxfp4_moe_group_calls;
    uint64_t ejwf_mxfp4_moe_group_experts;
    uint64_t ejwf_mxfp4_moe_group_wait_ns;
    uint64_t ejwf_mxfp4_moe_group_wait_calls;
    uint64_t ejwf_mxfp4_moe_sync_fallback_experts;
    uint64_t ejwf_mxfp4_moe_finish_calls;
    uint64_t ejwf_mxfp4_moe_route_reduce_ns;
    uint64_t ejwf_mxfp4_moe_output_copy_ns;
    uint64_t ejwf_mxfp4_moe_output_copy_calls;
    uint64_t ejwf_mxfp4_moe_output_copy_bytes;
    uint64_t ejwf_mxfp4_reuse_distance_log2[ERGO_MXFP4_REUSE_DISTANCE_BUCKETS];
    uint64_t ejwf_factor_upload_calls;
    uint64_t ejwf_factor_upload_bytes;
    uint64_t ejwf_input_upload_bytes;
    uint64_t output_head_cache_hits;
    uint64_t output_head_uploads;
    uint64_t output_head_upload_bytes;
    cache_entry_t *output_head_persistent_entry;
    uint64_t bf16_linear_calls;
    uint64_t bf16_kernel_launches;
    uint64_t bf16_input_upload_bytes;
    uint64_t bf16_output_download_bytes;
    uint64_t bf16_weight_upload_calls;
    uint64_t bf16_weight_upload_bytes;
    uint64_t ejwf_forward_calls;
    uint64_t ejwf_kernel_launches;
    uint64_t output_head_gemm_launches;
    uint64_t output_head_reduce_launches;
    uint64_t output_head_input_upload_bytes;
    uint64_t output_head_result_download_bytes;
    size_t transient_bytes_peak;
    uint64_t transient_uploads;
    size_t gpu_memory_total_bytes;
    size_t gpu_memory_free_bytes;
    size_t gpu_memory_initial_free_bytes;
    size_t gpu_memory_min_free_bytes;
    size_t gpu_memory_reserve_bytes;
    uint64_t memory_pressure_evictions;
    uint64_t device_free_failures;
    uint64_t device_accounting_errors;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    int integrated_gpu;
    uint8_t *ejwf_mxfp4_mapped_stage_host;
    void *ejwf_mxfp4_mapped_stage_device;
    size_t ejwf_mxfp4_mapped_stage_capacity;
    cache_entry_t entries[ERGO_ROCM_CACHE_ENTRIES];
    uint16_t *d_linear_input;
    uint16_t *d_linear_output;
    size_t linear_input_capacity;
    size_t linear_output_capacity;
    uint16_t *d_factor_input_bf16;
    size_t factor_input_capacity;
    float *d_factor_work;
    size_t factor_work_capacity;
    int ejwf_mxfp4_moe_active;
    size_t ejwf_mxfp4_moe_rows;
    size_t ejwf_mxfp4_moe_hidden;
    size_t ejwf_mxfp4_moe_top_k;
    size_t ejwf_mxfp4_moe_route_count;
    float ejwf_mxfp4_moe_rms_norm_eps;
    float *d_mxfp4_moe_route_weights;
    size_t mxfp4_moe_route_weights_capacity;
    uint16_t *d_mxfp4_moe_route_outputs;
    size_t mxfp4_moe_route_outputs_capacity;
    uint16_t *d_mxfp4_moe_routed_output;
    size_t mxfp4_moe_routed_output_capacity;
    uint32_t *d_mxfp4_moe_group_route_indices;
    size_t mxfp4_moe_group_route_indices_capacity;
    float *d_mxfp4_moe_group_norm_scales;
    size_t mxfp4_moe_group_norm_scales_capacity;
    uint32_t *d_mxfp4_moe_group_route_counts;
    size_t mxfp4_moe_group_route_counts_capacity;
    const uint8_t **d_mxfp4_moe_group_factor_bases;
    size_t mxfp4_moe_group_factor_bases_capacity;
    float *d_mxfp4_moe_norm_inverse;
    size_t mxfp4_moe_norm_inverse_capacity;
#ifdef ERGO_ROCM_TEST_HOOKS
    int test_moe_fail_after_enqueue;
    int test_moe_fail_group_acquire_once;
    uint64_t test_moe_abort_calls;
#endif
    float *d_output_head_input;
    size_t output_head_input_capacity;
    float *d_output_head_logits;
    size_t output_head_logits_capacity;
    output_logits_result_t *d_output_head_results;
    size_t output_head_results_capacity;
    int64_t *d_output_head_targets;
    size_t output_head_targets_capacity;
};

__device__ static float bf16_to_f32_device(uint16_t value) {
    union { uint32_t u; float f; } cvt;
    cvt.u = (uint32_t)value << 16;
    return cvt.f;
}

__device__ static uint16_t f32_to_bf16_device(float value) {
    union { uint32_t u; float f; } cvt;
    cvt.f = value;
    cvt.u += 0x7fffu + ((cvt.u >> 16) & 1u);
    return (uint16_t)(cvt.u >> 16);
}

__global__ static void bf16_linear_kernel(const uint16_t *input,
                                          const uint16_t *weights,
                                          uint16_t *output,
                                          size_t rows,
                                          size_t input_width,
                                          size_t output_width,
                                          int weight_layout) {
    __shared__ float tile_input[16][16];
    __shared__ float tile_weights[16][16];
    const size_t row = (size_t)blockIdx.y * 16 + threadIdx.y;
    const size_t out = (size_t)blockIdx.x * 16 + threadIdx.x;
    const size_t lane = (size_t)threadIdx.y * 16 + threadIdx.x;
    float sum = 0.0f;
    for (size_t k_base = 0; k_base < input_width; k_base += 16) {
        const size_t input_row = (size_t)blockIdx.y * 16 + lane / 16;
        const size_t input_k = k_base + lane % 16;
        tile_input[lane / 16][lane % 16] =
            input_row < rows && input_k < input_width
                ? bf16_to_f32_device(input[input_row * input_width + input_k])
                : 0.0f;

        size_t weight_k_local, weight_out_local;
        if (weight_layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) {
            weight_k_local = lane % 16;
            weight_out_local = lane / 16;
        } else {
            weight_k_local = lane / 16;
            weight_out_local = lane % 16;
        }
        const size_t weight_k = k_base + weight_k_local;
        const size_t weight_out = (size_t)blockIdx.x * 16 + weight_out_local;
        size_t weight_index = 0;
        if (weight_k < input_width && weight_out < output_width) {
            weight_index = weight_layout == ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR
                ? weight_out * input_width + weight_k
                : weight_k * output_width + weight_out;
            tile_weights[weight_k_local][weight_out_local] =
                bf16_to_f32_device(weights[weight_index]);
        } else {
            tile_weights[weight_k_local][weight_out_local] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            sum += tile_input[threadIdx.y][k] * tile_weights[k][threadIdx.x];
        __syncthreads();
    }
    if (row < rows && out < output_width)
        output[row * output_width + out] = f32_to_bf16_device(sum);
}

__global__ static void output_head_gemm_kernel(
    const float *input, const uint16_t *weights, float *logits,
    size_t rows, size_t hidden, size_t vocab) {
    __shared__ float tile_input[16][16];
    __shared__ float tile_weights[16][16];
    const size_t row = (size_t)blockIdx.y * 16 + threadIdx.y;
    const size_t token = (size_t)blockIdx.x * 16 + threadIdx.x;
    const size_t lane = (size_t)threadIdx.y * 16 + threadIdx.x;
    float sum = 0.0f;
    for (size_t k_base = 0; k_base < hidden; k_base += 16) {
        const size_t input_row = (size_t)blockIdx.y * 16 + lane / 16;
        const size_t input_k = k_base + lane % 16;
        tile_input[lane / 16][lane % 16] =
            input_row < rows && input_k < hidden
                ? input[input_row * hidden + input_k] : 0.0f;
        const size_t weight_k_local = lane % 16;
        const size_t weight_token_local = lane / 16;
        const size_t weight_k = k_base + weight_k_local;
        const size_t weight_token = (size_t)blockIdx.x * 16 + weight_token_local;
        tile_weights[weight_k_local][weight_token_local] =
            weight_k < hidden && weight_token < vocab
                ? bf16_to_f32_device(weights[weight_token * hidden + weight_k])
                : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            sum += tile_input[threadIdx.y][k] * tile_weights[k][threadIdx.x];
        __syncthreads();
    }
    if (row < rows && token < vocab) logits[row * vocab + token] = sum;
}

__global__ static void output_head_reduce_kernel(
    const float *logits, size_t rows, size_t vocab, const int64_t *targets,
    output_logits_result_t *results) {
    __shared__ float lane_max[256];
    __shared__ uint32_t lane_id[256];
    __shared__ double lane_sum[256];
    __shared__ int lane_finite[256];
    const size_t row = (size_t)blockIdx.x;
    const unsigned int lane = threadIdx.x;
    if (row >= rows) return;
    if (lane == 0) {
        results[row].target_logit = 0.0f;
        results[row].target_valid = 0;
        results[row].valid = 0;
    }
    __syncthreads();
    float local_max = -INFINITY;
    uint32_t local_id = UINT_MAX;
    int finite_values = 1;
    int64_t target = targets ? targets[row] : -1;
    for (size_t token = lane; token < vocab; token += blockDim.x) {
        float value = logits[row * vocab + token];
        if (!isfinite(value)) {
            finite_values = 0;
            continue;
        }
        if (value > local_max || (value == local_max && token < local_id)) {
            local_max = value;
            local_id = (uint32_t)token;
        }
        if (target >= 0 && token == (size_t)target) {
            results[row].target_logit = value;
            results[row].target_valid = 1;
        }
    }
    lane_max[lane] = local_max;
    lane_id[lane] = local_id;
    lane_finite[lane] = finite_values;
    __syncthreads();
    for (unsigned int step = 128; step > 0; step >>= 1) {
        if (lane < step) {
            float other = lane_max[lane + step];
            uint32_t other_id = lane_id[lane + step];
            if (other > lane_max[lane] ||
                (other == lane_max[lane] && other_id < lane_id[lane])) {
                lane_max[lane] = other;
                lane_id[lane] = other_id;
            }
            lane_finite[lane] &= lane_finite[lane + step];
        }
        __syncthreads();
    }
    if (!lane_finite[0] || lane_id[0] == UINT_MAX) {
        if (lane == 0) results[row].valid = 0;
        return;
    }
    const float maximum = lane_max[0];
    double local_sum = 0.0;
    for (size_t token = lane; token < vocab; token += blockDim.x)
        local_sum += exp((double)logits[row * vocab + token] - (double)maximum);
    lane_sum[lane] = local_sum;
    __syncthreads();
    for (unsigned int step = 128; step > 0; step >>= 1) {
        if (lane < step) lane_sum[lane] += lane_sum[lane + step];
        __syncthreads();
    }
    if (lane == 0) {
        results[row].top1_id = lane_id[0];
        results[row].top1_logit = maximum;
        results[row].logsumexp = (float)((double)maximum + log(lane_sum[0]));
        results[row].valid = isfinite(results[row].logsumexp) && lane_sum[0] > 0.0;
    }
}

__global__ static void ejwf_up_rank_kernel(const uint16_t *input_bf16,
                                           const uint16_t *a_up,
                                           float *rank_values,
                                           size_t rows, size_t hidden,
                                           size_t rank) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * rank;
    if (idx >= count) return;
    const size_t row = idx / rank;
    const size_t k = idx % rank;
    float sum = 0.0f;
    for (size_t h = 0; h < hidden; ++h)
        sum += bf16_to_f32_device(input_bf16[row * hidden + h]) *
               bf16_to_f32_device(a_up[h * rank + k]);
    rank_values[idx] = sum;
}

__global__ static void ejwf_up_expand_relu2_kernel(const float *rank_values,
                                                   const uint16_t *b_shared,
                                                   float *mid,
                                                   size_t rows, size_t rank,
                                                   size_t intermediate) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * intermediate;
    if (idx >= count) return;
    const size_t row = idx / intermediate;
    const size_t i = idx % intermediate;
    float sum = 0.0f;
    for (size_t k = 0; k < rank; ++k)
        sum += rank_values[row * rank + k] *
               bf16_to_f32_device(b_shared[k * intermediate + i]);
    mid[idx] = sum > 0.0f ? sum * sum : 0.0f;
}

__global__ static void ejwf_down_rank_kernel(const float *mid,
                                             const uint16_t *b_shared,
                                             float *rank_values,
                                             size_t rows, size_t rank,
                                             size_t intermediate) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * rank;
    if (idx >= count) return;
    const size_t row = idx / rank;
    const size_t k = idx % rank;
    float sum = 0.0f;
    for (size_t i = 0; i < intermediate; ++i)
        sum += mid[row * intermediate + i] *
               bf16_to_f32_device(b_shared[k * intermediate + i]);
    rank_values[idx] = sum;
}

__global__ static void ejwf_down_expand_kernel(const float *rank_values,
                                               const uint16_t *a_down_t,
                                               float *output,
                                               size_t rows, size_t hidden,
                                               size_t rank) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * hidden;
    if (idx >= count) return;
    const size_t row = idx / hidden;
    const size_t h = idx % hidden;
    float sum = 0.0f;
    for (size_t k = 0; k < rank; ++k)
        sum += rank_values[row * rank + k] *
               bf16_to_f32_device(a_down_t[h * rank + k]);
    output[idx] = sum;
}

__global__ static void ejwf_mxfp4_moe_up_rank_kernel(
    const uint16_t *layer_inputs, const uint32_t *route_indices,
    const uint16_t *a_up, float *rank_values, size_t rows,
    size_t hidden, size_t rank, size_t top_k) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * rank;
    if (idx >= count) return;
    const size_t row = idx / rank;
    const size_t k = idx % rank;
    const size_t input_row = route_indices[row] / top_k;
    float sum = 0.0f;
    for (size_t h = 0; h < hidden; ++h)
        sum += bf16_to_f32_device(layer_inputs[input_row * hidden + h]) *
               bf16_to_f32_device(a_up[h * rank + k]);
    rank_values[idx] = sum;
}

__global__ static void ejwf_mxfp4_moe_norm_inverse_kernel(
    const float *raw_outputs, float *inverse, size_t route_count,
    size_t hidden, float epsilon) {
    const size_t row = (size_t)blockIdx.x;
    if (row >= route_count || threadIdx.x != 0) return;
    float sum_sq = 0.0f;
    for (size_t h = 0; h < hidden; ++h) {
        const uint16_t rounded = f32_to_bf16_device(raw_outputs[row * hidden + h]);
        const float value = bf16_to_f32_device(rounded);
        sum_sq += value * value;
    }
    inverse[row] = 1.0f / sqrtf(sum_sq / (float)hidden + epsilon);
}

__global__ static void ejwf_mxfp4_moe_norm_scatter_kernel(
    const float *raw_outputs, const float *inverse,
    const float *norm_scale, const uint32_t *route_indices,
    uint16_t *route_outputs, size_t route_count, size_t hidden) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = route_count * hidden;
    if (idx >= total) return;
    const size_t row = idx / hidden;
    const size_t h = idx % hidden;
    const uint16_t rounded = f32_to_bf16_device(raw_outputs[idx]);
    const float value = bf16_to_f32_device(rounded);
    const size_t route = route_indices[row];
    route_outputs[route * hidden + h] =
        f32_to_bf16_device((value * inverse[row]) * norm_scale[h]);
}

__device__ static uint16_t ejwf_mxfp4_dequant_bf16_value(
    const uint8_t *packed, const uint8_t *scales, size_t columns,
    size_t row, size_t column);
__device__ static void ejwf_mxfp4_payload_matrix_view(
    const uint8_t *payload, size_t hidden, size_t intermediate, size_t rank,
    int matrix_id, const uint8_t **packed, const uint8_t **scales,
    size_t *columns);

__global__ static void ejwf_mxfp4_moe_batched_projection_kernel(
    const uint16_t *layer_inputs_bf16, float *work,
    const uint8_t *const *packed_bases,
    const uint32_t *route_indices, const uint32_t *route_counts,
    size_t expert_count, size_t max_rows, size_t hidden,
    size_t intermediate, size_t rank, size_t top_k,
    size_t expert_stride, size_t input_offset, size_t output_offset,
    int matrix_id, size_t input_width, size_t output_width,
    int input_from_layer, int weight_input_major, int relu2) {
    __shared__ float tile_input[16][16];
    __shared__ float tile_weights[16][16];
    const size_t expert = (size_t)blockIdx.z;
    const size_t row = (size_t)blockIdx.y * 16 + threadIdx.y;
    const size_t output = (size_t)blockIdx.x * 16 + threadIdx.x;
    if (expert >= expert_count) return;
    const size_t active_rows = route_counts[expert];
    const uint8_t *packed = packed_bases[expert];
    const uint8_t *matrix_packed = NULL, *matrix_scales = NULL;
    size_t matrix_columns = 0;
    ejwf_mxfp4_payload_matrix_view(packed, hidden, intermediate, rank,
        matrix_id, &matrix_packed, &matrix_scales, &matrix_columns);
    float *expert_work = work + expert * expert_stride;
    const size_t route_base = expert * ERGO_EJWF_MXFP4_MOE_ROWS_MAX;
    float sum = 0.0f;

    for (size_t k_base = 0; k_base < input_width; k_base += 16) {
        const size_t input_k = k_base + threadIdx.x;
        float input_value = 0.0f;
        if (row < active_rows && input_k < input_width) {
            if (input_from_layer) {
                const size_t input_row = route_indices[route_base + row] / top_k;
                input_value = bf16_to_f32_device(
                    layer_inputs_bf16[input_row * hidden + input_k]);
            } else {
                input_value = expert_work[input_offset + row * input_width + input_k];
            }
        }
        tile_input[threadIdx.y][threadIdx.x] = input_value;

        const size_t lane = (size_t)threadIdx.y * 16 + threadIdx.x;
        size_t weight_k_local, weight_output_local;
        if (weight_input_major) {
            weight_k_local = lane / 16;
            weight_output_local = lane % 16;
        } else {
            weight_k_local = lane % 16;
            weight_output_local = lane / 16;
        }
        const size_t weight_k = k_base + weight_k_local;
        const size_t weight_output = (size_t)blockIdx.x * 16 +
                                     weight_output_local;
        float weight_value = 0.0f;
        if (weight_k < input_width && weight_output < output_width) {
            const size_t source_row = weight_input_major
                ? weight_k : weight_output;
            const size_t source_column = weight_input_major
                ? weight_output : weight_k;
            weight_value = bf16_to_f32_device(
                ejwf_mxfp4_dequant_bf16_value(matrix_packed, matrix_scales,
                    matrix_columns, source_row, source_column));
        }
        tile_weights[weight_k_local][weight_output_local] = weight_value;
        __syncthreads();

        if (row < active_rows && output < output_width) {
            size_t tile_count = input_width - k_base;
            if (tile_count > 16) tile_count = 16;
            for (size_t k = 0; k < tile_count; ++k)
                sum += tile_input[threadIdx.y][k] * tile_weights[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < active_rows && output < output_width) {
        if (relu2) sum = sum > 0.0f ? sum * sum : 0.0f;
        expert_work[output_offset + row * output_width + output] = sum;
    }
}

__global__ static void ejwf_mxfp4_moe_batched_norm_inverse_kernel(
    const float *work, const uint32_t *route_counts, float *inverse,
    size_t expert_count, size_t max_rows, size_t expert_stride,
    size_t raw_output_offset, size_t hidden, float epsilon) {
    const size_t row = (size_t)blockIdx.x;
    const size_t expert = (size_t)blockIdx.y;
    if (expert >= expert_count || row >= max_rows || threadIdx.x != 0 ||
        row >= route_counts[expert]) return;
    const float *raw = work + expert * expert_stride + raw_output_offset +
                       row * hidden;
    float sum_sq = 0.0f;
    for (size_t h = 0; h < hidden; ++h) {
        const uint16_t rounded = f32_to_bf16_device(raw[h]);
        const float value = bf16_to_f32_device(rounded);
        sum_sq += value * value;
    }
    inverse[expert * max_rows + row] =
        1.0f / sqrtf(sum_sq / (float)hidden + epsilon);
}

__global__ static void ejwf_mxfp4_moe_batched_norm_scatter_kernel(
    const float *work, const float *inverse, const float *norm_scales,
    const uint32_t *route_indices, const uint32_t *route_counts,
    uint16_t *route_outputs, size_t expert_count, size_t max_rows,
    size_t expert_stride, size_t raw_output_offset, size_t hidden) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = expert_count * max_rows * hidden;
    if (idx >= total) return;
    const size_t expert_row = idx / hidden;
    const size_t h = idx % hidden;
    const size_t expert = expert_row / max_rows;
    const size_t row = expert_row % max_rows;
    if (row >= route_counts[expert]) return;
    const size_t route = route_indices[
        expert * ERGO_EJWF_MXFP4_MOE_ROWS_MAX + row];
    const float *raw = work + expert * expert_stride + raw_output_offset +
                       row * hidden;
    const uint16_t rounded = f32_to_bf16_device(raw[h]);
    const float value = bf16_to_f32_device(rounded);
    route_outputs[route * hidden + h] = f32_to_bf16_device(
        (value * inverse[expert * max_rows + row]) *
        norm_scales[expert * hidden + h]);
}

__global__ static void ejwf_mxfp4_moe_route_reduce_kernel(
    const uint16_t *route_outputs, const float *route_weights,
    uint16_t *routed_output, size_t rows, size_t hidden, size_t top_k) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * hidden;
    if (idx >= count) return;
    const size_t row = idx / hidden;
    const size_t h = idx % hidden;
    float sum = 0.0f;
    for (size_t slot = 0; slot < top_k; ++slot) {
        const size_t route = row * top_k + slot;
        sum += bf16_to_f32_device(route_outputs[route * hidden + h]) *
               route_weights[route];
    }
    routed_output[idx] = f32_to_bf16_device(sum);
}

__device__ static float mxfp4_e2m1_value(uint8_t code) {
    const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                2.0f, 3.0f, 4.0f, 6.0f};
    float value = magnitude[code & 7u];
    return (code & 8u) ? -value : value;
}

__device__ static uint16_t ejwf_mxfp4_dequant_bf16_value(
    const uint8_t *packed, const uint8_t *scales, size_t columns,
    size_t row, size_t column) {
    const uint8_t packed_byte = packed[row * (columns / 2) + column / 2];
    const uint8_t code = (uint8_t)((packed_byte >> ((column & 1u) * 4u)) & 0x0fu);
    const uint8_t scale_byte =
        scales[row * (columns / ERGO_EJWF_MXFP4_BLOCK_VALUES) +
               column / ERGO_EJWF_MXFP4_BLOCK_VALUES];
    const float scale = ldexpf(1.0f, (int)scale_byte - 127);
    return f32_to_bf16_device(mxfp4_e2m1_value(code) * scale);
}

__device__ static void ejwf_mxfp4_payload_matrix_view(
    const uint8_t *payload, size_t hidden, size_t intermediate, size_t rank,
    int matrix_id, const uint8_t **packed, const uint8_t **scales,
    size_t *columns) {
    const size_t hidden_rank = hidden * rank;
    const size_t rank_intermediate = rank * intermediate;
    const size_t up_packed_bytes = hidden_rank / 2;
    const size_t up_scale_bytes = hidden_rank / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    const size_t shared_packed_bytes = rank_intermediate / 2;
    const size_t shared_scale_bytes =
        rank_intermediate / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    if (matrix_id == 0) {
        *packed = payload;
        *scales = payload + up_packed_bytes;
        *columns = rank;
    } else if (matrix_id == 1) {
        *packed = payload + up_packed_bytes + up_scale_bytes;
        *scales = *packed + shared_packed_bytes;
        *columns = intermediate;
    } else {
        const size_t down_offset = up_packed_bytes + up_scale_bytes +
            shared_packed_bytes + shared_scale_bytes;
        *packed = payload + down_offset;
        *scales = *packed + up_packed_bytes;
        *columns = hidden;
    }
}

/* Decode one linear matrix position. A-downT writes its transpose so the
 * factor buffer matches the runtime [hidden,rank] layout. */
__device__ static void ejwf_mxfp4_decode_element(
    const uint8_t *packed, const uint8_t *scales, uint16_t *output,
    size_t rows, size_t columns, size_t index, int transpose) {
    const size_t row = index / columns;
    const size_t column = index % columns;
    const size_t output_index = transpose ? column * rows + row : index;
    output[output_index] = ejwf_mxfp4_dequant_bf16_value(
        packed, scales, columns, row, column);
}

__global__ static void ejwf_mxfp4_packed_projection_kernel(
    const uint16_t *layer_inputs_bf16, const float *input_values,
    const uint32_t *route_indices, const uint8_t *packed_payload,
    float *output, size_t rows, size_t hidden, size_t intermediate,
    size_t rank, size_t top_k, size_t input_width, size_t output_width,
    int input_from_layer, int matrix_id, int weight_input_major, int relu2) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = rows * output_width;
    if (idx >= count) return;
    const size_t row = idx / output_width;
    const size_t output_index = idx % output_width;
    const size_t input_row = route_indices
        ? route_indices[row] / top_k : row;
    const uint8_t *matrix_packed = NULL, *matrix_scales = NULL;
    size_t matrix_columns = 0;
    ejwf_mxfp4_payload_matrix_view(packed_payload, hidden, intermediate,
        rank, matrix_id, &matrix_packed, &matrix_scales, &matrix_columns);
    float sum = 0.0f;
    for (size_t k = 0; k < input_width; ++k) {
        const float input_value = input_from_layer
            ? bf16_to_f32_device(layer_inputs_bf16[input_row * hidden + k])
            : input_values[row * input_width + k];
        const size_t source_row = weight_input_major ? k : output_index;
        const size_t source_column = weight_input_major ? output_index : k;
        const float weight = bf16_to_f32_device(
            ejwf_mxfp4_dequant_bf16_value(matrix_packed, matrix_scales,
                matrix_columns, source_row, source_column));
        sum += input_value * weight;
    }
    if (relu2) sum = sum > 0.0f ? sum * sum : 0.0f;
    output[idx] = sum;
}

static int checked_mul(size_t a, size_t b, size_t *out);

static int launch_ejwf_mxfp4_packed_projection(
    ergo_rocm_backend_t *backend, const uint16_t *layer_inputs_bf16,
    const float *input_values, const uint32_t *route_indices,
    const uint8_t *packed_payload, float *output, size_t rows,
    size_t hidden, size_t intermediate, size_t rank, size_t top_k,
    size_t input_width, size_t output_width, int input_from_layer,
    int matrix_id, int weight_input_major, int relu2) {
    size_t count = 0;
    if (!backend || !packed_payload || !output || rows == 0 ||
        input_width == 0 || output_width == 0 || top_k == 0 ||
        (input_from_layer && !layer_inputs_bf16) ||
        (!input_from_layer && !input_values) ||
        !checked_mul(rows, output_width, &count) || count == 0 ||
        count > SIZE_MAX - 255 || (count + 255) / 256 > UINT_MAX)
        return -1;
    hipLaunchKernelGGL(ejwf_mxfp4_packed_projection_kernel,
        dim3((unsigned int)((count + 255) / 256)), dim3(256), 0, 0,
        layer_inputs_bf16, input_values, route_indices, packed_payload, output,
        rows, hidden, intermediate, rank, top_k, input_width, output_width,
        input_from_layer, matrix_id, weight_input_major, relu2);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;
    backend->ejwf_mxfp4_packed_projection_launches++;
    return 0;
}

/* Decode the three factor matrices in one launch: up [hidden,rank], shared
 * [rank,intermediate], and downT [rank,hidden] -> runtime [hidden,rank]. */
__global__ static void ejwf_mxfp4_decode_fused_kernel(
    const uint8_t *packed, uint16_t *decoded_up, uint16_t *decoded_down,
    uint16_t *decoded_shared, size_t hidden, size_t intermediate,
    size_t rank) {
    const size_t hidden_rank = hidden * rank;
    const size_t rank_intermediate = rank * intermediate;
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = 2 * hidden_rank + rank_intermediate;
    if (index >= total) return;

    const size_t up_packed_bytes = hidden_rank / 2;
    const size_t up_scale_bytes = hidden_rank / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    const size_t shared_packed_bytes = rank_intermediate / 2;
    const size_t shared_scale_bytes =
        rank_intermediate / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    const size_t down_offset = up_packed_bytes + up_scale_bytes +
                               shared_packed_bytes + shared_scale_bytes;
    if (index < hidden_rank) {
        ejwf_mxfp4_decode_element(packed, packed + up_packed_bytes,
                decoded_up, hidden, rank, index, 0);
    } else if (index < hidden_rank + rank_intermediate) {
        const size_t local = index - hidden_rank;
        const uint8_t *shared = packed + up_packed_bytes + up_scale_bytes;
        ejwf_mxfp4_decode_element(shared, shared + shared_packed_bytes,
                decoded_shared, rank, intermediate, local, 0);
    } else {
        const size_t local = index - hidden_rank - rank_intermediate;
        const uint8_t *down_t = packed + down_offset;
        ejwf_mxfp4_decode_element(down_t, down_t + up_packed_bytes,
                decoded_down, rank, hidden, local, 1);
    }
}

/* Copy a bounded batch of packed records into cache-owned allocations. The
 * source records may be contiguous in a temporary staging slab or exposed
 * through mapped-host aliases; destinations always belong to cache entries. */
__global__ static void ejwf_mxfp4_copy_batch_kernel(
    const uint8_t *packed_batch, const uint8_t *const *packed_ptrs,
    uint8_t *const *packed_targets, size_t packed_bytes, size_t batch_count) {
    const size_t expert = (size_t)blockIdx.y;
    const size_t offset = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= batch_count || offset >= packed_bytes) return;
    const uint8_t *source = packed_ptrs
        ? packed_ptrs[expert] : packed_batch + expert * packed_bytes;
    packed_targets[expert][offset] = source[offset];
}

static int make_device_room(ergo_rocm_backend_t *backend, size_t bytes,
                            cache_entry_t *protected_entry);
static int sample_device_memory(ergo_rocm_backend_t *backend);

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static int checked_add_size(size_t a, size_t b, size_t *out) {
    if (!out || b > SIZE_MAX - a) return 0;
    *out = a + b;
    return 1;
}

static int allocate_device_bytes(ergo_rocm_backend_t *backend,
                                 void **device_ptr, size_t bytes) {
    if (!backend || !device_ptr || bytes == 0 ||
        bytes > SIZE_MAX - backend->device_bytes_current ||
        hipMalloc(device_ptr, bytes) != hipSuccess) return -1;
    backend->device_bytes_current += bytes;
    if (backend->device_bytes_current > backend->device_bytes_peak)
        backend->device_bytes_peak = backend->device_bytes_current;
    (void)sample_device_memory(backend);
    return 0;
}

static int free_device_bytes_with(ergo_rocm_backend_t *backend, void *device_ptr,
                                  size_t bytes,
                                  hipError_t (*free_device)(void *)) {
    if (!backend || !device_ptr || !free_device) return -1;
    if (free_device(device_ptr) != hipSuccess) {
        backend->device_free_failures++;
        return -1;
    }
    if (backend->device_bytes_current < bytes) {
        backend->device_accounting_errors++;
        backend->device_bytes_current = 0;
        return 0;
    }
    backend->device_bytes_current -= bytes;
    return 0;
}

static int free_device_bytes(ergo_rocm_backend_t *backend, void *device_ptr,
                             size_t bytes) {
    return free_device_bytes_with(backend, device_ptr, bytes, hipFree);
}

static int allocate_transient_device(ergo_rocm_backend_t *backend,
                                     void **device_ptr, size_t bytes) {
    if (allocate_device_bytes(backend, device_ptr, bytes) != 0) return -1;
    if (bytes > SIZE_MAX - backend->transient_bytes_current) {
        (void)free_device_bytes(backend, *device_ptr, bytes);
        *device_ptr = NULL;
        return -1;
    }
    backend->transient_bytes_current += bytes;
    if (backend->transient_bytes_current > backend->transient_bytes_peak)
        backend->transient_bytes_peak = backend->transient_bytes_current;
    return 0;
}

static int free_transient_device(ergo_rocm_backend_t *backend, void *device_ptr,
                                 size_t bytes) {
    if (free_device_bytes(backend, device_ptr, bytes) != 0) return -1;
    if (backend->transient_bytes_current < bytes) {
        backend->device_accounting_errors++;
        backend->transient_bytes_current = 0;
        return -1;
    }
    backend->transient_bytes_current -= bytes;
    return 0;
}

static void update_scratch_peak(ergo_rocm_backend_t *backend) {
    size_t scratch = backend->linear_input_capacity +
                     backend->linear_output_capacity +
                     backend->factor_input_capacity +
                     backend->factor_work_capacity +
                     backend->mxfp4_moe_route_weights_capacity +
                     backend->mxfp4_moe_route_outputs_capacity +
                     backend->mxfp4_moe_routed_output_capacity +
                     backend->mxfp4_moe_group_route_indices_capacity +
                     backend->mxfp4_moe_group_norm_scales_capacity +
                     backend->mxfp4_moe_group_route_counts_capacity +
                     backend->mxfp4_moe_group_factor_bases_capacity +
                     backend->mxfp4_moe_norm_inverse_capacity +
                     backend->output_head_input_capacity +
                     backend->output_head_logits_capacity +
                     backend->output_head_results_capacity +
                     backend->output_head_targets_capacity;
    if (scratch > backend->scratch_bytes_peak)
        backend->scratch_bytes_peak = scratch;
}

template <typename T>
static int ensure_device_buffer(ergo_rocm_backend_t *backend, T **buffer,
                                size_t *capacity, size_t required_bytes) {
    if (*capacity >= required_bytes) return 0;
    if (make_device_room(backend, required_bytes, NULL) < 0) return -1;
    void *replacement_ptr = NULL;
    if (allocate_device_bytes(backend, &replacement_ptr, required_bytes) != 0)
        return -1;
    T *replacement = static_cast<T *>(replacement_ptr);
    if (*buffer && free_device_bytes(backend, *buffer, *capacity) != 0) {
        (void)free_device_bytes(backend, replacement, required_bytes);
        return -1;
    }
    *buffer = replacement;
    *capacity = required_bytes;
    update_scratch_peak(backend);
    return 0;
}

static void fill_cache_key(cache_key_t *key, int kind) {
    memset(key, 0, sizeof(*key));
    key->kind = kind;
}

static int cache_key_equal(const cache_key_t *a, const cache_key_t *b) {
    return memcmp(a, b, sizeof(*a)) == 0;
}

static int32_t cache_entry_index(const ergo_rocm_backend_t *backend,
                                 const cache_entry_t *entry) {
    ptrdiff_t index = entry - backend->entries;
    return index >= 0 && (size_t)index < ERGO_ROCM_CACHE_ENTRIES
        ? (int32_t)index : -1;
}

static size_t cache_hash_bucket(const cache_key_t *key) {
    const uint8_t *bytes = (const uint8_t *)key;
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < sizeof(*key); ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return (size_t)(hash % ERGO_ROCM_CACHE_BUCKETS);
}

static void cache_lru_remove(ergo_rocm_backend_t *backend, int32_t index) {
    cache_entry_t *entry = &backend->entries[index];
    if (entry->lru_prev >= 0)
        backend->entries[entry->lru_prev].lru_next = entry->lru_next;
    else if (backend->lru_head == index)
        backend->lru_head = entry->lru_next;
    if (entry->lru_next >= 0)
        backend->entries[entry->lru_next].lru_prev = entry->lru_prev;
    else if (backend->lru_tail == index)
        backend->lru_tail = entry->lru_prev;
    entry->lru_prev = -1;
    entry->lru_next = -1;
}

static void cache_lru_push_front(ergo_rocm_backend_t *backend, int32_t index) {
    cache_entry_t *entry = &backend->entries[index];
    entry->lru_prev = -1;
    entry->lru_next = backend->lru_head;
    if (backend->lru_head >= 0)
        backend->entries[backend->lru_head].lru_prev = index;
    else
        backend->lru_tail = index;
    backend->lru_head = index;
}

static void cache_touch(ergo_rocm_backend_t *backend, cache_entry_t *entry) {
    int32_t index = cache_entry_index(backend, entry);
    if (index < 0 || backend->lru_head == index) return;
    cache_lru_remove(backend, index);
    cache_lru_push_front(backend, index);
}

static void cache_decay_hit_scores(ergo_rocm_backend_t *backend) {
    for (size_t i = 0; i < ERGO_ROCM_CACHE_ENTRIES; ++i) {
        cache_entry_t *entry = &backend->entries[i];
        if (entry->valid && !entry->persistent) entry->hit_score >>= 1;
    }
}

static void cache_hash_insert(ergo_rocm_backend_t *backend, int32_t index) {
    cache_entry_t *entry = &backend->entries[index];
    size_t bucket = cache_hash_bucket(&entry->key);
    entry->hash_next = backend->hash_heads[bucket];
    backend->hash_heads[bucket] = index;
}

static void cache_hash_remove(ergo_rocm_backend_t *backend, int32_t index) {
    cache_entry_t *entry = &backend->entries[index];
    size_t bucket = cache_hash_bucket(&entry->key);
    int32_t *link = &backend->hash_heads[bucket];
    while (*link >= 0) {
        if (*link == index) {
            *link = backend->entries[*link].hash_next;
            break;
        }
        link = &backend->entries[*link].hash_next;
    }
    entry->hash_next = -1;
}

static cache_entry_t *cache_find_ready(ergo_rocm_backend_t *backend,
                                       const cache_key_t *key, size_t bytes) {
    size_t bucket = cache_hash_bucket(key);
    for (int32_t index = backend->hash_heads[bucket]; index >= 0;
         index = backend->entries[index].hash_next) {
        cache_entry_t *entry = &backend->entries[index];
        if (entry->valid && entry->ready && entry->bytes == bytes &&
            cache_key_equal(&entry->key, key)) return entry;
    }
    return NULL;
}

static int make_bf16_cache_key(ergo_rocm_backend_t *backend,
                               const ergo_compute_weight_key_t *key,
                               size_t input_width, size_t output_width,
                               int layout, cache_key_t *cache_key,
                               size_t *weight_bytes) {
    size_t elements;
    if (!backend || !key || !cache_key || !weight_bytes ||
        key->layer_id < 0 || key->tensor_id < ERGO_COMPUTE_TENSOR_ATTN_QKV ||
        key->tensor_id > ERGO_COMPUTE_TENSOR_OUTPUT_HEAD ||
        input_width == 0 || output_width == 0 ||
        (layout != ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR &&
         layout != ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) ||
        !checked_mul(input_width, output_width, &elements) ||
        !checked_mul(elements, sizeof(uint16_t), weight_bytes)) return 0;
    fill_cache_key(cache_key, CACHE_BF16);
    cache_key->layer_id = key->layer_id;
    cache_key->expert_id = key->expert_id;
    cache_key->tensor_id = (int)key->tensor_id;
    cache_key->layout = layout;
    cache_key->input_width = input_width;
    cache_key->output_width = output_width;
    memcpy(cache_key->config_sha256, backend->config_sha256, 32);
    memcpy(cache_key->index_sha256, backend->index_sha256, 32);
    return 1;
}

static int make_ejwf_cache_key(ergo_rocm_backend_t *backend,
                               const ergo_ejwf_header_t *header,
                               cache_key_t *cache_key, size_t *factor_bytes) {
    size_t hidden_rank, rank_intermediate, a_bytes, b_bytes;
    if (!backend || !header || !cache_key || !factor_bytes ||
        header->version != ERGO_EJWF_VERSION || header->layer == 0 ||
        header->layer >= 64 || header->expert_id >= 256 ||
        header->dtype != ERGO_EJWF_DTYPE_BF16 ||
        header->method != ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE ||
        header->hidden == 0 || header->intermediate == 0 || header->rank == 0 ||
        memcmp(header->config_sha256, backend->config_sha256, 32) != 0 ||
        memcmp(header->index_sha256, backend->index_sha256, 32) != 0 ||
        !checked_mul(header->hidden, header->rank, &hidden_rank) ||
        !checked_mul(header->rank, header->intermediate, &rank_intermediate) ||
        !checked_mul(hidden_rank, sizeof(uint16_t), &a_bytes) ||
        !checked_mul(rank_intermediate, sizeof(uint16_t), &b_bytes) ||
        header->a_up_bytes != a_bytes || header->a_down_t_bytes != a_bytes ||
        header->b_shared_bytes != b_bytes ||
        a_bytes > (SIZE_MAX - b_bytes) / 2) return 0;
    *factor_bytes = 2 * a_bytes + b_bytes;
    fill_cache_key(cache_key, CACHE_EJWF);
    cache_key->layer_id = (int)header->layer;
    cache_key->expert_id = (int32_t)header->expert_id;
    cache_key->crc32 = header->crc32;
    cache_key->hidden = header->hidden;
    cache_key->intermediate = header->intermediate;
    cache_key->rank = header->rank;
    memcpy(cache_key->config_sha256, header->config_sha256, 32);
    memcpy(cache_key->index_sha256, header->index_sha256, 32);
    return 1;
}

static int ejwf_mxfp4_device_sizes(
    const ergo_ejwf_mxfp4_header_t *header, size_t *packed_bytes,
    size_t *factor_bytes, size_t *hidden_rank_out,
    size_t *rank_intermediate_out) {
    size_t hidden_rank, rank_intermediate, packed_up, scale_up;
    size_t packed_shared, scale_shared, packed_down, scale_down;
    size_t total = 0, a_bytes, b_bytes;
    if (!header || !packed_bytes || !factor_bytes || !hidden_rank_out ||
        !rank_intermediate_out || header->version != ERGO_EJWF_MXFP4_VERSION ||
        header->dtype != ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0 ||
        header->method != ERGO_EJWF_MXFP4_METHOD_RELU2 ||
        header->layer == 0 || header->layer >= 64 || header->expert_id >= 256 ||
        header->hidden == 0 || header->intermediate == 0 || header->rank == 0 ||
        header->hidden % 32 != 0 || header->intermediate % 32 != 0 ||
        header->rank % 32 != 0 ||
        !checked_mul(header->hidden, header->rank, &hidden_rank) ||
        !checked_mul(header->rank, header->intermediate, &rank_intermediate))
        return 0;
    packed_up = hidden_rank / 2;
    scale_up = hidden_rank / 32;
    packed_shared = rank_intermediate / 2;
    scale_shared = rank_intermediate / 32;
    packed_down = packed_up;
    scale_down = scale_up;
    if (!checked_mul(hidden_rank, sizeof(uint16_t), &a_bytes) ||
        !checked_mul(rank_intermediate, sizeof(uint16_t), &b_bytes) ||
        a_bytes > (SIZE_MAX - b_bytes) / 2 ||
        !checked_add_size(total, packed_up, &total) ||
        !checked_add_size(total, scale_up, &total) ||
        !checked_add_size(total, packed_shared, &total) ||
        !checked_add_size(total, scale_shared, &total) ||
        !checked_add_size(total, packed_down, &total) ||
        !checked_add_size(total, scale_down, &total) ||
        header->payload_bytes != total) return 0;
    *packed_bytes = total;
    *factor_bytes = 2 * a_bytes + b_bytes;
    *hidden_rank_out = hidden_rank;
    *rank_intermediate_out = rank_intermediate;
    return 1;
}

static int make_ejwf_mxfp4_cache_key(
    ergo_rocm_backend_t *backend, const ergo_ejwf_mxfp4_header_t *header,
    cache_key_t *cache_key, size_t *packed_bytes, size_t *factor_bytes) {
    size_t hidden_rank, rank_intermediate;
    if (!backend || !header || !cache_key || !packed_bytes || !factor_bytes ||
        memcmp(header->config_sha256, backend->config_sha256, 32) != 0 ||
        memcmp(header->index_sha256, backend->index_sha256, 32) != 0 ||
        !ejwf_mxfp4_device_sizes(header, packed_bytes, factor_bytes,
                                 &hidden_rank, &rank_intermediate)) return 0;
    (void)hidden_rank;
    (void)rank_intermediate;
    /* Package identity is trusted immutable for this process; key by its
     * static digests and coordinates instead of hashing each payload read. */
    fill_cache_key(cache_key, CACHE_EJWF_MXFP4);
    cache_key->layer_id = (int)header->layer;
    cache_key->expert_id = (int32_t)header->expert_id;
    cache_key->hidden = header->hidden;
    cache_key->intermediate = header->intermediate;
    cache_key->rank = header->rank;
    memcpy(cache_key->config_sha256, header->config_sha256, 32);
    memcpy(cache_key->index_sha256, header->index_sha256, 32);
    memcpy(cache_key->manifest_sha256, header->manifest_sha256, 32);
    memcpy(cache_key->artifact_sha256, header->layer_sha256, 32);
    return 1;
}

static int cache_pin(ergo_rocm_backend_t *backend, const cache_key_t *key,
                     size_t bytes) {
    cache_entry_t *entry = cache_find_ready(backend, key, bytes);
    if (!entry) return 0;
    if (entry->pin_count == UINT32_MAX) return -1;
    entry->pin_count++;
    cache_touch(backend, entry);
    return 1;
}

static int cache_unpin(ergo_rocm_backend_t *backend, const cache_key_t *key,
                       size_t bytes) {
    cache_entry_t *entry = cache_find_ready(backend, key, bytes);
    if (!entry || entry->pin_count == 0) return -1;
    entry->pin_count--;
    return 0;
}

static int cache_mark_persistent(ergo_rocm_backend_t *backend,
                                 cache_entry_t *entry) {
    if (!backend || !entry || !entry->valid || !entry->ready) return -1;
    if (entry->persistent) return 0;
    if (entry->bytes > backend->max_cache_bytes ||
        backend->persistent_cache_bytes > backend->max_cache_bytes - entry->bytes)
        return -1;
    entry->persistent = 1;
    backend->persistent_cache_bytes += entry->bytes;
    backend->persistent_cache_entries++;
    return 0;
}

static int cache_unmark_persistent(ergo_rocm_backend_t *backend,
                                   cache_entry_t *entry) {
    if (!backend || !entry || !entry->valid || !entry->persistent ||
        backend->persistent_cache_bytes < entry->bytes ||
        backend->persistent_cache_entries == 0) return -1;
    entry->persistent = 0;
    backend->persistent_cache_bytes -= entry->bytes;
    backend->persistent_cache_entries--;
    return 0;
}

static int backend_bf16_cache_pin(void *user,
                                  const ergo_compute_weight_key_t *key,
                                  size_t input_width, size_t output_width,
                                  int layout) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t bytes;
    if (!make_bf16_cache_key(backend, key, input_width, output_width, layout,
                             &cache_key, &bytes)) return -1;
    return cache_pin(backend, &cache_key, bytes);
}

static int backend_bf16_cache_unpin(void *user,
                                    const ergo_compute_weight_key_t *key,
                                    size_t input_width, size_t output_width,
                                    int layout) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t bytes;
    if (!make_bf16_cache_key(backend, key, input_width, output_width, layout,
                             &cache_key, &bytes)) return -1;
    return cache_unpin(backend, &cache_key, bytes);
}

static int backend_ejwf_cache_pin(void *user,
                                  const ergo_ejwf_header_t *header) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t bytes;
    if (!make_ejwf_cache_key(backend, header, &cache_key, &bytes)) return -1;
    return cache_pin(backend, &cache_key, bytes);
}

static int backend_ejwf_cache_unpin(void *user,
                                    const ergo_ejwf_header_t *header) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t bytes;
    if (!make_ejwf_cache_key(backend, header, &cache_key, &bytes)) return -1;
    return cache_unpin(backend, &cache_key, bytes);
}

static int backend_ejwf_mxfp4_cache_pin(
    void *user, const ergo_ejwf_mxfp4_header_t *header) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t packed_bytes = 0, factor_bytes = 0;
    if (!make_ejwf_mxfp4_cache_key(backend, header, &cache_key,
            &packed_bytes, &factor_bytes)) return -1;
    (void)factor_bytes;
    return cache_pin(backend, &cache_key, packed_bytes);
}

static int backend_ejwf_mxfp4_cache_unpin(
    void *user, const ergo_ejwf_mxfp4_header_t *header) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t packed_bytes = 0, factor_bytes = 0;
    if (!make_ejwf_mxfp4_cache_key(backend, header, &cache_key,
            &packed_bytes, &factor_bytes)) return -1;
    (void)factor_bytes;
    return cache_unpin(backend, &cache_key, packed_bytes);
}

static int backend_ejwf_mxfp4_cache_ready(
    void *user, const ergo_ejwf_mxfp4_header_t *header) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    cache_key_t cache_key;
    size_t packed_bytes = 0, factor_bytes = 0;
    if (!backend || !make_ejwf_mxfp4_cache_key(backend, header, &cache_key,
            &packed_bytes, &factor_bytes)) return -1;
    (void)factor_bytes;
    return cache_find_ready(backend, &cache_key, packed_bytes) ? 1 : 0;
}

#ifdef ERGO_ROCM_TEST_HOOKS
extern "C" int ergo_rocm_backend_test_mxfp4_peek_unchanged(
    ergo_rocm_backend_t *backend,
    const ergo_ejwf_mxfp4_header_t *header, int expected_ready) {
    if (!backend || !header) return -1;
    ergo_rocm_backend_t *snapshot =
        static_cast<ergo_rocm_backend_t *>(malloc(sizeof(*backend)));
    if (!snapshot) return -1;
    memcpy(snapshot, backend, sizeof(*backend));
    int result = backend_ejwf_mxfp4_cache_ready(backend, header);
    int unchanged = memcmp(snapshot, backend, sizeof(*backend)) == 0;
    free(snapshot);
    return result == expected_ready && unchanged ? 0 : -1;
}
#endif

static int cache_remove_entry(ergo_rocm_backend_t *backend,
                               cache_entry_t *entry);

static int evict_lowest_rank_except(ergo_rocm_backend_t *backend,
                                    cache_entry_t *protected_entry) {
    int32_t candidate = -1;
    uint32_t lowest_score = UINT32_MAX;
    for (int32_t index = backend->lru_tail; index >= 0;
         index = backend->entries[index].lru_prev) {
        cache_entry_t *entry = &backend->entries[index];
        if (entry == protected_entry || entry->pin_count != 0 ||
            entry->persistent) continue;
        /* Tail-to-head traversal makes equal-frequency eviction oldest-first. */
        if (candidate < 0 || entry->hit_score < lowest_score) {
            candidate = index;
            lowest_score = entry->hit_score;
        }
    }
    if (candidate < 0) return -1;
    cache_entry_t *victim = &backend->entries[candidate];
    int kind = victim->key.kind;
    if (cache_remove_entry(backend, victim) != 0) return -2;
    if (kind == CACHE_BF16) backend->bf16_evictions++;
    else if (kind == CACHE_EJWF) backend->ejwf_evictions++;
    else if (kind == CACHE_EJWF_MXFP4) backend->ejwf_mxfp4_evictions++;
    return 0;
}

static int evict_oldest(ergo_rocm_backend_t *backend) {
    return evict_lowest_rank_except(backend, NULL);
}

static size_t percent_of(size_t value, unsigned percent) {
    return (value / 100) * percent + ((value % 100) * percent) / 100;
}

static int sample_device_memory(ergo_rocm_backend_t *backend) {
    size_t free_bytes = 0, total_bytes = 0;
    if (!backend || hipSetDevice(backend->device) != hipSuccess ||
        hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess ||
        total_bytes == 0) return -1;
    backend->gpu_memory_total_bytes = total_bytes;
    backend->gpu_memory_free_bytes = free_bytes;
    if (free_bytes < backend->gpu_memory_min_free_bytes ||
        backend->gpu_memory_min_free_bytes == 0)
        backend->gpu_memory_min_free_bytes = free_bytes;
    return 0;
}

/* Return 1 when the 20% initial-free reserve is available, 0 when only the
 * requested bytes fit, and -1 when even the requested allocation cannot fit. */
static int make_device_room(ergo_rocm_backend_t *backend, size_t bytes,
                            cache_entry_t *protected_entry) {
    if (sample_device_memory(backend) != 0) return -1;
    for (;;) {
        if (backend->gpu_memory_free_bytes >= bytes &&
            backend->gpu_memory_free_bytes - bytes >=
                backend->gpu_memory_reserve_bytes) return 1;
        int evict_status = evict_lowest_rank_except(backend, protected_entry);
        if (evict_status == -1)
            return backend->gpu_memory_free_bytes >= bytes ? 0 : -1;
        if (evict_status != 0) return -1;
        backend->memory_pressure_evictions++;
        if (sample_device_memory(backend) != 0) return -1;
    }
}

static int cache_acquire(ergo_rocm_backend_t *backend, const cache_key_t *key,
                         size_t bytes, void **device_data,
                         cache_entry_t **entry_out, int *is_hit) {
    if (!backend || !key || !device_data || !entry_out || !is_hit || bytes == 0)
        return -1;
    *device_data = NULL;
    *entry_out = NULL;
    *is_hit = 0;
    backend->cache_accesses++;
    if (backend->cache_accesses % ERGO_ROCM_CACHE_HIT_DECAY_INTERVAL == 0)
        cache_decay_hit_scores(backend);
    cache_entry_t *hit_entry = cache_find_ready(backend, key, bytes);
    if (hit_entry) {
        if (key->kind == CACHE_EJWF_MXFP4) {
            uint64_t distance =
                backend->cache_accesses - hit_entry->last_access_sequence;
            unsigned int bucket = 0;
            while (distance > 1 &&
                   bucket + 1 < ERGO_MXFP4_REUSE_DISTANCE_BUCKETS) {
                distance >>= 1;
                bucket++;
            }
            backend->ejwf_mxfp4_reuse_distance_log2[bucket]++;
        }
        hit_entry->last_access_sequence = backend->cache_accesses;
        cache_touch(backend, hit_entry);
        if (hit_entry->hit_score != UINT32_MAX) hit_entry->hit_score++;
        if (key->kind == CACHE_BF16) backend->bf16_hits++;
        else if (key->kind == CACHE_EJWF) backend->ejwf_hits++;
        else if (key->kind == CACHE_EJWF_MXFP4) backend->ejwf_mxfp4_hits++;
        *device_data = hit_entry->device_data;
        *entry_out = hit_entry;
        *is_hit = 1;
        return 0;
    }
    if (key->kind == CACHE_BF16) backend->bf16_misses++;
    else if (key->kind == CACHE_EJWF) backend->ejwf_misses++;
    else if (key->kind == CACHE_EJWF_MXFP4) backend->ejwf_mxfp4_misses++;

    int cacheable = bytes <= backend->max_cache_bytes;
    if (cacheable) {
        while (backend->current_cache_bytes > backend->max_cache_bytes - bytes ||
               backend->cache_entries >= backend->entry_limit) {
            if (evict_oldest(backend) != 0) return -1;
        }
    }
    int room = make_device_room(backend, bytes, NULL);
    if (room < 0) return -1;
    if (!cacheable || room == 0) {
        backend->transient_uploads++;
        return allocate_transient_device(backend, device_data, bytes);
    }
    if (backend->free_head < 0) return -1;
    int32_t slot_index = backend->free_head;
    cache_entry_t *slot = &backend->entries[slot_index];
    backend->free_head = slot->free_next;
    memset(slot, 0, sizeof(*slot));
    slot->hash_next = -1;
    slot->lru_prev = -1;
    slot->lru_next = -1;
    slot->free_next = -1;
    void *device_ptr = NULL;
    if (allocate_device_bytes(backend, &device_ptr, bytes) != 0) {
        slot->free_next = backend->free_head;
        backend->free_head = slot_index;
        return -1;
    }
    slot->valid = 1;
    slot->bytes = bytes;
    slot->device_data = device_ptr;
    slot->key = *key;
    slot->last_access_sequence = backend->cache_accesses;
    cache_hash_insert(backend, slot_index);
    cache_lru_push_front(backend, slot_index);
    backend->cache_entries++;
    backend->current_cache_bytes += bytes;
    if (key->kind == CACHE_EJWF_MXFP4) {
        backend->ejwf_mxfp4_packed_resident_bytes += bytes;
        if (backend->ejwf_mxfp4_packed_resident_bytes >
            backend->ejwf_mxfp4_packed_resident_bytes_peak)
            backend->ejwf_mxfp4_packed_resident_bytes_peak =
                backend->ejwf_mxfp4_packed_resident_bytes;
    }
    if (backend->current_cache_bytes > backend->peak_cache_bytes)
        backend->peak_cache_bytes = backend->current_cache_bytes;
    *device_data = device_ptr;
    *entry_out = slot;
    return 0;
}

static int cache_remove_entry_with_free(ergo_rocm_backend_t *backend,
                                        cache_entry_t *entry,
                                        hipError_t (*free_device)(void *)) {
    if (!backend || !entry || !entry->valid) return 0;
    int32_t index = cache_entry_index(backend, entry);
    if (index < 0 || entry->pin_count != 0 || entry->persistent) return -1;
    if (free_device_bytes_with(backend, entry->device_data, entry->bytes,
                               free_device) != 0) {
        entry->ready = 0;
        return -1;
    }
    cache_hash_remove(backend, index);
    cache_lru_remove(backend, index);
    backend->current_cache_bytes -= entry->bytes;
    if (entry->key.kind == CACHE_EJWF_MXFP4) {
        if (backend->ejwf_mxfp4_packed_resident_bytes < entry->bytes) {
            backend->device_accounting_errors++;
            backend->ejwf_mxfp4_packed_resident_bytes = 0;
        } else {
            backend->ejwf_mxfp4_packed_resident_bytes -= entry->bytes;
        }
    }
    backend->cache_entries--;
    memset(entry, 0, sizeof(*entry));
    entry->hash_next = -1;
    entry->lru_prev = -1;
    entry->lru_next = -1;
    entry->free_next = backend->free_head;
    backend->free_head = index;
    return 0;
}

static int cache_remove_entry(ergo_rocm_backend_t *backend,
                              cache_entry_t *entry) {
    return cache_remove_entry_with_free(backend, entry, hipFree);
}

#ifdef ERGO_ROCM_TEST_HOOKS
static cache_entry_t *test_oldest_entry(ergo_rocm_backend_t *backend) {
    if (!backend) return NULL;
    int32_t index = backend->lru_tail;
    while (index >= 0 && (backend->entries[index].pin_count != 0 ||
                          backend->entries[index].persistent))
        index = backend->entries[index].lru_prev;
    return index >= 0 ? &backend->entries[index] : NULL;
}

static hipError_t test_fail_device_free(void *device_data) {
    (void)device_data;
    return hipErrorUnknown;
}

extern "C" int ergo_rocm_backend_test_set_reserve(
    ergo_rocm_backend_t *backend, size_t reserve_bytes) {
    if (!backend) return -1;
    backend->gpu_memory_reserve_bytes = reserve_bytes;
    return 0;
}

extern "C" int ergo_rocm_backend_test_fail_oldest_free(
    ergo_rocm_backend_t *backend) {
    if (!backend) return -1;
    cache_entry_t *entry = test_oldest_entry(backend);
    if (!entry) return -1;
    return cache_remove_entry_with_free(backend, entry, test_fail_device_free);
}

extern "C" size_t ergo_rocm_backend_test_unready_entries(
    ergo_rocm_backend_t *backend) {
    size_t count = 0;
    if (!backend) return 0;
    for (size_t i = 0; i < ERGO_ROCM_CACHE_ENTRIES; ++i)
        if (backend->entries[i].valid && !backend->entries[i].ready) count++;
    return count;
}

extern "C" int ergo_rocm_backend_test_free_oldest(
    ergo_rocm_backend_t *backend) {
    if (!backend) return -1;
    cache_entry_t *entry = test_oldest_entry(backend);
    return entry ? cache_remove_entry(backend, entry) : -1;
}

extern "C" int ergo_rocm_backend_test_set_entry_limit(
    ergo_rocm_backend_t *backend, size_t max_entries) {
    if (!backend || max_entries == 0 ||
        max_entries > ERGO_ROCM_CACHE_ENTRIES ||
        backend->cache_entries > max_entries) return -1;
    backend->entry_limit = max_entries;
    return 0;
}

extern "C" int ergo_rocm_backend_test_fail_mxfp4_moe_after_enqueue(
    ergo_rocm_backend_t *backend) {
    if (!backend || backend->ejwf_mxfp4_moe_active ||
        backend->test_moe_fail_after_enqueue) return -1;
    backend->test_moe_fail_after_enqueue = 1;
    return 0;
}

extern "C" int ergo_rocm_backend_test_fail_mxfp4_moe_group_acquire_once(
    ergo_rocm_backend_t *backend) {
    if (!backend || backend->ejwf_mxfp4_moe_active ||
        backend->test_moe_fail_group_acquire_once) return -1;
    backend->test_moe_fail_group_acquire_once = 1;
    return 0;
}

extern "C" uint64_t ergo_rocm_backend_test_mxfp4_moe_abort_calls(
    const ergo_rocm_backend_t *backend) {
    return backend ? backend->test_moe_abort_calls : 0;
}

extern "C" int ergo_rocm_backend_test_cache_hit_frequency(
    ergo_rocm_backend_t *backend, const ergo_compute_weight_key_t *key,
    size_t input_width, size_t output_width, int weight_layout,
    uint32_t *out_frequency) {
    cache_key_t cache_key;
    size_t bytes = 0;
    if (!backend || !out_frequency ||
        !make_bf16_cache_key(backend, key, input_width, output_width,
            weight_layout, &cache_key, &bytes)) return -1;
    cache_entry_t *entry = cache_find_ready(backend, &cache_key, bytes);
    if (!entry) return 0;
    *out_frequency = entry->hit_score;
    return 1;
}

extern "C" int ergo_rocm_backend_test_launch_tiled_linear(
    const uint16_t *device_input, const uint16_t *device_weights,
    uint16_t *device_output, size_t rows, size_t input_width,
    size_t output_width, int weight_layout) {
    if (!device_input || !device_weights || !device_output || rows == 0 ||
        input_width == 0 || output_width == 0 ||
        (weight_layout != ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR &&
         weight_layout != ERGO_COMPUTE_WEIGHT_INPUT_MAJOR)) return -1;
    size_t grid_x = (output_width - 1) / 16 + 1;
    size_t grid_y = (rows - 1) / 16 + 1;
    if (grid_x > UINT_MAX || grid_y > UINT_MAX || hipSetDevice(0) != hipSuccess)
        return -1;
    dim3 grid((unsigned int)grid_x, (unsigned int)grid_y);
    dim3 block(16, 16);
    hipLaunchKernelGGL(bf16_linear_kernel, grid, block, 0, 0,
            device_input, device_weights, device_output, rows, input_width,
            output_width, weight_layout);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int ergo_rocm_backend_test_decode_mxfp4(
    ergo_rocm_backend_t *backend, const ergo_ejwf_mxfp4_view_t *view,
    uint16_t *a_up_bf16, size_t a_up_capacity,
    uint16_t *b_shared_bf16, size_t b_shared_capacity,
    uint16_t *a_down_t_bf16, size_t a_down_t_capacity) {
    size_t packed_bytes = 0, factor_bytes = 0;
    size_t hidden_rank = 0, rank_intermediate = 0;
    size_t total = 0, blocks = 0;
    const size_t threads = 256;
    uint16_t *decoded_up = NULL, *decoded_down = NULL, *decoded_shared = NULL;
    if (!backend || !view || !view->packed_data || !a_up_bf16 ||
        !b_shared_bf16 || !a_down_t_bf16 ||
        ergo_ejwf_mxfp4_validate_view_structure(view) != 0 ||
        !ejwf_mxfp4_device_sizes(&view->header, &packed_bytes, &factor_bytes,
            &hidden_rank, &rank_intermediate) ||
        view->packed_bytes != packed_bytes || a_up_capacity < hidden_rank ||
        b_shared_capacity < rank_intermediate ||
        a_down_t_capacity < hidden_rank ||
        factor_bytes % sizeof(uint16_t) != 0 ||
        hipSetDevice(backend->device) != hipSuccess) return -1;

    void *device_packed = NULL;
    void *device_factors = NULL;
    int result = -1;
    if (allocate_transient_device(backend, &device_packed, packed_bytes) != 0 ||
        allocate_transient_device(backend, &device_factors, factor_bytes) != 0)
        goto cleanup;
    if (hipMemcpy(device_packed, view->packed_data, packed_bytes,
            hipMemcpyHostToDevice) != hipSuccess) goto cleanup;

    total = factor_bytes / sizeof(uint16_t);
    if (total == 0 || total > SIZE_MAX - (threads - 1)) goto cleanup;
    blocks = (total + threads - 1) / threads;
    if (blocks == 0 || blocks > UINT_MAX) goto cleanup;
    decoded_up = static_cast<uint16_t *>(device_factors);
    decoded_down = decoded_up + hidden_rank;
    decoded_shared = decoded_down + hidden_rank;
    hipLaunchKernelGGL(ejwf_mxfp4_decode_fused_kernel,
        dim3((unsigned int)blocks), dim3((unsigned int)threads), 0, 0,
        static_cast<const uint8_t *>(device_packed), decoded_up, decoded_down,
        decoded_shared, view->header.hidden, view->header.intermediate,
        view->header.rank);
    if (hipGetLastError() != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) goto cleanup;
    if (hipMemcpy(a_up_bf16, decoded_up, hidden_rank * sizeof(uint16_t),
            hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(b_shared_bf16, decoded_shared,
            rank_intermediate * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(a_down_t_bf16, decoded_down,
            hidden_rank * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
        goto cleanup;
    result = 0;

cleanup:
    if (device_factors &&
        free_transient_device(backend, device_factors, factor_bytes) != 0)
        result = -1;
    if (device_packed &&
        free_transient_device(backend, device_packed, packed_bytes) != 0)
        result = -1;
    return result;
}
#endif


static int backend_bf16_linear(void *user, const ergo_compute_weight_key_t *key,
                               const uint16_t *input_bf16, size_t rows,
                               size_t input_width, const uint16_t *weights_bf16,
                               size_t output_width, int weight_layout,
                               uint16_t *output_bf16) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    size_t input_count, weight_count;
    if (!backend || !key || !input_bf16 || !output_bf16 ||
        rows == 0 || input_width == 0 || output_width == 0 ||
        (weight_layout != ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR &&
         weight_layout != ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) ||
        key->layer_id < 0 || key->tensor_id < ERGO_COMPUTE_TENSOR_ATTN_QKV ||
        key->tensor_id > ERGO_COMPUTE_TENSOR_OUTPUT_HEAD ||
        input_width > SIZE_MAX / rows || output_width > SIZE_MAX / rows ||
        input_width > SIZE_MAX / output_width) return -1;
    input_count = rows * input_width;
    weight_count = input_width * output_width;
    size_t output_count = rows * output_width;
    if (input_count > SIZE_MAX / sizeof(uint16_t) ||
        weight_count > SIZE_MAX / sizeof(uint16_t) ||
        output_count > SIZE_MAX / sizeof(uint16_t) ||
        output_count > (size_t)UINT_MAX ||
        hipSetDevice(backend->device) != hipSuccess) return -1;

    size_t input_bytes = input_count * sizeof(uint16_t);
    size_t weight_bytes = weight_count * sizeof(uint16_t);
    size_t output_bytes = output_count * sizeof(uint16_t);
    int persistent_weight = key->expert_id == -1 &&
        (key->tensor_id == ERGO_COMPUTE_TENSOR_ATTN_QKV ||
         key->tensor_id == ERGO_COMPUTE_TENSOR_ATTN_OUT ||
         key->tensor_id == ERGO_COMPUTE_TENSOR_DENSE_UP ||
         key->tensor_id == ERGO_COMPUTE_TENSOR_DENSE_DOWN ||
         key->tensor_id == ERGO_COMPUTE_TENSOR_SHARED_UP ||
         key->tensor_id == ERGO_COMPUTE_TENSOR_SHARED_DOWN);
    if (persistent_weight && weight_bytes > backend->max_cache_bytes) return -1;
    cache_key_t cache_key;
    size_t keyed_weight_bytes = 0;
    if (!make_bf16_cache_key(backend, key, input_width, output_width,
            weight_layout, &cache_key, &keyed_weight_bytes) ||
        keyed_weight_bytes != weight_bytes ||
        (!weights_bf16 && !cache_find_ready(backend, &cache_key, weight_bytes)))
        return -1;

    const dim3 linear_block(16, 16);
    const dim3 linear_grid(
        (unsigned int)((output_width + 15) / 16),
        (unsigned int)((rows + 15) / 16));
    if (ensure_device_buffer(backend, &backend->d_linear_input,
            &backend->linear_input_capacity, input_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_linear_output,
            &backend->linear_output_capacity, output_bytes) != 0) return -1;

    void *d_weights = NULL;
    cache_entry_t *entry = NULL;
    int hit = 0;
    if (cache_acquire(backend, &cache_key, weight_bytes, &d_weights,
            &entry, &hit) != 0) return -1;
    if (persistent_weight && !entry) {
        (void)free_transient_device(backend, d_weights, weight_bytes);
        return -1;
    }
    if (!hit) {
        if (!weights_bf16) {
            if (entry) (void)cache_remove_entry(backend, entry);
            else (void)free_transient_device(backend, d_weights, weight_bytes);
            return -1;
        }
        if (hipMemcpy(d_weights, weights_bf16, weight_bytes,
                hipMemcpyHostToDevice) != hipSuccess) {
            if (entry) (void)cache_remove_entry(backend, entry);
            else (void)free_transient_device(backend, d_weights, weight_bytes);
            return -1;
        }
        if (entry) entry->ready = 1;
        backend->bf16_weight_upload_calls++;
        backend->bf16_weight_upload_bytes += weight_bytes;
    }
    if (persistent_weight && cache_mark_persistent(backend, entry) != 0) {
        (void)cache_remove_entry(backend, entry);
        return -1;
    }
    if (hipMemcpy(backend->d_linear_input, input_bf16, input_bytes,
            hipMemcpyHostToDevice) != hipSuccess) goto linear_fail;
    backend->bf16_linear_calls++;
    backend->bf16_input_upload_bytes += input_bytes;
    hipLaunchKernelGGL(bf16_linear_kernel, linear_grid, linear_block, 0, 0,
        backend->d_linear_input, (const uint16_t *)d_weights,
        backend->d_linear_output, rows, input_width, output_width, weight_layout);
    if (hipGetLastError() != hipSuccess) goto linear_fail;
    backend->bf16_kernel_launches++;
    if (hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(output_bf16, backend->d_linear_output, output_bytes,
                  hipMemcpyDeviceToHost) != hipSuccess) goto linear_fail;
    backend->bf16_output_download_bytes += output_bytes;
    if (!entry) (void)free_transient_device(backend, d_weights, weight_bytes);
    return 0;

linear_fail:
    (void)hipDeviceSynchronize();
    if (!entry) (void)free_transient_device(backend, d_weights, weight_bytes);
    return -1;
}

static int backend_bf16_output_logits(
    void *user, const ergo_compute_weight_key_t *key,
    const float *normalized_input_f32, size_t rows, size_t hidden_size,
    size_t vocab_size, ergo_output_weight_chunk_reader_t read_weights,
    void *reader_user, const int64_t *target_ids,
    uint32_t *top1_ids, float *top1_logits, float *target_logits,
    float *logsumexp, uint8_t *target_valid) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    size_t input_elements_all, weight_elements, weight_bytes, row_bytes;
    if (!backend || !key || !normalized_input_f32 || rows == 0 ||
        hidden_size == 0 || vocab_size == 0 || vocab_size > UINT32_MAX ||
        !checked_mul(rows, hidden_size, &input_elements_all) ||
        key->tensor_id != ERGO_COMPUTE_TENSOR_OUTPUT_HEAD ||
        key->expert_id != -1 || !top1_ids || !top1_logits || !target_logits ||
        !logsumexp || !target_valid ||
        !checked_mul(hidden_size, vocab_size, &weight_elements) ||
        !checked_mul(weight_elements, sizeof(uint16_t), &weight_bytes) ||
        !checked_mul(hidden_size, sizeof(uint16_t), &row_bytes)) return -1;
    for (size_t row = 0; row < rows; ++row) {
        if (target_ids && (target_ids[row] < -1 ||
            (target_ids[row] >= 0 && (uint64_t)target_ids[row] >= vocab_size)))
            return -1;
    }
    size_t input_elements, input_bytes, logits_elements, logits_bytes;
    size_t result_bytes, target_bytes;
    size_t batch_rows = rows < ERGO_ROCM_OUTPUT_BATCH_ROWS
        ? rows : ERGO_ROCM_OUTPUT_BATCH_ROWS;
    if (!checked_mul(batch_rows, hidden_size, &input_elements) ||
        !checked_mul(input_elements, sizeof(float), &input_bytes) ||
        !checked_mul(batch_rows, vocab_size, &logits_elements) ||
        !checked_mul(logits_elements, sizeof(float), &logits_bytes) ||
        !checked_mul(batch_rows, sizeof(output_logits_result_t), &result_bytes) ||
        !checked_mul(batch_rows, sizeof(int64_t), &target_bytes) ||
        logits_elements > (size_t)UINT_MAX ||
        hipSetDevice(backend->device) != hipSuccess) return -1;
    for (size_t i = 0; i < input_elements_all; ++i)
        if (!isfinite(normalized_input_f32[i])) return -1;

    cache_key_t cache_key;
    size_t key_bytes = 0;
    const unsigned int vocab_grid_x =
        (unsigned int)((vocab_size - 1) / 16 + 1);
    if (!make_bf16_cache_key(backend, key, hidden_size, vocab_size,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, &cache_key, &key_bytes) ||
        key_bytes != weight_bytes) return -1;

    void *device_weights = NULL;
    cache_entry_t *entry = NULL;
    int hit = 0;
    if (cache_acquire(backend, &cache_key, weight_bytes, &device_weights,
            &entry, &hit) != 0) return -1;
    int pinned = 0;
    int launch_in_flight = 0;
    int result = -1;
    uint16_t *host_chunk = NULL;
    if (entry) {
        if (entry->pin_count == UINT32_MAX) goto output_logits_cleanup;
        entry->pin_count++;
        pinned = 1;
    }
    if (ensure_device_buffer(backend, &backend->d_output_head_input,
            &backend->output_head_input_capacity, input_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_output_head_logits,
            &backend->output_head_logits_capacity, logits_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_output_head_results,
            &backend->output_head_results_capacity, result_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_output_head_targets,
            &backend->output_head_targets_capacity, target_bytes) != 0)
        goto output_logits_cleanup;

    if (!hit) {
        if (!read_weights) goto output_logits_cleanup;
        size_t upload_rows = vocab_size < ERGO_ROCM_OUTPUT_UPLOAD_ROWS
            ? vocab_size : ERGO_ROCM_OUTPUT_UPLOAD_ROWS;
        size_t upload_elements, upload_bytes;
        if (!checked_mul(upload_rows, hidden_size, &upload_elements) ||
            !checked_mul(upload_elements, sizeof(uint16_t), &upload_bytes))
            goto output_logits_cleanup;
        host_chunk = (uint16_t *)malloc(upload_bytes);
        if (!host_chunk) goto output_logits_cleanup;
        uint64_t uploaded = 0;
        for (size_t first_vocab = 0; first_vocab < vocab_size;) {
            size_t chunk_rows = vocab_size - first_vocab;
            if (chunk_rows > upload_rows) chunk_rows = upload_rows;
            size_t chunk_elements, chunk_bytes, device_offset;
            if (!checked_mul(chunk_rows, hidden_size, &chunk_elements) ||
                !checked_mul(chunk_elements, sizeof(uint16_t), &chunk_bytes) ||
                !checked_mul(first_vocab, row_bytes, &device_offset) ||
                read_weights(reader_user, first_vocab, chunk_rows, host_chunk,
                             upload_elements) != 0 ||
                hipMemcpy((uint8_t *)device_weights + device_offset, host_chunk,
                          chunk_bytes, hipMemcpyHostToDevice) != hipSuccess)
                goto output_logits_cleanup;
            uploaded += (uint64_t)chunk_bytes;
            first_vocab += chunk_rows;
        }
        if (uploaded != weight_bytes) goto output_logits_cleanup;
        if (entry) entry->ready = 1;
        backend->output_head_uploads++;
        backend->output_head_upload_bytes += uploaded;
    } else {
        backend->output_head_cache_hits++;
    }
    free(host_chunk);
    host_chunk = NULL;

    for (size_t first_row = 0; first_row < rows;
         first_row += ERGO_ROCM_OUTPUT_BATCH_ROWS) {
        size_t current_rows = rows - first_row;
        if (current_rows > ERGO_ROCM_OUTPUT_BATCH_ROWS)
            current_rows = ERGO_ROCM_OUTPUT_BATCH_ROWS;
        size_t current_input_elements, current_input_bytes;
        size_t current_logits_elements, current_logits_bytes;
        size_t current_result_bytes, current_target_bytes;
        if (!checked_mul(current_rows, hidden_size, &current_input_elements) ||
            !checked_mul(current_input_elements, sizeof(float), &current_input_bytes) ||
            !checked_mul(current_rows, vocab_size, &current_logits_elements) ||
            !checked_mul(current_logits_elements, sizeof(float), &current_logits_bytes) ||
            !checked_mul(current_rows, sizeof(output_logits_result_t), &current_result_bytes) ||
            !checked_mul(current_rows, sizeof(int64_t), &current_target_bytes))
            goto output_logits_cleanup;
        int64_t host_targets[ERGO_ROCM_OUTPUT_BATCH_ROWS];
        for (size_t row = 0; row < current_rows; ++row)
            host_targets[row] = target_ids ? target_ids[first_row + row] : -1;
        if (hipMemcpy(backend->d_output_head_input,
                normalized_input_f32 + first_row * hidden_size,
                current_input_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(backend->d_output_head_targets, host_targets,
                current_target_bytes, hipMemcpyHostToDevice) != hipSuccess)
            goto output_logits_cleanup;
        backend->output_head_input_upload_bytes += current_input_bytes;
        dim3 gemm_grid(vocab_grid_x,
                (unsigned int)((current_rows - 1) / 16 + 1));
        dim3 gemm_block(16, 16);
        hipLaunchKernelGGL(output_head_gemm_kernel, gemm_grid, gemm_block, 0, 0,
                backend->d_output_head_input, (const uint16_t *)device_weights,
                backend->d_output_head_logits, current_rows, hidden_size, vocab_size);
        launch_in_flight = 1;
        if (hipGetLastError() != hipSuccess) goto output_logits_cleanup;
        backend->output_head_gemm_launches++;
        hipLaunchKernelGGL(output_head_reduce_kernel,
                dim3((unsigned int)current_rows), dim3(256), 0, 0,
                backend->d_output_head_logits, current_rows, vocab_size,
                backend->d_output_head_targets, backend->d_output_head_results);
        if (hipGetLastError() != hipSuccess) goto output_logits_cleanup;
        backend->output_head_reduce_launches++;
        if (hipDeviceSynchronize() != hipSuccess) goto output_logits_cleanup;
        launch_in_flight = 0;
        output_logits_result_t host_results[ERGO_ROCM_OUTPUT_BATCH_ROWS];
        if (hipMemcpy(host_results, backend->d_output_head_results,
                current_result_bytes, hipMemcpyDeviceToHost) != hipSuccess)
            goto output_logits_cleanup;
        backend->output_head_result_download_bytes += current_result_bytes;
        for (size_t row = 0; row < current_rows; ++row) {
            const output_logits_result_t *value = &host_results[row];
            if (!value->valid || !isfinite(value->top1_logit) ||
                !isfinite(value->logsumexp) ||
                (target_ids && target_ids[first_row + row] >= 0 &&
                 !value->target_valid)) goto output_logits_cleanup;
            top1_ids[first_row + row] = value->top1_id;
            top1_logits[first_row + row] = value->top1_logit;
            target_logits[first_row + row] = value->target_logit;
            logsumexp[first_row + row] = value->logsumexp;
            target_valid[first_row + row] = value->target_valid;
        }
    }
    if (entry) {
        if (backend->output_head_persistent_entry &&
            backend->output_head_persistent_entry != entry) {
            goto output_logits_cleanup;
        }
        if (!backend->output_head_persistent_entry) {
            if (cache_mark_persistent(backend, entry) != 0)
                goto output_logits_cleanup;
            backend->output_head_persistent_entry = entry;
        }
    }
    result = 0;

output_logits_cleanup:
    free(host_chunk);
    if (launch_in_flight) (void)hipDeviceSynchronize();
    if (entry) {
        if (pinned && entry->pin_count > 0) entry->pin_count--;
        if (result != 0 && !entry->ready) (void)cache_remove_entry(backend, entry);
    } else if (device_weights) {
        (void)free_transient_device(backend, device_weights, weight_bytes);
    }
    return result;
}

static int backend_ejwf_factor_forward(void *user, const ergo_ejwf_view_t *view,
                                       const uint16_t *inputs_bf16, size_t rows,
                                       float *outputs, size_t output_capacity) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !view || !inputs_bf16 || !outputs || rows == 0) return -1;
    const ergo_ejwf_header_t *h = &view->header;
    size_t hidden = h->hidden, intermediate = h->intermediate, rank = h->rank;
    size_t hidden_rank, rank_intermediate, input_count, output_count;
    size_t input_bytes, output_bytes, factor_bytes, work_elements, work_bytes;
    if (h->version != ERGO_EJWF_VERSION || h->layer == 0 || h->layer >= 64 ||
        h->expert_id >= 256 || h->dtype != ERGO_EJWF_DTYPE_BF16 ||
        h->method != ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE ||
        hidden == 0 || intermediate == 0 || rank == 0 ||
        memcmp(h->config_sha256, backend->config_sha256, 32) != 0 ||
        memcmp(h->index_sha256, backend->index_sha256, 32) != 0 ||
        !checked_mul(hidden, rank, &hidden_rank) ||
        !checked_mul(rank, intermediate, &rank_intermediate) ||
        !checked_mul(rows, hidden, &input_count) ||
        !checked_mul(rows, hidden, &output_count) ||
        input_count > SIZE_MAX / sizeof(uint16_t) ||
        output_count > SIZE_MAX / sizeof(float) ||
        hidden_rank > SIZE_MAX / (2 * sizeof(uint16_t)) ||
        rank_intermediate > SIZE_MAX / (2 * sizeof(uint16_t))) return -1;
    size_t a_bytes = hidden_rank * sizeof(uint16_t);
    size_t b_bytes = rank_intermediate * sizeof(uint16_t);
    if (h->a_up_bytes != a_bytes || h->a_down_t_bytes != a_bytes ||
        h->b_shared_bytes != b_bytes || output_count > output_capacity) return -1;
    if (a_bytes > (SIZE_MAX - b_bytes) / 2) return -1;
    factor_bytes = 2 * a_bytes + b_bytes;
    size_t work_per_row = hidden + 2 * rank + intermediate;
    if (rows > SIZE_MAX / work_per_row) return -1;
    work_elements = rows * work_per_row;
    if (work_elements > SIZE_MAX / sizeof(float)) return -1;
    work_bytes = work_elements * sizeof(float);
    input_bytes = input_count * sizeof(uint16_t);
    output_bytes = output_count * sizeof(float);
    if (hipSetDevice(backend->device) != hipSuccess ||
        ensure_device_buffer(backend, &backend->d_factor_input_bf16,
            &backend->factor_input_capacity, input_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_factor_work,
            &backend->factor_work_capacity, work_bytes) != 0) return -1;

    cache_key_t cache_key;
    size_t keyed_factor_bytes = 0;
    if (!make_ejwf_cache_key(backend, h, &cache_key, &keyed_factor_bytes) ||
        keyed_factor_bytes != factor_bytes ||
        ((!view->a_up_bf16 || !view->a_down_t_bf16 || !view->b_shared_bf16) &&
         !cache_find_ready(backend, &cache_key, factor_bytes))) return -1;

    void *device_factors = NULL;
    cache_entry_t *entry = NULL;
    int hit = 0;
    if (cache_acquire(backend, &cache_key, factor_bytes, &device_factors,
            &entry, &hit) != 0) return -1;
    if (!hit) {
        if (!view->a_up_bf16 || !view->a_down_t_bf16 || !view->b_shared_bf16) {
            if (entry) (void)cache_remove_entry(backend, entry);
            else (void)free_transient_device(backend, device_factors, factor_bytes);
            return -1;
        }
        uint8_t *dst = (uint8_t *)device_factors;
        uintptr_t up_address = (uintptr_t)view->a_up_bf16;
        uintptr_t down_address = (uintptr_t)view->a_down_t_bf16;
        uintptr_t shared_address = (uintptr_t)view->b_shared_bf16;
        int contiguous = up_address <= UINTPTR_MAX - a_bytes &&
            down_address == up_address + a_bytes &&
            down_address <= UINTPTR_MAX - a_bytes &&
            shared_address == down_address + a_bytes;
        if (contiguous) {
            if (hipMemcpy(dst, view->a_up_bf16, factor_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
                if (entry) (void)cache_remove_entry(backend, entry);
                else (void)free_transient_device(backend, device_factors, factor_bytes);
                return -1;
            }
            backend->ejwf_factor_upload_calls++;
            backend->ejwf_factor_upload_bytes += factor_bytes;
        } else {
            if (hipMemcpy(dst, view->a_up_bf16, a_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
                if (entry) (void)cache_remove_entry(backend, entry);
                else (void)free_transient_device(backend, device_factors, factor_bytes);
                return -1;
            }
            backend->ejwf_factor_upload_calls++;
            backend->ejwf_factor_upload_bytes += a_bytes;
            if (hipMemcpy(dst + a_bytes, view->a_down_t_bf16, a_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
                if (entry) (void)cache_remove_entry(backend, entry);
                else (void)free_transient_device(backend, device_factors, factor_bytes);
                return -1;
            }
            backend->ejwf_factor_upload_calls++;
            backend->ejwf_factor_upload_bytes += a_bytes;
            if (hipMemcpy(dst + 2 * a_bytes, view->b_shared_bf16, b_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
                if (entry) (void)cache_remove_entry(backend, entry);
                else (void)free_transient_device(backend, device_factors, factor_bytes);
                return -1;
            }
            backend->ejwf_factor_upload_calls++;
            backend->ejwf_factor_upload_bytes += b_bytes;
        }
        if (entry) entry->ready = 1;
    }

    uint16_t *d_input = backend->d_factor_input_bf16;
    float *work = backend->d_factor_work;
    float *d_up_rank = work;
    float *d_mid = d_up_rank + rows * rank;
    float *d_down_rank = d_mid + rows * intermediate;
    float *d_output = d_down_rank + rows * rank;
    const uint16_t *d_a_up = (const uint16_t *)device_factors;
    const uint16_t *d_a_down = d_a_up + hidden_rank;
    const uint16_t *d_b_shared = d_a_down + hidden_rank;
    const unsigned int threads = 256;
    size_t count = 0;
    if (hipMemcpy(d_input, inputs_bf16, input_bytes, hipMemcpyHostToDevice) != hipSuccess)
        goto ejwf_fail;
    backend->ejwf_input_upload_bytes += input_bytes;

    count = rows * rank;
    hipLaunchKernelGGL(ejwf_up_rank_kernel,
        dim3((unsigned int)((count + threads - 1) / threads)), dim3(threads), 0, 0,
        d_input, d_a_up, d_up_rank, rows, hidden, rank);
    if (hipGetLastError() != hipSuccess) goto ejwf_fail;
    backend->ejwf_kernel_launches++;
    count = rows * intermediate;
    hipLaunchKernelGGL(ejwf_up_expand_relu2_kernel,
        dim3((unsigned int)((count + threads - 1) / threads)), dim3(threads), 0, 0,
        d_up_rank, d_b_shared, d_mid, rows, rank, intermediate);
    if (hipGetLastError() != hipSuccess) goto ejwf_fail;
    backend->ejwf_kernel_launches++;
    count = rows * rank;
    hipLaunchKernelGGL(ejwf_down_rank_kernel,
        dim3((unsigned int)((count + threads - 1) / threads)), dim3(threads), 0, 0,
        d_mid, d_b_shared, d_down_rank, rows, rank, intermediate);
    if (hipGetLastError() != hipSuccess) goto ejwf_fail;
    backend->ejwf_kernel_launches++;
    count = rows * hidden;
    hipLaunchKernelGGL(ejwf_down_expand_kernel,
        dim3((unsigned int)((count + threads - 1) / threads)), dim3(threads), 0, 0,
        d_down_rank, d_a_down, d_output, rows, hidden, rank);
    if (hipGetLastError() != hipSuccess) goto ejwf_fail;
    backend->ejwf_kernel_launches++;
    if (hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(outputs, d_output, output_bytes, hipMemcpyDeviceToHost) != hipSuccess)
        goto ejwf_fail;
    backend->ejwf_forward_calls++;
    if (!entry) (void)free_transient_device(backend, device_factors, factor_bytes);
    return 0;

ejwf_fail:
    (void)hipDeviceSynchronize();
    if (!entry) (void)free_transient_device(backend, device_factors, factor_bytes);
    return -1;
}

static int stage_ejwf_mxfp4_packed(
    ergo_rocm_backend_t *backend, const ergo_ejwf_mxfp4_view_t *view,
    void *device_packed, cache_entry_t *entry, size_t packed_bytes) {
    if (!backend || !view || !view->packed_data || !device_packed ||
        view->packed_bytes != packed_bytes ||
        ergo_ejwf_mxfp4_validate_view_structure(view) != 0 ||
        (entry && entry->bytes != packed_bytes) ||
        hipSetDevice(backend->device) != hipSuccess) return -1;
    uint64_t copy_start_ns = host_monotonic_ns();
    hipError_t copy_status = hipMemcpy(device_packed, view->packed_data,
        packed_bytes, hipMemcpyHostToDevice);
    uint64_t copy_end_ns = host_monotonic_ns();
    if (copy_status != hipSuccess) return -1;
    backend->ejwf_mxfp4_packed_h2d_ns +=
        host_elapsed_ns(copy_start_ns, copy_end_ns);
    backend->ejwf_mxfp4_packed_h2d_calls++;
    backend->ejwf_mxfp4_packed_h2d_bytes += packed_bytes;
    backend->ejwf_mxfp4_factor_upload_calls++;
    backend->ejwf_mxfp4_factor_upload_bytes += packed_bytes;
    if (entry) entry->ready = 1;
    return 0;
}


static int backend_ejwf_mxfp4_factor_cache_stage(
    void *user, const ergo_ejwf_mxfp4_view_t *view) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !view || !view->packed_data ||
        ergo_ejwf_mxfp4_validate_view_structure(view) != 0) return -1;
    size_t packed_bytes = 0, factor_bytes = 0;
    cache_key_t cache_key;
    if (!make_ejwf_mxfp4_cache_key(backend, &view->header, &cache_key,
            &packed_bytes, &factor_bytes) || view->packed_bytes != packed_bytes)
        return -1;
    (void)factor_bytes;
    void *device_packed = NULL;
    cache_entry_t *entry = NULL;
    int hit = 0;
    if (cache_acquire(backend, &cache_key, packed_bytes, &device_packed,
            &entry, &hit) != 0) return -1;
    if (!entry) {
        if (device_packed)
            (void)free_transient_device(backend, device_packed, packed_bytes);
        return -1;
    }
    if (entry->pin_count == UINT32_MAX) return -1;
    entry->pin_count++;
    if (!hit && stage_ejwf_mxfp4_packed(backend, view, device_packed,
            entry, packed_bytes) != 0) {
        entry->pin_count--;
        if (!entry->ready) (void)cache_remove_entry(backend, entry);
        return -1;
    }
    return 0;
}

static int backend_ejwf_mxfp4_factor_cache_stage_buffer(
    void *user, size_t payload_bytes, uint8_t **host_payloads) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    size_t pointer_array_bytes = 0, pointer_area_bytes = 0;
    size_t required_bytes = 0;
    if (!backend || !host_payloads || !backend->integrated_gpu ||
        payload_bytes == 0 ||
        !checked_mul(ERGO_EJWF_MXFP4_STAGE_BATCH_MAX, sizeof(void *),
                     &pointer_array_bytes) ||
        !checked_mul(pointer_array_bytes, 2, &pointer_area_bytes) ||
        !checked_add_size(pointer_area_bytes, payload_bytes, &required_bytes) ||
        required_bytes > 64u * 1024u * 1024u ||
        hipSetDevice(backend->device) != hipSuccess) return -1;

    if (backend->ejwf_mxfp4_mapped_stage_capacity < required_bytes) {
        uint64_t alloc_start_ns = host_monotonic_ns();
        uint8_t *new_host = NULL;
        void *new_device = NULL;
        if (hipHostMalloc((void **)&new_host, required_bytes,
                          hipHostMallocMapped) != hipSuccess) return -1;
        if (hipHostGetDevicePointer(&new_device, new_host, 0) != hipSuccess) {
            (void)hipHostFree(new_host);
            return -1;
        }
        if (backend->ejwf_mxfp4_mapped_stage_host &&
            hipHostFree(backend->ejwf_mxfp4_mapped_stage_host) != hipSuccess) {
            (void)hipHostFree(new_host);
            return -1;
        }
        backend->ejwf_mxfp4_mapped_stage_host = new_host;
        backend->ejwf_mxfp4_mapped_stage_device = new_device;
        backend->ejwf_mxfp4_mapped_stage_capacity = required_bytes;
        backend->ejwf_mxfp4_mapped_host_stage_capacity_bytes = required_bytes;
        backend->ejwf_mxfp4_mapped_host_stage_alloc_ns +=
            host_elapsed_ns(alloc_start_ns, host_monotonic_ns());
        (void)sample_device_memory(backend);
    }
    *host_payloads = backend->ejwf_mxfp4_mapped_stage_host +
                     pointer_area_bytes;
    return 0;
}

static int backend_ejwf_mxfp4_factor_cache_stage_batch(
    void *user, const ergo_ejwf_mxfp4_view_t *views, size_t count,
    ergo_mxfp4_stage_result_t *results) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !views || !results || count == 0 ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX) return -1;
    for (size_t i = 0; i < count; ++i)
        results[i] = ERGO_MXFP4_STAGE_NOT_STAGED;
    if (hipSetDevice(backend->device) != hipSuccess) {
        for (size_t i = 0; i < count; ++i)
            results[i] = ERGO_MXFP4_STAGE_FAILED_DEVICE;
        return 0;
    }

    cache_entry_t *pending_entries[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    size_t pending_indices[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    uint8_t *target_ptrs[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    size_t pending_count = 0;
    size_t packed_bytes = 0, factor_bytes = 0;
    size_t hidden = 0, intermediate = 0, rank = 0;

    for (size_t i = 0; i < count; ++i) {
        const ergo_ejwf_mxfp4_view_t *view = &views[i];
        cache_key_t cache_key;
        size_t current_packed_bytes = 0, current_factor_bytes = 0;
        if (!view->packed_data ||
            ergo_ejwf_mxfp4_validate_view_structure(view) != 0 ||
            !make_ejwf_mxfp4_cache_key(backend, &view->header, &cache_key,
                &current_packed_bytes, &current_factor_bytes) ||
            view->packed_bytes != current_packed_bytes) {
            results[i] = ERGO_MXFP4_STAGE_FAILED_INVALID;
            continue;
        }
        if (packed_bytes == 0) {
            packed_bytes = current_packed_bytes;
            factor_bytes = current_factor_bytes;
            hidden = view->header.hidden;
            intermediate = view->header.intermediate;
            rank = view->header.rank;
        } else if (packed_bytes != current_packed_bytes ||
                   factor_bytes != current_factor_bytes ||
                   hidden != view->header.hidden ||
                   intermediate != view->header.intermediate ||
                   rank != view->header.rank) {
            results[i] = ERGO_MXFP4_STAGE_FAILED_INVALID;
            continue;
        }

        int duplicate_key = 0;
        for (size_t j = 0; j < i; ++j)
            if (views[j].header.layer == view->header.layer &&
                views[j].header.expert_id == view->header.expert_id) {
                duplicate_key = 1;
                break;
            }
        if (duplicate_key) {
            results[i] = ERGO_MXFP4_STAGE_FAILED_INVALID;
            continue;
        }

        void *device_packed = NULL;
        cache_entry_t *entry = NULL;
        int hit = 0;
        if (cache_acquire(backend, &cache_key, current_packed_bytes,
                &device_packed, &entry, &hit) != 0) {
            results[i] = ERGO_MXFP4_STAGE_FAILED_CACHE;
            continue;
        }
        if (!entry) {
            if (device_packed)
                (void)free_transient_device(backend, device_packed,
                                            current_packed_bytes);
            results[i] = ERGO_MXFP4_STAGE_FAILED_CACHE;
            continue;
        }
        if (entry->pin_count == UINT32_MAX) {
            if (!hit && !entry->ready) (void)cache_remove_entry(backend, entry);
            results[i] = ERGO_MXFP4_STAGE_FAILED_CACHE;
            continue;
        }
        entry->pin_count++;
        if (hit) {
            results[i] = ERGO_MXFP4_STAGE_CACHE_HIT;
            continue;
        }
        pending_entries[pending_count] = entry;
        pending_indices[pending_count] = i;
        target_ptrs[pending_count] = (uint8_t *)device_packed;
        pending_count++;
    }

    if (pending_count == 0) return 0;
    size_t pointer_bytes = 0, packed_total_bytes = 0, staging_bytes = 0;
    size_t mapped_pointer_array_bytes = 0, mapped_pointer_area_bytes = 0;
    size_t blocks = 0;
    const unsigned int threads = 256;
    uint8_t *host_staging = NULL;
    void *device_staging = NULL;
    int stage_ok = 1, launch_in_flight = 0, mapped_batch = 0;
    ergo_mxfp4_stage_result_t batch_failure =
        ERGO_MXFP4_STAGE_FAILED_DEVICE;
    hipError_t copy_status = hipSuccess, launch_status = hipSuccess;
    hipError_t sync_status = hipSuccess;
    uint64_t copy_start_ns = 0, copy_end_ns = 0;
    uint64_t wait_start_ns = 0, wait_end_ns = 0;

    if (!checked_mul(pending_count, sizeof(uint8_t *), &pointer_bytes) ||
        !checked_mul(pending_count, packed_bytes, &packed_total_bytes) ||
        !checked_add_size(pointer_bytes, packed_total_bytes, &staging_bytes) ||
        !checked_mul(ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     sizeof(uint8_t *), &mapped_pointer_array_bytes) ||
        !checked_mul(mapped_pointer_array_bytes, 2,
                     &mapped_pointer_area_bytes) ||
        packed_bytes > SIZE_MAX - (threads - 1) ||
        pending_count > UINT_MAX) {
        stage_ok = 0;
        batch_failure = ERGO_MXFP4_STAGE_FAILED_INVALID;
    }
    if (stage_ok) {
        blocks = (packed_bytes + threads - 1) / threads;
        if (blocks > UINT_MAX) {
            stage_ok = 0;
            batch_failure = ERGO_MXFP4_STAGE_FAILED_INVALID;
        }
    }
    /* On an integrated GPU, the provider may fill a bounded pinned/mapped
     * payload slab directly. The batch kernel then reads its mapped alias;
     * unsupported devices or buffers retain the explicit H2D fallback. */
    if (stage_ok && backend->integrated_gpu &&
        backend->ejwf_mxfp4_mapped_stage_host &&
        backend->ejwf_mxfp4_mapped_stage_device && pending_count == count) {
        const uintptr_t host_base =
            (uintptr_t)backend->ejwf_mxfp4_mapped_stage_host;
        const uintptr_t first_payload =
            (uintptr_t)views[pending_indices[0]].packed_data;
        size_t mapped_end = 0;
        if (backend->ejwf_mxfp4_mapped_stage_capacity >=
                mapped_pointer_area_bytes &&
            first_payload >= host_base + mapped_pointer_area_bytes &&
            checked_add_size((size_t)(first_payload - host_base),
                             packed_total_bytes, &mapped_end) &&
            mapped_end <= backend->ejwf_mxfp4_mapped_stage_capacity) {
            mapped_batch = 1;
            for (size_t i = 0; i < pending_count; ++i) {
                const size_t offset =
                    (size_t)((uintptr_t)views[pending_indices[i]].packed_data -
                             host_base);
                if (pending_indices[i] != i ||
                    offset != (size_t)(first_payload - host_base) +
                              i * packed_bytes) {
                    mapped_batch = 0;
                    break;
                }
            }
        }
    }
    if (stage_ok && mapped_batch) {
        uint8_t **host_targets =
            (uint8_t **)backend->ejwf_mxfp4_mapped_stage_host;
        const uint8_t **host_packed_ptrs = (const uint8_t **)(
            backend->ejwf_mxfp4_mapped_stage_host +
            mapped_pointer_array_bytes);
        for (size_t i = 0; i < pending_count; ++i) {
            const uintptr_t payload_offset =
                (uintptr_t)views[pending_indices[i]].packed_data -
                (uintptr_t)backend->ejwf_mxfp4_mapped_stage_host;
            host_targets[i] = target_ptrs[i];
            host_packed_ptrs[i] = (const uint8_t *)
                backend->ejwf_mxfp4_mapped_stage_device + payload_offset;
        }
        device_staging = backend->ejwf_mxfp4_mapped_stage_device;
    } else if (stage_ok) {
        backend->ejwf_mxfp4_mapped_host_stage_fallback_batches++;
        host_staging = (uint8_t *)malloc(staging_bytes);
        if (!host_staging) stage_ok = 0;
        if (stage_ok) {
            memcpy(host_staging, target_ptrs, pointer_bytes);
            uint8_t *packed_destination = host_staging + pointer_bytes;
            for (size_t i = 0; i < pending_count; ++i)
                memcpy(packed_destination + i * packed_bytes,
                       views[pending_indices[i]].packed_data, packed_bytes);
            if (make_device_room(backend, staging_bytes, NULL) < 0) {
                stage_ok = 0;
                batch_failure = ERGO_MXFP4_STAGE_FAILED_CACHE;
            } else if (allocate_transient_device(backend, &device_staging,
                                                 staging_bytes) != 0) {
                stage_ok = 0;
                batch_failure = ERGO_MXFP4_STAGE_FAILED_DEVICE;
            }
        }
        if (stage_ok) {
            copy_start_ns = host_monotonic_ns();
            copy_status = hipMemcpy(device_staging, host_staging,
                                    staging_bytes, hipMemcpyHostToDevice);
            copy_end_ns = host_monotonic_ns();
            if (copy_status != hipSuccess) {
                stage_ok = 0;
            } else {
                backend->ejwf_mxfp4_packed_h2d_ns +=
                    host_elapsed_ns(copy_start_ns, copy_end_ns);
                backend->ejwf_mxfp4_packed_h2d_calls++;
                backend->ejwf_mxfp4_packed_h2d_bytes += packed_total_bytes;
            }
        }
    }
    if (stage_ok) {
        uint8_t *const *device_targets =
            (uint8_t *const *)device_staging;
        const uint8_t *const *device_packed_ptrs = mapped_batch
            ? (const uint8_t *const *)((const uint8_t *)device_staging +
                                      mapped_pointer_array_bytes)
            : NULL;
        const uint8_t *device_packed = mapped_batch ? NULL :
            (const uint8_t *)device_staging + pointer_bytes;
        hipLaunchKernelGGL(ejwf_mxfp4_copy_batch_kernel,
            dim3((unsigned int)blocks, (unsigned int)pending_count),
            dim3(threads), 0, 0,
            device_packed, device_packed_ptrs, device_targets, packed_bytes,
            pending_count);
        launch_status = hipGetLastError();
        if (launch_status != hipSuccess) {
            stage_ok = 0;
        } else {
            launch_in_flight = 1;
            backend->ejwf_mxfp4_packed_copy_launches++;
            wait_start_ns = host_monotonic_ns();
            sync_status = hipDeviceSynchronize();
            wait_end_ns = host_monotonic_ns();
            if (sync_status != hipSuccess) {
                stage_ok = 0;
            } else {
                launch_in_flight = 0;
                backend->ejwf_mxfp4_packed_copy_wait_ns +=
                    host_elapsed_ns(wait_start_ns, wait_end_ns);
                backend->ejwf_mxfp4_packed_copy_wait_calls++;
                backend->ejwf_mxfp4_factor_upload_calls += pending_count;
                backend->ejwf_mxfp4_factor_upload_bytes += packed_total_bytes;
                if (mapped_batch) {
                    backend->ejwf_mxfp4_mapped_host_stage_batches++;
                    backend->ejwf_mxfp4_mapped_host_stage_experts +=
                        pending_count;
                    backend->ejwf_mxfp4_mapped_host_stage_bytes +=
                        packed_total_bytes;
                }
                for (size_t i = 0; i < pending_count; ++i) {
                    pending_entries[i]->ready = 1;
                    results[pending_indices[i]] = ERGO_MXFP4_STAGE_STAGED;
                }
            }
        }
    }
    if (launch_in_flight) (void)hipDeviceSynchronize();
    if (device_staging && !mapped_batch)
        (void)free_transient_device(backend, device_staging, staging_bytes);
    free(host_staging);
    if (!stage_ok) {
        for (size_t i = 0; i < pending_count; ++i) {
            cache_entry_t *entry = pending_entries[i];
            if (entry->pin_count > 0) entry->pin_count--;
            if (!entry->ready) (void)cache_remove_entry(backend, entry);
            results[pending_indices[i]] = batch_failure;
        }
    }
    return 0;
}

static int backend_ejwf_mxfp4_factor_forward(
    void *user, const ergo_ejwf_mxfp4_view_t *view,
    const uint16_t *inputs_bf16, size_t rows, float *outputs,
    size_t output_capacity) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !view || !inputs_bf16 || !outputs || rows == 0) return -1;
    const ergo_ejwf_mxfp4_header_t *h = &view->header;
    size_t hidden = h->hidden, intermediate = h->intermediate, rank = h->rank;
    size_t hidden_rank, rank_intermediate, input_count, output_count;
    size_t input_bytes, output_bytes, factor_bytes, work_elements, work_bytes;
    size_t packed_bytes = 0, keyed_packed_bytes = 0, keyed_factor_bytes = 0;
    if (!ejwf_mxfp4_device_sizes(h, &packed_bytes, &factor_bytes,
            &hidden_rank, &rank_intermediate) ||
        !checked_mul(rows, hidden, &input_count) ||
        !checked_mul(rows, hidden, &output_count) ||
        input_count > SIZE_MAX / sizeof(uint16_t) ||
        output_count > SIZE_MAX / sizeof(float) ||
        output_count > output_capacity) return -1;
    (void)hidden_rank;
    (void)rank_intermediate;
    size_t work_per_row = hidden + 2 * rank + intermediate;
    if (work_per_row < hidden || rows > SIZE_MAX / work_per_row) return -1;
    work_elements = rows * work_per_row;
    if (work_elements > SIZE_MAX / sizeof(float)) return -1;
    work_bytes = work_elements * sizeof(float);
    input_bytes = input_count * sizeof(uint16_t);
    output_bytes = output_count * sizeof(float);

    cache_key_t cache_key;
    if (!make_ejwf_mxfp4_cache_key(backend, h, &cache_key,
            &keyed_packed_bytes, &keyed_factor_bytes) ||
        keyed_packed_bytes != packed_bytes ||
        keyed_factor_bytes != factor_bytes ||
        (view->packed_data && (view->packed_bytes != packed_bytes ||
            ergo_ejwf_mxfp4_validate_view_structure(view) != 0)) ||
        (!view->packed_data && !cache_find_ready(backend, &cache_key,
                                                  packed_bytes))) return -1;
    if (hipSetDevice(backend->device) != hipSuccess ||
        ensure_device_buffer(backend, &backend->d_factor_input_bf16,
            &backend->factor_input_capacity, input_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_factor_work,
            &backend->factor_work_capacity, work_bytes) != 0) return -1;

    void *device_packed = NULL;
    cache_entry_t *entry = NULL;
    int hit = 0;
    int entry_temp_pin = 0;
    int launch_in_flight = 0;
    int result = -1;
    uint64_t input_copy_start_ns = 0, input_copy_end_ns = 0;
    uint64_t kernel_wait_start_ns = 0, kernel_wait_end_ns = 0;
    uint64_t output_copy_start_ns = 0, output_copy_end_ns = 0;
    hipError_t input_copy_status;
    hipError_t kernel_sync_status;
    hipError_t output_copy_status;
    if (cache_acquire(backend, &cache_key, packed_bytes, &device_packed,
            &entry, &hit) != 0) goto mxfp4_cleanup;
    if (entry) {
        if (entry->pin_count == UINT32_MAX) goto mxfp4_cleanup;
        entry->pin_count++;
        entry_temp_pin = 1;
    }
    if (!hit && stage_ejwf_mxfp4_packed(backend, view, device_packed,
            entry, packed_bytes) != 0) goto mxfp4_cleanup;

    {
        uint16_t *d_input = backend->d_factor_input_bf16;
        float *work = backend->d_factor_work;
        float *d_up_rank = work;
        float *d_mid = d_up_rank + rows * rank;
        float *d_down_rank = d_mid + rows * intermediate;
        float *d_output = d_down_rank + rows * rank;
        const uint8_t *packed = static_cast<const uint8_t *>(device_packed);
        input_copy_start_ns = host_monotonic_ns();
        input_copy_status = hipMemcpy(d_input, inputs_bf16, input_bytes,
            hipMemcpyHostToDevice);
        input_copy_end_ns = host_monotonic_ns();
        if (input_copy_status != hipSuccess) goto mxfp4_cleanup;
        backend->ejwf_mxfp4_forward_input_copy_ns +=
            host_elapsed_ns(input_copy_start_ns, input_copy_end_ns);
        backend->ejwf_mxfp4_forward_input_copy_calls++;
        backend->ejwf_mxfp4_forward_input_copy_bytes += input_bytes;
        backend->ejwf_input_upload_bytes += input_bytes;

        if (launch_ejwf_mxfp4_packed_projection(backend, d_input, NULL, NULL,
                packed, d_up_rank, rows, hidden, intermediate, rank, 1,
                hidden, rank, 1, 0, 1, 0) != 0) goto mxfp4_cleanup;
        launch_in_flight = 1;
        if (launch_ejwf_mxfp4_packed_projection(backend, NULL, d_up_rank,
                NULL, packed, d_mid, rows, hidden, intermediate, rank, 1,
                rank, intermediate, 0, 1, 1, 1) != 0 ||
            launch_ejwf_mxfp4_packed_projection(backend, NULL, d_mid, NULL,
                packed, d_down_rank, rows, hidden, intermediate, rank, 1,
                intermediate, rank, 0, 1, 0, 0) != 0 ||
            launch_ejwf_mxfp4_packed_projection(backend, NULL, d_down_rank,
                NULL, packed, d_output, rows, hidden, intermediate, rank, 1,
                rank, hidden, 0, 2, 1, 0) != 0) goto mxfp4_cleanup;
        kernel_wait_start_ns = host_monotonic_ns();
        kernel_sync_status = hipDeviceSynchronize();
        kernel_wait_end_ns = host_monotonic_ns();
        if (kernel_sync_status != hipSuccess) goto mxfp4_cleanup;
        backend->ejwf_mxfp4_forward_kernel_wait_ns +=
            host_elapsed_ns(kernel_wait_start_ns, kernel_wait_end_ns);
        backend->ejwf_mxfp4_forward_kernel_wait_calls++;
        launch_in_flight = 0;
        output_copy_start_ns = host_monotonic_ns();
        output_copy_status = hipMemcpy(outputs, d_output, output_bytes,
            hipMemcpyDeviceToHost);
        output_copy_end_ns = host_monotonic_ns();
        if (output_copy_status != hipSuccess) goto mxfp4_cleanup;
        backend->ejwf_mxfp4_forward_output_copy_ns +=
            host_elapsed_ns(output_copy_start_ns, output_copy_end_ns);
        backend->ejwf_mxfp4_forward_output_copy_calls++;
        backend->ejwf_mxfp4_forward_output_copy_bytes += output_bytes;
    }
    backend->ejwf_mxfp4_forward_calls++;
    result = 0;

mxfp4_cleanup:
    if (launch_in_flight) (void)hipDeviceSynchronize();
    if (entry && entry_temp_pin && entry->pin_count > 0)
        entry->pin_count--;
    if (entry) {
        if (result != 0 && !entry->ready) (void)cache_remove_entry(backend, entry);
    } else if (device_packed) {
        (void)free_transient_device(backend, device_packed, packed_bytes);
    }
    return result;
}

typedef struct {
    void *device_data;
    cache_entry_t *entry;
    size_t bytes;
    int pinned;
    int transient;
} ejwf_mxfp4_moe_lease_t;

static int backend_ejwf_mxfp4_moe_release_lease(
    ergo_rocm_backend_t *backend, ejwf_mxfp4_moe_lease_t *lease) {
    if (!backend || !lease) return -1;
    int status = 0;
    if (lease->entry && lease->pinned) {
        if (lease->entry->pin_count == 0) {
            backend->device_accounting_errors++;
            status = -1;
        } else {
            lease->entry->pin_count--;
        }
        if (!lease->entry->ready && lease->entry->pin_count == 0 &&
            cache_remove_entry(backend, lease->entry) != 0) status = -1;
    } else if (lease->transient && lease->device_data) {
        if (free_transient_device(backend, lease->device_data,
                                  lease->bytes) != 0) status = -1;
    }
    memset(lease, 0, sizeof(*lease));
    return status;
}

static int backend_ejwf_mxfp4_moe_acquire(
    ergo_rocm_backend_t *backend, const ergo_ejwf_mxfp4_view_t *view,
    ejwf_mxfp4_moe_lease_t *lease) {
    if (!backend || !view || !lease) return -1;
    memset(lease, 0, sizeof(*lease));
#ifdef ERGO_ROCM_TEST_HOOKS
    if (backend->test_moe_fail_group_acquire_once) {
        backend->test_moe_fail_group_acquire_once = 0;
        return -1;
    }
#endif
    size_t packed_bytes = 0, factor_bytes = 0;
    cache_key_t key;
    if (!make_ejwf_mxfp4_cache_key(backend, &view->header, &key,
            &packed_bytes, &factor_bytes) ||
        (view->packed_data && (view->packed_bytes != packed_bytes ||
            ergo_ejwf_mxfp4_validate_view_structure(view) != 0))) return -1;
    (void)factor_bytes;
    int hit = 0;
    if (cache_acquire(backend, &key, packed_bytes, &lease->device_data,
            &lease->entry, &hit) != 0) return -1;
    lease->bytes = packed_bytes;
    if (lease->entry) {
        if (lease->entry->pin_count == UINT32_MAX) {
            (void)backend_ejwf_mxfp4_moe_release_lease(backend, lease);
            return -1;
        }
        lease->entry->pin_count++;
        lease->pinned = 1;
    } else {
        lease->transient = 1;
    }
    if (!hit) {
        if (!view->packed_data || stage_ejwf_mxfp4_packed(backend, view,
                lease->device_data, lease->entry, packed_bytes) != 0) {
            (void)backend_ejwf_mxfp4_moe_release_lease(backend, lease);
            return -1;
        }
    }
    return 0;
}

static int backend_ejwf_mxfp4_moe_ensure_work(
    ergo_rocm_backend_t *backend, size_t rows, size_t hidden,
    size_t intermediate, size_t rank, size_t expert_count) {
    size_t work_per_row, work_elements, work_bytes;
    if (expert_count == 0 ||
        !checked_mul(rank, 2, &work_per_row) ||
        !checked_add_size(work_per_row, hidden, &work_per_row) ||
        !checked_add_size(work_per_row, intermediate, &work_per_row) ||
        !checked_mul(rows, work_per_row, &work_elements) ||
        !checked_mul(work_elements, expert_count, &work_elements) ||
        !checked_mul(work_elements, sizeof(float), &work_bytes)) return -1;
    return ensure_device_buffer(backend, &backend->d_factor_work,
                                &backend->factor_work_capacity, work_bytes);
}

static int backend_ejwf_mxfp4_moe_copy_group_metadata(
    ergo_rocm_backend_t *backend,
    const ergo_ejwf_mxfp4_moe_expert_t *experts, size_t count) {
    uint32_t route_counts[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    for (size_t i = 0; i < count; ++i) {
        size_t index_bytes, norm_bytes;
        if (!checked_mul(experts[i].route_count, sizeof(uint32_t), &index_bytes) ||
            !checked_mul(backend->ejwf_mxfp4_moe_hidden, sizeof(float),
                        &norm_bytes)) return -1;
        route_counts[i] = (uint32_t)experts[i].route_count;
        if (hipMemcpy(backend->d_mxfp4_moe_group_route_indices +
                          i * ERGO_EJWF_MXFP4_MOE_ROWS_MAX,
                      experts[i].route_indices, index_bytes,
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(backend->d_mxfp4_moe_group_norm_scales +
                          i * backend->ejwf_mxfp4_moe_hidden,
                      experts[i].norm_scale_f32, norm_bytes,
                      hipMemcpyHostToDevice) != hipSuccess) return -1;
    }
    size_t counts_bytes;
    if (!checked_mul(count, sizeof(route_counts[0]), &counts_bytes) ||
        hipMemcpy(backend->d_mxfp4_moe_group_route_counts, route_counts,
                  counts_bytes, hipMemcpyHostToDevice) != hipSuccess) return -1;
    return 0;
}

static int backend_ejwf_mxfp4_moe_copy_factor_bases(
    ergo_rocm_backend_t *backend, const ejwf_mxfp4_moe_lease_t *leases,
    size_t count) {
    const uint8_t *bases[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    if (!backend || !leases || count == 0 ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX) return -1;
    for (size_t i = 0; i < count; ++i) {
        if (!leases[i].device_data) return -1;
        bases[i] = static_cast<const uint8_t *>(leases[i].device_data);
    }
    size_t bytes;
    if (!checked_mul(count, sizeof(bases[0]), &bytes)) return -1;
    return hipMemcpy(backend->d_mxfp4_moe_group_factor_bases, bases,
                     bytes, hipMemcpyHostToDevice) == hipSuccess ? 0 : -1;
}

static int backend_ejwf_mxfp4_moe_launch_expert(
    ergo_rocm_backend_t *backend,
    const ergo_ejwf_mxfp4_moe_expert_t *expert, size_t group_index,
    void *device_packed) {
    if (!backend || !expert || !expert->view || !device_packed ||
        expert->route_count == 0) return -1;
    const ergo_ejwf_mxfp4_header_t *h = &expert->view->header;
    const size_t rows = expert->route_count;
    const size_t hidden = h->hidden, intermediate = h->intermediate;
    const size_t rank = h->rank;
    size_t work_rows, work_elements;
    if (!checked_mul(rank, 2, &work_rows) ||
        !checked_add_size(work_rows, hidden, &work_rows) ||
        !checked_add_size(work_rows, intermediate, &work_rows) ||
        !checked_mul(rows, work_rows, &work_elements) ||
        work_elements > SIZE_MAX / sizeof(float)) return -1;
    float *work = backend->d_factor_work;
    float *up_rank = work;
    float *mid = up_rank + rows * rank;
    float *down_rank = mid + rows * intermediate;
    float *raw_output = down_rank + rows * rank;
    const uint8_t *packed = static_cast<const uint8_t *>(device_packed);
    const uint32_t *route_indices = backend->d_mxfp4_moe_group_route_indices +
                                    group_index * ERGO_EJWF_MXFP4_MOE_ROWS_MAX;
    const float *norm_scale = backend->d_mxfp4_moe_group_norm_scales +
                              group_index * hidden;

    if (launch_ejwf_mxfp4_packed_projection(backend,
            backend->d_factor_input_bf16, NULL, route_indices, packed, up_rank,
            rows, hidden, intermediate, rank, backend->ejwf_mxfp4_moe_top_k,
            hidden, rank, 1, 0, 1, 0) != 0 ||
        launch_ejwf_mxfp4_packed_projection(backend, NULL, up_rank, NULL,
            packed, mid, rows, hidden, intermediate, rank, 1, rank,
            intermediate, 0, 1, 1, 1) != 0 ||
        launch_ejwf_mxfp4_packed_projection(backend, NULL, mid, NULL, packed,
            down_rank, rows, hidden, intermediate, rank, 1, intermediate,
            rank, 0, 1, 0, 0) != 0 ||
        launch_ejwf_mxfp4_packed_projection(backend, NULL, down_rank, NULL,
            packed, raw_output, rows, hidden, intermediate, rank, 1, rank,
            hidden, 0, 2, 1, 0) != 0) return -1;

    hipLaunchKernelGGL(ejwf_mxfp4_moe_norm_inverse_kernel,
        dim3((unsigned int)rows), dim3(1), 0, 0, raw_output,
        backend->d_mxfp4_moe_norm_inverse, rows, hidden,
        backend->ejwf_mxfp4_moe_rms_norm_eps);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;

    size_t count = 0;
    if (!checked_mul(rows, hidden, &count) || count > SIZE_MAX - 255 ||
        (count + 255) / 256 > UINT_MAX) return -1;
    hipLaunchKernelGGL(ejwf_mxfp4_moe_norm_scatter_kernel,
        dim3((unsigned int)((count + 255) / 256)), dim3(256), 0, 0,
        raw_output, backend->d_mxfp4_moe_norm_inverse, norm_scale,
        route_indices, backend->d_mxfp4_moe_route_outputs, rows, hidden);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;
    return 0;
}

static int backend_ejwf_mxfp4_moe_launch_batched_projection(
    ergo_rocm_backend_t *backend, size_t expert_count, size_t max_rows,
    size_t intermediate, size_t rank, size_t top_k,
    size_t expert_stride, size_t input_offset, size_t output_offset,
    int matrix_id, size_t input_width, size_t output_width,
    int input_from_layer, int weight_input_major, int relu2) {
    if (!backend || input_width == 0 || output_width == 0 ||
        expert_count == 0 ||
        expert_count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX || max_rows == 0 ||
        max_rows > ERGO_EJWF_MXFP4_MOE_ROWS_MAX || top_k == 0) return -1;
    size_t grid_x = (output_width - 1) / 16 + 1;
    size_t grid_y = (max_rows - 1) / 16 + 1;
    if (grid_x > UINT_MAX || grid_y > UINT_MAX ||
        expert_count > UINT_MAX) return -1;
    hipLaunchKernelGGL(ejwf_mxfp4_moe_batched_projection_kernel,
        dim3((unsigned int)grid_x, (unsigned int)grid_y,
             (unsigned int)expert_count), dim3(16, 16), 0, 0,
        backend->d_factor_input_bf16, backend->d_factor_work,
        backend->d_mxfp4_moe_group_factor_bases,
        backend->d_mxfp4_moe_group_route_indices,
        backend->d_mxfp4_moe_group_route_counts,
        expert_count, max_rows, backend->ejwf_mxfp4_moe_hidden,
        intermediate, rank, top_k, expert_stride, input_offset,
        output_offset, matrix_id, input_width, output_width,
        input_from_layer, weight_input_major, relu2);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;
    backend->ejwf_mxfp4_packed_projection_launches++;
    return 0;
}

static int backend_ejwf_mxfp4_moe_launch_group(
    ergo_rocm_backend_t *backend, size_t expert_count, size_t max_rows,
    size_t hidden, size_t intermediate, size_t rank, size_t top_k) {
    size_t work_per_row, expert_stride;
    size_t up_rank_offset = 0, mid_offset, down_rank_offset, raw_output_offset;
    size_t norm_elements, norm_blocks;
    if (!backend || expert_count == 0 ||
        expert_count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX ||
        expert_count > UINT_MAX || max_rows == 0 ||
        max_rows > ERGO_EJWF_MXFP4_MOE_ROWS_MAX || max_rows > UINT_MAX ||
        hidden == 0 || intermediate == 0 || rank == 0 || top_k == 0 ||
        !checked_mul(rank, 2, &work_per_row) ||
        !checked_add_size(work_per_row, intermediate, &work_per_row) ||
        !checked_add_size(work_per_row, hidden, &work_per_row) ||
        !checked_mul(max_rows, work_per_row, &expert_stride) ||
        !checked_mul(max_rows, rank, &mid_offset) ||
        !checked_mul(max_rows, intermediate, &down_rank_offset) ||
        !checked_add_size(down_rank_offset, mid_offset, &down_rank_offset) ||
        !checked_add_size(down_rank_offset, mid_offset, &raw_output_offset) ||
        !checked_mul(expert_count, max_rows, &norm_elements) ||
        !checked_mul(norm_elements, hidden, &norm_elements) ||
        !checked_add_size(norm_elements, 255, &norm_blocks)) return -1;
    norm_blocks /= 256;
    if (norm_blocks > UINT_MAX) return -1;

    if (backend_ejwf_mxfp4_moe_launch_batched_projection(
            backend, expert_count, max_rows, intermediate, rank, top_k,
            expert_stride, 0, up_rank_offset, 0, hidden, rank,
            1, 1, 0) != 0) return -1;
#ifdef ERGO_ROCM_TEST_HOOKS
    if (backend->test_moe_fail_after_enqueue) {
        backend->test_moe_fail_after_enqueue = 0;
        return -2;
    }
#endif
    if (backend_ejwf_mxfp4_moe_launch_batched_projection(
            backend, expert_count, max_rows, intermediate, rank, top_k,
            expert_stride, up_rank_offset, mid_offset, 1, rank, intermediate,
            0, 1, 1) != 0 ||
        backend_ejwf_mxfp4_moe_launch_batched_projection(
            backend, expert_count, max_rows, intermediate, rank, top_k,
            expert_stride, mid_offset, down_rank_offset, 1,
            intermediate, rank, 0, 0, 0) != 0 ||
        backend_ejwf_mxfp4_moe_launch_batched_projection(
            backend, expert_count, max_rows, intermediate, rank, top_k,
            expert_stride, down_rank_offset, raw_output_offset, 2,
            rank, hidden, 0, 1, 0) != 0) return -1;

    hipLaunchKernelGGL(ejwf_mxfp4_moe_batched_norm_inverse_kernel,
        dim3((unsigned int)max_rows, (unsigned int)expert_count), dim3(1),
        0, 0, backend->d_factor_work,
        backend->d_mxfp4_moe_group_route_counts,
        backend->d_mxfp4_moe_norm_inverse,
        expert_count, max_rows, expert_stride, raw_output_offset,
        hidden, backend->ejwf_mxfp4_moe_rms_norm_eps);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;

    hipLaunchKernelGGL(ejwf_mxfp4_moe_batched_norm_scatter_kernel,
        dim3((unsigned int)norm_blocks), dim3(256), 0, 0,
        backend->d_factor_work, backend->d_mxfp4_moe_norm_inverse,
        backend->d_mxfp4_moe_group_norm_scales,
        backend->d_mxfp4_moe_group_route_indices,
        backend->d_mxfp4_moe_group_route_counts,
        backend->d_mxfp4_moe_route_outputs,
        expert_count, max_rows, expert_stride, raw_output_offset, hidden);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;
    return 0;
}

static int backend_ejwf_mxfp4_moe_begin(
    void *user, const uint16_t *normalized_inputs_bf16,
    size_t rows, size_t hidden, size_t top_k, float rms_norm_eps,
    const float *bf16_rounded_route_weights) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    size_t input_elements, input_bytes, route_count, weight_bytes;
    size_t route_output_elements, route_output_bytes;
    size_t routed_bytes, group_index_elements, group_index_bytes;
    size_t group_norm_elements, group_norm_bytes, norm_inverse_elements;
    size_t norm_inverse_bytes, group_route_counts_bytes;
    size_t group_factor_bases_bytes;
    if (!backend || !normalized_inputs_bf16 || !bf16_rounded_route_weights ||
        backend->ejwf_mxfp4_moe_active || rows == 0 ||
        rows > ERGO_EJWF_MXFP4_MOE_ROWS_MAX || hidden == 0 ||
        hidden > 8192 || top_k == 0 ||
        top_k > ERGO_EJWF_MXFP4_MOE_TOP_K_MAX ||
        !(rms_norm_eps > 0.0f) || !isfinite(rms_norm_eps) ||
        !checked_mul(rows, hidden, &input_elements) ||
        !checked_mul(input_elements, sizeof(uint16_t), &input_bytes) ||
        !checked_mul(rows, top_k, &route_count) ||
        !checked_mul(route_count, sizeof(float), &weight_bytes) ||
        !checked_mul(route_count, hidden, &route_output_elements) ||
        !checked_mul(route_output_elements, sizeof(uint16_t),
                     &route_output_bytes) ||
        !checked_mul(input_elements, sizeof(uint16_t), &routed_bytes) ||
        !checked_mul(ERGO_EJWF_MXFP4_MOE_ROWS_MAX,
                     ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     &group_index_elements) ||
        !checked_mul(group_index_elements, sizeof(uint32_t),
                     &group_index_bytes) ||
        !checked_mul(hidden, ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     &group_norm_elements) ||
        !checked_mul(group_norm_elements, sizeof(float), &group_norm_bytes) ||
        !checked_mul(rows, ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     &norm_inverse_elements) ||
        !checked_mul(norm_inverse_elements, sizeof(float),
                     &norm_inverse_bytes) ||
        !checked_mul(ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     sizeof(uint32_t), &group_route_counts_bytes) ||
        !checked_mul(ERGO_EJWF_MXFP4_STAGE_BATCH_MAX,
                     sizeof(const uint8_t *), &group_factor_bases_bytes) ||
        hipSetDevice(backend ? backend->device : 0) != hipSuccess) return -1;
    if (ensure_device_buffer(backend, &backend->d_factor_input_bf16,
            &backend->factor_input_capacity, input_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_route_weights,
            &backend->mxfp4_moe_route_weights_capacity, weight_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_route_outputs,
            &backend->mxfp4_moe_route_outputs_capacity,
            route_output_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_routed_output,
            &backend->mxfp4_moe_routed_output_capacity, routed_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_group_route_indices,
            &backend->mxfp4_moe_group_route_indices_capacity,
            group_index_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_group_norm_scales,
            &backend->mxfp4_moe_group_norm_scales_capacity,
            group_norm_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_group_route_counts,
            &backend->mxfp4_moe_group_route_counts_capacity,
            group_route_counts_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_group_factor_bases,
            &backend->mxfp4_moe_group_factor_bases_capacity,
            group_factor_bases_bytes) != 0 ||
        ensure_device_buffer(backend, &backend->d_mxfp4_moe_norm_inverse,
            &backend->mxfp4_moe_norm_inverse_capacity,
            norm_inverse_bytes) != 0) return 1;
    if (hipMemcpy(backend->d_factor_input_bf16, normalized_inputs_bf16,
            input_bytes, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(backend->d_mxfp4_moe_route_weights,
            bf16_rounded_route_weights, weight_bytes,
            hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(backend->d_mxfp4_moe_route_outputs, 0,
            route_output_bytes) != hipSuccess) return -1;
    backend->ejwf_mxfp4_moe_rows = rows;
    backend->ejwf_mxfp4_moe_hidden = hidden;
    backend->ejwf_mxfp4_moe_top_k = top_k;
    backend->ejwf_mxfp4_moe_route_count = route_count;
    backend->ejwf_mxfp4_moe_rms_norm_eps = rms_norm_eps;
    backend->ejwf_mxfp4_moe_input_upload_bytes += input_bytes;
    backend->ejwf_mxfp4_moe_begin_calls++;
    backend->ejwf_mxfp4_moe_active = 1;
    return 0;
}

static int backend_ejwf_mxfp4_moe_forward_group(
    void *user, const ergo_ejwf_mxfp4_moe_expert_t *experts,
    size_t expert_count) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !backend->ejwf_mxfp4_moe_active || !experts ||
        expert_count == 0 || expert_count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX ||
        hipSetDevice(backend->device) != hipSuccess) return -1;
    size_t max_rows = 0;
    int batch_work_ready = 0;
    uint8_t seen_route_slots[ERGO_EJWF_MXFP4_MOE_ROWS_MAX *
                              ERGO_EJWF_MXFP4_MOE_TOP_K_MAX] = {0};
    const ergo_ejwf_mxfp4_header_t *first = NULL;
    for (size_t i = 0; i < expert_count; ++i) {
        if (!experts[i].view || !experts[i].norm_scale_f32 ||
            !experts[i].route_indices || experts[i].route_count == 0 ||
            experts[i].route_count > backend->ejwf_mxfp4_moe_rows) return -1;
        const ergo_ejwf_mxfp4_header_t *h = &experts[i].view->header;
        size_t packed_bytes = 0, factor_bytes = 0, hidden_rank = 0;
        size_t rank_intermediate = 0;
        if (h->hidden != backend->ejwf_mxfp4_moe_hidden ||
            !ejwf_mxfp4_device_sizes(h, &packed_bytes, &factor_bytes,
                &hidden_rank, &rank_intermediate) ||
            (experts[i].view->packed_data &&
             experts[i].view->packed_bytes != packed_bytes)) return -1;
        (void)factor_bytes;
        (void)hidden_rank;
        (void)rank_intermediate;
        if (!first) first = h;
        else if (h->hidden != first->hidden ||
                 h->intermediate != first->intermediate || h->rank != first->rank)
            return -1;
        for (size_t r = 0; r < experts[i].route_count; ++r) {
            uint32_t route = experts[i].route_indices[r];
            if (route >= backend->ejwf_mxfp4_moe_route_count ||
                route >= sizeof(seen_route_slots) || seen_route_slots[route])
                return -1;
            seen_route_slots[route] = 1;
        }
        if (experts[i].route_count > max_rows) max_rows = experts[i].route_count;
    }
    if (!first) return -1;
    batch_work_ready = backend_ejwf_mxfp4_moe_ensure_work(backend, max_rows,
        first->hidden, first->intermediate, first->rank, expert_count) == 0;
    if (!batch_work_ready && backend_ejwf_mxfp4_moe_ensure_work(backend,
            max_rows, first->hidden, first->intermediate, first->rank, 1) != 0)
        return -1;
    if (backend_ejwf_mxfp4_moe_copy_group_metadata(backend, experts,
                                                   expert_count) != 0) return -1;

    ejwf_mxfp4_moe_lease_t leases[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {};
    size_t acquired = 0;
    int full_group = 1;
    for (size_t i = 0; i < expert_count; ++i) {
        if (backend_ejwf_mxfp4_moe_acquire(backend, experts[i].view,
                                           &leases[i]) != 0) {
            full_group = 0;
            break;
        }
        acquired++;
    }
    if (full_group) {
        int launch_status = 0;
        if (batch_work_ready) {
            if (backend_ejwf_mxfp4_moe_copy_factor_bases(
                    backend, leases, expert_count) != 0) {
                launch_status = -1;
            } else {
                launch_status = backend_ejwf_mxfp4_moe_launch_group(
                    backend, expert_count, max_rows, first->hidden,
                    first->intermediate, first->rank,
                    backend->ejwf_mxfp4_moe_top_k);
            }
            if (launch_status == 0)
                backend->ejwf_mxfp4_forward_calls += expert_count;
        } else {
            for (size_t i = 0; i < expert_count; ++i) {
                if (backend_ejwf_mxfp4_moe_launch_expert(backend, &experts[i],
                        i, leases[i].device_data) != 0) {
                    launch_status = -1;
                    break;
                }
                backend->ejwf_mxfp4_forward_calls++;
#ifdef ERGO_ROCM_TEST_HOOKS
                if (backend->test_moe_fail_after_enqueue) {
                    backend->test_moe_fail_after_enqueue = 0;
                    launch_status = -1;
                    break;
                }
#endif
            }
        }
        uint64_t wait_start = host_monotonic_ns();
        hipError_t sync_status = hipDeviceSynchronize();
        uint64_t wait_end = host_monotonic_ns();
        backend->ejwf_mxfp4_moe_group_wait_ns +=
            host_elapsed_ns(wait_start, wait_end);
        backend->ejwf_mxfp4_moe_group_wait_calls++;
        for (size_t i = 0; i < acquired; ++i)
            if (backend_ejwf_mxfp4_moe_release_lease(backend, &leases[i]) != 0)
                sync_status = hipErrorUnknown;
        if (launch_status != 0 || sync_status != hipSuccess) return -1;
    } else {
        for (size_t i = 0; i < acquired; ++i)
            (void)backend_ejwf_mxfp4_moe_release_lease(backend, &leases[i]);
        backend->ejwf_mxfp4_moe_sync_fallback_experts += expert_count;
        for (size_t i = 0; i < expert_count; ++i) {
            ejwf_mxfp4_moe_lease_t lease = {};
            if (backend_ejwf_mxfp4_moe_acquire(backend, experts[i].view,
                                               &lease) != 0) return -1;
            if (backend_ejwf_mxfp4_moe_launch_expert(backend, &experts[i], i,
                    lease.device_data) != 0) {
                (void)hipDeviceSynchronize();
                (void)backend_ejwf_mxfp4_moe_release_lease(backend, &lease);
                return -1;
            }
            backend->ejwf_mxfp4_forward_calls++;
            uint64_t wait_start = host_monotonic_ns();
            hipError_t sync_status = hipDeviceSynchronize();
            uint64_t wait_end = host_monotonic_ns();
            backend->ejwf_mxfp4_moe_group_wait_ns +=
                host_elapsed_ns(wait_start, wait_end);
            backend->ejwf_mxfp4_moe_group_wait_calls++;
            if (backend_ejwf_mxfp4_moe_release_lease(backend, &lease) != 0 ||
                sync_status != hipSuccess) return -1;
        }
    }
    backend->ejwf_mxfp4_moe_group_calls++;
    backend->ejwf_mxfp4_moe_group_experts += expert_count;
    return 0;
}

static int backend_ejwf_mxfp4_moe_finish(
    void *user, uint16_t *routed_output_bf16, size_t output_capacity,
    uint16_t *route_outputs_bf16, size_t route_output_capacity) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend || !backend->ejwf_mxfp4_moe_active || !routed_output_bf16 ||
        output_capacity < backend->ejwf_mxfp4_moe_rows *
                          backend->ejwf_mxfp4_moe_hidden ||
        (route_outputs_bf16 && route_output_capacity <
            backend->ejwf_mxfp4_moe_route_count *
            backend->ejwf_mxfp4_moe_hidden) ||
        hipSetDevice(backend->device) != hipSuccess) return -1;
    size_t output_elements = backend->ejwf_mxfp4_moe_rows *
                             backend->ejwf_mxfp4_moe_hidden;
    if (output_elements > SIZE_MAX - 255 ||
        (output_elements + 255) / 256 > UINT_MAX) return -1;
    uint64_t reduce_start = host_monotonic_ns();
    hipLaunchKernelGGL(ejwf_mxfp4_moe_route_reduce_kernel,
        dim3((unsigned int)((output_elements + 255) / 256)), dim3(256),
        0, 0, backend->d_mxfp4_moe_route_outputs,
        backend->d_mxfp4_moe_route_weights,
        backend->d_mxfp4_moe_routed_output,
        backend->ejwf_mxfp4_moe_rows, backend->ejwf_mxfp4_moe_hidden,
        backend->ejwf_mxfp4_moe_top_k);
    if (hipGetLastError() != hipSuccess) return -1;
    backend->ejwf_kernel_launches++;
    hipError_t sync_status = hipDeviceSynchronize();
    uint64_t reduce_end = host_monotonic_ns();
    backend->ejwf_mxfp4_moe_route_reduce_ns +=
        host_elapsed_ns(reduce_start, reduce_end);
    if (sync_status != hipSuccess) return -1;

    uint64_t copy_start = host_monotonic_ns();
    if (route_outputs_bf16) {
        size_t bytes = backend->ejwf_mxfp4_moe_route_count *
                       backend->ejwf_mxfp4_moe_hidden * sizeof(uint16_t);
        if (hipMemcpy(route_outputs_bf16,
                backend->d_mxfp4_moe_route_outputs, bytes,
                hipMemcpyDeviceToHost) != hipSuccess) return -1;
        backend->ejwf_mxfp4_moe_output_copy_calls++;
        backend->ejwf_mxfp4_moe_output_copy_bytes += bytes;
    }
    size_t routed_bytes = output_elements * sizeof(uint16_t);
    if (hipMemcpy(routed_output_bf16, backend->d_mxfp4_moe_routed_output,
            routed_bytes, hipMemcpyDeviceToHost) != hipSuccess) return -1;
    backend->ejwf_mxfp4_moe_output_copy_calls++;
    backend->ejwf_mxfp4_moe_output_copy_bytes += routed_bytes;
    backend->ejwf_mxfp4_moe_output_copy_ns +=
        host_elapsed_ns(copy_start, host_monotonic_ns());
    backend->ejwf_mxfp4_moe_finish_calls++;
    backend->ejwf_mxfp4_moe_active = 0;
    return 0;
}

static int backend_ejwf_mxfp4_moe_abort(void *user) {
    ergo_rocm_backend_t *backend = static_cast<ergo_rocm_backend_t *>(user);
    if (!backend) return -1;
    if (hipSetDevice(backend->device) != hipSuccess) return -1;
#ifdef ERGO_ROCM_TEST_HOOKS
    backend->test_moe_abort_calls++;
#endif
    hipError_t status = backend->ejwf_mxfp4_moe_active
        ? hipDeviceSynchronize() : hipSuccess;
    backend->ejwf_mxfp4_moe_active = 0;
    return status == hipSuccess ? 0 : -1;
}

static int backend_get_stats(void *user, ergo_compute_backend_stats_t *out) {
    return ergo_rocm_backend_get_stats((ergo_rocm_backend_t *)user, out);
}

extern "C" int ergo_rocm_device_available(void) {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

extern "C" ergo_rocm_backend_t *ergo_rocm_backend_create(
    size_t max_cache_bytes, const uint8_t config_sha256[32],
    const uint8_t index_sha256[32]) {
    int device_count = 0;
    if (!config_sha256 || !index_sha256 ||
        hipGetDeviceCount(&device_count) != hipSuccess || device_count < 1 ||
        hipSetDevice(0) != hipSuccess) return NULL;
    ergo_rocm_backend_t *backend =
        (ergo_rocm_backend_t *)calloc(1, sizeof(*backend));
    if (!backend) return NULL;
    backend->device = 0;
    backend->entry_limit = ERGO_ROCM_CACHE_ENTRIES;
    backend->free_head = 0;
    backend->lru_head = -1;
    backend->lru_tail = -1;
    for (size_t i = 0; i < ERGO_ROCM_CACHE_BUCKETS; ++i)
        backend->hash_heads[i] = -1;
    for (size_t i = 0; i < ERGO_ROCM_CACHE_ENTRIES; ++i) {
        backend->entries[i].hash_next = -1;
        backend->entries[i].lru_prev = -1;
        backend->entries[i].lru_next = -1;
        backend->entries[i].free_next = i + 1 < ERGO_ROCM_CACHE_ENTRIES
            ? (int32_t)(i + 1) : -1;
    }
    if (sample_device_memory(backend) != 0) {
        free(backend);
        return NULL;
    }
    int integrated_gpu = 0;
    if (hipDeviceGetAttribute(&integrated_gpu, hipDeviceAttributeIntegrated,
                              backend->device) == hipSuccess)
        backend->integrated_gpu = integrated_gpu != 0;
    backend->gpu_memory_initial_free_bytes = backend->gpu_memory_free_bytes;
    backend->gpu_memory_reserve_bytes = backend->gpu_memory_initial_free_bytes -
        percent_of(backend->gpu_memory_initial_free_bytes,
                   ERGO_ROCM_CACHE_BUDGET_PERCENT);
    size_t available_budget = percent_of(backend->gpu_memory_initial_free_bytes,
                                         ERGO_ROCM_CACHE_BUDGET_PERCENT);
    backend->max_cache_bytes = max_cache_bytes < available_budget
        ? max_cache_bytes : available_budget;
    memcpy(backend->config_sha256, config_sha256, 32);
    memcpy(backend->index_sha256, index_sha256, 32);
    return backend;
}

extern "C" void ergo_rocm_backend_destroy(ergo_rocm_backend_t *backend) {
    if (!backend) return;
    if (hipSetDevice(backend->device) != hipSuccess) {
        fprintf(stderr, "[ergo-rocm] cleanup could not select device %d\n", backend->device);
        if (backend->ejwf_mxfp4_mapped_stage_host)
            (void)hipHostFree(backend->ejwf_mxfp4_mapped_stage_host);
        free(backend);
        return;
    }
    if (hipDeviceSynchronize() != hipSuccess)
        fprintf(stderr, "[ergo-rocm] cleanup device synchronization failed\n");
    backend->output_head_persistent_entry = NULL;
    for (size_t i = 0; i < ERGO_ROCM_CACHE_ENTRIES; ++i)
        if (backend->entries[i].valid && backend->entries[i].persistent)
            (void)cache_unmark_persistent(backend, &backend->entries[i]);
    for (size_t i = 0; i < ERGO_ROCM_CACHE_ENTRIES; ++i) {
        cache_entry_t *entry = &backend->entries[i];
        if (entry->valid && cache_remove_entry(backend, entry) != 0)
            fprintf(stderr, "[ergo-rocm] cleanup failed to free cache entry bytes=%zu\n",
                    entry->bytes);
    }
    if (backend->d_linear_input && free_device_bytes(backend,
            backend->d_linear_input, backend->linear_input_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free linear input scratch\n");
    if (backend->d_linear_output && free_device_bytes(backend,
            backend->d_linear_output, backend->linear_output_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free linear output scratch\n");
    if (backend->d_factor_input_bf16 && free_device_bytes(backend,
            backend->d_factor_input_bf16, backend->factor_input_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free EJWF input scratch\n");
    if (backend->d_factor_work && free_device_bytes(backend,
            backend->d_factor_work, backend->factor_work_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free EJWF scratch\n");
    if (backend->d_mxfp4_moe_route_weights)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_route_weights,
            backend->mxfp4_moe_route_weights_capacity);
    if (backend->d_mxfp4_moe_route_outputs)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_route_outputs,
            backend->mxfp4_moe_route_outputs_capacity);
    if (backend->d_mxfp4_moe_routed_output)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_routed_output,
            backend->mxfp4_moe_routed_output_capacity);
    if (backend->d_mxfp4_moe_group_route_indices)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_group_route_indices,
            backend->mxfp4_moe_group_route_indices_capacity);
    if (backend->d_mxfp4_moe_group_norm_scales)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_group_norm_scales,
            backend->mxfp4_moe_group_norm_scales_capacity);
    if (backend->d_mxfp4_moe_group_route_counts)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_group_route_counts,
            backend->mxfp4_moe_group_route_counts_capacity);
    if (backend->d_mxfp4_moe_group_factor_bases)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_group_factor_bases,
            backend->mxfp4_moe_group_factor_bases_capacity);
    if (backend->d_mxfp4_moe_norm_inverse)
        (void)free_device_bytes(backend, backend->d_mxfp4_moe_norm_inverse,
            backend->mxfp4_moe_norm_inverse_capacity);
    if (backend->d_output_head_input && free_device_bytes(backend,
            backend->d_output_head_input, backend->output_head_input_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free output-head input scratch\n");
    if (backend->d_output_head_logits && free_device_bytes(backend,
            backend->d_output_head_logits, backend->output_head_logits_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free output-head logits scratch\n");
    if (backend->d_output_head_results && free_device_bytes(backend,
            backend->d_output_head_results, backend->output_head_results_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free output-head result scratch\n");
    if (backend->d_output_head_targets && free_device_bytes(backend,
            backend->d_output_head_targets, backend->output_head_targets_capacity) != 0)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free output-head target scratch\n");
    if (backend->ejwf_mxfp4_mapped_stage_host &&
        hipHostFree(backend->ejwf_mxfp4_mapped_stage_host) != hipSuccess)
        fprintf(stderr, "[ergo-rocm] cleanup failed to free mapped MXFP4 staging buffer\n");
    free(backend);
}

extern "C" ergo_compute_backend_t ergo_rocm_backend_interface(
    ergo_rocm_backend_t *backend) {
    ergo_compute_backend_t api = {0};
    if (backend) {
        api.user = backend;
        api.bf16_weight_cache_pin = backend_bf16_cache_pin;
        api.bf16_weight_cache_unpin = backend_bf16_cache_unpin;
        api.ejwf_factor_cache_pin = backend_ejwf_cache_pin;
        api.ejwf_factor_cache_unpin = backend_ejwf_cache_unpin;
        api.ejwf_mxfp4_factor_cache_pin = backend_ejwf_mxfp4_cache_pin;
        api.ejwf_mxfp4_factor_cache_unpin = backend_ejwf_mxfp4_cache_unpin;
        api.ejwf_mxfp4_factor_cache_ready = backend_ejwf_mxfp4_cache_ready;
        api.ejwf_mxfp4_factor_cache_stage = backend_ejwf_mxfp4_factor_cache_stage;
        if (backend->integrated_gpu)
            api.ejwf_mxfp4_factor_cache_stage_buffer =
                backend_ejwf_mxfp4_factor_cache_stage_buffer;
        api.ejwf_mxfp4_factor_cache_stage_batch =
            backend_ejwf_mxfp4_factor_cache_stage_batch;
        api.bf16_linear = backend_bf16_linear;
        api.bf16_output_logits = backend_bf16_output_logits;
        api.ejwf_factor_forward = backend_ejwf_factor_forward;
        api.ejwf_mxfp4_factor_forward = backend_ejwf_mxfp4_factor_forward;
        api.ejwf_mxfp4_moe_begin = backend_ejwf_mxfp4_moe_begin;
        api.ejwf_mxfp4_moe_forward_group =
            backend_ejwf_mxfp4_moe_forward_group;
        api.ejwf_mxfp4_moe_finish = backend_ejwf_mxfp4_moe_finish;
        api.ejwf_mxfp4_moe_abort = backend_ejwf_mxfp4_moe_abort;
        api.get_stats = backend_get_stats;
    }
    return api;
}

extern "C" int ergo_rocm_backend_get_stats(
    ergo_rocm_backend_t *backend, ergo_compute_backend_stats_t *out) {
    if (!backend || !out || sample_device_memory(backend) != 0) return -1;
    size_t scratch = backend->linear_input_capacity +
                     backend->linear_output_capacity +
                     backend->factor_input_capacity +
                     backend->factor_work_capacity +
                     backend->mxfp4_moe_route_weights_capacity +
                     backend->mxfp4_moe_route_outputs_capacity +
                     backend->mxfp4_moe_routed_output_capacity +
                     backend->mxfp4_moe_group_route_indices_capacity +
                     backend->mxfp4_moe_group_norm_scales_capacity +
                     backend->mxfp4_moe_group_route_counts_capacity +
                     backend->mxfp4_moe_group_factor_bases_capacity +
                     backend->mxfp4_moe_norm_inverse_capacity +
                     backend->output_head_input_capacity +
                     backend->output_head_logits_capacity +
                     backend->output_head_results_capacity +
                     backend->output_head_targets_capacity;
    *out = (ergo_compute_backend_stats_t){
        .max_bytes = backend->max_cache_bytes,
        .current_bytes = backend->current_cache_bytes,
        .peak_bytes = backend->peak_cache_bytes,
        .entries = backend->cache_entries,
        .max_entries = backend->entry_limit,
        .persistent_cache_bytes = backend->persistent_cache_bytes,
        .persistent_cache_entries = backend->persistent_cache_entries,
        .device_bytes_current = backend->device_bytes_current,
        .device_bytes_peak = backend->device_bytes_peak,
        .scratch_bytes_peak = backend->scratch_bytes_peak,
        .transient_bytes_current = backend->transient_bytes_current,
        .gpu_memory_total_bytes = backend->gpu_memory_total_bytes,
        .gpu_memory_free_bytes = backend->gpu_memory_free_bytes,
        .gpu_memory_initial_free_bytes = backend->gpu_memory_initial_free_bytes,
        .gpu_memory_min_free_bytes = backend->gpu_memory_min_free_bytes,
        .gpu_memory_reserve_bytes = backend->gpu_memory_reserve_bytes,
        .scratch_bytes = scratch,
        .transient_bytes_peak = backend->transient_bytes_peak,
        .transient_uploads = backend->transient_uploads,
        .memory_pressure_evictions = backend->memory_pressure_evictions,
        .device_free_failures = backend->device_free_failures,
        .device_accounting_errors = backend->device_accounting_errors,
        .bf16_hits = backend->bf16_hits,
        .bf16_misses = backend->bf16_misses,
        .bf16_evictions = backend->bf16_evictions,
        .ejwf_hits = backend->ejwf_hits,
        .ejwf_misses = backend->ejwf_misses,
        .ejwf_evictions = backend->ejwf_evictions,
        .ejwf_mxfp4_hits = backend->ejwf_mxfp4_hits,
        .ejwf_mxfp4_misses = backend->ejwf_mxfp4_misses,
        .ejwf_mxfp4_evictions = backend->ejwf_mxfp4_evictions,
        .ejwf_mxfp4_factor_upload_calls =
            backend->ejwf_mxfp4_factor_upload_calls,
        .ejwf_mxfp4_factor_upload_bytes =
            backend->ejwf_mxfp4_factor_upload_bytes,
        .ejwf_mxfp4_decode_launches = backend->ejwf_mxfp4_decode_launches,
        .ejwf_mxfp4_forward_calls = backend->ejwf_mxfp4_forward_calls,
        .ejwf_mxfp4_packed_resident_bytes =
            backend->ejwf_mxfp4_packed_resident_bytes,
        .ejwf_mxfp4_packed_resident_bytes_peak =
            backend->ejwf_mxfp4_packed_resident_bytes_peak,
        .ejwf_mxfp4_packed_copy_launches =
            backend->ejwf_mxfp4_packed_copy_launches,
        .ejwf_mxfp4_packed_copy_wait_ns =
            backend->ejwf_mxfp4_packed_copy_wait_ns,
        .ejwf_mxfp4_packed_copy_wait_calls =
            backend->ejwf_mxfp4_packed_copy_wait_calls,
        .ejwf_mxfp4_packed_projection_launches =
            backend->ejwf_mxfp4_packed_projection_launches,
        .ejwf_mxfp4_mapped_host_stage_capacity_bytes =
            backend->ejwf_mxfp4_mapped_host_stage_capacity_bytes,
        .ejwf_mxfp4_mapped_host_stage_batches =
            backend->ejwf_mxfp4_mapped_host_stage_batches,
        .ejwf_mxfp4_mapped_host_stage_experts =
            backend->ejwf_mxfp4_mapped_host_stage_experts,
        .ejwf_mxfp4_mapped_host_stage_bytes =
            backend->ejwf_mxfp4_mapped_host_stage_bytes,
        .ejwf_mxfp4_mapped_host_stage_alloc_ns =
            backend->ejwf_mxfp4_mapped_host_stage_alloc_ns,
        .ejwf_mxfp4_mapped_host_stage_fallback_batches =
            backend->ejwf_mxfp4_mapped_host_stage_fallback_batches,
        .ejwf_mxfp4_packed_h2d_ns = backend->ejwf_mxfp4_packed_h2d_ns,
        .ejwf_mxfp4_packed_h2d_calls = backend->ejwf_mxfp4_packed_h2d_calls,
        .ejwf_mxfp4_packed_h2d_bytes = backend->ejwf_mxfp4_packed_h2d_bytes,
        .ejwf_mxfp4_decode_wait_ns = backend->ejwf_mxfp4_decode_wait_ns,
        .ejwf_mxfp4_decode_wait_calls = backend->ejwf_mxfp4_decode_wait_calls,
        .ejwf_mxfp4_forward_input_copy_ns =
            backend->ejwf_mxfp4_forward_input_copy_ns,
        .ejwf_mxfp4_forward_input_copy_calls =
            backend->ejwf_mxfp4_forward_input_copy_calls,
        .ejwf_mxfp4_forward_input_copy_bytes =
            backend->ejwf_mxfp4_forward_input_copy_bytes,
        .ejwf_mxfp4_forward_kernel_wait_ns =
            backend->ejwf_mxfp4_forward_kernel_wait_ns,
        .ejwf_mxfp4_forward_kernel_wait_calls =
            backend->ejwf_mxfp4_forward_kernel_wait_calls,
        .ejwf_mxfp4_forward_output_copy_ns =
            backend->ejwf_mxfp4_forward_output_copy_ns,
        .ejwf_mxfp4_forward_output_copy_calls =
            backend->ejwf_mxfp4_forward_output_copy_calls,
        .ejwf_mxfp4_forward_output_copy_bytes =
            backend->ejwf_mxfp4_forward_output_copy_bytes,
        .ejwf_mxfp4_moe_begin_calls = backend->ejwf_mxfp4_moe_begin_calls,
        .ejwf_mxfp4_moe_input_upload_bytes =
            backend->ejwf_mxfp4_moe_input_upload_bytes,
        .ejwf_mxfp4_moe_group_calls = backend->ejwf_mxfp4_moe_group_calls,
        .ejwf_mxfp4_moe_group_experts = backend->ejwf_mxfp4_moe_group_experts,
        .ejwf_mxfp4_moe_group_wait_ns =
            backend->ejwf_mxfp4_moe_group_wait_ns,
        .ejwf_mxfp4_moe_group_wait_calls =
            backend->ejwf_mxfp4_moe_group_wait_calls,
        .ejwf_mxfp4_moe_sync_fallback_experts =
            backend->ejwf_mxfp4_moe_sync_fallback_experts,
        .ejwf_mxfp4_moe_finish_calls = backend->ejwf_mxfp4_moe_finish_calls,
        .ejwf_mxfp4_moe_route_reduce_ns =
            backend->ejwf_mxfp4_moe_route_reduce_ns,
        .ejwf_mxfp4_moe_output_copy_ns =
            backend->ejwf_mxfp4_moe_output_copy_ns,
        .ejwf_mxfp4_moe_output_copy_calls =
            backend->ejwf_mxfp4_moe_output_copy_calls,
        .ejwf_mxfp4_moe_output_copy_bytes =
            backend->ejwf_mxfp4_moe_output_copy_bytes,
        .ejwf_mxfp4_moe_scratch_capacity_bytes =
            backend->mxfp4_moe_route_weights_capacity +
            backend->mxfp4_moe_route_outputs_capacity +
            backend->mxfp4_moe_routed_output_capacity +
            backend->mxfp4_moe_group_route_indices_capacity +
            backend->mxfp4_moe_group_norm_scales_capacity +
            backend->mxfp4_moe_norm_inverse_capacity,
        .ejwf_factor_upload_calls = backend->ejwf_factor_upload_calls,
        .ejwf_factor_upload_bytes = backend->ejwf_factor_upload_bytes,
        .ejwf_input_upload_bytes = backend->ejwf_input_upload_bytes,
        .output_head_cache_hits = backend->output_head_cache_hits,
        .output_head_uploads = backend->output_head_uploads,
        .output_head_upload_bytes = backend->output_head_upload_bytes,
        .bf16_linear_calls = backend->bf16_linear_calls,
        .bf16_kernel_launches = backend->bf16_kernel_launches,
        .bf16_input_upload_bytes = backend->bf16_input_upload_bytes,
        .bf16_output_download_bytes = backend->bf16_output_download_bytes,
        .bf16_weight_upload_calls = backend->bf16_weight_upload_calls,
        .bf16_weight_upload_bytes = backend->bf16_weight_upload_bytes,
        .ejwf_forward_calls = backend->ejwf_forward_calls,
        .ejwf_kernel_launches = backend->ejwf_kernel_launches,
        .output_head_gemm_launches = backend->output_head_gemm_launches,
        .output_head_reduce_launches = backend->output_head_reduce_launches,
        .output_head_input_upload_bytes = backend->output_head_input_upload_bytes,
        .output_head_result_download_bytes = backend->output_head_result_download_bytes,
    };
    memcpy(out->ejwf_mxfp4_reuse_distance_log2,
           backend->ejwf_mxfp4_reuse_distance_log2,
           sizeof(out->ejwf_mxfp4_reuse_distance_log2));
    return 0;
}
