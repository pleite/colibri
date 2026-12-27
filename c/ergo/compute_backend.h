#ifndef ERGO_COMPUTE_BACKEND_H
#define ERGO_COMPUTE_BACKEND_H

#include <stddef.h>
#include <stdint.h>
#include "formats/ejwf_v1.h"
#include "formats/ejwf_mxfp4_v1.h"

/* Optional synchronous kernel vtable. The caller owns its context; weight keys
 * identify immutable tensors within the bound model/checkpoint scope. */
#ifdef __cplusplus
extern "C" {
#endif

enum {
    ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR = 0,
    ERGO_COMPUTE_WEIGHT_INPUT_MAJOR = 1
};

enum { ERGO_MXFP4_REUSE_DISTANCE_BUCKETS = 16 };
enum {
    ERGO_EJWF_MXFP4_STAGE_BATCH_MAX = 8,
    ERGO_EJWF_MXFP4_MOE_ROWS_MAX = 64,
    ERGO_EJWF_MXFP4_MOE_TOP_K_MAX = 8,
};

typedef enum {
    ERGO_MXFP4_STAGE_NOT_STAGED = 0,
    ERGO_MXFP4_STAGE_STAGED = 1,
    ERGO_MXFP4_STAGE_CACHE_HIT = 2,
    /* Cache-key/pin/admission boundary; not a specific OOM diagnosis. */
    ERGO_MXFP4_STAGE_FAILED_CACHE = 3,
    ERGO_MXFP4_STAGE_FAILED_DEVICE = 4,
    ERGO_MXFP4_STAGE_FAILED_INVALID = 5
} ergo_mxfp4_stage_result_t;

typedef enum {
    ERGO_COMPUTE_TENSOR_ATTN_QKV = 1,
    ERGO_COMPUTE_TENSOR_ATTN_OUT = 2,
    ERGO_COMPUTE_TENSOR_DENSE_UP = 3,
    ERGO_COMPUTE_TENSOR_DENSE_DOWN = 4,
    ERGO_COMPUTE_TENSOR_EXPERT_UP = 5,
    ERGO_COMPUTE_TENSOR_EXPERT_DOWN = 6,
    ERGO_COMPUTE_TENSOR_SHARED_UP = 7,
    ERGO_COMPUTE_TENSOR_SHARED_DOWN = 8,
    ERGO_COMPUTE_TENSOR_OUTPUT_HEAD = 9
} ergo_compute_tensor_id_t;

typedef struct {
    int layer_id;
    int32_t expert_id; /* -1 for a non-routed tensor */
    ergo_compute_tensor_id_t tensor_id;
} ergo_compute_weight_key_t;

typedef struct {
    size_t max_bytes;
    size_t current_bytes;
    size_t peak_bytes;
    size_t entries;
    size_t max_entries;
    size_t persistent_cache_bytes;
    size_t persistent_cache_entries;
    size_t device_bytes_current;
    size_t device_bytes_peak;
    size_t scratch_bytes_peak;
    size_t transient_bytes_current;
    size_t gpu_memory_total_bytes;
    size_t gpu_memory_free_bytes;
    size_t gpu_memory_initial_free_bytes;
    size_t gpu_memory_min_free_bytes;
    size_t gpu_memory_reserve_bytes;
    size_t scratch_bytes;
    size_t transient_bytes_peak;
    uint64_t transient_uploads;
    uint64_t memory_pressure_evictions;
    uint64_t device_free_failures;
    uint64_t device_accounting_errors;
    uint64_t bf16_hits;
    uint64_t bf16_misses;
    uint64_t bf16_evictions;
    uint64_t ejwf_hits;
    uint64_t ejwf_misses;
    uint64_t ejwf_evictions;
    uint64_t ejwf_mxfp4_hits;
    uint64_t ejwf_mxfp4_misses;
    uint64_t ejwf_mxfp4_evictions;
    uint64_t ejwf_mxfp4_factor_upload_calls;
    uint64_t ejwf_mxfp4_factor_upload_bytes;
    uint64_t ejwf_mxfp4_decode_launches;
    uint64_t ejwf_mxfp4_forward_calls;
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
    uint64_t ejwf_mxfp4_packed_h2d_ns;
    uint64_t ejwf_mxfp4_packed_h2d_calls;
    uint64_t ejwf_mxfp4_packed_h2d_bytes;
    uint64_t ejwf_mxfp4_decode_wait_ns;
    uint64_t ejwf_mxfp4_decode_wait_calls;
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
    size_t ejwf_mxfp4_moe_scratch_capacity_bytes;
    uint64_t ejwf_mxfp4_reuse_distance_log2[ERGO_MXFP4_REUSE_DISTANCE_BUCKETS];
    uint64_t ejwf_factor_upload_calls;
    uint64_t ejwf_factor_upload_bytes;
    uint64_t ejwf_input_upload_bytes;
    uint64_t output_head_cache_hits;
    uint64_t output_head_uploads;
    uint64_t output_head_upload_bytes;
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
} ergo_compute_backend_stats_t;

typedef int (*ergo_output_weight_chunk_reader_t)(
    void *reader_user, size_t first_vocab, size_t chunk_rows,
    uint16_t *weights_bf16, size_t capacity_elements);

typedef struct {
    const ergo_ejwf_mxfp4_view_t *view;
    const float *norm_scale_f32;
    const uint32_t *route_indices; /* linear [row, top_k] indices */
    size_t route_count;             /* at most the layer row count */
} ergo_ejwf_mxfp4_moe_expert_t;

typedef struct {
    void *user;
    int (*bf16_weight_cache_pin)(void *user,
                       const ergo_compute_weight_key_t *key,
                       size_t input_width, size_t output_width,
                       int weight_layout);
    int (*bf16_weight_cache_unpin)(void *user,
                       const ergo_compute_weight_key_t *key,
                       size_t input_width, size_t output_width,
                       int weight_layout);
    int (*ejwf_factor_cache_pin)(void *user, const ergo_ejwf_header_t *header);
    int (*ejwf_factor_cache_unpin)(void *user, const ergo_ejwf_header_t *header);
    int (*ejwf_mxfp4_factor_cache_pin)(
        void *user, const ergo_ejwf_mxfp4_header_t *header);
    int (*ejwf_mxfp4_factor_cache_unpin)(
        void *user, const ergo_ejwf_mxfp4_header_t *header);
    /* Side-effect-free ready check. Unlike pin, this must not touch LRU/LFU
     * state, access sequences, or cache metrics. */
    int (*ejwf_mxfp4_factor_cache_ready)(
        void *user, const ergo_ejwf_mxfp4_header_t *header);
    /* Decode a packed expert into the bounded cache and keep it pinned until
     * the caller releases it with ejwf_mxfp4_factor_cache_unpin. */
    int (*ejwf_mxfp4_factor_cache_stage)(
        void *user, const ergo_ejwf_mxfp4_view_t *view);
    /* Reserve a bounded mapped-host payload region for the next synchronous
     * stage batch. On mapped backends the pointer-table prefix is reserved;
     * returned payload bytes remain valid until stage_batch returns. */
    int (*ejwf_mxfp4_factor_cache_stage_buffer)(
        void *user, size_t payload_bytes, uint8_t **host_payloads);
    /* One bounded microbatch of unique, same-shape views. Each result reports
     * staged, cache hit, or a per-entry failure; successful factors stay pinned.
     * Returns 0 for per-entry outcomes and -1 only before any entry is changed. */
    int (*ejwf_mxfp4_factor_cache_stage_batch)(
        void *user, const ergo_ejwf_mxfp4_view_t *views, size_t count,
        ergo_mxfp4_stage_result_t *results);
    int (*bf16_linear)(void *user, const ergo_compute_weight_key_t *key,
                       const uint16_t *input_bf16, size_t rows,
                       size_t input_width, const uint16_t *weights_bf16,
                       size_t output_width, int weight_layout,
                       uint16_t *output_bf16);
    int (*bf16_output_logits)(
        void *user, const ergo_compute_weight_key_t *key,
        const float *normalized_input_f32, size_t rows, size_t hidden_size,
        size_t vocab_size, ergo_output_weight_chunk_reader_t read_weights,
        void *reader_user, const int64_t *target_ids,
        uint32_t *top1_ids, float *top1_logits, float *target_logits,
        float *logsumexp, uint8_t *target_valid);
    int (*ejwf_factor_forward)(void *user, const ergo_ejwf_view_t *view,
                               const uint16_t *inputs_bf16, size_t rows,
                               float *outputs, size_t output_capacity);
    int (*ejwf_mxfp4_factor_forward)(
        void *user, const ergo_ejwf_mxfp4_view_t *view,
        const uint16_t *inputs_bf16, size_t rows,
        float *outputs, size_t output_capacity);
    /* Optional resident MoE transaction. begin returns 1 only when no device
     * work/state was started and the caller may use the synchronous path. */
    int (*ejwf_mxfp4_moe_begin)(
        void *user, const uint16_t *normalized_inputs_bf16,
        size_t rows, size_t hidden, size_t top_k, float rms_norm_eps,
        const float *bf16_rounded_route_weights);
    /* One bounded group (<= ERGO_EJWF_MXFP4_STAGE_BATCH_MAX). A return error
     * must drain queued work before returning. */
    int (*ejwf_mxfp4_moe_forward_group)(
        void *user, const ergo_ejwf_mxfp4_moe_expert_t *experts,
        size_t expert_count);
    /* Finish the ordered slot accumulation and return BF16 routed branch. The
     * per-route output buffer is optional and used only for trace capture. */
    int (*ejwf_mxfp4_moe_finish)(
        void *user, uint16_t *routed_output_bf16, size_t output_capacity,
        uint16_t *route_outputs_bf16, size_t route_output_capacity);
    /* Synchronize before releasing any backend scratch or cache pins. */
    int (*ejwf_mxfp4_moe_abort)(void *user);
    int (*get_stats)(void *user, ergo_compute_backend_stats_t *out);
} ergo_compute_backend_t;

#ifdef __cplusplus
}
#endif
#endif
