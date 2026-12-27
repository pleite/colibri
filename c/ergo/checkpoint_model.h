#ifndef ERGO_CHECKPOINT_MODEL_H
#define ERGO_CHECKPOINT_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "../ergo_catalog.h"
#include "model_cpu.h"
#include "weight_provider.h"

typedef struct {
    uint8_t ready;
    float *attention_norm;
    float *q_norm;
    float *k_norm;
    float *post_attention_norm;
    float *attention_gate;
    float *dense_pre_norm;
    float *dense_post_norm;
    float *dense_gate;
    uint16_t *router_gate;
    float *router_bias;
    float *moe_pre_norm;
    float *shared_norm;
    float *moe_post_norm;
    float *moe_gate;
} ergo_checkpoint_host_layer_cache_t;

typedef struct {
    ergo_catalog_t catalog;
    ergo_weight_provider_t weight_provider;
    const ergo_compute_backend_t *compute_backend;
    char *snapshot_dir;
    char *overlay_dir;
    ergo_weight_source_t expert_source;
    size_t layers;
    size_t max_context;
    size_t output_chunk_rows;
    float *final_norm_f32;
    st_tensor embeddings_meta;
    st_tensor output_meta;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    uint64_t source_bytes_read;
    uint64_t bf16_weight_slice_reads;
    uint64_t bf16_weight_slice_bytes;
    uint64_t bf16_weight_cache_skips;
    uint64_t static_weight_source_reads;
    uint64_t static_weight_cache_hits;
    uint64_t static_weight_source_bytes;
    uint64_t static_weight_logical_bytes_skipped;
    uint64_t layer_static_weight_source_reads[64];
    uint64_t layer_static_weight_cache_hits[64];
    uint64_t layer_static_weight_source_bytes[64];
    uint64_t layer_static_weight_logical_bytes_skipped[64];
    uint64_t ejwf_payload_reads;
    uint64_t ejwf_payload_cache_skips;
    uint64_t ejwf_mxfp4_payload_reads;
    uint64_t ejwf_mxfp4_payload_cache_skips;
    uint64_t expert_load_calls;
    uint64_t expert_load_wall_ns;
    uint64_t output_bytes_read;
    uint64_t output_passes;
    uint64_t output_head_wall_ns;
    uint64_t output_weight_read_ns;
    uint64_t output_head_cache_hits;
    uint64_t output_head_weight_uploads;
    ergo_checkpoint_host_layer_cache_t host_layers[64];
    uint64_t host_layer_cache_bytes;
    float *expert_norm_cache[64][256];
    uint64_t expert_norm_cache_hits;
    uint64_t expert_norm_cache_misses;
    uint64_t expert_norm_cache_bytes;
    uint64_t layer_expert_dispatches[64];
    uint64_t layer_expert_route_selections[64][256];
    uint64_t layer_route_selections_total[64];
    uint64_t layer_mxfp4_payload_reads[64];
    uint64_t layer_mxfp4_cache_skips[64];
    uint64_t layer_norm_cache_hits[64];
    uint64_t layer_norm_cache_misses[64];
    uint64_t prefetch_advice_calls;
    uint64_t prefetch_advised_bytes;
    uint64_t prefetch_advice_wall_ns;
    uint64_t prefetch_cache_skips;
    uint64_t prefetch_failures;
    uint64_t prefetch_advice_header_failures;
    uint64_t prefetch_advice_cache_check_failures;
    uint64_t prefetch_advice_unpin_failures;
    uint64_t prefetch_advice_willneed_failures;
    uint64_t prefetch_stage_attempts;
    uint64_t prefetch_stage_calls;
    uint64_t prefetch_stage_cache_hits;
    uint64_t prefetch_stage_bytes;
    uint64_t prefetch_stage_provider_read_ns;
    uint64_t prefetch_stage_backend_wall_ns;
    uint64_t prefetch_stage_failures;
    uint64_t prefetch_stage_unavailable;
    uint64_t prefetch_stage_fail_metadata;
    uint64_t prefetch_stage_fail_norm;
    uint64_t prefetch_stage_fail_cache_pin;
    uint64_t prefetch_stage_fail_source_read;
    uint64_t prefetch_stage_fail_gpu;
    uint64_t prefetch_stage_unpin_failures;
    uint64_t prefetch_stage_batches;
    uint64_t prefetch_stage_partial_batches;
    uint64_t prefetch_stage_batches_with_fallback;
    uint64_t prefetch_stage_selected_experts;
    uint64_t prefetch_stage_retained_experts;
    uint64_t prefetch_stage_fallback_experts;
    uint64_t prefetch_stage_batch_rollbacks;
    uint64_t prefetch_stage_max_selected_experts;
    uint64_t prefetch_stage_max_retained_experts;
    uint64_t prefetch_stage_max_selected_factor_bytes;
    uint64_t prefetch_stage_max_retained_factor_bytes;
    /* Worker wall and forward-group overlap are elapsed intervals; provider
     * read span sum is the sum of individual raw-read call durations. */
    uint64_t provider_read_ahead_batches;
    uint64_t provider_read_ahead_bytes_read;
    uint64_t provider_read_ahead_worker_wall_ns;
    uint64_t provider_read_ahead_forward_group_overlap_ns;
    uint64_t provider_read_ahead_provider_read_span_sum_ns;
    uint64_t provider_read_ahead_successful_reads;
    uint64_t provider_read_ahead_failed_reads;
    uint64_t layer_prefetch_advice_calls[64];
    uint64_t layer_prefetch_stage_attempts[64];
    uint64_t layer_prefetch_stage_calls[64];
    uint64_t layer_prefetch_stage_bytes[64];
    uint32_t *last_argmax;
    float *last_top1_logit;
    float *last_target_logit;
    float *last_logsumexp;
    uint8_t *last_target_valid;
} ergo_checkpoint_model_t;

#ifdef ERGO_CHECKPOINT_MODEL_TEST_HOOKS
void ergo_checkpoint_model_test_round_lm_head_input(float *values, size_t count);
int ergo_checkpoint_model_test_load_expert(ergo_checkpoint_model_t *checkpoint,
                                            int layer_id, uint32_t expert_id,
                                            ergo_moe_expert_weights_t *out);
void ergo_checkpoint_model_test_release_expert(
    ergo_checkpoint_model_t *checkpoint, int layer_id,
    ergo_moe_expert_weights_t *weights);
#endif

/* Loads verified checkpoint metadata and small final-norm state only. Model
 * projection tensors remain streamed per layer/active expert. */
int ergo_checkpoint_model_open(ergo_checkpoint_model_t *checkpoint,
                               const char *snapshot_dir,
                               size_t layers,
                               size_t max_context,
                               size_t output_chunk_rows);
int ergo_checkpoint_model_open_source(ergo_checkpoint_model_t *checkpoint,
                                      const char *snapshot_dir,
                                      const char *overlay_dir,
                                      ergo_weight_source_t expert_source,
                                      size_t layers,
                                      size_t max_context,
                                      size_t output_chunk_rows);
void ergo_checkpoint_model_close(ergo_checkpoint_model_t *checkpoint);
void ergo_checkpoint_model_set_compute_backend(
    ergo_checkpoint_model_t *checkpoint,
    const ergo_compute_backend_t *backend);
void ergo_checkpoint_model_make_config(const ergo_checkpoint_model_t *checkpoint,
                                       size_t chunk_rows,
                                       ergo_model_cpu_config_t *config);
ergo_model_cpu_callbacks_t ergo_checkpoint_model_callbacks(void);

#endif
