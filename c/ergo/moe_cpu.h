#ifndef ERGO_MOE_CPU_H
#define ERGO_MOE_CPU_H

#include <stddef.h>
#include <stdint.h>
#include "compute_backend.h"
#include "formats/ejwf_v1.h"
#include "formats/ejwf_mxfp4_v1.h"

#define ERGO_MOE_MAX_ROWS ERGO_EJWF_MXFP4_MOE_ROWS_MAX

typedef struct {
    size_t hidden;
    size_t intermediate;
    size_t shared_intermediate;
    size_t experts;
    size_t top_k;
    float rms_norm_eps;
    float routed_scaling_factor;
} ergo_moe_shape_t;

typedef struct {
    uint64_t scratch_alloc_ns;
    uint64_t preprocess_router_ns;
    uint64_t prefetch_ns;
    uint64_t stage_ns;
    uint64_t active_expert_gather_ns;
    uint64_t expert_load_ns;
    uint64_t expert_forward_ns;
    uint64_t expert_scatter_ns;
    uint64_t shared_forward_ns;
    uint64_t routed_mix_post_norm_ns;
    uint64_t cleanup_ns;
    uint64_t total_ns;
    uint64_t provider_read_ahead_ns;
    uint64_t provider_read_ahead_forward_group_overlap_ns;
} ergo_moe_timing_t;

typedef struct {
    int layer_id;
    const float *pre_ffn_norm_scale_f32;       /* [hidden] */
    const uint16_t *router_gate_bf16;          /* [hidden, experts] */
    size_t router_gate_elements;
    const float *router_bias_f32;              /* [experts], selection only */
    size_t router_bias_elements;
    const uint16_t *shared_up_bf16;            /* [hidden, shared_intermediate] */
    size_t shared_up_elements;
    uint8_t shared_up_device_cached;
    const uint16_t *shared_down_bf16;          /* [shared_intermediate, hidden] */
    size_t shared_down_elements;
    uint8_t shared_down_device_cached;
    const float *shared_norm_scale_f32;        /* [hidden] */
    size_t shared_norm_elements;
    const float *post_ffn_norm_scale_f32;      /* [hidden] */
    const float *post_ffn_residual_scale_f32;  /* [hidden] */
    uint8_t small_weights_validated;
    /* Set only when a validated package supplies every expert in this layer
     * as MXFP4; enables the optional resident MoE transaction. */
    uint8_t ejwf_mxfp4_complete_layer;
    /* Advice is issued for selected experts before staging begins. */
    int (*prefetch_expert)(void *user, int layer_id, uint32_t expert_id);
    /* Returns 1 when the selected expert is staged and pinned. */
    int (*stage_expert)(void *user, int layer_id, uint32_t expert_id);
    /* Optional bounded batch variant; staged[i]=1 only for pinned successes.
     * A nonzero return must retain no pins for this batch. */
    int (*stage_experts)(void *user, int layer_id, const uint32_t *expert_ids,
                         size_t count,
                         const ergo_ejwf_mxfp4_view_t *prefetched_views,
                         const uint8_t *prefetched_valid, uint8_t *staged);
    /* Optional read-only-provider lookahead. prepare/start/join/drain and
     * metrics callbacks are called by the owner; the worker only performs
     * raw reads into the owner-reserved mapped staging slot. */
    int (*prepare_read_ahead)(void *user, int layer_id,
                              const uint32_t *expert_ids, size_t count,
                              size_t *payload_stride);
    int (*start_read_ahead)(void *user, int layer_id,
                            const uint32_t *expert_ids, size_t count,
                            uint8_t *payload_slot, size_t payload_stride);
    int (*join_read_ahead)(void *user, int layer_id,
                           ergo_ejwf_mxfp4_view_t *views, uint8_t *valid,
                           size_t count, uint64_t *worker_start_ns,
                           uint64_t *worker_end_ns, uint64_t *bytes_read);
    void (*drain_read_ahead)(void *user, int layer_id);
    void (*record_read_ahead)(void *user, int layer_id, uint64_t worker_ns,
                              uint64_t overlap_ns, uint64_t bytes_read,
                              size_t successful_reads);
    void (*release_staged_expert)(void *user, int layer_id,
                                  uint32_t expert_id);
    void (*record_stage_batch)(void *user, int layer_id,
                              size_t selected_experts,
                              size_t staged_experts,
                              size_t on_demand_experts,
                              int rolled_back);
    void (*record_route_selections)(void *user, int layer_id,
                                    const uint32_t *per_expert_counts,
                                    size_t expert_count);
} ergo_moe_layer_weights_t;

typedef enum {
    ERGO_MOE_EXPERT_BF16 = 0,
    ERGO_MOE_EXPERT_EJWF = 1,
    ERGO_MOE_EXPERT_EJWF_MXFP4 = 2
} ergo_moe_expert_format_t;

typedef struct {
    uint32_t expert_id;
    ergo_moe_expert_format_t format;
    const uint16_t *up_bf16;       /* [hidden, intermediate], BF16 source only */
    size_t up_elements;
    const uint16_t *down_bf16;     /* [intermediate, hidden], BF16 source only */
    size_t down_elements;
    const float *norm_scale_f32;   /* [hidden], retained from base checkpoint */
    size_t norm_elements;
    ergo_ejwf_view_t ejwf;         /* candidate factors, valid while loaded */
    void *ejwf_file_data;          /* malloc-owned backing buffer for ejwf view */
    ergo_ejwf_mxfp4_view_t ejwf_mxfp4;
    void *ejwf_mxfp4_file_data;     /* malloc-owned packed MXFP4 expert payload */
    uint8_t up_device_cached;
    uint8_t down_device_cached;
    uint8_t ejwf_device_cached;
    uint8_t ejwf_mxfp4_device_cached;
    uint8_t norm_scale_cached;
} ergo_moe_expert_weights_t;

typedef int (*ergo_moe_load_expert_fn)(void *user, int layer_id,
                                       uint32_t expert_id,
                                       ergo_moe_expert_weights_t *out);
typedef void (*ergo_moe_release_expert_fn)(void *user,
                                           ergo_moe_expert_weights_t *weights);

typedef struct {
    uint32_t *expert_ids;          /* optional [rows, top_k] */
    size_t expert_ids_capacity;
    float *route_weights_f32;      /* optional [rows, top_k], BF16-rounded */
    size_t route_weights_capacity;
    float *pre_ffn_residual_f32;   /* optional [rows, hidden] */
    size_t pre_ffn_residual_capacity;
    uint16_t *normalized_input_bf16; /* optional [rows, hidden] */
    size_t normalized_input_capacity;
    uint16_t *expert_outputs_bf16; /* optional [rows, top_k, hidden], post expert norm */
    size_t expert_outputs_capacity;
    uint16_t *routed_branch_bf16;  /* optional [rows, hidden], weighted route sum */
    size_t routed_branch_capacity;
    uint16_t *shared_branch_bf16;  /* optional [rows, hidden], normalized shared branch */
    size_t shared_branch_capacity;
    uint16_t *branch_bf16;         /* optional [rows, hidden], routed + shared */
    size_t branch_capacity;
    float *post_ffn_normalized_f32; /* optional [rows, hidden], before residual gate */
    size_t post_ffn_normalized_capacity;
    ergo_moe_timing_t timing;       /* host wall spans; nested GPU calls stay inclusive */
} ergo_moe_trace_t;

/* Sparse Ergo MLP block from the F32 post-attention residual through pre-FFN
 * RMSNorm/BF16 branch execution to the F32 post-FFN residual-gated output.
 * Uses one loaded expert at a time; rows are capped at 64 for bounded scratch.
 * The route trace and branch output are optional, but capacities are checked.
 * Route IDs use deterministic descending selection-score order (expert ID
 * breaks ties); weights remain the corresponding uncorrected sigmoid scores. */
int ergo_moe_forward(const ergo_moe_shape_t *shape,
                     const ergo_moe_layer_weights_t *layer,
                     const float *residual_f32, size_t rows,
                     ergo_moe_load_expert_fn load_expert,
                     ergo_moe_release_expert_fn release_expert,
                     void *provider_user,
                     float *output_f32, size_t output_capacity,
                     ergo_moe_trace_t *trace);
int ergo_moe_forward_with_backend(
    const ergo_moe_shape_t *shape, const ergo_moe_layer_weights_t *layer,
    const float *residual_f32, size_t rows, ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *trace,
    const ergo_compute_backend_t *backend);

/* Diagnostic-only replay with caller-supplied router IDs/weights. The arrays
 * are [rows, top_k], must be valid top-k selections, and are not recalculated. */
int ergo_moe_forward_forced_routes(const ergo_moe_shape_t *shape,
                                   const ergo_moe_layer_weights_t *layer,
                                   const float *residual_f32, size_t rows,
                                   const uint32_t *forced_expert_ids,
                                   size_t expert_ids_capacity,
                                   const float *forced_route_weights_f32,
                                   size_t route_weights_capacity,
                                   ergo_moe_load_expert_fn load_expert,
                                   ergo_moe_release_expert_fn release_expert,
                                   void *provider_user,
                                   float *output_f32, size_t output_capacity,
                                   ergo_moe_trace_t *trace);
int ergo_moe_forward_forced_routes_with_backend(
    const ergo_moe_shape_t *shape, const ergo_moe_layer_weights_t *layer,
    const float *residual_f32, size_t rows,
    const uint32_t *forced_expert_ids, size_t expert_ids_capacity,
    const float *forced_route_weights_f32, size_t route_weights_capacity,
    ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *trace,
    const ergo_compute_backend_t *backend);

#endif
