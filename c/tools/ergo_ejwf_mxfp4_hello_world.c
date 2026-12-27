#define _XOPEN_SOURCE 700
#define _POSIX_C_SOURCE 200809L
#include "ergo/checkpoint_model.h"
#include "ergo/rocm_linear.h"
#include "ergo/sha256.h"
#include "ergo_progress_status.h"
#include "ergo_token_fixture.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define LAYERS 64u
#define GREEDY_CAP 128u
#define OUTPUT_CHUNK_ROWS 2u
#ifndef ERGO_PREFILL_CHUNK_ROWS
#define ERGO_PREFILL_CHUNK_ROWS ERGO_TOKEN_FIXTURE_PROMPT_COUNT
#endif
#define MAX_CONTEXT (ERGO_TOKEN_FIXTURE_PROMPT_COUNT + GREEDY_CAP + 1u)
#define EXPECTED_CONFIG_SHA256 "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b"
#define EXPECTED_SOURCE_INDEX_SHA256 "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e"

typedef struct {
    ergo_progress_status_t *status;
    uint64_t token_layer_steps;
    uint64_t prefill_end_ns;
    uint64_t layers_seen_mask;
    uint64_t max_position;
    uint64_t moe_timing_total_samples;
    uint64_t moe_timing_prefill_samples;
    uint64_t moe_timing_greedy_samples;
    ergo_moe_timing_t moe_timing_total;
    ergo_moe_timing_t moe_timing_prefill;
    ergo_moe_timing_t moe_timing_greedy;
} progress_state_t;

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void add_moe_timing(ergo_moe_timing_t *dst,
                           const ergo_moe_timing_t *src) {
    dst->scratch_alloc_ns += src->scratch_alloc_ns;
    dst->preprocess_router_ns += src->preprocess_router_ns;
    dst->prefetch_ns += src->prefetch_ns;
    dst->stage_ns += src->stage_ns;
    dst->active_expert_gather_ns += src->active_expert_gather_ns;
    dst->expert_load_ns += src->expert_load_ns;
    dst->expert_forward_ns += src->expert_forward_ns;
    dst->expert_scatter_ns += src->expert_scatter_ns;
    dst->shared_forward_ns += src->shared_forward_ns;
    dst->routed_mix_post_norm_ns += src->routed_mix_post_norm_ns;
    dst->cleanup_ns += src->cleanup_ns;
    dst->total_ns += src->total_ns;
}

static int format_moe_timing_json(const ergo_moe_timing_t *timing,
                                  uint64_t samples, char *buffer,
                                  size_t capacity) {
    int n = snprintf(buffer, capacity,
        "{\"samples\":%llu,\"total_ms\":%.3f,\"scratch_alloc_ms\":%.3f,"
        "\"preprocess_router_ms\":%.3f,\"prefetch_ms\":%.3f,"
        "\"stage_ms\":%.3f,\"active_expert_gather_ms\":%.3f,"
        "\"expert_load_ms\":%.3f,\"expert_forward_wall_ms\":%.3f,"
        "\"expert_scatter_ms\":%.3f,\"shared_forward_wall_ms\":%.3f,"
        "\"routed_mix_post_norm_ms\":%.3f,\"cleanup_ms\":%.3f}",
        (unsigned long long)samples, (double)timing->total_ns / 1e6,
        (double)timing->scratch_alloc_ns / 1e6,
        (double)timing->preprocess_router_ns / 1e6,
        (double)timing->prefetch_ns / 1e6,
        (double)timing->stage_ns / 1e6,
        (double)timing->active_expert_gather_ns / 1e6,
        (double)timing->expert_load_ns / 1e6,
        (double)timing->expert_forward_ns / 1e6,
        (double)timing->expert_scatter_ns / 1e6,
        (double)timing->shared_forward_ns / 1e6,
        (double)timing->routed_mix_post_norm_ns / 1e6,
        (double)timing->cleanup_ns / 1e6);
    return n >= 0 && (size_t)n < capacity;
}

static int verbose_progress_enabled(void) {
    const char *value = getenv("ERGO_VERBOSE_PROGRESS");
    return value && value[0] && strcmp(value, "0") != 0;
}

static int fresh_path(const char *path) {
    struct stat st;
    return path && path[0] && lstat(path, &st) != 0 && errno == ENOENT;
}

static void hash_ids(const uint32_t *ids, size_t count, char hex[65]) {
    ergo_sha256_ctx ctx;
    uint8_t digest[32];
    ergo_sha256_init(&ctx);
    for (size_t i = 0; i < count; ++i) {
        uint32_t id = ids[i];
        uint8_t le[4] = {(uint8_t)id, (uint8_t)(id >> 8),
                         (uint8_t)(id >> 16), (uint8_t)(id >> 24)};
        ergo_sha256_update(&ctx, le, sizeof(le));
    }
    ergo_sha256_final(&ctx, digest);
    ergo_sha256_hex(digest, hex);
}

static int verify_generation_config(const char *package_dir) {
    char path[4096], hex[65];
    uint8_t digest[32];
    int n = snprintf(path, sizeof(path), "%s/generation_config.json", package_dir);
    if (n < 0 || (size_t)n >= sizeof(path) ||
        ergo_sha256_file(path, digest) != 0) return 0;
    ergo_sha256_hex(digest, hex);
    return strcmp(hex, ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256) == 0;
}

static int verify_prompt_fixture(void) {
    char prompt_hex[65];
    hash_ids(ergo_token_fixture_prompt,
             ERGO_TOKEN_FIXTURE_PROMPT_COUNT, prompt_hex);
    return strcmp(prompt_hex, ERGO_TOKEN_FIXTURE_PROMPT_SHA256) == 0 &&
           ERGO_TOKEN_FIXTURE_PROMPT_COUNT == 52 &&
           ERGO_TOKEN_FIXTURE_EOS_COUNT == 2 &&
           ergo_token_fixture_eos_ids[0] == 1 &&
           ergo_token_fixture_eos_ids[1] == 248;
}

static int write_status(progress_state_t *state, const char *run_status,
                        const char *phase, const char *event) {
    ergo_progress_status_t *s = state->status;
    s->run_status = run_status;
    s->variant = "EJWF-MXFP4";
    s->phase = phase;
    s->event = event;
    s->prompt_tokens_total = ERGO_TOKEN_FIXTURE_PROMPT_COUNT;
    s->continuation_inputs_total = 0;
    s->layers_total = LAYERS;
    s->greedy_token_cap = GREEDY_CAP;
    if (strcmp(phase, "greedy") == 0) {
        s->phase_position_limit = ERGO_TOKEN_FIXTURE_PROMPT_COUNT + GREEDY_CAP - 1;
        s->token_layer_steps_expected = (uint64_t)s->phase_position_limit * LAYERS;
    } else {
        s->phase_position_limit = 0;
        s->token_layer_steps_expected = 0;
    }
    s->token_layer_steps_completed = state->token_layer_steps;
    s->sequence++;
    return ergo_progress_status_write(s);
}

static int layer_progress(void *opaque, size_t layer,
                          const uint64_t *positions, const float *hidden,
                          size_t rows, size_t width,
                          const ergo_moe_trace_t *moe_trace) {
    progress_state_t *state = opaque;
    if (!state || !state->status || !positions || !hidden || rows == 0 ||
        layer >= LAYERS || width != 8192 ||
        rows > UINT64_MAX - state->token_layer_steps) return -1;
    uint64_t position = positions[rows - 1];
    if (moe_trace) {
        add_moe_timing(&state->moe_timing_total, &moe_trace->timing);
        state->moe_timing_total_samples++;
        int is_prefill = positions[0] < ERGO_TOKEN_FIXTURE_PROMPT_COUNT;
        ergo_moe_timing_t *phase_timing = is_prefill
            ? &state->moe_timing_prefill : &state->moe_timing_greedy;
        add_moe_timing(phase_timing, &moe_trace->timing);
        if (is_prefill) state->moe_timing_prefill_samples++;
        else state->moe_timing_greedy_samples++;
        if (verbose_progress_enabled() &&
            (rows > 1 || (position % 16u) == 0)) {
            const ergo_moe_timing_t *t = &moe_trace->timing;
            fprintf(stderr,
                "[ergo-moe-timing] layer=%zu position=%llu rows=%zu route_norm_ms=%.3f prefetch_ms=%.3f stage_ms=%.3f active_gather_ms=%.3f load_ms=%.3f expert_forward_wall_ms=%.3f scatter_ms=%.3f shared_wall_ms=%.3f mix_postnorm_ms=%.3f total_ms=%.3f\n",
                layer, (unsigned long long)position, rows,
                (double)t->preprocess_router_ns / 1e6,
                (double)t->prefetch_ns / 1e6,
                (double)t->stage_ns / 1e6,
                (double)t->active_expert_gather_ns / 1e6,
                (double)t->expert_load_ns / 1e6,
                (double)t->expert_forward_ns / 1e6,
                (double)t->expert_scatter_ns / 1e6,
                (double)t->shared_forward_ns / 1e6,
                (double)t->routed_mix_post_norm_ns / 1e6,
                (double)t->total_ns / 1e6);
            fflush(stderr);
        }
    }
    state->layers_seen_mask |= UINT64_C(1) << layer;
    if (position > state->max_position) state->max_position = position;
    state->token_layer_steps += rows;
    ergo_progress_status_t *s = state->status;
    s->has_position = 1;
    s->last_position_zero_based = position;
    s->current_layer_one_based = layer + 1;
    s->positions_completed_in_current_layer = (size_t)position + 1;
    s->prompt_tokens_processed = position + 1 < ERGO_TOKEN_FIXTURE_PROMPT_COUNT
        ? (size_t)position + 1 : ERGO_TOKEN_FIXTURE_PROMPT_COUNT;
    s->greedy_tokens_emitted = position + 1 > ERGO_TOKEN_FIXTURE_PROMPT_COUNT
        ? (size_t)(position + 1 - ERGO_TOKEN_FIXTURE_PROMPT_COUNT) : 0;
    s->token_layer_steps_completed = state->token_layer_steps;
    if (layer + 1 == LAYERS && position == ERGO_TOKEN_FIXTURE_PROMPT_COUNT - 1)
        state->prefill_end_ns = monotonic_ns();
    /* Publish each completed decode position; a 16-token cadence hides long waits. */
    int publish = position == ERGO_TOKEN_FIXTURE_PROMPT_COUNT - 1 ||
        (layer + 1 == LAYERS && position >= ERGO_TOKEN_FIXTURE_PROMPT_COUNT);
    if (publish) {
        if (write_status(state, "running", "greedy", "layer_progress") != 0)
            return -1;
        fprintf(stderr,
            "[ergo-progress] variant=EJWF-MXFP4 phase=greedy layer=%zu/%u position=%llu generated=%zu/%u steps=%llu/%llu\n",
            layer + 1, LAYERS, (unsigned long long)position,
            s->greedy_tokens_emitted, GREEDY_CAP,
            (unsigned long long)s->token_layer_steps_completed,
            (unsigned long long)s->token_layer_steps_expected);
        fflush(stderr);
    }
    return 0;
}

static int write_report(const char *path, const char *package_path,
                        const ergo_checkpoint_model_t *checkpoint,
                        const ergo_compute_backend_stats_t *stats,
                        const progress_state_t *progress,
                        const uint32_t *generated, size_t generated_count,
                        uint64_t total_ns, uint64_t init_ns,
                        uint64_t inference_ns, uint64_t prefill_boundary_ns,
                        uint64_t inference_start_ns, int ended_on_eos) {
    FILE *f = fopen(path, "wx");
    if (!f) return 0;
    char moe_timing_total_json[1024], moe_timing_prefill_json[1024];
    char moe_timing_greedy_json[1024];
    if (!progress ||
        !format_moe_timing_json(&progress->moe_timing_total,
            progress->moe_timing_total_samples, moe_timing_total_json,
            sizeof(moe_timing_total_json)) ||
        !format_moe_timing_json(&progress->moe_timing_prefill,
            progress->moe_timing_prefill_samples, moe_timing_prefill_json,
            sizeof(moe_timing_prefill_json)) ||
        !format_moe_timing_json(&progress->moe_timing_greedy,
            progress->moe_timing_greedy_samples, moe_timing_greedy_json,
            sizeof(moe_timing_greedy_json))) {
        fclose(f);
        return 0;
    }
    char prompt_hex[65], config_hex[65], index_hex[65], manifest_hex[65];
    hash_ids(ergo_token_fixture_prompt,
             ERGO_TOKEN_FIXTURE_PROMPT_COUNT, prompt_hex);
    ergo_sha256_hex(checkpoint->config_sha256, config_hex);
    ergo_sha256_hex(checkpoint->index_sha256, index_hex);
    ergo_sha256_hex(checkpoint->weight_provider.mxfp4_manifest_sha256,
                    manifest_hex);
    uint64_t prefill_ns = prefill_boundary_ns >= inference_start_ns
        ? prefill_boundary_ns - inference_start_ns : 0;
    uint64_t decode_ns = inference_ns >= prefill_ns ? inference_ns - prefill_ns : 0;
    size_t output_head_persistent_bytes =
        (checkpoint->output_head_weight_uploads > 0 ||
         checkpoint->output_head_cache_hits > 0) &&
        checkpoint->output_meta.nbytes > 0
            ? (size_t)checkpoint->output_meta.nbytes : 0;
    size_t static_weight_persistent_bytes =
        stats->persistent_cache_bytes >= output_head_persistent_bytes
            ? stats->persistent_cache_bytes - output_head_persistent_bytes : 0;
    size_t static_weight_persistent_entries =
        stats->persistent_cache_entries > 0 && output_head_persistent_bytes > 0
            ? stats->persistent_cache_entries - 1
            : stats->persistent_cache_entries;
    char reuse_distance_json[ERGO_MXFP4_REUSE_DISTANCE_BUCKETS * 21 + 1] = {0};
    size_t reuse_distance_offset = 0;
    for (size_t i = 0; i < ERGO_MXFP4_REUSE_DISTANCE_BUCKETS; ++i) {
        int written = snprintf(reuse_distance_json + reuse_distance_offset,
                sizeof(reuse_distance_json) - reuse_distance_offset,
                "%s%llu", i ? "," : "",
                (unsigned long long)stats->ejwf_mxfp4_reuse_distance_log2[i]);
        if (written < 0 || (size_t)written >=
                sizeof(reuse_distance_json) - reuse_distance_offset) {
            fclose(f);
            return 0;
        }
        reuse_distance_offset += (size_t)written;
    }
    fprintf(f,
        "{\n"
        "  \"status\":\"completed_bounded_ejwf_mxfp4_greedy_run\",\n"
        "  \"scope\":{\"full_model\":false,\"model_layers_executed\":%u,\"prompt_text\":\"Hello, world!\",\"prompt_tokens\":%u,\"prefill_chunk_rows\":%u,\"prompt_fixture_sha256\":\"%s\",\"greedy_token_cap\":%u,\"termination\":\"%s\"},\n"
        "  \"package_path\":\"%s\",\n"
        "  \"checkpoint_identity\":{\"config_sha256\":\"%s\",\"package_index_sha256\":\"%s\",\"source_base_index_sha256\":\"%s\",\"mxfp4_manifest_sha256\":\"%s\"},\n"
        "  \"timing_ms\":{\"checkpoint_open_and_init\":%.3f,\"greedy_total\":%.3f,\"prefill_to_last_layer_callback\":%.3f,\"decode_and_finalization_approx\":%.3f,\"process_total\":%.3f},\n"
        "  \"moe_timing_ms\":{\"total\":%s,\"prefill\":%s,\"greedy\":%s},\n"
        "  \"checkpoint_io\":{\"source_bytes_read\":%llu,\"mxfp4_factor_payload_reads\":%llu,\"mxfp4_cache_skips\":%llu,\"static_weight_source_reads\":%llu,\"static_weight_cache_hits\":%llu,\"static_weight_source_bytes\":%llu,\"static_weight_logical_bytes_skipped\":%llu,\"output_weight_bytes_read\":%llu,\"output_projection_passes\":%llu,\"output_head_wall_ns\":%llu,\"output_weight_read_ns\":%llu,\"host_layer_cache_bytes\":%llu,\"expert_norm_cache_bytes\":%llu,\"expert_norm_cache_hits\":%llu,\"expert_norm_cache_misses\":%llu,\"expert_load_wall_ns\":%llu,\"prefetch_willneed_calls\":%llu,\"prefetch_willneed_bytes\":%llu,\"prefetch_willneed_wall_ns\":%llu,\"prefetch_cache_skips\":%llu,\"prefetch_failures\":%llu,\"prefetch_advice_header_failures\":%llu,\"prefetch_advice_cache_check_failures\":%llu,\"prefetch_advice_unpin_failures\":%llu,\"prefetch_advice_willneed_failures\":%llu,\"prefetch_gpu_stage_attempts\":%llu,\"prefetch_gpu_stage_calls\":%llu,\"prefetch_gpu_stage_cache_hits\":%llu,\"prefetch_gpu_stage_factor_bytes\":%llu,\"prefetch_gpu_stage_provider_read_ns\":%llu,\"prefetch_gpu_stage_backend_wall_ns\":%llu,\"prefetch_gpu_stage_failures\":%llu,\"prefetch_gpu_stage_unavailable\":%llu,\"prefetch_gpu_stage_fail_metadata\":%llu,\"prefetch_gpu_stage_fail_norm\":%llu,\"prefetch_gpu_stage_fail_cache_pin\":%llu,\"prefetch_gpu_stage_fail_source_read\":%llu,\"prefetch_gpu_stage_fail_gpu\":%llu,\"prefetch_gpu_stage_unpin_failures\":%llu,\"prefetch_gpu_stage_batches\":%llu,\"prefetch_gpu_stage_batches_with_fallback\":%llu,\"prefetch_gpu_stage_partial_batches\":%llu,\"prefetch_gpu_stage_selected_experts\":%llu,\"prefetch_gpu_stage_retained_experts\":%llu,\"prefetch_gpu_stage_fallback_experts\":%llu,\"prefetch_gpu_stage_batch_rollbacks\":%llu,\"prefetch_gpu_stage_max_selected_experts\":%llu,\"prefetch_gpu_stage_max_retained_experts\":%llu,\"prefetch_gpu_stage_max_selected_factor_bytes\":%llu,\"prefetch_gpu_stage_max_retained_factor_bytes\":%llu,\"provider_read_ahead_batches\":%llu,\"provider_read_ahead_bytes_read\":%llu,\"provider_read_ahead_worker_wall_ns\":%llu,\"provider_read_ahead_forward_group_overlap_ns\":%llu,\"provider_read_ahead_provider_read_span_sum_ns\":%llu,\"provider_read_ahead_successful_reads\":%llu,\"provider_read_ahead_failed_reads\":%llu},\n"
        "  \"gpu_cache\":{\"enabled\":true,\"effective_cap_bytes\":%zu,\"current_bytes\":%zu,\"peak_bytes\":%zu,\"entries\":%zu,\"max_entries\":%zu,\"hip_free_initial_bytes\":%zu,\"hip_free_min_bytes\":%zu,\"hip_reserve_bytes\":%zu,\"device_bytes_current\":%zu,\"scratch_bytes\":%zu,\"transient_bytes_current\":%zu,\"pressure_evictions\":%llu,\"device_free_failures\":%llu,\"accounting_errors\":%llu,\"persistent_cache_bytes\":%zu,\"persistent_cache_entries\":%zu,\"static_weight_persistent_bytes\":%zu,\"static_weight_persistent_entries\":%zu,\"output_head_persistent_bytes\":%zu,\"bf16_hits\":%llu,\"bf16_misses\":%llu,\"bf16_evictions\":%llu,\"bf16_weight_upload_calls\":%llu,\"bf16_weight_upload_bytes\":%llu,\"mxfp4_hits\":%llu,\"mxfp4_misses\":%llu,\"mxfp4_evictions\":%llu,\"mxfp4_factor_upload_calls\":%llu,\"mxfp4_factor_upload_bytes\":%llu,\"mxfp4_decode_launches\":%llu,\"mxfp4_packed_resident_bytes\":%zu,\"mxfp4_packed_resident_bytes_peak\":%zu,\"mxfp4_packed_copy_launches\":%llu,\"mxfp4_packed_copy_wait_ns\":%llu,\"mxfp4_packed_copy_wait_calls\":%llu,\"mxfp4_packed_projection_launches\":%llu,\"mxfp4_forward_calls\":%llu,\"ejwf_kernel_launches\":%llu,\"mxfp4_packed_h2d_ns\":%llu,\"mxfp4_packed_h2d_calls\":%llu,\"mxfp4_packed_h2d_bytes\":%llu,\"mxfp4_decode_wait_ns\":%llu,\"mxfp4_decode_wait_calls\":%llu,\"mxfp4_forward_input_copy_ns\":%llu,\"mxfp4_forward_input_copy_calls\":%llu,\"mxfp4_forward_input_copy_bytes\":%llu,\"mxfp4_forward_kernel_wait_ns\":%llu,\"mxfp4_forward_kernel_wait_calls\":%llu,\"mxfp4_forward_output_copy_ns\":%llu,\"mxfp4_forward_output_copy_calls\":%llu,\"mxfp4_forward_output_copy_bytes\":%llu,\"mxfp4_resident_begin_calls\":%llu,\"mxfp4_resident_input_upload_bytes\":%llu,\"mxfp4_resident_group_calls\":%llu,\"mxfp4_resident_group_experts\":%llu,\"mxfp4_resident_group_wait_ns\":%llu,\"mxfp4_resident_group_wait_calls\":%llu,\"mxfp4_resident_sync_fallback_experts\":%llu,\"mxfp4_resident_finish_calls\":%llu,\"mxfp4_resident_route_reduce_ns\":%llu,\"mxfp4_resident_output_copy_ns\":%llu,\"mxfp4_resident_output_copy_calls\":%llu,\"mxfp4_resident_output_copy_bytes\":%llu,\"mxfp4_resident_scratch_capacity_bytes\":%zu,\"bf16_linear_calls\":%llu,\"bf16_kernel_launches\":%llu,\"output_head_cache_hits\":%llu,\"output_head_uploads\":%llu,\"mxfp4_reuse_distance_log2\":[%s]},\n"
        "  \"generated_count\":%zu,\n  \"generated_token_ids\":[",
        LAYERS, ERGO_TOKEN_FIXTURE_PROMPT_COUNT, ERGO_PREFILL_CHUNK_ROWS,
        prompt_hex, GREEDY_CAP,
        ended_on_eos ? "eos" : "token_cap", package_path,
        config_hex, index_hex,
        "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e",
        manifest_hex, (double)init_ns / 1e6, (double)inference_ns / 1e6,
        (double)prefill_ns / 1e6, (double)decode_ns / 1e6,
        (double)total_ns / 1e6,
        moe_timing_total_json, moe_timing_prefill_json,
        moe_timing_greedy_json,
        (unsigned long long)checkpoint->source_bytes_read,
        (unsigned long long)checkpoint->ejwf_mxfp4_payload_reads,
        (unsigned long long)checkpoint->ejwf_mxfp4_payload_cache_skips,
        (unsigned long long)checkpoint->static_weight_source_reads,
        (unsigned long long)checkpoint->static_weight_cache_hits,
        (unsigned long long)checkpoint->static_weight_source_bytes,
        (unsigned long long)checkpoint->static_weight_logical_bytes_skipped,
        (unsigned long long)checkpoint->output_bytes_read,
        (unsigned long long)checkpoint->output_passes,
        (unsigned long long)checkpoint->output_head_wall_ns,
        (unsigned long long)checkpoint->output_weight_read_ns,
        (unsigned long long)checkpoint->host_layer_cache_bytes,
        (unsigned long long)checkpoint->expert_norm_cache_bytes,
        (unsigned long long)checkpoint->expert_norm_cache_hits,
        (unsigned long long)checkpoint->expert_norm_cache_misses,
        (unsigned long long)checkpoint->expert_load_wall_ns,
        (unsigned long long)checkpoint->prefetch_advice_calls,
        (unsigned long long)checkpoint->prefetch_advised_bytes,
        (unsigned long long)checkpoint->prefetch_advice_wall_ns,
        (unsigned long long)checkpoint->prefetch_cache_skips,
        (unsigned long long)checkpoint->prefetch_failures,
        (unsigned long long)checkpoint->prefetch_advice_header_failures,
        (unsigned long long)checkpoint->prefetch_advice_cache_check_failures,
        (unsigned long long)checkpoint->prefetch_advice_unpin_failures,
        (unsigned long long)checkpoint->prefetch_advice_willneed_failures,
        (unsigned long long)checkpoint->prefetch_stage_attempts,
        (unsigned long long)checkpoint->prefetch_stage_calls,
        (unsigned long long)checkpoint->prefetch_stage_cache_hits,
        (unsigned long long)checkpoint->prefetch_stage_bytes,
        (unsigned long long)checkpoint->prefetch_stage_provider_read_ns,
        (unsigned long long)checkpoint->prefetch_stage_backend_wall_ns,
        (unsigned long long)checkpoint->prefetch_stage_failures,
        (unsigned long long)checkpoint->prefetch_stage_unavailable,
        (unsigned long long)checkpoint->prefetch_stage_fail_metadata,
        (unsigned long long)checkpoint->prefetch_stage_fail_norm,
        (unsigned long long)checkpoint->prefetch_stage_fail_cache_pin,
        (unsigned long long)checkpoint->prefetch_stage_fail_source_read,
        (unsigned long long)checkpoint->prefetch_stage_fail_gpu,
        (unsigned long long)checkpoint->prefetch_stage_unpin_failures,
        (unsigned long long)checkpoint->prefetch_stage_batches,
        (unsigned long long)checkpoint->prefetch_stage_batches_with_fallback,
        (unsigned long long)checkpoint->prefetch_stage_partial_batches,
        (unsigned long long)checkpoint->prefetch_stage_selected_experts,
        (unsigned long long)checkpoint->prefetch_stage_retained_experts,
        (unsigned long long)checkpoint->prefetch_stage_fallback_experts,
        (unsigned long long)checkpoint->prefetch_stage_batch_rollbacks,
        (unsigned long long)checkpoint->prefetch_stage_max_selected_experts,
        (unsigned long long)checkpoint->prefetch_stage_max_retained_experts,
        (unsigned long long)checkpoint->prefetch_stage_max_selected_factor_bytes,
        (unsigned long long)checkpoint->prefetch_stage_max_retained_factor_bytes,
        (unsigned long long)checkpoint->provider_read_ahead_batches,
        (unsigned long long)checkpoint->provider_read_ahead_bytes_read,
        (unsigned long long)checkpoint->provider_read_ahead_worker_wall_ns,
        (unsigned long long)checkpoint->provider_read_ahead_forward_group_overlap_ns,
        (unsigned long long)checkpoint->provider_read_ahead_provider_read_span_sum_ns,
        (unsigned long long)checkpoint->provider_read_ahead_successful_reads,
        (unsigned long long)checkpoint->provider_read_ahead_failed_reads,
        stats->max_bytes, stats->current_bytes, stats->peak_bytes,
        stats->entries, stats->max_entries, stats->gpu_memory_initial_free_bytes,
        stats->gpu_memory_min_free_bytes, stats->gpu_memory_reserve_bytes,
        stats->device_bytes_current, stats->scratch_bytes,
        stats->transient_bytes_current,
        (unsigned long long)stats->memory_pressure_evictions,
        (unsigned long long)stats->device_free_failures,
        (unsigned long long)stats->device_accounting_errors,
        stats->persistent_cache_bytes, stats->persistent_cache_entries,
        static_weight_persistent_bytes, static_weight_persistent_entries,
        output_head_persistent_bytes,
        (unsigned long long)stats->bf16_hits,
        (unsigned long long)stats->bf16_misses,
        (unsigned long long)stats->bf16_evictions,
        (unsigned long long)stats->bf16_weight_upload_calls,
        (unsigned long long)stats->bf16_weight_upload_bytes,
        (unsigned long long)stats->ejwf_mxfp4_hits,
        (unsigned long long)stats->ejwf_mxfp4_misses,
        (unsigned long long)stats->ejwf_mxfp4_evictions,
        (unsigned long long)stats->ejwf_mxfp4_factor_upload_calls,
        (unsigned long long)stats->ejwf_mxfp4_factor_upload_bytes,
        (unsigned long long)stats->ejwf_mxfp4_decode_launches,
        stats->ejwf_mxfp4_packed_resident_bytes,
        stats->ejwf_mxfp4_packed_resident_bytes_peak,
        (unsigned long long)stats->ejwf_mxfp4_packed_copy_launches,
        (unsigned long long)stats->ejwf_mxfp4_packed_copy_wait_ns,
        (unsigned long long)stats->ejwf_mxfp4_packed_copy_wait_calls,
        (unsigned long long)stats->ejwf_mxfp4_packed_projection_launches,
        (unsigned long long)stats->ejwf_mxfp4_forward_calls,
        (unsigned long long)stats->ejwf_kernel_launches,
        (unsigned long long)stats->ejwf_mxfp4_packed_h2d_ns,
        (unsigned long long)stats->ejwf_mxfp4_packed_h2d_calls,
        (unsigned long long)stats->ejwf_mxfp4_packed_h2d_bytes,
        (unsigned long long)stats->ejwf_mxfp4_decode_wait_ns,
        (unsigned long long)stats->ejwf_mxfp4_decode_wait_calls,
        (unsigned long long)stats->ejwf_mxfp4_forward_input_copy_ns,
        (unsigned long long)stats->ejwf_mxfp4_forward_input_copy_calls,
        (unsigned long long)stats->ejwf_mxfp4_forward_input_copy_bytes,
        (unsigned long long)stats->ejwf_mxfp4_forward_kernel_wait_ns,
        (unsigned long long)stats->ejwf_mxfp4_forward_kernel_wait_calls,
        (unsigned long long)stats->ejwf_mxfp4_forward_output_copy_ns,
        (unsigned long long)stats->ejwf_mxfp4_forward_output_copy_calls,
        (unsigned long long)stats->ejwf_mxfp4_forward_output_copy_bytes,
        (unsigned long long)stats->ejwf_mxfp4_moe_begin_calls,
        (unsigned long long)stats->ejwf_mxfp4_moe_input_upload_bytes,
        (unsigned long long)stats->ejwf_mxfp4_moe_group_calls,
        (unsigned long long)stats->ejwf_mxfp4_moe_group_experts,
        (unsigned long long)stats->ejwf_mxfp4_moe_group_wait_ns,
        (unsigned long long)stats->ejwf_mxfp4_moe_group_wait_calls,
        (unsigned long long)stats->ejwf_mxfp4_moe_sync_fallback_experts,
        (unsigned long long)stats->ejwf_mxfp4_moe_finish_calls,
        (unsigned long long)stats->ejwf_mxfp4_moe_route_reduce_ns,
        (unsigned long long)stats->ejwf_mxfp4_moe_output_copy_ns,
        (unsigned long long)stats->ejwf_mxfp4_moe_output_copy_calls,
        (unsigned long long)stats->ejwf_mxfp4_moe_output_copy_bytes,
        stats->ejwf_mxfp4_moe_scratch_capacity_bytes,
        (unsigned long long)stats->bf16_linear_calls,
        (unsigned long long)stats->bf16_kernel_launches,
        (unsigned long long)stats->output_head_cache_hits,
        (unsigned long long)stats->output_head_uploads,
        reuse_distance_json,
        generated_count);
    for (size_t i = 0; i < generated_count; ++i)
        fprintf(f, "%s%u", i ? "," : "", generated[i]);
    fprintf(f, "],\n  \"layer_route_summary\":[");
    for (size_t layer = 1; layer < checkpoint->layers; ++layer) {
        uint32_t top_ids[8] = {0};
        uint64_t top_counts[8] = {0};
        size_t unique_experts = 0;
        for (uint32_t expert = 0; expert < 256; ++expert) {
            uint64_t count =
                checkpoint->layer_expert_route_selections[layer][expert];
            if (!count) continue;
            unique_experts++;
            for (size_t rank = 0; rank < 8; ++rank) {
                if (count <= top_counts[rank]) continue;
                for (size_t shift = 7; shift > rank; --shift) {
                    top_counts[shift] = top_counts[shift - 1];
                    top_ids[shift] = top_ids[shift - 1];
                }
                top_counts[rank] = count;
                top_ids[rank] = expert;
                break;
            }
        }
        fprintf(f,
            "%s{\"layer\":%zu,\"expert_dispatch_calls\":%llu,"
            "\"route_selection_count\":%llu,\"unique_experts\":%zu,\"static_weight_source_reads\":%llu,"
            "\"static_weight_cache_hits\":%llu,\"static_weight_source_bytes\":%llu,"
            "\"static_weight_logical_bytes_skipped\":%llu,"
            "\"mxfp4_payload_reads\":%llu,\"mxfp4_cache_skips\":%llu,"
            "\"norm_cache_hits\":%llu,\"norm_cache_misses\":%llu,"
            "\"prefetch_willneed_calls\":%llu,\"prefetch_gpu_stage_attempts\":%llu,\"prefetch_gpu_stage_calls\":%llu,\"prefetch_gpu_stage_factor_bytes\":%llu,\"top_experts\":[",
            layer == 1 ? "" : ",", layer,
            (unsigned long long)checkpoint->layer_expert_dispatches[layer],
            (unsigned long long)checkpoint->layer_route_selections_total[layer],
            unique_experts,
            (unsigned long long)checkpoint->layer_static_weight_source_reads[layer],
            (unsigned long long)checkpoint->layer_static_weight_cache_hits[layer],
            (unsigned long long)checkpoint->layer_static_weight_source_bytes[layer],
            (unsigned long long)checkpoint->layer_static_weight_logical_bytes_skipped[layer],
            (unsigned long long)checkpoint->layer_mxfp4_payload_reads[layer],
            (unsigned long long)checkpoint->layer_mxfp4_cache_skips[layer],
            (unsigned long long)checkpoint->layer_norm_cache_hits[layer],
            (unsigned long long)checkpoint->layer_norm_cache_misses[layer],
            (unsigned long long)checkpoint->layer_prefetch_advice_calls[layer],
            (unsigned long long)checkpoint->layer_prefetch_stage_attempts[layer],
            (unsigned long long)checkpoint->layer_prefetch_stage_calls[layer],
            (unsigned long long)checkpoint->layer_prefetch_stage_bytes[layer]);
        for (size_t rank = 0; rank < 8 && top_counts[rank]; ++rank)
            fprintf(f, "%s{\"expert_id\":%u,\"route_selections\":%llu}",
                    rank ? "," : "", top_ids[rank],
                    (unsigned long long)top_counts[rank]);
        fprintf(f, "]}");
    }
    fprintf(f,
        "],\n  \"mapped_host_stage\":{\"capacity_bytes\":%zu,\"batches\":%llu,\"experts\":%llu,\"bytes\":%llu,\"alloc_ns\":%llu,\"fallback_batches\":%llu}\n}\n",
        stats->ejwf_mxfp4_mapped_host_stage_capacity_bytes,
        (unsigned long long)stats->ejwf_mxfp4_mapped_host_stage_batches,
        (unsigned long long)stats->ejwf_mxfp4_mapped_host_stage_experts,
        (unsigned long long)stats->ejwf_mxfp4_mapped_host_stage_bytes,
        (unsigned long long)stats->ejwf_mxfp4_mapped_host_stage_alloc_ns,
        (unsigned long long)stats->ejwf_mxfp4_mapped_host_stage_fallback_batches);
    int stream_ok = !ferror(f);
    int close_ok = fclose(f) == 0;
    return stream_ok && close_ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <nvme-ejwf-mxfp4-package> <fresh-report.json>\n", argv[0]);
        return 2;
    }
    const char *package_dir = argv[1];
    const char *report_path = argv[2];
    char status_path[4096], package_real[4096];
    int n = snprintf(status_path, sizeof(status_path), "%s.progress.json", report_path);
    if (n < 0 || (size_t)n >= sizeof(status_path) ||
        !fresh_path(report_path) || !fresh_path(status_path) ||
        !verify_prompt_fixture() || !realpath(package_dir, package_real)) {
        fprintf(stderr, "report/status must be fresh and the pinned Hello World fixture/package path valid\n");
        return 2;
    }
    if (!verify_generation_config(package_real)) {
        fprintf(stderr, "generation-config identity differs from the pinned Hello World fixture\n");
        return 3;
    }

    uint64_t total_start = monotonic_ns();
    ergo_checkpoint_model_t checkpoint;
    ergo_model_cpu_t model;
    ergo_rocm_backend_t *rocm = NULL;
    ergo_compute_backend_t compute = {0};
    memset(&checkpoint, 0, sizeof(checkpoint));
    memset(&model, 0, sizeof(model));
    int opened = 0, initialized = 0, rc = 1;
    ergo_progress_status_t status = {.path = status_path};
    progress_state_t progress = {.status = &status};
    if (write_status(&progress, "running", "initializing", "package_open") != 0)
        goto cleanup;

    uint64_t init_start = monotonic_ns();
    if (!ergo_rocm_device_available() ||
        ergo_checkpoint_model_open_source(&checkpoint, package_real, package_real,
            ERGO_WEIGHT_SOURCE_EJWF_MXFP4, LAYERS, MAX_CONTEXT, OUTPUT_CHUNK_ROWS) != 0)
        goto cleanup;
    opened = 1;
    char config_hex[65], source_index_hex[65];
    ergo_sha256_hex(checkpoint.config_sha256, config_hex);
    ergo_sha256_hex(checkpoint.weight_provider.mxfp4_source_base_index_sha256,
                    source_index_hex);
    if (strcmp(config_hex, EXPECTED_CONFIG_SHA256) != 0 ||
        strcmp(source_index_hex, EXPECTED_SOURCE_INDEX_SHA256) != 0) goto cleanup;

    ergo_model_cpu_config_t model_config;
    ergo_checkpoint_model_make_config(&checkpoint, ERGO_PREFILL_CHUNK_ROWS,
                                      &model_config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    if (ergo_model_cpu_init(&model, &model_config, &callbacks, &checkpoint) != 0)
        goto cleanup;
    initialized = 1;
    rocm = ergo_rocm_backend_create((size_t)-1, checkpoint.config_sha256,
                                    checkpoint.index_sha256);
    if (!rocm) goto cleanup;
    compute = ergo_rocm_backend_interface(rocm);
    ergo_model_cpu_set_compute_backend(&model, &compute);
    ergo_checkpoint_model_set_compute_backend(&checkpoint, &compute);
    ergo_model_cpu_set_layer_trace(&model, layer_progress, &progress);
    uint64_t init_end = monotonic_ns();
    uint64_t inference_start = init_end;
    uint64_t init_ns = init_end >= init_start ? init_end - init_start : 0;

    if (write_status(&progress, "running", "greedy", "phase_started") != 0)
        goto cleanup;
    uint32_t generated[GREEDY_CAP];
    size_t generated_count = 0;
    if (ergo_model_cpu_greedy(&model, ergo_token_fixture_prompt,
            ERGO_TOKEN_FIXTURE_PROMPT_COUNT, GREEDY_CAP,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            generated, GREEDY_CAP, &generated_count) != 0 || generated_count == 0)
        goto cleanup;
    if (progress.layers_seen_mask != UINT64_MAX ||
        progress.max_position + 1 < ERGO_TOKEN_FIXTURE_PROMPT_COUNT ||
        progress.token_layer_steps <
            (uint64_t)LAYERS * ERGO_TOKEN_FIXTURE_PROMPT_COUNT) goto cleanup;
    uint64_t inference_end = monotonic_ns();
    uint64_t inference_ns = inference_end >= inference_start
        ? inference_end - inference_start : 0;
    int ended_on_eos = 0;
    for (size_t i = 0; i < ERGO_TOKEN_FIXTURE_EOS_COUNT; ++i)
        if (generated[generated_count - 1] == ergo_token_fixture_eos_ids[i])
            ended_on_eos = 1;
    ergo_compute_backend_stats_t stats;
    if (ergo_rocm_backend_get_stats(rocm, &stats) != 0 ||
        stats.ejwf_mxfp4_forward_calls == 0 ||
        stats.ejwf_mxfp4_decode_launches != 0 ||
        stats.ejwf_mxfp4_packed_copy_launches == 0 ||
        stats.ejwf_mxfp4_packed_projection_launches == 0 ||
        stats.ejwf_mxfp4_packed_resident_bytes_peak == 0 ||
        stats.ejwf_mxfp4_packed_resident_bytes_peak > stats.max_bytes ||
        stats.device_accounting_errors != 0) goto cleanup;
    if (write_status(&progress, "running", "complete", "inference_complete") != 0 ||
        !write_report(report_path, package_real, &checkpoint, &stats, &progress,
            generated, generated_count, monotonic_ns() - total_start,
            init_ns, inference_ns, progress.prefill_end_ns, inference_start,
            ended_on_eos)) goto cleanup;
    status.greedy_tokens_emitted = generated_count;
    status.current_layer_one_based = LAYERS;
    status.run_status = "completed";
    status.phase = "complete";
    status.event = "run_complete";
    status.sequence++;
    if (ergo_progress_status_write(&status) != 0) goto cleanup;
    printf("status=completed variant=EJWF-MXFP4 layers=%u prompt_tokens=%u generated=%zu termination=%s wall_ms=%.3f report=%s progress=%s\n",
        LAYERS, ERGO_TOKEN_FIXTURE_PROMPT_COUNT, generated_count,
        ended_on_eos ? "eos" : "token_cap", (double)(monotonic_ns()-total_start)/1e6,
        report_path, status_path);
    rc = 0;

cleanup:
    if (rc != 0) {
        (void)write_status(&progress, "failed", "failed", "run_failed");
        fprintf(stderr, "EJWF-MXFP4 Hello World run failed\n");
    }
    if (initialized) ergo_model_cpu_free(&model);
    if (rocm) ergo_rocm_backend_destroy(rocm);
    if (opened) ergo_checkpoint_model_close(&checkpoint);
    return rc;
}
