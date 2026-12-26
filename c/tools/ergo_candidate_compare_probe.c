#define _POSIX_C_SOURCE 200809L
#include "../ergo/checkpoint_model.h"
#include "../ergo/sha256.h"
#include "../tests/ergo_token_fixture.h"
#include "ergo_progress_status.h"
#ifdef ERGO_USE_ROCM
#include "../ergo/rocm_linear.h"
#define COMPUTE_BACKEND "HIP hybrid: GPU BF16 and EJWF factor projections; CPU router, norms, attention reductions, output head"
#else
#define COMPUTE_BACKEND "CPU"
#endif

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef PREFIX_LAYERS
#define PREFIX_LAYERS 4
#endif
#define MAX_CONTEXT (PROMPT_PREFIX + GREEDY_TOKENS + 1)
#define CHUNK_ROWS 2
#define PROMPT_PREFIX ERGO_TOKEN_FIXTURE_PROMPT_COUNT
#define TEACHER_FORCED_TOKENS 1
#define GREEDY_TOKENS 128
#define POSITIONS (PROMPT_PREFIX + GREEDY_TOKENS)
#define ROUTE_TOP_K 8
#define HIDDEN 8192
#define PHASES 2
#define EXPECTED_OVERLAY_MANIFEST_SHA256 "ec3551f3ec8497e0fe97592300fceba9e2daa391270faf7be031fa6869b4b054"
#if PREFIX_LAYERS == 64
#define LAYER_SCOPE_LIMITATION "all 64 decoder layers; one 52-token deterministic prompt; greedy cap 128 tokens"
#else
#define LAYER_SCOPE_LIMITATION "only a truncated decoder prefix was executed"
#endif
#ifdef ERGO_USE_ROCM
#define BACKEND_LIMITATION "hybrid path: GPU BF16 linear, EJWF factor projections, and output-head logits/top-1/target/log-sum-exp; router, normalization, and attention reductions remain CPU"
#else
#define BACKEND_LIMITATION "CPU backend; no GPU execution in this comparison"
#endif

typedef struct {
    uint32_t argmax;
    float top1_logit;
    float top1_logprob;
    uint8_t target_valid;
    float target_logit;
    float target_logprob;
} output_metric_t;

typedef struct {
    double max_abs;
    double relative_l2;
    double cosine;
    size_t route_id_mismatches;
    double route_weight_max_abs;
    int hidden_exact_equal;
    int routes_exact_equal;
    int seen;
} layer_delta_t;

typedef struct {
    size_t teacher_next_position;
    size_t teacher_kv_counts[PREFIX_LAYERS];
    output_metric_t teacher_outputs[PROMPT_PREFIX + TEACHER_FORCED_TOKENS];
    size_t greedy_position_count;
    size_t greedy_next_position;
    size_t greedy_kv_counts[PREFIX_LAYERS];
    output_metric_t greedy_outputs[POSITIONS];
    uint32_t generated[GREEDY_TOKENS];
    size_t generated_count;
    uint64_t source_bytes_read;
    uint64_t bf16_weight_slice_reads;
    uint64_t bf16_weight_cache_skips;
    uint64_t ejwf_payload_reads;
    uint64_t ejwf_payload_cache_skips;
    uint64_t output_bytes_read;
    uint64_t output_passes;
    uint64_t output_head_wall_ns;
    uint64_t output_weight_read_ns;
    uint64_t output_head_cache_hits;
    uint64_t output_head_weight_uploads;
    int gpu_cache_stats_valid;
    ergo_compute_backend_stats_t gpu_cache_before;
    ergo_compute_backend_stats_t gpu_cache_after_teacher;
    ergo_compute_backend_stats_t gpu_cache_after_greedy;
} variant_result_t;

typedef struct {
    int candidate_mode;
    int phase;
    ergo_progress_status_t progress_status;
    uint64_t phase_token_layer_steps;
    float *base_hidden; /* [phase, layer, position, hidden] */
    uint8_t base_seen[PHASES][PREFIX_LAYERS][POSITIONS];
    uint32_t base_route_ids[PHASES][PREFIX_LAYERS][POSITIONS][ROUTE_TOP_K];
    float base_route_weights[PHASES][PREFIX_LAYERS][POSITIONS][ROUTE_TOP_K];
    uint8_t base_routes_seen[PHASES][PREFIX_LAYERS][POSITIONS];
    layer_delta_t metrics[PHASES][PREFIX_LAYERS][POSITIONS];
} trace_state_t;

static size_t hidden_index(size_t phase, size_t layer, size_t position) {
    return (((phase * PREFIX_LAYERS) + layer) * POSITIONS + position) * HIDDEN;
}

static int hash_ids(const uint32_t *ids, size_t count, char hex[65]) {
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
    return 1;
}

static int fresh_path(const char *path) {
    struct stat st;
    return path && path[0] && lstat(path, &st) != 0 && errno == ENOENT;
}

static int verify_token_fixture(void) {
    char prompt_hex[65], continuation_hex[65];
    hash_ids(ergo_token_fixture_prompt, ERGO_TOKEN_FIXTURE_PROMPT_COUNT, prompt_hex);
    hash_ids(ergo_token_fixture_continuation,
             ERGO_TOKEN_FIXTURE_CONTINUATION_COUNT, continuation_hex);
    return strcmp(prompt_hex, ERGO_TOKEN_FIXTURE_PROMPT_SHA256) == 0 &&
           strcmp(continuation_hex, ERGO_TOKEN_FIXTURE_CONTINUATION_SHA256) == 0 &&
           ERGO_TOKEN_FIXTURE_EOS_COUNT == 2 &&
           ergo_token_fixture_eos_ids[0] == 1 &&
           ergo_token_fixture_eos_ids[1] == 248;
}

static int verify_overlay_manifest(const char *overlay_dir, char manifest_hex[65]) {
    char manifest_path[4096], sidecar_path[4096], sidecar_digest[65];
    uint8_t digest[32];
    int mn = snprintf(manifest_path, sizeof(manifest_path), "%s/package_manifest.json", overlay_dir);
    int sn = snprintf(sidecar_path, sizeof(sidecar_path), "%s/package_manifest.sha256", overlay_dir);
    if (mn < 0 || (size_t)mn >= sizeof(manifest_path) ||
        sn < 0 || (size_t)sn >= sizeof(sidecar_path) ||
        ergo_sha256_file(manifest_path, digest) != 0) return 0;
    ergo_sha256_hex(digest, manifest_hex);
    if (strcmp(manifest_hex, EXPECTED_OVERLAY_MANIFEST_SHA256) != 0) return 0;
    FILE *sidecar = fopen(sidecar_path, "rb");
    if (!sidecar) return 0;
    int ok = fscanf(sidecar, "%64s", sidecar_digest) == 1;
    fclose(sidecar);
    return ok && strcmp(sidecar_digest, manifest_hex) == 0;
}

static int verify_generation_config(const char *model_dir) {
    char path[4096], hex[65];
    uint8_t digest[32];
    int n = snprintf(path, sizeof(path), "%s/generation_config.json", model_dir);
    if (n < 0 || (size_t)n >= sizeof(path) || ergo_sha256_file(path, digest) != 0)
        return 0;
    ergo_sha256_hex(digest, hex);
    return strcmp(hex, ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256) == 0;
}

static int write_progress_event(trace_state_t *state, const char *run_status,
                                const char *phase, const char *event,
                                int reset_phase) {
    if (!state || !state->progress_status.path) return 0;
    ergo_progress_status_t *status = &state->progress_status;
    status->run_status = run_status;
    status->variant = state->candidate_mode ? "EJWF" : "BF16";
    status->phase = phase;
    status->event = event;
    status->prompt_tokens_total = PROMPT_PREFIX;
    status->continuation_inputs_total = TEACHER_FORCED_TOKENS;
    status->layers_total = PREFIX_LAYERS;
    status->greedy_token_cap = GREEDY_TOKENS;
    if (reset_phase) {
        state->phase_token_layer_steps = 0;
        status->has_position = 0;
        status->last_position_zero_based = 0;
        status->current_layer_one_based = 0;
        status->positions_completed_in_current_layer = 0;
        status->prompt_tokens_processed = 0;
        status->continuation_inputs_processed = 0;
        status->token_layer_steps_completed = 0;
        status->greedy_tokens_emitted = 0;
    }
    if (strcmp(phase, "teacher_forced") == 0) {
        status->phase_position_limit = PROMPT_PREFIX + TEACHER_FORCED_TOKENS;
        status->token_layer_steps_expected =
            (uint64_t)status->phase_position_limit * PREFIX_LAYERS;
    } else if (strcmp(phase, "greedy") == 0) {
        status->phase_position_limit = PROMPT_PREFIX + GREEDY_TOKENS - 1;
        status->token_layer_steps_expected =
            (uint64_t)status->phase_position_limit * PREFIX_LAYERS;
    } else {
        status->phase_position_limit = 0;
        status->token_layer_steps_expected = 0;
    }
    status->sequence++;
    return ergo_progress_status_write(status);
}

static int layer_trace(void *opaque, size_t layer, const uint64_t *positions,
                       const float *hidden, size_t rows, size_t width,
                       const ergo_moe_trace_t *moe_trace) {
    trace_state_t *state = opaque;
    if (!state || layer >= PREFIX_LAYERS || !positions || !hidden ||
        width != HIDDEN || rows == 0 || state->phase >= PHASES) return -1;
    if (layer > 0) {
        if (!moe_trace || !moe_trace->expert_ids || !moe_trace->route_weights_f32 ||
            moe_trace->expert_ids_capacity < rows * ROUTE_TOP_K ||
            moe_trace->route_weights_capacity < rows * ROUTE_TOP_K) return -1;
    } else if (moe_trace) {
        return -1;
    }

    for (size_t row = 0; row < rows; ++row) {
        uint64_t position = positions[row];
        if (position >= POSITIONS) return -1;
        size_t p = (size_t)position;
        const float *actual = hidden + row * width;
        if (!state->candidate_mode) {
            size_t idx = hidden_index(state->phase, layer, p);
            memcpy(state->base_hidden + idx, actual, HIDDEN * sizeof(float));
            state->base_seen[state->phase][layer][p] = 1;
            if (layer > 0) {
                for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot) {
                    size_t route_index = row * ROUTE_TOP_K + slot;
                    if (moe_trace->expert_ids[route_index] >= 256 ||
                        !isfinite(moe_trace->route_weights_f32[route_index])) return -1;
                    state->base_route_ids[state->phase][layer][p][slot] =
                        moe_trace->expert_ids[route_index];
                    state->base_route_weights[state->phase][layer][p][slot] =
                        moe_trace->route_weights_f32[route_index];
                }
                state->base_routes_seen[state->phase][layer][p] = 1;
            }
        } else {
            if (!state->base_seen[state->phase][layer][p]) return -1;
            size_t idx = hidden_index(state->phase, layer, p);
            const float *reference = state->base_hidden + idx;
            double diff_sq = 0.0, ref_sq = 0.0, cand_sq = 0.0, dot = 0.0;
            double max_abs = 0.0;
            int exact = 1;
            for (size_t h = 0; h < HIDDEN; ++h) {
                double r = reference[h], c = actual[h];
                if (!isfinite(r) || !isfinite(c)) return -1;
                double delta = c - r;
                if (delta != 0.0) exact = 0;
                if (fabs(delta) > max_abs) max_abs = fabs(delta);
                diff_sq += delta * delta;
                ref_sq += r * r;
                cand_sq += c * c;
                dot += r * c;
            }
            double denom = sqrt(ref_sq);
            double cosine_denom = sqrt(ref_sq * cand_sq);
            state->metrics[state->phase][layer][p].max_abs = max_abs;
            state->metrics[state->phase][layer][p].relative_l2 =
                denom > 0.0 ? sqrt(diff_sq) / denom : sqrt(diff_sq);
            state->metrics[state->phase][layer][p].cosine =
                cosine_denom > 0.0 ? dot / cosine_denom : (exact ? 1.0 : 0.0);
            state->metrics[state->phase][layer][p].hidden_exact_equal = exact;
            state->metrics[state->phase][layer][p].routes_exact_equal = layer == 0;
            if (layer > 0) {
                if (!state->base_routes_seen[state->phase][layer][p]) return -1;
                size_t mismatches = 0;
                double route_max = 0.0;
                for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot) {
                    size_t route_index = row * ROUTE_TOP_K + slot;
                    if (moe_trace->expert_ids[route_index] !=
                        state->base_route_ids[state->phase][layer][p][slot]) mismatches++;
                    double delta = (double)moe_trace->route_weights_f32[route_index] -
                                   state->base_route_weights[state->phase][layer][p][slot];
                    if (fabs(delta) > route_max) route_max = fabs(delta);
                }
                state->metrics[state->phase][layer][p].route_id_mismatches = mismatches;
                state->metrics[state->phase][layer][p].route_weight_max_abs = route_max;
                state->metrics[state->phase][layer][p].routes_exact_equal = mismatches == 0 && route_max == 0.0;
            }
            state->metrics[state->phase][layer][p].seen = 1;
        }
    }
    uint64_t last_position = positions[rows - 1];
    if (rows > UINT64_MAX - state->phase_token_layer_steps) return -1;
    state->phase_token_layer_steps += rows;
    ergo_progress_status_t *status = &state->progress_status;
    if (status->path) {
        uint64_t position_count = last_position + 1;
        status->has_position = 1;
        status->last_position_zero_based = last_position;
        status->current_layer_one_based = layer + 1;
        status->layers_total = PREFIX_LAYERS;
        status->positions_completed_in_current_layer = (size_t)position_count;
        status->prompt_tokens_processed = position_count < PROMPT_PREFIX
            ? (size_t)position_count : PROMPT_PREFIX;
        status->continuation_inputs_processed = state->phase == 0 &&
            position_count > PROMPT_PREFIX
                ? (size_t)(position_count - PROMPT_PREFIX) : 0;
        status->greedy_tokens_emitted = state->phase == 1 &&
            position_count > PROMPT_PREFIX
                ? (size_t)(position_count - PROMPT_PREFIX) : 0;
        status->token_layer_steps_completed = state->phase_token_layer_steps;
    }
    int progress = last_position == PROMPT_PREFIX - 1;
    if (state->phase == 0 && last_position >= PROMPT_PREFIX) progress = 1;
    if (state->phase == 1 && last_position >= PROMPT_PREFIX) {
        uint64_t generated_step = last_position - PROMPT_PREFIX + 1;
        if (generated_step == 1 || generated_step % 16 == 0) progress = 1;
    }
    if (progress) {
        if (state->progress_status.path &&
            write_progress_event(state, "running",
                state->phase ? "greedy" : "teacher_forced",
                "layer_progress", 0) != 0) return -1;
        fprintf(stderr,
            "[ergo-progress] variant=%s phase=%s layer=%zu/%zu last_position=%llu\n",
            state->candidate_mode ? "EJWF" : "BF16",
            state->phase ? "greedy" : "teacher_forced",
            layer + 1, (size_t)PREFIX_LAYERS,
            (unsigned long long)last_position);
        fflush(stderr);
    }
    return 0;
}

static void copy_outputs(const ergo_checkpoint_model_t *checkpoint,
                         output_metric_t *dest, size_t count) {
    for (size_t i = 0; i < count; ++i)
        dest[i] = (output_metric_t){
            .argmax = checkpoint->last_argmax[i],
            .top1_logit = checkpoint->last_top1_logit[i],
            .top1_logprob = checkpoint->last_top1_logit[i] - checkpoint->last_logsumexp[i],
            .target_valid = checkpoint->last_target_valid[i],
            .target_logit = checkpoint->last_target_logit[i],
            .target_logprob = checkpoint->last_target_valid[i]
                ? checkpoint->last_target_logit[i] - checkpoint->last_logsumexp[i]
                : 0.0f,
        };
}

#ifdef ERGO_USE_ROCM
static void log_gpu_cache_progress(const char *variant, const char *phase,
                                   const ergo_compute_backend_stats_t *stats) {
    fprintf(stderr,
        "[ergo-progress] variant=%s gpu_cache phase=%s free=%zu total=%zu initial_free=%zu min_free=%zu reserve=%zu cache=%zu/%zu entries=%zu/%zu device=%zu/%zu scratch=%zu/%zu transient=%zu/%zu pressure_evictions=%llu free_failures=%llu accounting_errors=%llu ejwf_factor_upload_calls=%llu ejwf_factor_upload_bytes=%llu ejwf_input_upload_bytes=%llu\n",
        variant, phase, stats->gpu_memory_free_bytes,
        stats->gpu_memory_total_bytes, stats->gpu_memory_initial_free_bytes,
        stats->gpu_memory_min_free_bytes, stats->gpu_memory_reserve_bytes,
        stats->current_bytes, stats->max_bytes,
        stats->entries, stats->max_entries,
        stats->device_bytes_current, stats->device_bytes_peak,
        stats->scratch_bytes, stats->scratch_bytes_peak,
        stats->transient_bytes_current, stats->transient_bytes_peak,
        (unsigned long long)stats->memory_pressure_evictions,
        (unsigned long long)stats->device_free_failures,
        (unsigned long long)stats->device_accounting_errors,
        (unsigned long long)stats->ejwf_factor_upload_calls,
        (unsigned long long)stats->ejwf_factor_upload_bytes,
        (unsigned long long)stats->ejwf_input_upload_bytes);
    fprintf(stderr,
        "[ergo-progress] variant=%s gpu_ops phase=%s bf16_calls=%llu bf16_kernels=%llu bf16_input_bytes=%llu bf16_output_bytes=%llu bf16_weight_upload_calls=%llu bf16_weight_upload_bytes=%llu ejwf_calls=%llu ejwf_kernels=%llu output_head_hits=%llu output_head_uploads=%llu output_head_weight_bytes=%llu output_head_gemm=%llu output_head_reduce=%llu output_head_input_bytes=%llu output_head_result_bytes=%llu\n",
        variant, phase,
        (unsigned long long)stats->bf16_linear_calls,
        (unsigned long long)stats->bf16_kernel_launches,
        (unsigned long long)stats->bf16_input_upload_bytes,
        (unsigned long long)stats->bf16_output_download_bytes,
        (unsigned long long)stats->bf16_weight_upload_calls,
        (unsigned long long)stats->bf16_weight_upload_bytes,
        (unsigned long long)stats->ejwf_forward_calls,
        (unsigned long long)stats->ejwf_kernel_launches,
        (unsigned long long)stats->output_head_cache_hits,
        (unsigned long long)stats->output_head_uploads,
        (unsigned long long)stats->output_head_upload_bytes,
        (unsigned long long)stats->output_head_gemm_launches,
        (unsigned long long)stats->output_head_reduce_launches,
        (unsigned long long)stats->output_head_input_upload_bytes,
        (unsigned long long)stats->output_head_result_download_bytes);
    fflush(stderr);
}
#endif

static int run_variant(const char *model_dir, const char *overlay_dir,
                       ergo_weight_source_t source,
                       const uint32_t *prompt_ids,
                       const int64_t *teacher_targets,
                       trace_state_t *trace,
                       variant_result_t *result) {
    ergo_checkpoint_model_t checkpoint;
    ergo_model_cpu_t model;
#ifdef ERGO_USE_ROCM
    ergo_rocm_backend_t *rocm_backend = NULL;
    ergo_compute_backend_t compute_backend = {0};
#endif
    memset(&checkpoint, 0, sizeof(checkpoint));
    memset(&model, 0, sizeof(model));
    int opened = 0, initialized = 0, rc = -1;
    trace->candidate_mode = source == ERGO_WEIGHT_SOURCE_EJWF;
    const char *variant_name = trace->candidate_mode ? "EJWF" : "BF16";
    if (write_progress_event(trace, "running", "initializing",
                             "variant_started", 1) != 0) goto cleanup;
    if (ergo_checkpoint_model_open_source(&checkpoint, model_dir, overlay_dir,
            source, PREFIX_LAYERS, MAX_CONTEXT, 32) != 0) goto cleanup;
    opened = 1;
    char config_hex[65], index_hex[65];
    ergo_sha256_hex(checkpoint.config_sha256, config_hex);
    ergo_sha256_hex(checkpoint.index_sha256, index_hex);
    if (strcmp(config_hex, "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b") != 0 ||
        strcmp(index_hex, "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e") != 0) goto cleanup;
    ergo_model_cpu_config_t config;
    ergo_checkpoint_model_make_config(&checkpoint, CHUNK_ROWS, &config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    if (ergo_model_cpu_init(&model, &config, &callbacks, &checkpoint) != 0) goto cleanup;
    initialized = 1;
#ifdef ERGO_USE_ROCM
    /* Let HIP free memory, not a fixed 512 MiB cap, size the LRU budget. */
    rocm_backend = ergo_rocm_backend_create(
            (size_t)-1, checkpoint.config_sha256,
            checkpoint.index_sha256);
    if (!rocm_backend) goto cleanup;
    compute_backend = ergo_rocm_backend_interface(rocm_backend);
    ergo_model_cpu_set_compute_backend(&model, &compute_backend);
    ergo_checkpoint_model_set_compute_backend(&checkpoint, &compute_backend);
    if (ergo_rocm_backend_get_stats(rocm_backend, &result->gpu_cache_before) != 0)
        goto cleanup;
    result->gpu_cache_stats_valid = 1;
    log_gpu_cache_progress(variant_name, "backend_init", &result->gpu_cache_before);
#endif
    ergo_model_cpu_set_layer_trace(&model, layer_trace, trace);

    fprintf(stderr, "[ergo-progress] variant=%s status=started layers=%zu prompt_tokens=%zu greedy_cap=%d\n",
            variant_name, (size_t)PREFIX_LAYERS, (size_t)PROMPT_PREFIX,
            GREEDY_TOKENS);
    fflush(stderr);
    trace->phase = 0;
    if (write_progress_event(trace, "running", "teacher_forced",
                             "phase_started", 1) != 0) goto cleanup;
    fprintf(stderr, "[ergo-progress] variant=%s phase=teacher_forced status=started\n",
            variant_name);
    fflush(stderr);
    if (ergo_model_cpu_prefill(&model, prompt_ids, PROMPT_PREFIX,
            teacher_targets, NULL) != 0 ||
        ergo_model_cpu_decode_one(&model, ergo_token_fixture_continuation[0],
            ergo_token_fixture_continuation[1], NULL) != 0) goto cleanup;
#ifdef ERGO_USE_ROCM
    if (ergo_rocm_backend_get_stats(rocm_backend,
            &result->gpu_cache_after_teacher) != 0) goto cleanup;
    log_gpu_cache_progress(variant_name, "teacher_forced", &result->gpu_cache_after_teacher);
#endif
    if (write_progress_event(trace, "running", "teacher_forced",
                             "phase_complete", 0) != 0) goto cleanup;
    fprintf(stderr, "[ergo-progress] variant=%s phase=teacher_forced status=complete positions=%zu\n",
            variant_name, (size_t)(PROMPT_PREFIX + TEACHER_FORCED_TOKENS));
    fflush(stderr);
    result->teacher_next_position = model.next_position;
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        result->teacher_kv_counts[layer] = model.kv[layer].count;
    copy_outputs(&checkpoint, result->teacher_outputs,
                 PROMPT_PREFIX + TEACHER_FORCED_TOKENS);

    ergo_model_cpu_reset(&model);
    if (model.state != ERGO_MODEL_CPU_FRESH) goto cleanup;
    trace->phase = 1;
    if (write_progress_event(trace, "running", "greedy",
                             "phase_started", 1) != 0) goto cleanup;
    fprintf(stderr, "[ergo-progress] variant=%s phase=greedy status=started cap=%d\n",
            variant_name, GREEDY_TOKENS);
    fflush(stderr);
    if (ergo_model_cpu_greedy(&model, prompt_ids, PROMPT_PREFIX, GREEDY_TOKENS,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            result->generated, GREEDY_TOKENS, &result->generated_count) != 0 ||
        result->generated_count == 0) goto cleanup;
#ifdef ERGO_USE_ROCM
    if (ergo_rocm_backend_get_stats(rocm_backend,
            &result->gpu_cache_after_greedy) != 0) goto cleanup;
    log_gpu_cache_progress(variant_name, "greedy_prefill_and_decode",
                           &result->gpu_cache_after_greedy);
#endif
    trace->progress_status.greedy_tokens_emitted = result->generated_count;
    if (write_progress_event(trace, "running", "greedy",
                             "phase_complete", 0) != 0) goto cleanup;
    int ended_on_eos = 0;
    for (size_t eos = 0; eos < ERGO_TOKEN_FIXTURE_EOS_COUNT; ++eos)
        if (result->generated[result->generated_count - 1] ==
                ergo_token_fixture_eos_ids[eos]) ended_on_eos = 1;
    fprintf(stderr, "[ergo-progress] variant=%s phase=greedy status=complete generated=%zu termination=%s\n",
            variant_name, result->generated_count,
            ended_on_eos ? "eos" : "token_cap");
    fflush(stderr);
    result->greedy_position_count = PROMPT_PREFIX + result->generated_count - 1;
    result->greedy_next_position = model.next_position;
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        result->greedy_kv_counts[layer] = model.kv[layer].count;
    copy_outputs(&checkpoint, result->greedy_outputs, result->greedy_position_count);
    result->source_bytes_read = checkpoint.source_bytes_read;
    result->bf16_weight_slice_reads = checkpoint.bf16_weight_slice_reads;
    result->bf16_weight_cache_skips = checkpoint.bf16_weight_cache_skips;
    result->ejwf_payload_reads = checkpoint.ejwf_payload_reads;
    result->ejwf_payload_cache_skips = checkpoint.ejwf_payload_cache_skips;
    result->output_bytes_read = checkpoint.output_bytes_read;
    result->output_passes = checkpoint.output_passes;
    result->output_head_wall_ns = checkpoint.output_head_wall_ns;
    result->output_weight_read_ns = checkpoint.output_weight_read_ns;
    result->output_head_cache_hits = checkpoint.output_head_cache_hits;
    result->output_head_weight_uploads = checkpoint.output_head_weight_uploads;
    if (write_progress_event(trace, "running", "complete",
                             "variant_complete", 0) != 0) goto cleanup;
    rc = 0;

cleanup:
    if (initialized) ergo_model_cpu_free(&model);
#ifdef ERGO_USE_ROCM
    if (rocm_backend) ergo_rocm_backend_destroy(rocm_backend);
#endif
    if (opened) ergo_checkpoint_model_close(&checkpoint);
    return rc;
}

static void write_variant(FILE *file, const char *name,
                          const variant_result_t *result) {
    fprintf(file,
        "    \"%s\": {\"teacher_forced_next_position\":%zu,\"teacher_forced_kv_counts\":[",
        name, result->teacher_next_position);
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        fprintf(file, "%s%zu", layer ? "," : "", result->teacher_kv_counts[layer]);
    fprintf(file, "],\"teacher_forced_outputs\":[");
    for (size_t i = 0; i < PROMPT_PREFIX + TEACHER_FORCED_TOKENS; ++i) {
        const output_metric_t *m = &result->teacher_outputs[i];
        fprintf(file, "%s{\"position\":%zu,\"argmax\":%u,\"top1_logit\":%.9g,\"top1_logprob\":%.9g,\"target_valid\":%s,\"target_logit\":%.9g,\"target_logprob\":%.9g}",
                i ? "," : "", i, m->argmax, m->top1_logit, m->top1_logprob,
                m->target_valid ? "true" : "false", m->target_logit,
                m->target_logprob);
    }
    fprintf(file, "],\"greedy_generated_count\":%zu,\"greedy_generated_ids\":[",
            result->generated_count);
    for (size_t i = 0; i < result->generated_count; ++i)
        fprintf(file, "%s%u", i ? "," : "", result->generated[i]);
    fprintf(file, "],\"greedy_next_position\":%zu,\"greedy_kv_counts\":[",
            result->greedy_next_position);
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        fprintf(file, "%s%zu", layer ? "," : "", result->greedy_kv_counts[layer]);
    fprintf(file, "],\"greedy_output_positions\":[");
    for (size_t i = 0; i < result->greedy_position_count; ++i) {
        const output_metric_t *m = &result->greedy_outputs[i];
        fprintf(file, "%s{\"position\":%zu,\"argmax\":%u,\"top1_logit\":%.9g,\"top1_logprob\":%.9g}",
                i ? "," : "", i, m->argmax, m->top1_logit, m->top1_logprob);
    }
    if (!result->gpu_cache_stats_valid) {
        fprintf(file,
            "],\"source_bytes_read\":%llu,\"bf16_weight_slice_reads\":%llu,\"bf16_weight_cache_skips\":%llu,\"ejwf_payload_reads\":%llu,\"ejwf_payload_cache_skips\":%llu,\"output_weight_bytes_read\":%llu,\"output_projection_passes\":%llu,\"output_head_wall_ns\":%llu,\"output_weight_read_ns\":%llu,\"output_head_cache_hits\":%llu,\"output_head_weight_uploads\":%llu,\"gpu_weight_cache\":{\"enabled\":false}}",
            (unsigned long long)result->source_bytes_read,
            (unsigned long long)result->bf16_weight_slice_reads,
            (unsigned long long)result->bf16_weight_cache_skips,
            (unsigned long long)result->ejwf_payload_reads,
            (unsigned long long)result->ejwf_payload_cache_skips,
            (unsigned long long)result->output_bytes_read,
            (unsigned long long)result->output_passes,
            (unsigned long long)result->output_head_wall_ns,
            (unsigned long long)result->output_weight_read_ns,
            (unsigned long long)result->output_head_cache_hits,
            (unsigned long long)result->output_head_weight_uploads);
    } else {
        const ergo_compute_backend_stats_t *before = &result->gpu_cache_before;
        const ergo_compute_backend_stats_t *teacher = &result->gpu_cache_after_teacher;
        const ergo_compute_backend_stats_t *greedy = &result->gpu_cache_after_greedy;
        fprintf(file,
            "],\"source_bytes_read\":%llu,\"bf16_weight_slice_reads\":%llu,\"bf16_weight_cache_skips\":%llu,\"ejwf_payload_reads\":%llu,\"ejwf_payload_cache_skips\":%llu,\"output_weight_bytes_read\":%llu,\"output_projection_passes\":%llu,\"output_head_wall_ns\":%llu,\"output_weight_read_ns\":%llu,\"output_head_cache_hits\":%llu,\"output_head_weight_uploads\":%llu,\"gpu_weight_cache\":{\"enabled\":true,\"max_bytes\":%zu,\"gpu_memory_total_bytes\":%zu,\"gpu_memory_free_bytes\":%zu,\"gpu_memory_initial_free_bytes\":%zu,\"gpu_memory_min_free_bytes\":%zu,\"gpu_memory_reserve_bytes\":%zu,\"memory_pressure_evictions\":%llu,\"current_bytes\":%zu,\"device_bytes_current\":%zu,\"device_bytes_peak\":%zu,\"peak_bytes\":%zu,\"scratch_bytes\":%zu,\"scratch_bytes_peak\":%zu,\"transient_bytes_current\":%zu,\"transient_bytes_peak\":%zu,\"device_free_failures\":%llu,\"device_accounting_errors\":%llu,\"transient_uploads\":%llu,\"entries\":%zu,\"max_entries\":%zu,\"ejwf_factor_upload_calls\":%llu,\"ejwf_factor_upload_bytes\":%llu,\"ejwf_input_upload_bytes\":%llu,\"output_head_cache_hits\":%llu,\"output_head_uploads\":%llu,\"output_head_upload_bytes\":%llu,\"bf16_linear_calls\":%llu,\"bf16_kernel_launches\":%llu,\"bf16_input_upload_bytes\":%llu,\"bf16_output_download_bytes\":%llu,\"bf16_weight_upload_calls\":%llu,\"bf16_weight_upload_bytes\":%llu,\"ejwf_forward_calls\":%llu,\"ejwf_kernel_launches\":%llu,\"output_head_gemm_launches\":%llu,\"output_head_reduce_launches\":%llu,\"output_head_input_upload_bytes\":%llu,\"output_head_result_download_bytes\":%llu,\"teacher_forced\":{\"bf16_hits\":%llu,\"bf16_misses\":%llu,\"bf16_evictions\":%llu,\"ejwf_hits\":%llu,\"ejwf_misses\":%llu,\"ejwf_evictions\":%llu},\"greedy_prefill_and_decode\":{\"bf16_hits\":%llu,\"bf16_misses\":%llu,\"bf16_evictions\":%llu,\"ejwf_hits\":%llu,\"ejwf_misses\":%llu,\"ejwf_evictions\":%llu}}}",
            (unsigned long long)result->source_bytes_read,
            (unsigned long long)result->bf16_weight_slice_reads,
            (unsigned long long)result->bf16_weight_cache_skips,
            (unsigned long long)result->ejwf_payload_reads,
            (unsigned long long)result->ejwf_payload_cache_skips,
            (unsigned long long)result->output_bytes_read,
            (unsigned long long)result->output_passes,
            (unsigned long long)result->output_head_wall_ns,
            (unsigned long long)result->output_weight_read_ns,
            (unsigned long long)result->output_head_cache_hits,
            (unsigned long long)result->output_head_weight_uploads,
            greedy->max_bytes, greedy->gpu_memory_total_bytes,
            greedy->gpu_memory_free_bytes, greedy->gpu_memory_initial_free_bytes,
            greedy->gpu_memory_min_free_bytes, greedy->gpu_memory_reserve_bytes,
            (unsigned long long)greedy->memory_pressure_evictions,
            greedy->current_bytes, greedy->device_bytes_current,
            greedy->device_bytes_peak, greedy->peak_bytes,
            greedy->scratch_bytes, greedy->scratch_bytes_peak,
            greedy->transient_bytes_current, greedy->transient_bytes_peak,
            (unsigned long long)greedy->device_free_failures,
            (unsigned long long)greedy->device_accounting_errors,
            (unsigned long long)greedy->transient_uploads, greedy->entries,
            greedy->max_entries,
            (unsigned long long)greedy->ejwf_factor_upload_calls,
            (unsigned long long)greedy->ejwf_factor_upload_bytes,
            (unsigned long long)greedy->ejwf_input_upload_bytes,
            (unsigned long long)greedy->output_head_cache_hits,
            (unsigned long long)greedy->output_head_uploads,
            (unsigned long long)greedy->output_head_upload_bytes,
            (unsigned long long)greedy->bf16_linear_calls,
            (unsigned long long)greedy->bf16_kernel_launches,
            (unsigned long long)greedy->bf16_input_upload_bytes,
            (unsigned long long)greedy->bf16_output_download_bytes,
            (unsigned long long)greedy->bf16_weight_upload_calls,
            (unsigned long long)greedy->bf16_weight_upload_bytes,
            (unsigned long long)greedy->ejwf_forward_calls,
            (unsigned long long)greedy->ejwf_kernel_launches,
            (unsigned long long)greedy->output_head_gemm_launches,
            (unsigned long long)greedy->output_head_reduce_launches,
            (unsigned long long)greedy->output_head_input_upload_bytes,
            (unsigned long long)greedy->output_head_result_download_bytes,
            (unsigned long long)(teacher->bf16_hits - before->bf16_hits),
            (unsigned long long)(teacher->bf16_misses - before->bf16_misses),
            (unsigned long long)(teacher->bf16_evictions - before->bf16_evictions),
            (unsigned long long)(teacher->ejwf_hits - before->ejwf_hits),
            (unsigned long long)(teacher->ejwf_misses - before->ejwf_misses),
            (unsigned long long)(teacher->ejwf_evictions - before->ejwf_evictions),
            (unsigned long long)(greedy->bf16_hits - teacher->bf16_hits),
            (unsigned long long)(greedy->bf16_misses - teacher->bf16_misses),
            (unsigned long long)(greedy->bf16_evictions - teacher->bf16_evictions),
            (unsigned long long)(greedy->ejwf_hits - teacher->ejwf_hits),
            (unsigned long long)(greedy->ejwf_misses - teacher->ejwf_misses),
            (unsigned long long)(greedy->ejwf_evictions - teacher->ejwf_evictions));
    }
}

static int write_report(const char *path, const char *manifest_hex,
                        const variant_result_t *base,
                        const variant_result_t *candidate,
                        const trace_state_t *trace) {
    FILE *file = fopen(path, "wx");
    if (!file) return 0;
    fprintf(file,
        "{\n"
        "  \"status\": \"sequential_bf16_vs_ejwf_bounded_sequence_measurement\",\n"
        "  \"model_layers_executed\": %d,\n"
        "  \"compute_backend\": \"%s\",\n"
        "  \"gpu_cache_stat_scope\": \"per fresh-KV session; greedy session includes prompt prefill plus generation decode; cache persists across model reset\",\n"
        "  \"gpu_cache_memory_policy\": \"effective cache ceiling is min(requested cap, 80%% of initial HIP free memory); pressure LRU evicts to preserve 20%% of initial free memory when possible\",\n"
        "  \"full_model\": false,\n"
        "  \"all_64_decoder_layers_executed\": %s,\n"
        "  \"candidate_overlay_enabled\": true,\n"
        "  \"prompt_tokens_used\": %u,\n"
        "  \"greedy_token_cap\": %u,\n"
        "  \"statistical_scope\": \"one prompt; token-position descriptives, not population inference\",\n"
        "  \"overlay_manifest_sha256\": \"%s\",\n"
        "  \"overlay_manifest_matches_previously_verified_full_sparse_package\": true,\n"
        "  \"candidate_factor_compute\": \"EJWF FP32 accumulation/output with BF16 cast before base expert RMSNorm; no BF16 intermediate round between factor projections\",\n"
        "  \"prompt_fixture_count\": %u,\n"
        "  \"prompt_fixture_sha256\": \"%s\",\n"
        "  \"continuation_fixture_count\": %u,\n"
        "  \"continuation_fixture_sha256\": \"%s\",\n"
        "  \"generation_config_sha256\": \"%s\",\n"
        "  \"generation_eos_token_ids\": [1,248],\n"
        "  \"variants\": {\n",
        PREFIX_LAYERS,
        COMPUTE_BACKEND,
        PREFIX_LAYERS == 64 ? "true" : "false",
        (unsigned)PROMPT_PREFIX,
        (unsigned)GREEDY_TOKENS,
        manifest_hex,
        (unsigned)ERGO_TOKEN_FIXTURE_PROMPT_COUNT,
        ERGO_TOKEN_FIXTURE_PROMPT_SHA256,
        (unsigned)ERGO_TOKEN_FIXTURE_CONTINUATION_COUNT,
        ERGO_TOKEN_FIXTURE_CONTINUATION_SHA256,
        ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256);
    write_variant(file, "bf16", base);
    fprintf(file, ",\n");
    write_variant(file, "ejwf_candidate", candidate);
    fprintf(file, "\n  },\n  \"per_layer_comparison\": [");
    int emitted = 0;
    int first_divergence[PHASES][POSITIONS];
    for (size_t phase = 0; phase < PHASES; ++phase)
        for (size_t pos = 0; pos < POSITIONS; ++pos) first_divergence[phase][pos] = -1;
    for (size_t phase = 0; phase < PHASES; ++phase) {
        for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer) {
            for (size_t pos = 0; pos < POSITIONS; ++pos) {
                const layer_delta_t *m = &trace->metrics[phase][layer][pos];
                if (!m->seen) continue;
                if (first_divergence[phase][pos] < 0 && !m->hidden_exact_equal)
                    first_divergence[phase][pos] = (int)layer;
                fprintf(file,
                    "%s{\"phase\":\"%s\",\"layer\":%zu,\"position\":%zu,\"hidden_max_abs\":%.9g,\"hidden_relative_l2\":%.9g,\"hidden_cosine\":%.9g,\"hidden_exact_equal\":%s,\"route_id_mismatches\":%zu,\"route_weight_max_abs\":%.9g,\"routes_exact_equal\":%s}",
                    emitted++ ? "," : "", phase ? "greedy" : "teacher_forced",
                    layer, pos, m->max_abs, m->relative_l2, m->cosine,
                    m->hidden_exact_equal ? "true" : "false",
                    m->route_id_mismatches, m->route_weight_max_abs,
                    m->routes_exact_equal ? "true" : "false");
            }
        }
    }
    fprintf(file, "],\n  \"first_nonidentical_hidden_layer_by_phase_position\": [");
    emitted = 0;
    for (size_t phase = 0; phase < PHASES; ++phase)
        for (size_t pos = 0; pos < POSITIONS; ++pos)
            if (trace->base_seen[phase][0][pos] &&
                trace->metrics[phase][0][pos].seen)
                fprintf(file, "%s{\"phase\":\"%s\",\"position\":%zu,\"layer\":%d}",
                        emitted++ ? "," : "", phase ? "greedy" : "teacher_forced",
                        pos, first_divergence[phase][pos]);
    int greedy_first_diff = -1;
    size_t compare_n = base->generated_count < candidate->generated_count
        ? base->generated_count : candidate->generated_count;
    for (size_t i = 0; i < compare_n; ++i)
        if (base->generated[i] != candidate->generated[i]) { greedy_first_diff = (int)i; break; }
    if (greedy_first_diff < 0 && base->generated_count != candidate->generated_count)
        greedy_first_diff = (int)compare_n;
    fprintf(file,
        "],\n  \"greedy_first_token_divergence_index\": %d,\n"
        "  \"limitations\": [\n"
        "    \"%s\",\n"
        "    \"%s\",\n"
        "    \"one deterministic prompt only; token-position statistics are descriptive, not a significance test\",\n"
        "    \"the overlay manifest hash is pinned to a previously full-verified package; each selected EJWF file is revalidated by header, identity, and CRC during read\",\n"
        "    \"no full base Safetensors shard hash inventory was verified; package provenance binds config/index and per-expert slice hashes\",\n"
        "    \"measurement only; no tolerance, parity pass, or answer-quality claim\"\n"
        "  ]\n}\n", greedy_first_diff, LAYER_SCOPE_LIMITATION,
        BACKEND_LIMITATION);
    if (ferror(file)) { fclose(file); return 0; }
    return fclose(file) == 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <checkpoint-dir> <full-ejwf-overlay-dir> <fresh-report.json>\n", argv[0]);
        return 2;
    }
    fprintf(stderr, "[ergo-progress] compute_backend=%s\n", COMPUTE_BACKEND);
    fflush(stderr);
#ifdef ERGO_USE_ROCM
    if (!ergo_rocm_device_available()) {
        fprintf(stderr, "ROCm backend requested but no HIP device is available\n");
        return 3;
    }
#endif
    char progress_path[4096];
    int progress_path_len = snprintf(progress_path, sizeof(progress_path),
                                    "%s.progress.json", argv[3]);
    if (!fresh_path(argv[3]) || progress_path_len < 0 ||
        (size_t)progress_path_len >= sizeof(progress_path) ||
        !fresh_path(progress_path) || !verify_token_fixture()) {
        fprintf(stderr, "report or progress path is not fresh, or tokenizer fixture identity failed\n");
        return 2;
    }
    char manifest_hex[65];
    if (!verify_overlay_manifest(argv[2], manifest_hex) ||
        !verify_generation_config(argv[1])) {
        fprintf(stderr, "overlay manifest or generation-config identity mismatch\n");
        return 3;
    }
    uint32_t prompt_ids[PROMPT_PREFIX];
    int64_t targets[PROMPT_PREFIX];
    if (PROMPT_PREFIX != ERGO_TOKEN_FIXTURE_PROMPT_COUNT) {
        fprintf(stderr, "compiled prompt length differs from pinned fixture\n");
        return 2;
    }
    for (size_t i = 0; i < PROMPT_PREFIX; ++i) {
        prompt_ids[i] = ergo_token_fixture_prompt[i];
        targets[i] = (i + 1 < PROMPT_PREFIX)
            ? (int64_t)ergo_token_fixture_prompt[i + 1]
            : (int64_t)ergo_token_fixture_continuation[0];
    }
    size_t baseline_elements = (size_t)PHASES * PREFIX_LAYERS * POSITIONS * HIDDEN;
    float *base_hidden = calloc(baseline_elements, sizeof(float));
    if (!base_hidden) return 4;
    trace_state_t trace;
    memset(&trace, 0, sizeof(trace));
    trace.base_hidden = base_hidden;
    trace.progress_status.path = progress_path;
    trace.progress_status.prompt_tokens_total = PROMPT_PREFIX;
    trace.progress_status.continuation_inputs_total = TEACHER_FORCED_TOKENS;
    trace.progress_status.greedy_token_cap = GREEDY_TOKENS;
    fprintf(stderr, "[ergo-progress] status_sidecar=%s.progress.json schema_version=1\n", argv[3]);
    fflush(stderr);
    variant_result_t base, candidate;
    memset(&base, 0, sizeof(base));
    memset(&candidate, 0, sizeof(candidate));

    if (run_variant(argv[1], argv[2], ERGO_WEIGHT_SOURCE_BF16,
            prompt_ids, targets, &trace, &base) != 0) {
        const char *failed_phase = trace.progress_status.phase
            ? trace.progress_status.phase : "initializing";
        (void)write_progress_event(&trace, "failed", failed_phase,
                                   "run_failed", 0);
        fprintf(stderr, "BF16 full-prompt 64-layer run failed\n");
        free(base_hidden);
        return 1;
    }
    if (run_variant(argv[1], argv[2], ERGO_WEIGHT_SOURCE_EJWF,
            prompt_ids, targets, &trace, &candidate) != 0) {
        const char *failed_phase = trace.progress_status.phase
            ? trace.progress_status.phase : "initializing";
        (void)write_progress_event(&trace, "failed", failed_phase,
                                   "run_failed", 0);
        fprintf(stderr, "strict EJWF candidate full-prompt 64-layer run failed\n");
        free(base_hidden);
        return 1;
    }
    if (!write_report(argv[3], manifest_hex, &base, &candidate, &trace)) {
        (void)write_progress_event(&trace, "failed", "complete",
                                   "run_failed", 0);
        fprintf(stderr, "fresh comparison report write failed: %s\n", argv[3]);
        free(base_hidden);
        return 1;
    }
    if (write_progress_event(&trace, "completed", "complete",
                             "run_complete", 0) != 0) {
        fprintf(stderr, "comparison report exists, but progress sidecar finalization failed\n");
        free(base_hidden);
        return 1;
    }
    printf("sequential_prefix_comparison_complete bf16_passes=%llu ejwf_passes=%llu report=%s\n",
           (unsigned long long)base.output_passes,
           (unsigned long long)candidate.output_passes, argv[3]);
    free(base_hidden);
    return 0;
}
