#define _XOPEN_SOURCE 700
#define _POSIX_C_SOURCE 200809L
#include "../ergo/checkpoint_model.h"
#ifdef ERGO_USE_ROCM
#include "../ergo/rocm_linear.h"
#endif
#include "../ergo/sha256.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define LAYERS 64u
#define OUTPUT_CHUNK_ROWS 2u
#ifndef ERGO_PROBE_PREFILL_CHUNK_ROWS
#define ERGO_PROBE_PREFILL_CHUNK_ROWS 2u
#endif
#define CHUNK_ROWS ERGO_PROBE_PREFILL_CHUNK_ROWS
#define PROGRESS_INTERVAL 8u

typedef struct {
    ergo_checkpoint_model_t *checkpoint;
    FILE *trace;
    const char *status_path;
    size_t prompt_count;
    size_t max_new_tokens;
    size_t emitted;
    size_t argmax_matches;
    uint32_t last_token_id;
    uint32_t eos_target_id;
} probe_state_t;

static int parse_size(const char *text, size_t *value) {
    if (!text || !*text || !value || *text == '-') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(text, &end, 10);
    if (errno || !end || *end || parsed > SIZE_MAX) return 0;
    *value = (size_t)parsed;
    return 1;
}

static int read_ids(size_t *count, uint32_t **ids) {
    if (!count || !ids || scanf("%zu", count) != 1 || *count == 0 ||
        *count > 1000000u) return -1;
    *ids = calloc(*count, sizeof(**ids));
    if (!*ids) return -1;
    for (size_t i = 0; i < *count; ++i) {
        unsigned long long value;
        if (scanf("%llu", &value) != 1 || value > UINT32_MAX) {
            free(*ids);
            *ids = NULL;
            return -1;
        }
        (*ids)[i] = (uint32_t)value;
    }
    return 0;
}

static int write_status(const probe_state_t *state, const char *status,
                        const char *phase, const char *finish_reason) {
    if (!state || !state->status_path) return -1;
    char temporary[4096];
    int n = snprintf(temporary, sizeof(temporary), "%s.tmp.%ld",
                     state->status_path, (long)getpid());
    if (n < 0 || (size_t)n >= sizeof(temporary)) return -1;
    int fd = open(temporary, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    FILE *file = fdopen(fd, "w");
    if (!file) {
        close(fd);
        unlink(temporary);
        return -1;
    }
    const char *finish_json = "null";
    if (finish_reason && strcmp(finish_reason, "eos") == 0)
        finish_json = "\"eos\"";
    else if (finish_reason && strcmp(finish_reason, "length") == 0)
        finish_json = "\"length\"";
    fprintf(file,
            "{\"status\":\"%s\",\"phase\":\"%s\","
            "\"tokens_emitted\":%zu,\"token_cap\":%zu,"
            "\"argmax_matches\":%zu,\"last_token_id\":%u,"
            "\"finish_reason\":%s}\n",
            status, phase, state->emitted, state->max_new_tokens,
            state->argmax_matches, state->last_token_id, finish_json);
    int ok = fflush(file) == 0 && fsync(fd) == 0;
    if (fclose(file) != 0) ok = 0;
    if (!ok || rename(temporary, state->status_path) != 0) {
        unlink(temporary);
        return -1;
    }
    return 0;
}

static int token_is_eos(uint32_t token, const uint32_t *eos_ids,
                        size_t eos_count) {
    for (size_t i = 0; i < eos_count; ++i)
        if (token == eos_ids[i]) return 1;
    return 0;
}

static int trace_token(void *opaque, uint32_t token_id, size_t step) {
    probe_state_t *state = opaque;
    if (!state || !state->checkpoint || !state->trace ||
        step != state->emitted || state->prompt_count == 0) return -1;
    size_t position = state->prompt_count - 1 + step;
    if (position >= state->checkpoint->max_context) return -1;

    uint32_t argmax_id = state->checkpoint->last_argmax[position];
    float top1_logit = state->checkpoint->last_top1_logit[position];
    float eos_logit = state->checkpoint->last_target_logit[position];
    float logsumexp = state->checkpoint->last_logsumexp[position];
    int target_valid = state->checkpoint->last_target_valid[position] != 0;
    int matches = token_id == argmax_id;
    if (!target_valid || !isfinite(top1_logit) || !isfinite(eos_logit) ||
        !isfinite(logsumexp)) return -1;

    fprintf(state->trace,
            "{\"type\":\"token\",\"step\":%zu,\"position\":%zu,"
            "\"selected_id\":%u,\"argmax_id\":%u,\"argmax_matches\":%s,"
            "\"top1_logit\":%.9g,\"top1_logprob\":%.9g,"
            "\"eos_target_id\":%u,\"eos_logit\":%.9g,"
            "\"eos_logprob\":%.9g,\"top1_minus_eos_logit\":%.9g}\n",
            step, position, token_id, argmax_id, matches ? "true" : "false",
            top1_logit, top1_logit - logsumexp, state->eos_target_id,
            eos_logit, eos_logit - logsumexp, top1_logit - eos_logit);
    if (fflush(state->trace) != 0) return -1;

    state->emitted++;
    state->last_token_id = token_id;
    if (matches) state->argmax_matches++;
    if (!matches) {
        write_status(state, "failed", "argmax_mismatch", NULL);
        return -1;
    }
    if (state->emitted % PROGRESS_INTERVAL == 0) {
        if (write_status(state, "running", "greedy", NULL) != 0) return -1;
        fprintf(stderr, "[ergo-logit-probe] emitted=%zu/%zu argmax_matches=%zu\n",
                state->emitted, state->max_new_tokens, state->argmax_matches);
        fflush(stderr);
    }
    return ERGO_MODEL_CPU_STREAM_CONTINUE;
}

static void print_usage(const char *program) {
    fprintf(stderr,
        "usage: %s <model-dir> <overlay-dir> <bf16|ejwf_mxfp4> "
        "<context-limit> <max-new-tokens> <eos-score-id> <trace.jsonl> <status.json>\n"
        "stdin: <eos-count> <eos-id>... <prompt-count> <prompt-id>...\n",
        program);
}

int main(int argc, char **argv) {
    if (argc != 9) {
        print_usage(argv[0]);
        return 2;
    }
#ifndef ERGO_USE_ROCM
    fprintf(stderr, "probe must be built with ERGO_USE_ROCM for the pinned GPU path\n");
    return 2;
#else
    const char *model_dir = argv[1];
    const char *overlay_dir = argv[2];
    const char *source_name = argv[3];
    size_t context_limit, max_new_tokens, score_id_value;
    if (!parse_size(argv[4], &context_limit) ||
        !parse_size(argv[5], &max_new_tokens) ||
        !parse_size(argv[6], &score_id_value) || score_id_value > UINT32_MAX) {
        print_usage(argv[0]);
        return 2;
    }
    ergo_weight_source_t source;
    if (strcmp(source_name, "bf16") == 0)
        source = ERGO_WEIGHT_SOURCE_BF16;
    else if (strcmp(source_name, "ejwf_mxfp4") == 0)
        source = ERGO_WEIGHT_SOURCE_EJWF_MXFP4;
    else {
        print_usage(argv[0]);
        return 2;
    }

    size_t eos_count = 0, prompt_count = 0;
    uint32_t *eos_ids = NULL, *prompt_ids = NULL;
    if (read_ids(&eos_count, &eos_ids) != 0 ||
        read_ids(&prompt_count, &prompt_ids) != 0) {
        fprintf(stderr, "invalid EOS/prompt ID stream\n");
        free(eos_ids);
        free(prompt_ids);
        return 2;
    }
    int trailing_data = 0;
    int ch;
    while ((ch = getchar()) != EOF)
        if (!isspace((unsigned char)ch)) trailing_data = 1;
    if (ferror(stdin) || trailing_data) {
        fprintf(stderr, "invalid trailing data in EOS/prompt ID stream\n");
        free(eos_ids);
        free(prompt_ids);
        return 2;
    }
    int score_id_is_eos = 0;
    for (size_t i = 0; i < eos_count; ++i)
        if (eos_ids[i] == (uint32_t)score_id_value) score_id_is_eos = 1;
    if (!score_id_is_eos || context_limit == 0 || max_new_tokens == 0 ||
        prompt_count > context_limit ||
        max_new_tokens > context_limit - prompt_count) {
        fprintf(stderr, "EOS score ID or prompt-plus-output context is invalid\n");
        free(eos_ids);
        free(prompt_ids);
        return 2;
    }

    int trace_fd = open(argv[7], O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (trace_fd < 0) {
        perror("open trace file");
        free(eos_ids);
        free(prompt_ids);
        return 2;
    }
    FILE *trace = fdopen(trace_fd, "w");
    if (!trace) {
        close(trace_fd);
        unlink(argv[7]);
        free(eos_ids);
        free(prompt_ids);
        return 2;
    }

    ergo_checkpoint_model_t checkpoint;
    ergo_model_cpu_t model;
    ergo_rocm_backend_t *rocm = NULL;
    ergo_compute_backend_t compute = {0};
    memset(&checkpoint, 0, sizeof(checkpoint));
    memset(&model, 0, sizeof(model));
    probe_state_t state = {
        .trace = trace,
        .status_path = argv[8],
        .prompt_count = prompt_count,
        .max_new_tokens = max_new_tokens,
        .eos_target_id = (uint32_t)score_id_value,
    };
    int opened = 0, initialized = 0, result = 1;
    if (write_status(&state, "running", "loading", NULL) != 0) goto cleanup;
    if (!ergo_rocm_device_available() ||
        ergo_checkpoint_model_open_source(&checkpoint, model_dir, overlay_dir,
                source, LAYERS, context_limit, OUTPUT_CHUNK_ROWS) != 0) {
        fprintf(stderr, "failed to open selected model/source\n");
        goto cleanup;
    }
    opened = 1;
    state.checkpoint = &checkpoint;
    ergo_model_cpu_config_t config;
    ergo_checkpoint_model_make_config(&checkpoint, CHUNK_ROWS, &config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    if (ergo_model_cpu_init(&model, &config, &callbacks, &checkpoint) != 0)
        goto cleanup;
    initialized = 1;
    rocm = ergo_rocm_backend_create((size_t)-1, checkpoint.config_sha256,
                                    checkpoint.index_sha256);
    if (!rocm) goto cleanup;
    compute = ergo_rocm_backend_interface(rocm);
    ergo_model_cpu_set_compute_backend(&model, &compute);
    ergo_checkpoint_model_set_compute_backend(&checkpoint, &compute);

    char config_sha256[65], index_sha256[65];
    ergo_sha256_hex(checkpoint.config_sha256, config_sha256);
    ergo_sha256_hex(checkpoint.index_sha256, index_sha256);
    fprintf(trace,
            "{\"type\":\"header\",\"source\":\"%s\","
            "\"context_limit\":%zu,\"prompt_tokens\":%zu,"
            "\"max_new_tokens\":%zu,\"prefill_chunk_rows\":%u,\"eos_ids\":[",
            source_name, context_limit, prompt_count, max_new_tokens,
            (unsigned)CHUNK_ROWS);
    for (size_t i = 0; i < eos_count; ++i)
        fprintf(trace, "%s%u", i ? "," : "", eos_ids[i]);
    fprintf(trace,
            "],\"eos_score_id\":%u,\"config_sha256\":\"%s\","
            "\"index_sha256\":\"%s\"}\n",
            (uint32_t)score_id_value, config_sha256, index_sha256);
    if (fflush(trace) != 0) goto cleanup;
    if (write_status(&state, "running", "greedy", NULL) != 0) goto cleanup;

    size_t output_count = 0;
    if (ergo_model_cpu_greedy_stream_with_target_logit(&model, prompt_ids,
            prompt_count, max_new_tokens, eos_ids, eos_count,
            (int64_t)score_id_value, trace_token, &state, &output_count) != 0 ||
        output_count != state.emitted || state.argmax_matches != state.emitted) {
        fprintf(stderr, "greedy trace failed; selected/argmax counts disagree\n");
        goto cleanup;
    }
    const char *finish_reason = token_is_eos(state.last_token_id, eos_ids,
            eos_count) ? "eos" : "length";
    fprintf(trace,
            "{\"type\":\"summary\",\"generated_tokens\":%zu,"
            "\"argmax_matches\":%zu,\"finish_reason\":\"%s\"}\n",
            state.emitted, state.argmax_matches, finish_reason);
    fprintf(trace,
            "{\"type\":\"runtime_metrics\","
            "\"source_bytes_read\":%llu,\"bf16_weight_slice_reads\":%llu,"
            "\"bf16_weight_slice_bytes\":%llu,\"bf16_weight_cache_skips\":%llu,"
            "\"static_weight_source_reads\":%llu,\"static_weight_source_bytes\":%llu,"
            "\"static_weight_cache_hits\":%llu,\"host_layer_cache_bytes\":%zu,"
            "\"expert_load_calls\":%llu,\"expert_load_wall_ns\":%llu,"
            "\"expert_norm_cache_hits\":%llu,\"expert_norm_cache_misses\":%llu,"
            "\"prefetch_advice_calls\":%llu,\"prefetch_advised_bytes\":%llu,"
            "\"prefetch_advice_wall_ns\":%llu,\"prefetch_failures\":%llu,"
            "\"prefetch_willneed_failures\":%llu,"
            "\"provider_read_ahead_batches\":%llu,"
            "\"provider_read_ahead_bytes_read\":%llu}\n",
            (unsigned long long)checkpoint.source_bytes_read,
            (unsigned long long)checkpoint.bf16_weight_slice_reads,
            (unsigned long long)checkpoint.bf16_weight_slice_bytes,
            (unsigned long long)checkpoint.bf16_weight_cache_skips,
            (unsigned long long)checkpoint.static_weight_source_reads,
            (unsigned long long)checkpoint.static_weight_source_bytes,
            (unsigned long long)checkpoint.static_weight_cache_hits,
            checkpoint.host_layer_cache_bytes,
            (unsigned long long)checkpoint.expert_load_calls,
            (unsigned long long)checkpoint.expert_load_wall_ns,
            (unsigned long long)checkpoint.expert_norm_cache_hits,
            (unsigned long long)checkpoint.expert_norm_cache_misses,
            (unsigned long long)checkpoint.prefetch_advice_calls,
            (unsigned long long)checkpoint.prefetch_advised_bytes,
            (unsigned long long)checkpoint.prefetch_advice_wall_ns,
            (unsigned long long)checkpoint.prefetch_failures,
            (unsigned long long)checkpoint.prefetch_advice_willneed_failures,
            (unsigned long long)checkpoint.provider_read_ahead_batches,
            (unsigned long long)checkpoint.provider_read_ahead_bytes_read);
    if (fflush(trace) != 0 || write_status(&state, "completed", "done",
            finish_reason) != 0)
        goto cleanup;
    result = 0;

cleanup:
    if (result != 0) write_status(&state, "failed", "error", NULL);
    if (initialized) ergo_model_cpu_free(&model);
    if (rocm) ergo_rocm_backend_destroy(rocm);
    if (opened) ergo_checkpoint_model_close(&checkpoint);
    if (fclose(trace) != 0 && result == 0) result = 1;
    free(eos_ids);
    free(prompt_ids);
    return result;
#endif
}
