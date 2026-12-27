#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700

#include "ergo/checkpoint_model.h"
#include "ergo/rocm_linear.h"
#include "ergo/sha256.h"

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 64u
#define DEFAULT_CONTEXT_LIMIT 65536u
#define MAX_CONTEXT_LIMIT 65536u
#define MIN_CONTEXT_LIMIT 2u
#define OUTPUT_CHUNK_ROWS 2u
#ifndef ERGO_PREFILL_CHUNK_ROWS
#define ERGO_PREFILL_CHUNK_ROWS 52u
#endif
#define EXPECTED_CONFIG_SHA256 \
    "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b"
#define EXPECTED_SOURCE_INDEX_SHA256 \
    "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e"
#define EXPECTED_GENERATION_CONFIG_SHA256 \
    "b769a629ffad9bd136f50c70322ab3fa97c965d7d24712db7abc784e56db6356"

/*
 * Protocol framing (all stdout is protocol; diagnostics go to stderr):
 *   READY context_limit vocab_size\n
 *   REQ prompt_count max_new_tokens eos_count\n
 *   <prompt_count little-endian uint32 token IDs><eos_count little-endian IDs>
 *   PREFILL duration_ns\n (immediately before the first TOKEN)
 *   TOKEN id zero_based_index\n
 *   <parent writes exactly one CONTINUE\n or CANCEL\n after each TOKEN>
 *   DONE completion_count prefill_ns total_ns status ended_on_eos\n
 * The binary arrays have no separators; the next request line starts directly
 * after the last EOS uint32. A malformed or truncated frame/control is fatal
 * (the process exits rather than risk interpreting a desynchronized stream).
 * CANCEL stops after the already-emitted token; DONE reports that token in the
 * count. Each completed/cancelled request resets KV before the next request,
 * while the model, package, ROCm backend, and bounded weight cache stay open.
 * prefill_ns ends at the final prompt row's callback in the last layer. It is
 * a monotonic-clock boundary measurement, not an isolated kernel duration.
 */

typedef struct {
    size_t prompt_count;
    const uint32_t *eos_ids;
    size_t eos_count;
    uint64_t inference_start_ns;
    uint64_t prefill_boundary_ns;
    int prefill_sent;
    int clock_failed;
    int protocol_failed;
    uint32_t last_token;
    int has_token;
} request_state_t;

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) +
           (uint64_t)ts.tv_nsec;
}

static int parse_decimal(const char **cursor, uint64_t *value) {
    const char *p = *cursor;
    if (*p < '0' || *p > '9') return 0;
    uint64_t n = 0;
    do {
        unsigned digit = (unsigned)(*p - '0');
        if (n > (UINT64_MAX - digit) / 10u) return 0;
        n = n * 10u + digit;
        ++p;
    } while (*p >= '0' && *p <= '9');
    *cursor = p;
    *value = n;
    return 1;
}

static int parse_context_limit(const char *text, size_t *context_limit) {
    const char *p = text;
    uint64_t value;
    if (!parse_decimal(&p, &value) || *p != '\0' ||
        value < MIN_CONTEXT_LIMIT || value > MAX_CONTEXT_LIMIT) return 0;
    *context_limit = (size_t)value;
    return 1;
}

/* A protocol line must be newline-terminated and fit completely in the buffer. */
static int read_line(char *buffer, size_t capacity) {
    if (!fgets(buffer, (int)capacity, stdin))
        return feof(stdin) ? 0 : -1;
    size_t length = strlen(buffer);
    if (length == 0 || buffer[length - 1] != '\n') return -1;
    buffer[length - 1] = '\0';
    return 1;
}

static int parse_request_line(const char *line, uint64_t fields[3]) {
    if (strncmp(line, "REQ ", 4) != 0) return 0;
    const char *p = line + 4;
    for (size_t i = 0; i < 3; ++i) {
        if (!parse_decimal(&p, &fields[i])) return 0;
        if (i < 2) {
            if (*p != ' ') return 0;
            ++p;
        }
    }
    return *p == '\0';
}

static int read_u32_le_array(uint32_t *values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint8_t bytes[4];
        if (fread(bytes, 1, sizeof(bytes), stdin) != sizeof(bytes)) return 0;
        values[i] = (uint32_t)bytes[0] |
                    ((uint32_t)bytes[1] << 8) |
                    ((uint32_t)bytes[2] << 16) |
                    ((uint32_t)bytes[3] << 24);
    }
    return 1;
}

static int verify_file_sha256(const char *path, const char *expected) {
    uint8_t digest[32];
    char hex[65];
    if (ergo_sha256_file(path, digest) != 0) return 0;
    ergo_sha256_hex(digest, hex);
    return strcmp(hex, expected) == 0;
}

static int verify_package_identity(const char *package_dir,
                                   const ergo_checkpoint_model_t *checkpoint) {
    char path[4096], config_hex[65], source_index_hex[65];
    int n = snprintf(path, sizeof(path), "%s/generation_config.json",
                     package_dir);
    if (n < 0 || (size_t)n >= sizeof(path) ||
        !verify_file_sha256(path, EXPECTED_GENERATION_CONFIG_SHA256)) return 0;
    ergo_sha256_hex(checkpoint->config_sha256, config_hex);
    ergo_sha256_hex(checkpoint->weight_provider.mxfp4_source_base_index_sha256,
                    source_index_hex);
    return strcmp(config_hex, EXPECTED_CONFIG_SHA256) == 0 &&
           strcmp(source_index_hex, EXPECTED_SOURCE_INDEX_SHA256) == 0;
}

static int layer_trace(void *opaque, size_t layer_id,
                       const uint64_t *positions, const float *hidden_f32,
                       size_t rows, size_t hidden_size,
                       const ergo_moe_trace_t *moe_trace) {
    (void)hidden_f32;
    (void)moe_trace;
    request_state_t *state = opaque;
    if (!state || !positions || rows == 0 || layer_id >= LAYERS ||
        hidden_size != 8192) return -1;
    if (layer_id + 1 == LAYERS &&
        positions[rows - 1] == (uint64_t)(state->prompt_count - 1)) {
        state->prefill_boundary_ns = monotonic_ns();
        if (state->prefill_boundary_ns == 0) {
            state->clock_failed = 1;
            return -1;
        }
    }
    return 0;
}

static int token_is_eos(uint32_t token_id, const request_state_t *state) {
    for (size_t i = 0; i < state->eos_count; ++i)
        if (token_id == state->eos_ids[i]) return 1;
    return 0;
}

static int stream_token(void *opaque, uint32_t token_id, size_t token_index) {
    request_state_t *state = opaque;
    if (!state) return -1;
    if (!state->prefill_sent) {
        if (state->prefill_boundary_ns < state->inference_start_ns ||
            fprintf(stdout, "PREFILL %" PRIu64 "\n", state->prefill_boundary_ns -
                    state->inference_start_ns) < 0) {
            state->protocol_failed = 1;
            return -1;
        }
        state->prefill_sent = 1;
    }
    if (fprintf(stdout, "TOKEN %" PRIu32 " %zu\n", token_id, token_index) < 0 ||
        fflush(stdout) != 0) {
        state->protocol_failed = 1;
        return -1;
    }
    state->last_token = token_id;
    state->has_token = 1;

    char line[64];
    int read_result = read_line(line, sizeof(line));
    if (read_result != 1) {
        state->protocol_failed = 1;
        return -1;
    }
    if (strcmp(line, "CONTINUE") == 0)
        return ERGO_MODEL_CPU_STREAM_CONTINUE;
    if (strcmp(line, "CANCEL") == 0)
        return ERGO_MODEL_CPU_STREAM_CANCEL;
    state->protocol_failed = 1;
    return -1;
}

static int process_request(ergo_model_cpu_t *model, request_state_t *state,
                           const uint32_t *prompt_ids, size_t prompt_count,
                           size_t max_new_tokens, const uint32_t *eos_ids,
                           size_t eos_count) {
    ergo_model_cpu_reset(model);
    if (model->state != ERGO_MODEL_CPU_FRESH) {
        fprintf(stderr, "failed to reset model KV state\n");
        return 0;
    }

    memset(state, 0, sizeof(*state));
    state->prompt_count = prompt_count;
    state->eos_ids = eos_ids;
    state->eos_count = eos_count;
    uint64_t inference_start_ns = monotonic_ns();
    if (inference_start_ns == 0) {
        fprintf(stderr, "monotonic clock unavailable\n");
        return 0;
    }
    state->inference_start_ns = inference_start_ns;

    size_t completion_count = 0;
    int result = ergo_model_cpu_greedy_stream(model, prompt_ids, prompt_count,
        max_new_tokens, eos_ids, eos_count, stream_token, state,
        &completion_count);
    uint64_t inference_end_ns = monotonic_ns();
    if (inference_end_ns == 0 || result < 0 || state->clock_failed ||
        state->protocol_failed || completion_count == 0 ||
        state->prefill_boundary_ns < inference_start_ns ||
        state->prefill_boundary_ns > inference_end_ns) {
        fprintf(stderr, "request inference or stream protocol failed\n");
        return 0;
    }

    int ended_on_eos = state->has_token && token_is_eos(state->last_token, state);
    const char *status = result == ERGO_MODEL_CPU_STREAM_CANCEL
        ? "cancelled" : "ok";
    uint64_t prefill_ns = state->prefill_boundary_ns - inference_start_ns;
    uint64_t total_ns = inference_end_ns - inference_start_ns;
    if (printf("DONE %zu %" PRIu64 " %" PRIu64 " %s %d\n",
               completion_count, prefill_ns, total_ns, status,
               ended_on_eos) < 0 || fflush(stdout) != 0) {
        fprintf(stderr, "failed to write DONE frame\n");
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s <ejwf-mxfp4-package> [context_limit]\n",
                argv[0]);
        return 2;
    }
    size_t context_limit = DEFAULT_CONTEXT_LIMIT;
    if (argc == 3 && !parse_context_limit(argv[2], &context_limit)) {
        fprintf(stderr, "context_limit must be an integer from %u to %u\n",
                MIN_CONTEXT_LIMIT, MAX_CONTEXT_LIMIT);
        return 2;
    }

    char package_real[4096];
    if (!realpath(argv[1], package_real)) {
        fprintf(stderr, "cannot resolve package path: %s\n", strerror(errno));
        return 2;
    }

    ergo_checkpoint_model_t checkpoint;
    ergo_model_cpu_t model;
    ergo_rocm_backend_t *rocm = NULL;
    ergo_compute_backend_t compute = {0};
    memset(&checkpoint, 0, sizeof(checkpoint));
    memset(&model, 0, sizeof(model));
    int opened = 0;
    int initialized = 0;
    int result = 1;
    request_state_t request = {0};

    if (!ergo_rocm_device_available() ||
        ergo_checkpoint_model_open_source(&checkpoint, package_real, package_real,
            ERGO_WEIGHT_SOURCE_EJWF_MXFP4, LAYERS, context_limit,
            OUTPUT_CHUNK_ROWS) != 0) {
        fprintf(stderr, "failed to open EJWF-MXFP4 package on ROCm\n");
        goto cleanup;
    }
    opened = 1;
    if (!verify_package_identity(package_real, &checkpoint)) {
        fprintf(stderr, "package identity differs from the pinned EJWF-MXFP4 checkpoint\n");
        goto cleanup;
    }

    ergo_model_cpu_config_t model_config;
    ergo_checkpoint_model_make_config(&checkpoint, ERGO_PREFILL_CHUNK_ROWS,
                                      &model_config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    if (ergo_model_cpu_init(&model, &model_config, &callbacks, &checkpoint) != 0) {
        fprintf(stderr, "failed to initialize model/KV cache\n");
        goto cleanup;
    }
    initialized = 1;
    rocm = ergo_rocm_backend_create((size_t)-1, checkpoint.config_sha256,
                                    checkpoint.index_sha256);
    if (!rocm) {
        fprintf(stderr, "failed to initialize persistent ROCm backend\n");
        goto cleanup;
    }
    compute = ergo_rocm_backend_interface(rocm);
    ergo_model_cpu_set_compute_backend(&model, &compute);
    ergo_checkpoint_model_set_compute_backend(&checkpoint, &compute);
    ergo_model_cpu_set_layer_trace(&model, layer_trace, &request);

    if (printf("READY %zu %zu\n", context_limit, model.config.vocab_size) < 0 ||
        fflush(stdout) != 0) {
        fprintf(stderr, "failed to write READY frame\n");
        goto cleanup;
    }

    for (;;) {
        char line[256];
        int line_result = read_line(line, sizeof(line));
        if (line_result == 0) {
            result = 0;
            break;
        }
        if (line_result < 0) {
            fprintf(stderr, "malformed or truncated request line\n");
            break;
        }
        uint64_t fields[3];
        if (!parse_request_line(line, fields) || fields[0] == 0 ||
            fields[1] == 0 || fields[0] > context_limit ||
            fields[1] > context_limit ||
            fields[0] + fields[1] > context_limit ||
            fields[2] > model.config.vocab_size) {
            fprintf(stderr, "invalid request counts or context bound\n");
            break;
        }
        size_t prompt_count = (size_t)fields[0];
        size_t max_new_tokens = (size_t)fields[1];
        size_t eos_count = (size_t)fields[2];
        uint32_t *prompt_ids = malloc(prompt_count * sizeof(*prompt_ids));
        uint32_t *eos_ids = eos_count ? malloc(eos_count * sizeof(*eos_ids)) : NULL;
        if (!prompt_ids || (eos_count && !eos_ids)) {
            fprintf(stderr, "failed to allocate request token arrays\n");
            free(prompt_ids);
            free(eos_ids);
            break;
        }
        if (!read_u32_le_array(prompt_ids, prompt_count) ||
            !read_u32_le_array(eos_ids, eos_count)) {
            fprintf(stderr, "truncated request token arrays\n");
            free(prompt_ids);
            free(eos_ids);
            break;
        }
        int ids_valid = 1;
        for (size_t i = 0; i < prompt_count; ++i)
            if ((uint64_t)prompt_ids[i] >= model.config.vocab_size) ids_valid = 0;
        for (size_t i = 0; i < eos_count; ++i)
            if ((uint64_t)eos_ids[i] >= model.config.vocab_size) ids_valid = 0;
        if (!ids_valid) {
            fprintf(stderr, "request contains token ID outside vocabulary\n");
            free(prompt_ids);
            free(eos_ids);
            break;
        }

        if (!process_request(&model, &request, prompt_ids, prompt_count,
                             max_new_tokens, eos_ids, eos_count)) {
            free(prompt_ids);
            free(eos_ids);
            break;
        }
        free(prompt_ids);
        free(eos_ids);
    }

cleanup:
    if (initialized) ergo_model_cpu_free(&model);
    if (rocm) ergo_rocm_backend_destroy(rocm);
    if (opened) ergo_checkpoint_model_close(&checkpoint);
    return result;
}
