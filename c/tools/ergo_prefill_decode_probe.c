#define _POSIX_C_SOURCE 200809L
#include "../ergo/checkpoint_model.h"
#include "../ergo/sha256.h"
#include "../tests/ergo_token_fixture.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define PREFIX_LAYERS 4
#define MAX_CONTEXT 64
#define CHUNK_ROWS 2
#define PROMPT_PREFIX 2
#define TEACHER_FORCED_TOKENS 1
#define GREEDY_TOKENS 2

typedef struct {
    uint32_t argmax;
    float top1_logit;
    uint8_t target_valid;
    float target_logit;
} probe_output_t;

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

static int token_fixture_valid(void) {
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

static int report_path_is_fresh(const char *path) {
    return path && path[0] != '\0' && access(path, F_OK) != 0 && errno == ENOENT;
}

static int generation_config_valid(const char *checkpoint_dir) {
    char path[4096], hex[65];
    uint8_t digest[32];
    int n = snprintf(path, sizeof(path), "%s/generation_config.json", checkpoint_dir);
    if (n < 0 || (size_t)n >= sizeof(path) ||
        ergo_sha256_file(path, digest) != 0) return 0;
    ergo_sha256_hex(digest, hex);
    return strcmp(hex, ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256) == 0;
}

static void capture_outputs(const ergo_checkpoint_model_t *checkpoint,
                            probe_output_t *outputs, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        outputs[i] = (probe_output_t){
            .argmax = checkpoint->last_argmax[i],
            .top1_logit = checkpoint->last_top1_logit[i],
            .target_valid = checkpoint->last_target_valid[i],
            .target_logit = checkpoint->last_target_logit[i],
        };
    }
}

static void write_positions(FILE *file, const probe_output_t *outputs,
                            size_t count) {
    fprintf(file, "[");
    for (size_t i = 0; i < count; ++i) {
        fprintf(file,
            "%s{\"position\":%zu,\"greedy_token_id\":%u,\"top1_logit\":%.9g,\"target_logit_valid\":%s,\"target_logit\":%.9g}",
            i ? "," : "", i, outputs[i].argmax, outputs[i].top1_logit,
            outputs[i].target_valid ? "true" : "false", outputs[i].target_logit);
    }
    fprintf(file, "]");
}

static int write_report(const char *path, const ergo_checkpoint_model_t *checkpoint,
                        size_t teacher_next_position,
                        const size_t *teacher_kv_counts,
                        const probe_output_t *teacher_outputs,
                        size_t greedy_next_position,
                        const size_t *greedy_kv_counts,
                        const probe_output_t *greedy_outputs,
                        size_t greedy_output_positions,
                        const uint32_t *generated_ids,
                        size_t generated_count) {
    if (!report_path_is_fresh(path)) return 0;
    FILE *file = fopen(path, "wx");
    if (!file) return 0;
    char config_hex[65], index_hex[65];
    ergo_sha256_hex(checkpoint->config_sha256, config_hex);
    ergo_sha256_hex(checkpoint->index_sha256, index_hex);
    fprintf(file,
        "{\n"
        "  \"status\": \"real_checkpoint_four_layer_prefix_prefill_teacher_forced_and_greedy_measured\",\n"
        "  \"transformers_reference\": \"5.25.0 ErgoTokenizer and GenerationConfig\",\n"
        "  \"model_layers_executed\": %zu,\n"
        "  \"full_model\": false,\n"
        "  \"tokenizer_fixture_count\": %u,\n"
        "  \"tokenizer_fixture_sha256\": \"%s\",\n"
        "  \"continuation_fixture_count\": %u,\n"
        "  \"continuation_fixture_sha256\": \"%s\",\n"
        "  \"generation_config_sha256\": \"%s\",\n"
        "  \"generation_mode\": \"greedy\",\n"
        "  \"generation_eos_token_ids\": [1, 248],\n"
        "  \"prefill_positions\": %d,\n"
        "  \"teacher_forced_decode_tokens\": %d,\n"
        "  \"teacher_forced_next_position\": %zu,\n"
        "  \"teacher_forced_kv_counts\": [",
        checkpoint->layers,
        (unsigned)ERGO_TOKEN_FIXTURE_PROMPT_COUNT,
        ERGO_TOKEN_FIXTURE_PROMPT_SHA256,
        (unsigned)ERGO_TOKEN_FIXTURE_CONTINUATION_COUNT,
        ERGO_TOKEN_FIXTURE_CONTINUATION_SHA256,
        ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256,
        PROMPT_PREFIX, TEACHER_FORCED_TOKENS, teacher_next_position);
    for (size_t layer = 0; layer < checkpoint->layers; ++layer)
        fprintf(file, "%s%zu", layer ? ", " : "", teacher_kv_counts[layer]);
    fprintf(file, "],\n  \"teacher_forced_output_positions\": ");
    write_positions(file, teacher_outputs, PROMPT_PREFIX + TEACHER_FORCED_TOKENS);
    fprintf(file,
        ",\n  \"greedy_generated_count\": %zu,\n"
        "  \"greedy_generated_token_ids\": [", generated_count);
    for (size_t i = 0; i < generated_count; ++i)
        fprintf(file, "%s%u", i ? ", " : "", generated_ids[i]);
    fprintf(file,
        "],\n  \"greedy_next_position\": %zu,\n"
        "  \"greedy_kv_counts\": [", greedy_next_position);
    for (size_t layer = 0; layer < checkpoint->layers; ++layer)
        fprintf(file, "%s%zu", layer ? ", " : "", greedy_kv_counts[layer]);
    fprintf(file, "],\n  \"greedy_output_positions\": ");
    write_positions(file, greedy_outputs, greedy_output_positions);
    fprintf(file,
        ",\n  \"checkpoint_config_sha256\": \"%s\",\n"
        "  \"checkpoint_index_sha256\": \"%s\",\n"
        "  \"source_bytes_read\": %llu,\n"
        "  \"output_weight_bytes_read\": %llu,\n"
        "  \"output_projection_passes\": %llu,\n"
        "  \"limitations\": [\n"
        "    \"only layers 0-3 executed; output logits are from this truncated prefix, not a full-model prediction\",\n"
        "    \"only the first two prompt tokens and one teacher-forced continuation token were executed\",\n"
        "    \"fixed tokenizer fixture only; not a natural prompt distribution or quality evaluation\",\n"
        "    \"candidate overlay disabled; no BF16-vs-candidate comparison\"\n"
        "  ]\n"
        "}\n",
        config_hex, index_hex,
        (unsigned long long)checkpoint->source_bytes_read,
        (unsigned long long)checkpoint->output_bytes_read,
        (unsigned long long)checkpoint->output_passes);
    if (ferror(file)) { fclose(file); return 0; }
    return fclose(file) == 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <checkpoint-dir> <fresh-report.json>\n", argv[0]);
        return 2;
    }
    if (!report_path_is_fresh(argv[2]) || !token_fixture_valid()) {
        fprintf(stderr, "report path is not fresh or tokenizer fixture identity failed\n");
        return 2;
    }
    const uint32_t prefill_ids[PROMPT_PREFIX] = {
        ergo_token_fixture_prompt[0], ergo_token_fixture_prompt[1]
    };
    const int64_t prefill_targets[PROMPT_PREFIX] = {
        ergo_token_fixture_prompt[1], ergo_token_fixture_continuation[0]
    };

    ergo_checkpoint_model_t checkpoint;
    ergo_model_cpu_t model;
    memset(&checkpoint, 0, sizeof(checkpoint));
    memset(&model, 0, sizeof(model));
    int opened = 0, initialized = 0;
    int result = 1;
    if (ergo_checkpoint_model_open(&checkpoint, argv[1], PREFIX_LAYERS,
            MAX_CONTEXT, 32) != 0) {
        fprintf(stderr, "checkpoint model metadata/load failed\n");
        goto cleanup;
    }
    opened = 1;
    char config_hex[65], index_hex[65];
    ergo_sha256_hex(checkpoint.config_sha256, config_hex);
    ergo_sha256_hex(checkpoint.index_sha256, index_hex);
    if (strcmp(config_hex, "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b") != 0 ||
        strcmp(index_hex, "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e") != 0 ||
        !generation_config_valid(argv[1])) {
        fprintf(stderr, "pinned checkpoint config/index/generation identity mismatch\n");
        goto cleanup;
    }
    ergo_model_cpu_config_t config;
    ergo_checkpoint_model_make_config(&checkpoint, CHUNK_ROWS, &config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    if (ergo_model_cpu_init(&model, &config, &callbacks, &checkpoint) != 0) {
        fprintf(stderr, "sequence session initialization failed\n");
        goto cleanup;
    }
    initialized = 1;

    if (ergo_model_cpu_prefill(&model, prefill_ids, PROMPT_PREFIX,
            prefill_targets, NULL) != 0 ||
        ergo_model_cpu_decode_one(&model, ergo_token_fixture_continuation[0],
            ergo_token_fixture_continuation[1], NULL) != 0) {
        fprintf(stderr, "real-checkpoint prefill or teacher-forced decode failed\n");
        goto cleanup;
    }
    probe_output_t teacher_outputs[PROMPT_PREFIX + TEACHER_FORCED_TOKENS];
    size_t teacher_kv_counts[PREFIX_LAYERS];
    capture_outputs(&checkpoint, teacher_outputs,
                    PROMPT_PREFIX + TEACHER_FORCED_TOKENS);
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        teacher_kv_counts[layer] = model.kv[layer].count;
    size_t teacher_next_position = model.next_position;
    printf("teacher_forced_complete positions=%d decode_tokens=%d prefix_layers=%d\n",
           PROMPT_PREFIX, TEACHER_FORCED_TOKENS, PREFIX_LAYERS);

    ergo_model_cpu_reset(&model);
    if (model.state != ERGO_MODEL_CPU_FRESH) {
        fprintf(stderr, "fresh greedy session reset failed\n");
        goto cleanup;
    }
    uint32_t generated[GREEDY_TOKENS] = {0};
    size_t generated_count = 0;
    if (ergo_model_cpu_greedy(&model, prefill_ids, PROMPT_PREFIX, GREEDY_TOKENS,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            generated, GREEDY_TOKENS, &generated_count) != 0 || generated_count == 0) {
        fprintf(stderr, "real-checkpoint incremental greedy decode failed\n");
        goto cleanup;
    }
    size_t greedy_output_positions = PROMPT_PREFIX + generated_count - 1;
    probe_output_t greedy_outputs[PROMPT_PREFIX + GREEDY_TOKENS - 1];
    size_t greedy_kv_counts[PREFIX_LAYERS];
    capture_outputs(&checkpoint, greedy_outputs, greedy_output_positions);
    for (size_t layer = 0; layer < PREFIX_LAYERS; ++layer)
        greedy_kv_counts[layer] = model.kv[layer].count;
    size_t greedy_next_position = model.next_position;

    if (!write_report(argv[2], &checkpoint, teacher_next_position,
            teacher_kv_counts, teacher_outputs, greedy_next_position,
            greedy_kv_counts, greedy_outputs, greedy_output_positions,
            generated, generated_count)) {
        fprintf(stderr, "report write failed or target already exists: %s\n", argv[2]);
        goto cleanup;
    }
    printf("greedy_complete generated=%zu next_position=%zu report=%s\n",
           generated_count, greedy_next_position, argv[2]);
    result = 0;

cleanup:
    if (initialized) ergo_model_cpu_free(&model);
    if (opened) ergo_checkpoint_model_close(&checkpoint);
    return result;
}
