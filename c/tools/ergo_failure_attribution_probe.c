#define _POSIX_C_SOURCE 200809L
#include "../ergo/checkpoint_model.h"
#include "../ergo/sha256.h"
#include "../tests/ergo_token_fixture.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DIAG_LAYERS 2
#define LAYER_ID 1
#define HIDDEN 8192
#define ROUTE_TOP_K 8
#define MAX_CONTEXT 64
#define CHUNK_ROWS 2
#define EXPECTED_OVERLAY_MANIFEST_SHA256 "ec3551f3ec8497e0fe97592300fceba9e2daa391270faf7be031fa6869b4b054"

typedef struct {
    uint32_t expert_ids[ROUTE_TOP_K];
    float route_weights[ROUTE_TOP_K];
    float pre_ffn_residual[HIDDEN];
    float natural_layer_output[HIDDEN];
    uint64_t source_bytes_read;
    int seen;
} natural_capture_t;

typedef struct {
    uint32_t expert_ids[ROUTE_TOP_K];
    float route_weights[ROUTE_TOP_K];
    float pre_ffn_residual[HIDDEN];
    uint16_t normalized_input[HIDDEN];
    uint16_t expert_outputs[ROUTE_TOP_K * HIDDEN];
    uint16_t routed_branch[HIDDEN];
    uint16_t shared_branch[HIDDEN];
    uint16_t combined_branch[HIDDEN];
    float post_ffn_normalized[HIDDEN];
    float block_output[HIDDEN];
    uint64_t layer_weight_bytes_read;
    uint64_t expert_source_bytes_read;
} forced_result_t;

typedef struct {
    double max_abs;
    double relative_l2;
    double cosine;
    int exact_equal;
} numeric_metrics_t;

static float bf16_to_f32_local(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void metrics_init(numeric_metrics_t *metrics) {
    *metrics = (numeric_metrics_t){.exact_equal = 1};
}

static void metrics_add(numeric_metrics_t *metrics,
                        double *diff_sq, double *ref_sq,
                        double *cand_sq, double *dot,
                        double reference, double candidate) {
    double delta = candidate - reference;
    if (delta != 0.0) metrics->exact_equal = 0;
    if (fabs(delta) > metrics->max_abs) metrics->max_abs = fabs(delta);
    *diff_sq += delta * delta;
    *ref_sq += reference * reference;
    *cand_sq += candidate * candidate;
    *dot += reference * candidate;
}

static numeric_metrics_t compare_f32(const float *reference,
                                     const float *candidate,
                                     size_t count) {
    numeric_metrics_t metrics;
    metrics_init(&metrics);
    double diff_sq = 0.0, ref_sq = 0.0, cand_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < count; ++i)
        metrics_add(&metrics, &diff_sq, &ref_sq, &cand_sq, &dot,
                    reference[i], candidate[i]);
    double ref_norm = sqrt(ref_sq), cosine_norm = sqrt(ref_sq * cand_sq);
    metrics.relative_l2 = ref_norm > 0.0 ? sqrt(diff_sq) / ref_norm : sqrt(diff_sq);
    metrics.cosine = cosine_norm > 0.0 ? dot / cosine_norm :
                     (metrics.exact_equal ? 1.0 : 0.0);
    return metrics;
}

static numeric_metrics_t compare_bf16(const uint16_t *reference,
                                      const uint16_t *candidate,
                                      size_t count, float scale) {
    numeric_metrics_t metrics;
    metrics_init(&metrics);
    double diff_sq = 0.0, ref_sq = 0.0, cand_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < count; ++i)
        metrics_add(&metrics, &diff_sq, &ref_sq, &cand_sq, &dot,
                    (double)bf16_to_f32_local(reference[i]) * scale,
                    (double)bf16_to_f32_local(candidate[i]) * scale);
    double ref_norm = sqrt(ref_sq), cosine_norm = sqrt(ref_sq * cand_sq);
    metrics.relative_l2 = ref_norm > 0.0 ? sqrt(diff_sq) / ref_norm : sqrt(diff_sq);
    metrics.cosine = cosine_norm > 0.0 ? dot / cosine_norm :
                     (metrics.exact_equal ? 1.0 : 0.0);
    return metrics;
}

static int fresh_path(const char *path) {
    return path && path[0] != '\0' && access(path, F_OK) != 0 && errno == ENOENT;
}

static int token_fixture_valid(void) {
    ergo_sha256_ctx ctx;
    uint8_t digest[32];
    char hex[65];
    const uint32_t *sets[] = {ergo_token_fixture_prompt,
                              ergo_token_fixture_continuation};
    const size_t counts[] = {ERGO_TOKEN_FIXTURE_PROMPT_COUNT,
                             ERGO_TOKEN_FIXTURE_CONTINUATION_COUNT};
    const char *expected[] = {ERGO_TOKEN_FIXTURE_PROMPT_SHA256,
                              ERGO_TOKEN_FIXTURE_CONTINUATION_SHA256};
    for (size_t set = 0; set < 2; ++set) {
        ergo_sha256_init(&ctx);
        for (size_t i = 0; i < counts[set]; ++i) {
            uint32_t id = sets[set][i];
            uint8_t le[4] = {(uint8_t)id, (uint8_t)(id >> 8),
                             (uint8_t)(id >> 16), (uint8_t)(id >> 24)};
            ergo_sha256_update(&ctx, le, sizeof(le));
        }
        ergo_sha256_final(&ctx, digest);
        ergo_sha256_hex(digest, hex);
        if (strcmp(hex, expected[set]) != 0) return 0;
    }
    return ERGO_TOKEN_FIXTURE_EOS_COUNT == 2 &&
           ergo_token_fixture_eos_ids[0] == 1 && ergo_token_fixture_eos_ids[1] == 248;
}

static int verify_identity_files(const char *model_dir, const char *overlay_dir,
                                 char manifest_hex[65]) {
    char manifest_path[4096], sidecar_path[4096], generation_path[4096];
    char sidecar[65], actual[65];
    uint8_t digest[32];
    int mn = snprintf(manifest_path, sizeof(manifest_path), "%s/package_manifest.json", overlay_dir);
    int sn = snprintf(sidecar_path, sizeof(sidecar_path), "%s/package_manifest.sha256", overlay_dir);
    int gn = snprintf(generation_path, sizeof(generation_path), "%s/generation_config.json", model_dir);
    if (mn < 0 || (size_t)mn >= sizeof(manifest_path) ||
        sn < 0 || (size_t)sn >= sizeof(sidecar_path) ||
        gn < 0 || (size_t)gn >= sizeof(generation_path) ||
        ergo_sha256_file(manifest_path, digest) != 0) return 0;
    ergo_sha256_hex(digest, manifest_hex);
    if (strcmp(manifest_hex, EXPECTED_OVERLAY_MANIFEST_SHA256) != 0) return 0;
    FILE *side = fopen(sidecar_path, "rb");
    if (!side) return 0;
    int ok = fscanf(side, "%64s", sidecar) == 1;
    fclose(side);
    if (!ok || strcmp(sidecar, manifest_hex) != 0 ||
        ergo_sha256_file(generation_path, digest) != 0) return 0;
    ergo_sha256_hex(digest, actual);
    return strcmp(actual, ERGO_TOKEN_FIXTURE_GENERATION_CONFIG_SHA256) == 0;
}

static int diagnostic_logits(void *user, uint64_t first_position,
                             const float *hidden_f32, size_t rows,
                             size_t hidden_size, const int64_t *targets,
                             uint32_t *greedy_ids) {
    (void)user; (void)first_position; (void)hidden_f32;
    (void)hidden_size; (void)targets;
    if (!greedy_ids || rows == 0) return -1;
    for (size_t i = 0; i < rows; ++i) greedy_ids[i] = 0;
    return 0;
}

static int capture_layer1(void *opaque, size_t layer_id,
                          const uint64_t *positions, const float *hidden,
                          size_t rows, size_t hidden_size,
                          const ergo_moe_trace_t *moe_trace) {
    natural_capture_t *capture = opaque;
    if (layer_id != LAYER_ID) return 0;
    if (!capture || !positions || !hidden || hidden_size != HIDDEN || !moe_trace ||
        !moe_trace->pre_ffn_residual_f32 || !moe_trace->expert_ids ||
        !moe_trace->route_weights_f32 || rows == 0 ||
        moe_trace->pre_ffn_residual_capacity < rows * HIDDEN ||
        moe_trace->expert_ids_capacity < rows * ROUTE_TOP_K ||
        moe_trace->route_weights_capacity < rows * ROUTE_TOP_K) return -1;
    for (size_t row = 0; row < rows; ++row) {
        if (positions[row] != 0) continue;
        memcpy(capture->pre_ffn_residual,
               moe_trace->pre_ffn_residual_f32 + row * HIDDEN,
               HIDDEN * sizeof(float));
        memcpy(capture->natural_layer_output, hidden + row * HIDDEN,
               HIDDEN * sizeof(float));
        memcpy(capture->expert_ids,
               moe_trace->expert_ids + row * ROUTE_TOP_K,
               ROUTE_TOP_K * sizeof(uint32_t));
        memcpy(capture->route_weights,
               moe_trace->route_weights_f32 + row * ROUTE_TOP_K,
               ROUTE_TOP_K * sizeof(float));
        capture->seen = 1;
    }
    return 0;
}

static int run_natural_capture(ergo_checkpoint_model_t *checkpoint,
                               const char *model_dir, const char *overlay_dir,
                               ergo_weight_source_t source,
                               natural_capture_t *capture) {
    memset(checkpoint, 0, sizeof(*checkpoint));
    memset(capture, 0, sizeof(*capture));
    if (ergo_checkpoint_model_open_source(checkpoint, model_dir, overlay_dir,
            source, DIAG_LAYERS, MAX_CONTEXT, 32) != 0) return -1;
    ergo_model_cpu_config_t config;
    ergo_checkpoint_model_make_config(checkpoint, CHUNK_ROWS, &config);
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    callbacks.logits = diagnostic_logits;
    ergo_model_cpu_t model;
    memset(&model, 0, sizeof(model));
    if (ergo_model_cpu_init(&model, &config, &callbacks, checkpoint) != 0) {
        ergo_checkpoint_model_close(checkpoint);
        return -1;
    }
    ergo_model_cpu_set_layer_trace(&model, capture_layer1, capture);
    const uint32_t prompt[2] = {
        ergo_token_fixture_prompt[0], ergo_token_fixture_prompt[1]
    };
    int result = ergo_model_cpu_prefill(&model, prompt, 2, NULL, NULL);
    capture->source_bytes_read = checkpoint->source_bytes_read;
    ergo_model_cpu_free(&model);
    if (result != 0 || !capture->seen) {
        ergo_checkpoint_model_close(checkpoint);
        return -1;
    }
    return 0;
}

static int run_forced_block(ergo_checkpoint_model_t *checkpoint,
                            const natural_capture_t *route_reference,
                            forced_result_t *result) {
    ergo_model_cpu_callbacks_t callbacks = ergo_checkpoint_model_callbacks();
    ergo_model_cpu_layer_t layer;
    memset(&layer, 0, sizeof(layer));
    uint64_t before_layer = checkpoint->source_bytes_read;
    if (callbacks.load_layer(checkpoint, LAYER_ID, &layer) != 0) return -1;
    result->layer_weight_bytes_read = checkpoint->source_bytes_read - before_layer;
    if (layer.mlp_type != ERGO_DECODER_MLP_MOE ||
        layer.moe_layer.layer_id != LAYER_ID) {
        callbacks.release_layer(checkpoint, LAYER_ID, &layer);
        return -1;
    }
    ergo_moe_trace_t trace = {
        .expert_ids = result->expert_ids, .expert_ids_capacity = ROUTE_TOP_K,
        .route_weights_f32 = result->route_weights, .route_weights_capacity = ROUTE_TOP_K,
        .pre_ffn_residual_f32 = result->pre_ffn_residual,
        .pre_ffn_residual_capacity = HIDDEN,
        .normalized_input_bf16 = result->normalized_input,
        .normalized_input_capacity = HIDDEN,
        .expert_outputs_bf16 = result->expert_outputs,
        .expert_outputs_capacity = ROUTE_TOP_K * HIDDEN,
        .routed_branch_bf16 = result->routed_branch,
        .routed_branch_capacity = HIDDEN,
        .shared_branch_bf16 = result->shared_branch,
        .shared_branch_capacity = HIDDEN,
        .branch_bf16 = result->combined_branch,
        .branch_capacity = HIDDEN,
        .post_ffn_normalized_f32 = result->post_ffn_normalized,
        .post_ffn_normalized_capacity = HIDDEN,
    };
    uint64_t before_experts = checkpoint->source_bytes_read;
    int status = ergo_moe_forward_forced_routes(&layer.moe_shape,
            &layer.moe_layer, route_reference->pre_ffn_residual, 1,
            route_reference->expert_ids, ROUTE_TOP_K,
            route_reference->route_weights, ROUTE_TOP_K,
            layer.load_expert, layer.release_expert, layer.provider_user,
            result->block_output, HIDDEN, &trace);
    result->expert_source_bytes_read = checkpoint->source_bytes_read - before_experts;
    callbacks.release_layer(checkpoint, LAYER_ID, &layer);
    return status;
}

static int checked_hex_identity(const ergo_checkpoint_model_t *checkpoint) {
    char config_hex[65], index_hex[65];
    ergo_sha256_hex(checkpoint->config_sha256, config_hex);
    ergo_sha256_hex(checkpoint->index_sha256, index_hex);
    return strcmp(config_hex, "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b") == 0 &&
           strcmp(index_hex, "ce43e8f166b41ed4f1041370f9ba438e78a3b460d2ba9928587f181ad758436e") == 0;
}

static int write_metrics(FILE *file, const numeric_metrics_t *m) {
    return fprintf(file,
        "{\"max_abs\":%.9g,\"relative_l2\":%.9g,\"cosine\":%.9g,\"exact_equal\":%s}",
        m->max_abs, m->relative_l2, m->cosine,
        m->exact_equal ? "true" : "false") > 0;
}

static int write_report(const char *path, const char *manifest_hex,
                        const natural_capture_t *base_capture,
                        const natural_capture_t *candidate_capture,
                        const forced_result_t *base,
                        const forced_result_t *candidate,
                        const numeric_metrics_t *pre_ffn_input,
                        const numeric_metrics_t *normalized_input,
                        const numeric_metrics_t *routed_branch,
                        const numeric_metrics_t *shared_branch,
                        const numeric_metrics_t *combined_branch,
                        const numeric_metrics_t *post_norm,
                        const numeric_metrics_t *post_gate_output,
                        const numeric_metrics_t *base_replay,
                        const numeric_metrics_t *candidate_replay,
                        size_t route_id_mismatches,
                        double route_weight_max_abs) {
    FILE *file = fopen(path, "wx");
    if (!file) return 0;
    fprintf(file,
        "{\n"
        "  \"status\": \"fixed_route_first_sparse_layer_branch_attribution\",\n"
        "  \"layer\": 1,\n"
        "  \"position\": 0,\n"
        "  \"model_layers_executed_for_capture\": 2,\n"
        "  \"full_model\": false,\n"
        "  \"token_fixture_sha256\": \"%s\",\n"
        "  \"prompt_tokens_used\": 2,\n"
        "  \"overlay_manifest_sha256\": \"%s\",\n"
        "  \"forced_routes\": true,\n"
        "  \"route_ids\": [", ERGO_TOKEN_FIXTURE_PROMPT_SHA256, manifest_hex);
    for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot)
        fprintf(file, "%s%u", slot ? "," : "", base_capture->expert_ids[slot]);
    fprintf(file, "],\n  \"route_weights\": [");
    for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot)
        fprintf(file, "%s%.9g", slot ? "," : "", base_capture->route_weights[slot]);
    fprintf(file,
        "],\n"
        "  \"natural_route_id_mismatches_candidate_vs_bf16\": %zu,\n"
        "  \"natural_route_weight_max_abs_candidate_vs_bf16\": %.9g,\n"
        "  \"bf16_candidate_pre_ffn_residual_delta\": ",
        route_id_mismatches, route_weight_max_abs);
    write_metrics(file, pre_ffn_input);
    fprintf(file, ",\n  \"normalized_input_bf16_delta\": ");
    write_metrics(file, normalized_input);
    fprintf(file, ",\n  \"natural_vs_forced_replay\": {\"bf16\": ");
    write_metrics(file, base_replay);
    fprintf(file, ",\"ejwf_candidate\": ");
    write_metrics(file, candidate_replay);
    fprintf(file, "},\n  \"per_expert_output_deltas\": [");
    for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot) {
        numeric_metrics_t unweighted = compare_bf16(
            base->expert_outputs + slot * HIDDEN,
            candidate->expert_outputs + slot * HIDDEN, HIDDEN, 1.0f);
        numeric_metrics_t weighted = compare_bf16(
            base->expert_outputs + slot * HIDDEN,
            candidate->expert_outputs + slot * HIDDEN, HIDDEN,
            base_capture->route_weights[slot]);
        fprintf(file, "%s{\"slot\":%zu,\"expert_id\":%u,\"route_weight\":%.9g,\"unweighted\":",
                slot ? "," : "", slot, base_capture->expert_ids[slot],
                base_capture->route_weights[slot]);
        write_metrics(file, &unweighted);
        fprintf(file, ",\"route_weighted\":");
        write_metrics(file, &weighted);
        fprintf(file, "}");
    }
    fprintf(file, "],\n  \"branch_deltas\": {\"routed_only_bf16\":");
    write_metrics(file, routed_branch);
    fprintf(file, ",\"shared_only_bf16\":");
    write_metrics(file, shared_branch);
    fprintf(file, ",\"routed_plus_shared_bf16\":");
    write_metrics(file, combined_branch);
    fprintf(file, ",\"post_ffn_normalized_f32\":");
    write_metrics(file, post_norm);
    fprintf(file, ",\"residual_gated_block_output_f32\":");
    write_metrics(file, post_gate_output);
    fprintf(file,
        "},\n"
        "  \"natural_capture_source_bytes_read\": {\"bf16\":%llu,\"ejwf_candidate\":%llu},\n"
        "  \"forced_replay_layer_weight_bytes_read\": {\"bf16\":%llu,\"ejwf_candidate\":%llu},\n"
        "  \"forced_replay_expert_source_bytes_read\": {\"bf16\":%llu,\"ejwf_candidate\":%llu},\n",
        (unsigned long long)base_capture->source_bytes_read,
        (unsigned long long)candidate_capture->source_bytes_read,
        (unsigned long long)base->layer_weight_bytes_read,
        (unsigned long long)candidate->layer_weight_bytes_read,
        (unsigned long long)base->expert_source_bytes_read,
        (unsigned long long)candidate->expert_source_bytes_read);
    fprintf(file,
        "  \"factor_policy\": \"frozen rank-512 EJWF v1; no refit/retuning or causal restoration\",\n"
        "  \"limitations\": [\n"
        "    \"one captured BF16 pre-FFN residual at position 0 of the short tokenizer fixture\",\n"
        "    \"fixed routes isolate expert operator effects; later natural route divergence is separate\",\n"
        "    \"not a full-model output, quality evaluation, or parity threshold\",\n"
        "    \"base Safetensors shard content was not fully hashed\"\n"
        "  ]\n}\n");
    if (ferror(file)) { fclose(file); return 0; }
    return fclose(file) == 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <checkpoint-dir> <full-ejwf-overlay-dir> <fresh-report.json>\n", argv[0]);
        return 2;
    }
    if (!fresh_path(argv[3]) || !token_fixture_valid()) {
        fprintf(stderr, "report path is not fresh or tokenizer fixture identity failed\n");
        return 2;
    }
    char manifest_hex[65];
    if (!verify_identity_files(argv[1], argv[2], manifest_hex)) {
        fprintf(stderr, "manifest or generation-config identity mismatch\n");
        return 3;
    }
    ergo_checkpoint_model_t base_checkpoint, candidate_checkpoint;
    natural_capture_t base_capture, candidate_capture;
    memset(&base_checkpoint, 0, sizeof(base_checkpoint));
    memset(&candidate_checkpoint, 0, sizeof(candidate_checkpoint));
    if (run_natural_capture(&base_checkpoint, argv[1], argv[2],
            ERGO_WEIGHT_SOURCE_BF16, &base_capture) != 0 ||
        !checked_hex_identity(&base_checkpoint)) {
        fprintf(stderr, "BF16 layer-1 natural capture failed\n");
        ergo_checkpoint_model_close(&base_checkpoint);
        return 1;
    }
    if (run_natural_capture(&candidate_checkpoint, argv[1], argv[2],
            ERGO_WEIGHT_SOURCE_EJWF, &candidate_capture) != 0 ||
        !checked_hex_identity(&candidate_checkpoint)) {
        fprintf(stderr, "EJWF layer-1 natural capture failed\n");
        ergo_checkpoint_model_close(&base_checkpoint);
        ergo_checkpoint_model_close(&candidate_checkpoint);
        return 1;
    }
    size_t route_id_mismatches = 0;
    double route_weight_max_abs = 0.0;
    for (size_t slot = 0; slot < ROUTE_TOP_K; ++slot) {
        if (base_capture.expert_ids[slot] != candidate_capture.expert_ids[slot])
            route_id_mismatches++;
        double delta = fabs((double)base_capture.route_weights[slot] -
                            candidate_capture.route_weights[slot]);
        if (delta > route_weight_max_abs) route_weight_max_abs = delta;
    }
    forced_result_t base_result, candidate_result;
    memset(&base_result, 0, sizeof(base_result));
    memset(&candidate_result, 0, sizeof(candidate_result));
    if (run_forced_block(&base_checkpoint, &base_capture, &base_result) != 0 ||
        run_forced_block(&candidate_checkpoint, &base_capture, &candidate_result) != 0) {
        fprintf(stderr, "fixed-route MoE replay failed\n");
        ergo_checkpoint_model_close(&base_checkpoint);
        ergo_checkpoint_model_close(&candidate_checkpoint);
        return 1;
    }
    numeric_metrics_t pre_ffn = compare_f32(base_capture.pre_ffn_residual,
            candidate_capture.pre_ffn_residual, HIDDEN);
    numeric_metrics_t normalized = compare_bf16(base_result.normalized_input,
            candidate_result.normalized_input, HIDDEN, 1.0f);
    numeric_metrics_t routed = compare_bf16(base_result.routed_branch,
            candidate_result.routed_branch, HIDDEN, 1.0f);
    numeric_metrics_t shared = compare_bf16(base_result.shared_branch,
            candidate_result.shared_branch, HIDDEN, 1.0f);
    numeric_metrics_t combined = compare_bf16(base_result.combined_branch,
            candidate_result.combined_branch, HIDDEN, 1.0f);
    numeric_metrics_t post_norm = compare_f32(base_result.post_ffn_normalized,
            candidate_result.post_ffn_normalized, HIDDEN);
    numeric_metrics_t block_output = compare_f32(base_result.block_output,
            candidate_result.block_output, HIDDEN);
    numeric_metrics_t base_replay = compare_f32(base_capture.natural_layer_output,
            base_result.block_output, HIDDEN);
    numeric_metrics_t candidate_replay = compare_f32(candidate_capture.natural_layer_output,
            candidate_result.block_output, HIDDEN);
    if (!write_report(argv[3], manifest_hex, &base_capture, &candidate_capture,
            &base_result, &candidate_result,
            &pre_ffn, &normalized, &routed, &shared, &combined, &post_norm,
            &block_output, &base_replay, &candidate_replay,
            route_id_mismatches, route_weight_max_abs)) {
        fprintf(stderr, "diagnostic report write failed: %s\n", argv[3]);
        ergo_checkpoint_model_close(&base_checkpoint);
        ergo_checkpoint_model_close(&candidate_checkpoint);
        return 1;
    }
    printf("fixed_route_layer1_attribution_complete routes=%u report=%s\n",
           ROUTE_TOP_K, argv[3]);
    ergo_checkpoint_model_close(&base_checkpoint);
    ergo_checkpoint_model_close(&candidate_checkpoint);
    return 0;
}
