#define _POSIX_C_SOURCE 200809L
#include "../ergo_runtime.h"
#include "../ergo/sha256.h"
#include "../json.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define DEFAULT_CACHE_BYTES ((size_t)1024 * 1024 * 1024)

typedef struct {
    const char *model_dir;
    const char *overlay_dir;
    const char *config_hash_hex;
    const char *index_hash_hex;
    const char *manifest_hash_hex;
    const char *artifact_hash_hex;
    uint8_t config_hash[32];
    uint8_t index_hash[32];
    uint8_t manifest_hash[32];
    uint8_t artifact_hash[32];
    int layer;
    int expert;
    uint32_t token_id;
    size_t cache_bytes;
    int have_config_hash;
    int have_index_hash;
} options_t;

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(s, &end, 10);
    if (errno || !s[0] || !end || *end || value > UINT32_MAX) return 0;
    *out = (uint32_t)value;
    return 1;
}

static int parse_int(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || !s[0] || !end || *end || value < INT32_MIN || value > INT32_MAX) return 0;
    *out = (int)value;
    return 1;
}

static int parse_size(const char *s, size_t *out) {
    if (!s || !s[0] || !out) return 0;
    for (const char *p = s; *p; ++p)
        if (*p < '0' || *p > '9') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(s, &end, 10);
    if (errno || !s[0] || !end || *end || value == 0 || value > SIZE_MAX) return 0;
    *out = (size_t)value;
    return 1;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_sha256(const char *text, uint8_t out[32]) {
    if (!text || strlen(text) != 64) return 0;
    for (size_t i = 0; i < 32; ++i) {
        int hi = hex_nibble(text[i * 2]);
        int lo = hex_nibble(text[i * 2 + 1]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
}

static void usage(const char *name) {
    fprintf(stderr,
        "Usage: %s --model-dir DIR --overlay-dir DIR --config-sha256 HEX "
        "--index-sha256 HEX --manifest-sha256 HEX --artifact-sha256 HEX "
        "--layer N --expert N [--token-id N] [--cache-bytes N]\n",
        name);
}

static int parse_args(int argc, char **argv, options_t *o) {
    memset(o, 0, sizeof(*o));
    o->layer = -1;
    o->expert = -1;
    o->token_id = 42;
    o->cache_bytes = DEFAULT_CACHE_BYTES;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) return 0;
        const char *key = argv[i++];
        const char *value = argv[i];
        if (!strcmp(key, "--model-dir")) o->model_dir = value;
        else if (!strcmp(key, "--overlay-dir")) o->overlay_dir = value;
        else if (!strcmp(key, "--config-sha256")) { o->config_hash_hex = value; o->have_config_hash = parse_sha256(value, o->config_hash); }
        else if (!strcmp(key, "--index-sha256")) { o->index_hash_hex = value; o->have_index_hash = parse_sha256(value, o->index_hash); }
        else if (!strcmp(key, "--manifest-sha256")) { o->manifest_hash_hex = value; if (!parse_sha256(value, o->manifest_hash)) return 0; }
        else if (!strcmp(key, "--artifact-sha256")) { o->artifact_hash_hex = value; if (!parse_sha256(value, o->artifact_hash)) return 0; }
        else if (!strcmp(key, "--layer")) { if (!parse_int(value, &o->layer)) return 0; }
        else if (!strcmp(key, "--expert")) { if (!parse_int(value, &o->expert)) return 0; }
        else if (!strcmp(key, "--token-id")) { if (!parse_u32(value, &o->token_id)) return 0; }
        else if (!strcmp(key, "--cache-bytes")) { if (!parse_size(value, &o->cache_bytes)) return 0; }
        else return 0;
    }
    return o->model_dir && o->overlay_dir && o->have_config_hash &&
           o->have_index_hash && o->manifest_hash_hex && strlen(o->manifest_hash_hex) == 64 &&
           o->artifact_hash_hex && strlen(o->artifact_hash_hex) == 64 &&
           o->layer >= 1 && o->layer < 64 &&
           o->expert >= 0 && o->expert < 256;
}

static void free_json_tree(jval *v) {
    if (!v) return;
    if (v->t == J_STR) {
        free(v->str);
    } else if (v->t == J_ARR || v->t == J_OBJ) {
        for (int i = 0; i < v->len; ++i) {
            free_json_tree(v->kids[i]);
            if (v->t == J_OBJ) free(v->keys[i]);
        }
        free(v->kids);
        if (v->t == J_OBJ) free(v->keys);
    }
    free(v);
}

static int json_uint64(jval *v, uint64_t *out) {
    if (!v || v->t != J_NUM || !isfinite(v->num) || v->num < 0.0 ||
        v->num > 9007199254740991.0 ||
        (double)(uint64_t)v->num != v->num) return 0;
    *out = (uint64_t)v->num;
    return 1;
}

static jval *read_json_document(const char *path, char **arena_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long length = ftell(f);
    if (length <= 0 || (uint64_t)length > 64u * 1024u * 1024u ||
        fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *text = malloc((size_t)length + 1);
    if (!text) { fclose(f); return NULL; }
    size_t read_count = fread(text, 1, (size_t)length, f);
    int close_status = fclose(f);
    if (read_count != (size_t)length || close_status != 0) {
        free(text);
        return NULL;
    }
    text[length] = '\0';
    jval *root = json_parse(text, arena_out);
    free(text);
    return root;
}

static int verify_manifest_override(const char *overlay_dir, const options_t *o,
                                    char artifact_path[4096], size_t *artifact_bytes) {
    char manifest_path[4096], relative_path[128];
    int n = snprintf(manifest_path, sizeof(manifest_path), "%s/package_manifest.json", overlay_dir);
    if (n < 0 || (size_t)n >= sizeof(manifest_path)) return 0;
    n = snprintf(relative_path, sizeof(relative_path),
                 "overrides/layer_%02d/expert_%03d.ejwf", o->layer, o->expert);
    if (n < 0 || (size_t)n >= sizeof(relative_path)) return 0;
    n = snprintf(artifact_path, 4096, "%s/%s", overlay_dir, relative_path);
    if (n < 0 || n >= 4096) return 0;

    uint8_t digest[32];
    if (ergo_sha256_file(manifest_path, digest) != 0 ||
        memcmp(digest, o->manifest_hash, 32) != 0 ||
        ergo_sha256_file(artifact_path, digest) != 0 ||
        memcmp(digest, o->artifact_hash, 32) != 0) return 0;
    char config_path[4096], index_path[4096];
    n = snprintf(config_path, sizeof(config_path), "%s/config.json", o->model_dir);
    if (n < 0 || (size_t)n >= sizeof(config_path) ||
        ergo_sha256_file(config_path, digest) != 0 ||
        memcmp(digest, o->config_hash, 32) != 0) return 0;
    n = snprintf(index_path, sizeof(index_path), "%s/model.safetensors.index.json", o->model_dir);
    if (n < 0 || (size_t)n >= sizeof(index_path) ||
        ergo_sha256_file(index_path, digest) != 0 ||
        memcmp(digest, o->index_hash, 32) != 0) return 0;

    struct stat artifact_stat;
    if (stat(artifact_path, &artifact_stat) != 0 || artifact_stat.st_size <= 0 ||
        (uint64_t)artifact_stat.st_size > SIZE_MAX) return 0;
    *artifact_bytes = (size_t)artifact_stat.st_size;

    char *arena = NULL;
    jval *root = read_json_document(manifest_path, &arena);
    if (!root || root->t != J_OBJ) {
        free_json_tree(root);
        free(arena);
        return 0;
    }
    jval *schema = json_get(root, "schema");
    jval *scope = json_get(root, "scope");
    jval *coverage = json_get(scope, "full_sparse_model_coverage");
    jval *count = json_get(scope, "candidate_artifact_count");
    jval *files = json_get(root, "files");
    jval *overrides = json_get(root, "overrides");
    jval *source = json_get(root, "source_checkpoint");
    jval *source_model = json_get(source, "model");
    jval *source_revision = json_get(source, "revision");
    jval *source_config = json_get(source, "config_sha256");
    jval *source_index = json_get(source, "index_sha256");
    uint64_t count_value = 0;
    int valid = schema && schema->t == J_STR &&
                strcmp(schema->str, "ergo-weighted-joint-svd-overlay-v1") == 0 &&
                coverage && coverage->t == J_BOOL && coverage->boolean == 1 &&
                json_uint64(count, &count_value) && count_value == 16128 &&
                source_model && source_model->t == J_STR &&
                strcmp(source_model->str, "Amazon-FMR-Ergo-bf16") == 0 &&
                source_revision && source_revision->t == J_STR &&
                strcmp(source_revision->str, "f47e685ec4b5095a0880e05cc514a4026859f9ed") == 0 &&
                source_config && source_config->t == J_STR &&
                strcmp(source_config->str, o->config_hash_hex) == 0 &&
                source_index && source_index->t == J_STR &&
                strcmp(source_index->str, o->index_hash_hex) == 0 &&
                files && files->t == J_OBJ && overrides && overrides->t == J_ARR &&
                overrides->len == 16128;
    int target_count = 0;
    if (valid) {
        for (int i = 0; i < overrides->len; ++i) {
            jval *entry = overrides->kids[i];
            uint64_t layer = 0, expert = 0;
            if (!json_uint64(json_get(entry, "layer"), &layer) ||
                !json_uint64(json_get(entry, "expert"), &expert)) { valid = 0; break; }
            if (layer != (uint64_t)o->layer || expert != (uint64_t)o->expert) continue;
            ++target_count;
            jval *path_value = json_get(entry, "artifact_path");
            jval *hash_value = json_get(entry, "artifact_sha256");
            jval *up_key = json_get(entry, "up_tensor_key");
            jval *down_key = json_get(entry, "down_tensor_key");
            uint64_t up_axis = UINT64_MAX, down_axis = UINT64_MAX;
            uint64_t bytes_value = 0;
            char expected_up[128], expected_down[128];
            snprintf(expected_up, sizeof(expected_up), "layers.%d.feed_forward.up_proj", o->layer);
            snprintf(expected_down, sizeof(expected_down), "layers.%d.feed_forward.down_proj", o->layer);
            jval *factor_metadata = json_get(entry, "factor_metadata");
            uint64_t fm_layer = 0, fm_expert = 0, fm_hidden = 0, fm_intermediate = 0, fm_rank = 0;
            jval *fm_dtype = json_get(factor_metadata, "dtype");
            jval *fm_config = json_get(factor_metadata, "config_sha256");
            jval *fm_index = json_get(factor_metadata, "index_sha256");
            if (!path_value || path_value->t != J_STR ||
                strcmp(path_value->str, relative_path) != 0 ||
                !hash_value || hash_value->t != J_STR ||
                strcmp(hash_value->str, o->artifact_hash_hex) != 0 ||
                !json_uint64(json_get(entry, "artifact_bytes"), &bytes_value) ||
                bytes_value != (uint64_t)*artifact_bytes ||
                !up_key || up_key->t != J_STR || strcmp(up_key->str, expected_up) != 0 ||
                !down_key || down_key->t != J_STR || strcmp(down_key->str, expected_down) != 0 ||
                !json_uint64(json_get(entry, "up_expert_axis"), &up_axis) || up_axis != 0 ||
                !json_uint64(json_get(entry, "down_expert_axis"), &down_axis) || down_axis != 0 ||
                !json_uint64(json_get(factor_metadata, "layer"), &fm_layer) || fm_layer != layer ||
                !json_uint64(json_get(factor_metadata, "expert"), &fm_expert) || fm_expert != expert ||
                !json_uint64(json_get(factor_metadata, "hidden"), &fm_hidden) || fm_hidden != 8192 ||
                !json_uint64(json_get(factor_metadata, "intermediate"), &fm_intermediate) || fm_intermediate != 4096 ||
                !json_uint64(json_get(factor_metadata, "rank"), &fm_rank) || fm_rank != 512 ||
                !fm_dtype || fm_dtype->t != J_STR || strcmp(fm_dtype->str, "BF16") != 0 ||
                !fm_config || fm_config->t != J_STR || strcmp(fm_config->str, o->config_hash_hex) != 0 ||
                !fm_index || fm_index->t != J_STR || strcmp(fm_index->str, o->index_hash_hex) != 0) {
                valid = 0;
                break;
            }
            jval *file_entry = json_get(files, relative_path);
            jval *file_hash = json_get(file_entry, "sha256");
            uint64_t file_bytes = 0;
            if (!file_entry || !file_hash || file_hash->t != J_STR ||
                strcmp(file_hash->str, o->artifact_hash_hex) != 0 ||
                !json_uint64(json_get(file_entry, "bytes"), &file_bytes) ||
                file_bytes != (uint64_t)*artifact_bytes) { valid = 0; break; }
        }
    }
    if (target_count != 1) valid = 0;
    free_json_tree(root);
    free(arena);
    return valid;
}

static float *deterministic_token_input(uint32_t token_id, size_t hidden) {
    float *x = malloc(hidden * sizeof(*x));
    if (!x) return NULL;
    uint32_t state = 0x9e3779b9u ^ token_id;
    for (size_t i = 0; i < hidden; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        int32_t centered = (int32_t)(state & 0xffffu) - 32768;
        x[i] = (float)centered / 32768.0f;
    }
    return x;
}

int main(int argc, char **argv) {
    options_t opt;
    if (!parse_args(argc, argv, &opt)) {
        usage(argv[0]);
        return 2;
    }

    char verified_artifact_path[4096];
    size_t verified_artifact_bytes = 0;
    if (!verify_manifest_override(opt.overlay_dir, &opt,
            verified_artifact_path, &verified_artifact_bytes)) {
        fputs("FAIL: checkpoint/package/artifact integrity preflight failed", stderr);
        return 3;
    }

    ergo_catalog_t catalog;
    if (ergo_catalog_load(opt.model_dir, &catalog) != 0) {
        fprintf(stderr, "FAIL: Ergo catalog/config load failed\n");
        return 3;
    }
    if (catalog.num_hidden_layers != 64 || catalog.hidden_size != 8192) {
        fprintf(stderr, "FAIL: unexpected model dimensions layers=%d hidden=%d\n",
                catalog.num_hidden_layers, catalog.hidden_size);
        ergo_catalog_free(&catalog);
        return 4;
    }

    float *input = deterministic_token_input(opt.token_id, (size_t)catalog.hidden_size);
    if (!input) {
        ergo_catalog_free(&catalog);
        return 5;
    }
    ergo_runtime_t runtime;
    if (ergo_runtime_init(&runtime, &catalog, opt.model_dir, opt.overlay_dir,
            opt.config_hash, opt.index_hash, opt.cache_bytes) != 0) {
        free(input);
        ergo_catalog_free(&catalog);
        fprintf(stderr, "FAIL: runtime initialization failed\n");
        return 6;
    }

    ergo_runtime_compare_report_t report, replay_report;
    int rc = ergo_runtime_compare_layer(&runtime, opt.layer, opt.expert,
                                        input, 1, &report);
    uint64_t replay_hits = 0;
    size_t replay_read_delta = 0;
    int cache_replay_verified = 0;
    if (rc == 0) {
        const float *range_inputs[1] = { input };
        size_t range_rows[1] = { 1 };
        rc = ergo_runtime_compare_range(&runtime, opt.layer, opt.layer,
                opt.expert, range_inputs, range_rows, &replay_report);
        if (rc == 0) {
            replay_hits = replay_report.cache_hits - report.cache_hits;
            replay_read_delta = replay_report.source_bytes_read - report.source_bytes_read;
            cache_replay_verified = replay_hits == 4 && replay_read_delta == 0 &&
                replay_report.cache_current_bytes == report.cache_current_bytes &&
                replay_report.cache_peak_bytes == report.cache_peak_bytes &&
                replay_report.cache_evictions == report.cache_evictions;
            if (!cache_replay_verified) rc = -1;
        }
    }
    if (rc != 0) {
        fprintf(stderr, "FAIL: real expert operator/cache replay failed (layer=%d expert=%d)\n",
                opt.layer, opt.expert);
    } else {
        printf("{\"status\":\"operator_probe_complete\","
               "\"scope\":\"one_expert_not_full_model\","
               "\"input_source\":\"seeded_synthetic_expert_boundary\","
               "\"integrity_preflight_verified\":true,\"verified_artifact_bytes\":%zu,"
               "\"config_sha256\":\"%s\",\"index_sha256\":\"%s\","
               "\"overlay_manifest_sha256\":\"%s\",\"artifact_sha256\":\"%s\","
               "\"token_fixture_id\":%u,\"input_rows\":1,"
               "\"layer\":%d,\"expert\":%d,"
               "\"cache_limit_bytes\":%zu,\"cache_current_bytes\":%zu,"
               "\"cache_peak_bytes\":%zu,\"cache_within_limit\":%s,"
               "\"cache_hits\":%llu,\"cache_misses\":%llu,"
               "\"cache_evictions\":%llu,\"source_bytes_read\":%zu,"
               "\"cache_replay_verified\":%s,\"cache_replay_hit_delta\":%llu,"
               "\"cache_replay_read_bytes_delta\":%zu,"
               "\"pre_norm\":{\"elements\":%zu,\"max_abs\":%.9g,"
               "\"relative_l2\":%.9g,\"cosine\":%.12g},"
               "\"post_expert_norm\":{\"elements\":%zu,\"max_abs\":%.9g,"
               "\"relative_l2\":%.9g,\"cosine\":%.12g}}\n",
               verified_artifact_bytes,
               opt.config_hash_hex, opt.index_hash_hex,
               opt.manifest_hash_hex, opt.artifact_hash_hex,
               opt.token_id, opt.layer, opt.expert,
               report.cache_limit_bytes, report.cache_current_bytes,
               report.cache_peak_bytes,
               report.cache_peak_bytes <= report.cache_limit_bytes ? "true" : "false",
               (unsigned long long)report.cache_hits,
               (unsigned long long)report.cache_misses,
               (unsigned long long)report.cache_evictions,
               report.source_bytes_read,
               cache_replay_verified ? "true" : "false",
               (unsigned long long)replay_hits, replay_read_delta,
               report.pre_norm.elements, report.pre_norm.max_abs,
               report.pre_norm.relative_l2, report.pre_norm.cosine,
               report.post_expert_norm.elements, report.post_expert_norm.max_abs,
               report.post_expert_norm.relative_l2, report.post_expert_norm.cosine);
    }

    ergo_runtime_free(&runtime);
    free(input);
    ergo_catalog_free(&catalog);
    return rc == 0 ? 0 : 7;
}
