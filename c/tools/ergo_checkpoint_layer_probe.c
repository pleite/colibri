#define _POSIX_C_SOURCE 200809L
#include "../ergo_catalog.h"
#include "../ergo/attention_cpu.h"
#include "../ergo/dense_cpu.h"
#include "../ergo/layer_cpu.h"
#include "../ergo/moe_cpu.h"
#include "../ergo/kv_cache.h"
#include "../ergo/sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define HIDDEN 8192
#define EXPERTS 256
#define TOP_K 8
#define DENSE_INTERMEDIATE 32768
#define MOE_INTERMEDIATE 4096
#define SHARED_INTERMEDIATE 8192
#define PROBE_ROWS 2
#define TOKEN0 2
#define TOKEN1 3

typedef struct {
    ergo_catalog_t *catalog;
} probe_provider_t;

typedef struct {
    uint16_t *qkv;
    uint16_t *wo;
    float *attention_norm;
    float *post_attention_norm;
    float *attention_gate;
    float *q_norm;
    float *k_norm;
    uint16_t *dense_up;
    uint16_t *dense_down;
    float *pre_ffn_norm;
    float *post_ffn_norm;
    float *ffn_gate;
    uint16_t *router_gate;
    float *router_bias;
    uint16_t *shared_up;
    uint16_t *shared_down;
    float *shared_norm;
} layer_storage_t;

static int read_exact(int fd, void *buffer, size_t size, int64_t offset) {
    uint8_t *dst = buffer;
    size_t done = 0;
    while (done < size) {
        if (offset < 0 || (uint64_t)offset + done > (uint64_t)INT64_MAX) return 0;
        ssize_t n = pread(fd, dst + done, size - done, (off_t)(offset + (int64_t)done));
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static int expected_numel(int ndim, const int64_t *shape, size_t *count) {
    size_t n = 1;
    if (ndim <= 0 || ndim > 3 || !shape || !count) return 0;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] <= 0 || (uint64_t)shape[i] > SIZE_MAX / n) return 0;
        n *= (size_t)shape[i];
    }
    *count = n;
    return 1;
}

static int find_tensor(ergo_catalog_t *catalog, const char *name,
                       int ndim, const int64_t *shape, int dtype,
                       st_tensor *meta, size_t *elements) {
    size_t expected;
    if (!expected_numel(ndim, shape, &expected) ||
        !ergo_catalog_find_tensor(catalog, name, meta) || meta->ndim != ndim ||
        meta->dtype != dtype || meta->numel != (int64_t)expected ||
        meta->nbytes <= 0 || meta->off < 0) return 0;
    for (int i = 0; i < ndim; ++i)
        if (meta->shape[i] != shape[i]) return 0;
    size_t item_size = dtype == 0 ? 2 : dtype == 2 ? 4 : 0;
    if (!item_size || expected > SIZE_MAX / item_size ||
        (size_t)meta->nbytes != expected * item_size ||
        (uint64_t)meta->off > (uint64_t)INT64_MAX - (uint64_t)meta->nbytes) return 0;
    if (elements) *elements = expected;
    return 1;
}

static int load_bf16(ergo_catalog_t *catalog, const char *name,
                     int ndim, const int64_t *shape, uint16_t **out) {
    st_tensor meta;
    if (!out || !find_tensor(catalog, name, ndim, shape, 0, &meta, NULL)) return 0;
    uint16_t *buffer = malloc((size_t)meta.nbytes);
    if (!buffer) return 0;
    if (!read_exact(meta.fd, buffer, (size_t)meta.nbytes, meta.off)) {
        free(buffer);
        return 0;
    }
    *out = buffer;
    return 1;
}

static int load_f32(ergo_catalog_t *catalog, const char *name,
                    int ndim, const int64_t *shape, float **out) {
    st_tensor meta;
    if (!out || !find_tensor(catalog, name, ndim, shape, 2, &meta, NULL)) return 0;
    float *buffer = malloc((size_t)meta.nbytes);
    if (!buffer) return 0;
    if (!read_exact(meta.fd, buffer, (size_t)meta.nbytes, meta.off)) {
        free(buffer);
        return 0;
    }
    *out = buffer;
    return 1;
}

static void free_layer(layer_storage_t *s) {
    if (!s) return;
    free(s->qkv); free(s->wo); free(s->attention_norm);
    free(s->post_attention_norm); free(s->attention_gate);
    free(s->q_norm); free(s->k_norm); free(s->dense_up); free(s->dense_down);
    free(s->pre_ffn_norm); free(s->post_ffn_norm); free(s->ffn_gate);
    free(s->router_gate); free(s->router_bias); free(s->shared_up);
    free(s->shared_down); free(s->shared_norm);
    memset(s, 0, sizeof(*s));
}

static int load_layer(ergo_catalog_t *catalog, int layer_id,
                      layer_storage_t *s) {
    char key[160];
    const int64_t qkv_shape[2] = {10240, HIDDEN};
    const int64_t wo_shape[2] = {HIDDEN, HIDDEN};
    const int64_t norm_shape[1] = {HIDDEN};
    const int64_t head_norm_shape[1] = {128};
    if (!s) return 0;
    memset(s, 0, sizeof(*s));
#define LOAD_BF16_FIELD(field, fmt, ndim, shp) \
    do { snprintf(key, sizeof(key), fmt, layer_id); \
         if (!load_bf16(catalog, key, ndim, shp, &s->field)) goto fail; } while (0)
#define LOAD_F32_FIELD(field, fmt, ndim, shp) \
    do { snprintf(key, sizeof(key), fmt, layer_id); \
         if (!load_f32(catalog, key, ndim, shp, &s->field)) goto fail; } while (0)
    LOAD_BF16_FIELD(qkv, "layers.%d.attention.wqkv.weight", 2, qkv_shape);
    LOAD_BF16_FIELD(wo, "layers.%d.attention.wo.weight", 2, wo_shape);
    LOAD_F32_FIELD(attention_norm, "layers.%d.attention_norm.weight", 1, norm_shape);
    LOAD_F32_FIELD(post_attention_norm, "layers.%d.post_attention_norm.weight", 1, norm_shape);
    LOAD_F32_FIELD(attention_gate, "layers.%d.post_attention_residual.scale", 1, norm_shape);
    LOAD_F32_FIELD(q_norm, "layers.%d.attention.q_norm.weight", 1, head_norm_shape);
    LOAD_F32_FIELD(k_norm, "layers.%d.attention.k_norm.weight", 1, head_norm_shape);
    LOAD_F32_FIELD(pre_ffn_norm, "layers.%d.ffn_norm.weight", 1, norm_shape);
    LOAD_F32_FIELD(post_ffn_norm, "layers.%d.post_ffn_norm.weight", 1, norm_shape);
    LOAD_F32_FIELD(ffn_gate, "layers.%d.post_ffn_residual.scale", 1, norm_shape);

    if (layer_id == 0) {
        const int64_t up_shape[2] = {DENSE_INTERMEDIATE, HIDDEN};
        const int64_t down_shape[2] = {HIDDEN, DENSE_INTERMEDIATE};
        LOAD_BF16_FIELD(dense_up, "layers.%d.feed_forward.up.weight", 2, up_shape);
        LOAD_BF16_FIELD(dense_down, "layers.%d.feed_forward.down.weight", 2, down_shape);
    } else {
        const int64_t router_shape[2] = {HIDDEN, EXPERTS};
        const int64_t experts_shape[1] = {EXPERTS};
        const int64_t shared_shape[2] = {HIDDEN, SHARED_INTERMEDIATE};
        const int64_t shared_down_shape[2] = {SHARED_INTERMEDIATE, HIDDEN};
        LOAD_BF16_FIELD(router_gate, "layers.%d.feed_forward.gate_kernel", 2, router_shape);
        LOAD_F32_FIELD(router_bias, "layers.%d.feed_forward.router_bias", 1, experts_shape);
        LOAD_BF16_FIELD(shared_up, "layers.%d.feed_forward.shared_up_proj", 2, shared_shape);
        LOAD_BF16_FIELD(shared_down, "layers.%d.feed_forward.shared_down_proj", 2, shared_down_shape);
        LOAD_F32_FIELD(shared_norm, "layers.%d.feed_forward.shared_expert_output_norm.scale", 1, norm_shape);
    }
#undef LOAD_BF16_FIELD
#undef LOAD_F32_FIELD
    return 1;
fail:
#undef LOAD_BF16_FIELD
#undef LOAD_F32_FIELD
    free_layer(s);
    return 0;
}

static int load_expert_slice(ergo_catalog_t *catalog, const char *name,
                             int expert_id, int expected_dtype,
                             int expected_ndim, const int64_t *expected_shape,
                             size_t expected_bytes, void **out) {
    st_tensor meta;
    if (!out || expert_id < 0 || expert_id >= EXPERTS ||
        !ergo_catalog_find_tensor(catalog, name, &meta) ||
        meta.ndim != expected_ndim || meta.shape[0] != EXPERTS ||
        meta.dtype != expected_dtype ||
        meta.nbytes <= 0 || meta.nbytes % EXPERTS != 0 || meta.off < 0 ||
        (size_t)(meta.nbytes / EXPERTS) != expected_bytes ||
        (uint64_t)meta.off > (uint64_t)INT64_MAX - (uint64_t)meta.nbytes) return 0;
    for (int i = 0; i < expected_ndim; ++i)
        if (meta.shape[i] != expected_shape[i]) return 0;
    size_t slice_bytes = (size_t)(meta.nbytes / EXPERTS);
    uint64_t delta = (uint64_t)expert_id * slice_bytes;
    if (delta > (uint64_t)INT64_MAX - (uint64_t)meta.off) return 0;
    void *buffer = malloc(slice_bytes);
    if (!buffer) return 0;
    if (!read_exact(meta.fd, buffer, slice_bytes, meta.off + (int64_t)delta)) {
        free(buffer);
        return 0;
    }
    *out = buffer;
    return 1;
}

static int load_expert(void *opaque, int layer_id, uint32_t expert_id,
                       ergo_moe_expert_weights_t *out) {
    probe_provider_t *provider = opaque;
    if (!provider || !provider->catalog || !out || layer_id < 1 ||
        layer_id >= 64 || expert_id >= EXPERTS) return -1;
    char up_key[128], down_key[128], norm_key[128];
    const int64_t up_shape[3] = {EXPERTS, HIDDEN, MOE_INTERMEDIATE};
    const int64_t down_shape[3] = {EXPERTS, MOE_INTERMEDIATE, HIDDEN};
    const int64_t norm_shape[2] = {EXPERTS, HIDDEN};
    snprintf(up_key, sizeof(up_key), "layers.%d.feed_forward.up_proj", layer_id);
    snprintf(down_key, sizeof(down_key), "layers.%d.feed_forward.down_proj", layer_id);
    snprintf(norm_key, sizeof(norm_key), "layers.%d.feed_forward.expert_output_norm.scale", layer_id);
    uint16_t *up = NULL, *down = NULL;
    float *norm = NULL;
    if (!load_expert_slice(provider->catalog, up_key, (int)expert_id, 0,
                           3, up_shape,
                           HIDDEN * MOE_INTERMEDIATE * sizeof(uint16_t), (void **)&up) ||
        !load_expert_slice(provider->catalog, down_key, (int)expert_id, 0,
                           3, down_shape,
                           MOE_INTERMEDIATE * HIDDEN * sizeof(uint16_t), (void **)&down) ||
        !load_expert_slice(provider->catalog, norm_key, (int)expert_id, 2,
                           2, norm_shape,
                           HIDDEN * sizeof(float), (void **)&norm)) {
        free(up); free(down); free(norm);
        return -1;
    }
    *out = (ergo_moe_expert_weights_t){
        .expert_id = expert_id,
        .up_bf16 = up, .up_elements = HIDDEN * MOE_INTERMEDIATE,
        .down_bf16 = down, .down_elements = MOE_INTERMEDIATE * HIDDEN,
        .norm_scale_f32 = norm, .norm_elements = HIDDEN
    };
    return 0;
}

static void release_expert(void *opaque, ergo_moe_expert_weights_t *weights) {
    (void)opaque;
    if (!weights) return;
    free((void *)weights->up_bf16);
    free((void *)weights->down_bf16);
    free((void *)weights->norm_scale_f32);
    memset(weights, 0, sizeof(*weights));
}

static int load_embedding_rows(ergo_catalog_t *catalog, float *hidden) {
    st_tensor meta;
    const char *key = "tok_embeddings.weight";
    const uint64_t ids[PROBE_ROWS] = {TOKEN0, TOKEN1};
    if (!ergo_catalog_find_tensor(catalog, key, &meta) || meta.dtype != 2 ||
        meta.ndim != 2 || meta.shape[0] != 262144 || meta.shape[1] != HIDDEN ||
        meta.nbytes != (int64_t)262144 * HIDDEN * (int64_t)sizeof(float) || meta.off < 0)
        return 0;
    size_t row_bytes = HIDDEN * sizeof(float);
    for (size_t row = 0; row < PROBE_ROWS; ++row) {
        uint64_t delta = ids[row] * row_bytes;
        if (delta > (uint64_t)INT64_MAX - (uint64_t)meta.off ||
            !read_exact(meta.fd, hidden + row * HIDDEN, row_bytes,
                        meta.off + (int64_t)delta)) return 0;
    }
    return 1;
}

static int write_layer_output(const char *out_dir, int layer_id,
                              const float *values, size_t elements) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/layer_%02d.bin", out_dir, layer_id);
    if (n < 0 || (size_t)n >= sizeof(path)) return 0;
    size_t bytes = elements * sizeof(float);
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return 0;
    size_t done = 0;
    while (done < bytes) {
        ssize_t written = write(fd, (const uint8_t *)values + done, bytes - done);
        if (written <= 0) { close(fd); return 0; }
        done += (size_t)written;
    }
    int ok = fsync(fd) == 0;
    if (close(fd) != 0) ok = 0;
    return ok;
}

static int write_blob(const char *out_dir, const char *name,
                      const void *data, size_t bytes) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/%s", out_dir, name);
    if (n < 0 || (size_t)n >= sizeof(path)) return 0;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return 0;
    size_t done = 0;
    while (done < bytes) {
        ssize_t written = write(fd, (const uint8_t *)data + done, bytes - done);
        if (written <= 0) { close(fd); return 0; }
        done += (size_t)written;
    }
    int ok = fsync(fd) == 0;
    if (close(fd) != 0) ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <bf16-checkpoint-dir> <fresh-output-dir>\n", argv[0]);
        return 2;
    }
    if (mkdir(argv[2], 0755) != 0) {
        perror("mkdir output");
        return 2;
    }
    ergo_catalog_t catalog;
    if (ergo_catalog_load(argv[1], &catalog) != 0) {
        fprintf(stderr, "checkpoint metadata catalogue rejected input\n");
        return 3;
    }
    if (catalog.num_hidden_layers != 64 || catalog.hidden_size != HIDDEN ||
        catalog.num_attention_heads != 64 || catalog.num_key_value_heads != 8 ||
        catalog.head_dim != 128) {
        ergo_catalog_free(&catalog);
        fprintf(stderr, "unexpected catalog topology\n");
        return 3;
    }

    char config_path[4096], index_path[4096], config_hash[65], index_hash[65];
    uint8_t digest[32];
    snprintf(config_path, sizeof(config_path), "%s/config.json", argv[1]);
    snprintf(index_path, sizeof(index_path), "%s/model.safetensors.index.json", argv[1]);
    if (ergo_sha256_file(config_path, digest) != 0) {
        ergo_catalog_free(&catalog);
        fprintf(stderr, "cannot hash checkpoint config\n");
        return 3;
    }
    ergo_sha256_hex(digest, config_hash);
    if (ergo_sha256_file(index_path, digest) != 0) {
        ergo_catalog_free(&catalog);
        fprintf(stderr, "cannot hash checkpoint index\n");
        return 3;
    }
    ergo_sha256_hex(digest, index_hash);
    printf("config_sha256=%s\nindex_sha256=%s\n", config_hash, index_hash);

    float *hidden = malloc(PROBE_ROWS * HIDDEN * sizeof(float));
    float *next = malloc(PROBE_ROWS * HIDDEN * sizeof(float));
    if (!hidden || !next || !load_embedding_rows(&catalog, hidden)) {
        free(hidden); free(next); ergo_catalog_free(&catalog);
        fprintf(stderr, "failed to read the two checkpoint embedding rows\n");
        return 4;
    }
    uint64_t positions[PROBE_ROWS] = {0, 1};
    uint8_t valid[PROBE_ROWS] = {1, 1};
    probe_provider_t provider = {.catalog = &catalog};

    for (int layer_id = 0; layer_id <= 3; ++layer_id) {
        layer_storage_t storage;
        if (!load_layer(&catalog, layer_id, &storage)) {
            fprintf(stderr, "layer %d weight inventory/type mismatch\n", layer_id);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            return 5;
        }
        size_t sliding_window = catalog.layers[layer_id].attn_type == ERGO_ATTN_SLIDING ? 512 : 0;
        ergo_attention_shape_t attention_shape = {
            .hidden = HIDDEN, .query_heads = 64, .kv_heads = 8, .head_dim = 128,
            .sliding_window = sliding_window, .rope_theta = 1000000.0,
            .rms_norm_eps = 1e-12f, .use_rope = sliding_window != 0
        };
        ergo_attention_weights_t attention_weights = {
            .input_norm_scale_f32 = storage.attention_norm,
            .qkv_weight_bf16 = storage.qkv,
            .qkv_weight_elements = 10240u * HIDDEN,
            .q_norm_scale_f32 = storage.q_norm,
            .k_norm_scale_f32 = storage.k_norm,
            .output_weight_bf16 = storage.wo,
            .output_weight_elements = HIDDEN * HIDDEN,
            .post_norm_scale_f32 = storage.post_attention_norm,
            .residual_gate_scale_f32 = storage.attention_gate
        };
        ergo_kv_cache_t cache;
        if (ergo_kv_cache_init(&cache, 8, 128,
                sliding_window ? 0 : PROBE_ROWS, sliding_window) != 0) {
            free_layer(&storage); free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d KV init failed\n", layer_id);
            return 6;
        }

        int rc;
        float after_attention[PROBE_ROWS * HIDDEN];
        uint16_t qkv_trace[PROBE_ROWS * 10240];
        uint16_t query_trace[PROBE_ROWS * HIDDEN];
        uint16_t key_trace[PROBE_ROWS * 8 * 128];
        uint16_t value_trace[PROBE_ROWS * 8 * 128];
        uint16_t probability_trace[PROBE_ROWS * 64 * 512];
        uint16_t attention_context[PROBE_ROWS * HIDDEN];
        uint16_t attention_projected[PROBE_ROWS * HIDDEN];
        ergo_attention_trace_t attention_trace = {
            .qkv_bf16 = qkv_trace, .qkv_capacity = PROBE_ROWS * 10240,
            .query_bf16 = query_trace, .query_capacity = PROBE_ROWS * HIDDEN,
            .key_bf16 = key_trace, .key_capacity = PROBE_ROWS * 8 * 128,
            .value_bf16 = value_trace, .value_capacity = PROBE_ROWS * 8 * 128,
            .attention_probabilities_bf16 = probability_trace,
            .attention_probabilities_capacity = PROBE_ROWS * 64 * cache.capacity,
            .context_bf16 = attention_context,
            .context_capacity = PROBE_ROWS * HIDDEN,
            .projected_bf16 = attention_projected,
            .projected_capacity = PROBE_ROWS * HIDDEN
        };
        uint32_t route_ids[PROBE_ROWS * TOP_K];
        float route_weights[PROBE_ROWS * TOP_K];
        uint16_t branch_bf16[PROBE_ROWS * HIDDEN];
        ergo_moe_trace_t moe_trace = {0};
        rc = ergo_attention_forward_traced(&attention_shape, &attention_weights,
                hidden, positions, positions, valid, PROBE_ROWS, &cache,
                after_attention, PROBE_ROWS * HIDDEN, &attention_trace);
        if (rc != 0) {
            ergo_kv_cache_free(&cache); free_layer(&storage);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d attention forward failed\n", layer_id);
            return 7;
        }
        char attention_name[64];
        snprintf(attention_name, sizeof(attention_name),
                 "after_attention_layer_%02d.f32", layer_id);
        if (!write_blob(argv[2], attention_name, after_attention, sizeof(after_attention))) {
            ergo_kv_cache_free(&cache); free_layer(&storage);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d attention output write failed\n", layer_id);
            return 8;
        }
        char context_name[64], projected_name[64];
        char qkv_name[64], query_name[64], key_name[64], value_name[64], probability_name[64];
        snprintf(context_name, sizeof(context_name),
                 "attention_context_layer_%02d.bf16", layer_id);
        snprintf(projected_name, sizeof(projected_name),
                 "attention_projected_layer_%02d.bf16", layer_id);
        snprintf(qkv_name, sizeof(qkv_name), "qkv_layer_%02d.bf16", layer_id);
        snprintf(query_name, sizeof(query_name), "query_layer_%02d.bf16", layer_id);
        snprintf(key_name, sizeof(key_name), "key_layer_%02d.bf16", layer_id);
        snprintf(value_name, sizeof(value_name), "value_layer_%02d.bf16", layer_id);
        snprintf(probability_name, sizeof(probability_name),
                 "attention_probabilities_layer_%02d.bf16", layer_id);
        size_t probability_trace_bytes =
            PROBE_ROWS * 64 * cache.capacity * sizeof(uint16_t);
        if (!write_blob(argv[2], context_name, attention_context, sizeof(attention_context)) ||
            !write_blob(argv[2], projected_name, attention_projected, sizeof(attention_projected)) ||
            !write_blob(argv[2], qkv_name, qkv_trace, sizeof(qkv_trace)) ||
            !write_blob(argv[2], query_name, query_trace, sizeof(query_trace)) ||
            !write_blob(argv[2], key_name, key_trace, sizeof(key_trace)) ||
            !write_blob(argv[2], value_name, value_trace, sizeof(value_trace)) ||
            !write_blob(argv[2], probability_name, probability_trace,
                        probability_trace_bytes)) {
            ergo_kv_cache_free(&cache); free_layer(&storage);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d attention trace write failed\n", layer_id);
            return 8;
        }
        if (layer_id == 0) {
            ergo_dense_ffn_shape_t dense_shape = {
                .hidden = HIDDEN, .intermediate = DENSE_INTERMEDIATE,
                .rms_norm_eps = 1e-12f
            };
            ergo_dense_ffn_weights_t dense_weights = {
                .pre_ffn_norm_scale_f32 = storage.pre_ffn_norm,
                .up_weight_bf16 = storage.dense_up,
                .up_weight_elements = HIDDEN * DENSE_INTERMEDIATE,
                .down_weight_bf16 = storage.dense_down,
                .down_weight_elements = DENSE_INTERMEDIATE * HIDDEN,
                .post_ffn_norm_scale_f32 = storage.post_ffn_norm,
                .post_ffn_residual_scale_f32 = storage.ffn_gate
            };
            rc = ergo_dense_ffn_forward(&dense_shape, &dense_weights,
                    after_attention, PROBE_ROWS, next, PROBE_ROWS * HIDDEN);
        } else {
            moe_trace = (ergo_moe_trace_t){
                .expert_ids = route_ids, .expert_ids_capacity = PROBE_ROWS * TOP_K,
                .route_weights_f32 = route_weights,
                .route_weights_capacity = PROBE_ROWS * TOP_K,
                .branch_bf16 = branch_bf16,
                .branch_capacity = PROBE_ROWS * HIDDEN
            };
            ergo_moe_shape_t moe_shape = {
                .hidden = HIDDEN, .intermediate = MOE_INTERMEDIATE,
                .shared_intermediate = SHARED_INTERMEDIATE,
                .experts = EXPERTS, .top_k = TOP_K, .rms_norm_eps = 1e-12f,
                .routed_scaling_factor = 2.8284271247461903f
            };
            ergo_moe_layer_weights_t moe_layer = {
                .layer_id = layer_id,
                .pre_ffn_norm_scale_f32 = storage.pre_ffn_norm,
                .router_gate_bf16 = storage.router_gate,
                .router_gate_elements = HIDDEN * EXPERTS,
                .router_bias_f32 = storage.router_bias,
                .router_bias_elements = EXPERTS,
                .shared_up_bf16 = storage.shared_up,
                .shared_up_elements = HIDDEN * SHARED_INTERMEDIATE,
                .shared_down_bf16 = storage.shared_down,
                .shared_down_elements = SHARED_INTERMEDIATE * HIDDEN,
                .shared_norm_scale_f32 = storage.shared_norm,
                .shared_norm_elements = HIDDEN,
                .post_ffn_norm_scale_f32 = storage.post_ffn_norm,
                .post_ffn_residual_scale_f32 = storage.ffn_gate
            };
            rc = ergo_moe_forward(&moe_shape, &moe_layer, after_attention,
                    PROBE_ROWS, load_expert, release_expert, &provider,
                    next, PROBE_ROWS * HIDDEN, &moe_trace);
        }
        if (rc != 0) {
            ergo_kv_cache_free(&cache); free_layer(&storage);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d forward failed\n", layer_id);
            return 7;
        }
        if (!write_layer_output(argv[2], layer_id, next, PROBE_ROWS * HIDDEN)) {
            ergo_kv_cache_free(&cache); free_layer(&storage);
            free(hidden); free(next); ergo_catalog_free(&catalog);
            fprintf(stderr, "layer %d output write failed\n", layer_id);
            return 8;
        }
        if (layer_id > 0) {
            char ids_name[64], weights_name[64], branch_name[64];
            snprintf(ids_name, sizeof(ids_name), "routes_layer_%02d.u32", layer_id);
            snprintf(weights_name, sizeof(weights_name), "route_weights_layer_%02d.f32", layer_id);
            snprintf(branch_name, sizeof(branch_name), "branch_layer_%02d.bf16", layer_id);
            if (!write_blob(argv[2], ids_name, route_ids, sizeof(route_ids)) ||
                !write_blob(argv[2], weights_name, route_weights, sizeof(route_weights)) ||
                !write_blob(argv[2], branch_name, branch_bf16, sizeof(branch_bf16))) {
                ergo_kv_cache_free(&cache); free_layer(&storage);
                free(hidden); free(next); ergo_catalog_free(&catalog);
                fprintf(stderr, "layer %d trace write failed\n", layer_id);
                return 8;
            }
        }
        printf("layer=%d type=%s attention=%s positions=2 status=complete\n",
               layer_id, layer_id == 0 ? "dense" : "sparse",
               sliding_window ? "sliding" : "full");
        memcpy(hidden, next, PROBE_ROWS * HIDDEN * sizeof(float));
        ergo_kv_cache_free(&cache);
        free_layer(&storage);
    }

    free(hidden); free(next);
    ergo_catalog_free(&catalog);
    return 0;
}
