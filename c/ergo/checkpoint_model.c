#define _POSIX_C_SOURCE 200809L
#include "checkpoint_model.h"
#include "attention_cpu.h"
#include "dense_cpu.h"
#include "layer_cpu.h"
#include "moe_cpu.h"
#include "sha256.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sys/types.h>

#define ERGO_HIDDEN 8192
#define ERGO_VOCAB 262144
#define ERGO_QUERY_HEADS 64
#define ERGO_KV_HEADS 8
#define ERGO_HEAD_DIM 128
#define ERGO_EXPERTS 256
#define ERGO_TOP_K 8
#define ERGO_DENSE_INTERMEDIATE 32768
#define ERGO_MOE_INTERMEDIATE 4096
#define ERGO_SHARED_INTERMEDIATE 8192
#define ERGO_SLIDING_WINDOW 512
#define ERGO_RMS_EPS 1e-12f
#define ERGO_ROPE_THETA 1000000.0
#define ERGO_ROUTED_SCALE 2.8284271247461903f

typedef struct {
    ergo_checkpoint_model_t *owner;
    int layer_id;
    uint16_t *qkv;
    uint8_t qkv_device_cached;
    uint16_t *attention_out;
    uint8_t attention_out_device_cached;
    float *attention_norm;
    float *q_norm;
    float *k_norm;
    float *post_attention_norm;
    float *attention_gate;
    uint16_t *dense_up;
    uint8_t dense_up_device_cached;
    uint16_t *dense_down;
    uint8_t dense_down_device_cached;
    float *dense_pre_norm;
    float *dense_post_norm;
    float *dense_gate;
    uint16_t *router_gate;
    float *router_bias;
    uint16_t *shared_up;
    uint8_t shared_up_device_cached;
    uint16_t *shared_down;
    uint8_t shared_down_device_cached;
    float *shared_norm;
    float *moe_pre_norm;
    float *moe_post_norm;
    float *moe_gate;
    size_t stage_batch_selected_factor_bytes;
    size_t stage_batch_staged_factor_bytes;
    pthread_t read_ahead_thread;
    int read_ahead_active;
    size_t read_ahead_count;
    size_t read_ahead_stride;
    uint32_t read_ahead_ids[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
    uint8_t read_ahead_should_read[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
    size_t read_ahead_slot_indices[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
    size_t read_ahead_read_count;
    uint8_t *read_ahead_slot;
    ergo_ejwf_mxfp4_view_t read_ahead_views[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
    uint8_t read_ahead_valid[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
    uint64_t read_ahead_start_ns;
    uint64_t read_ahead_end_ns;
    uint64_t read_ahead_bytes;
    uint64_t read_ahead_provider_read_span_sum_ns;
} ergo_checkpoint_layer_storage_t;

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static int verbose_progress_enabled(void) {
    const char *value = getenv("ERGO_VERBOSE_PROGRESS");
    return value && value[0] && strcmp(value, "0") != 0;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int read_exact(int fd, void *buffer, size_t size, int64_t offset) {
    uint8_t *dst = buffer;
    size_t done = 0;
    if (fd < 0 || !buffer || offset < 0) return 0;
    while (done < size) {
        if ((uint64_t)offset + done > (uint64_t)INT64_MAX) return 0;
        ssize_t n = pread(fd, dst + done, size - done,
                          (off_t)(offset + (int64_t)done));
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static inline float bf16_to_f32_fast(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float round_to_bf16_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bf16_to_f32_fast((uint16_t)(bits >> 16));
}

#ifdef ERGO_CHECKPOINT_MODEL_TEST_HOOKS
void ergo_checkpoint_model_test_round_lm_head_input(float *values, size_t count) {
    if (!values) return;
    for (size_t i = 0; i < count; ++i)
        values[i] = round_to_bf16_f32(values[i]);
}
#endif

static int finite_bf16_data(const uint16_t *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if ((values[i] & 0x7f80u) == 0x7f80u) return 0;
    return 1;
}

static int finite_f32_data(const float *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

static size_t dtype_size(int dtype) {
    switch (dtype) {
        case 0: case 1: return 2;
        case 2: return 4;
        case 3: return 1;
        default: return 0;
    }
}

static int find_tensor(ergo_catalog_t *catalog, const char *name,
                       int ndim, const int64_t *shape, int dtype,
                       st_tensor *meta) {
    size_t count = 1;
    if (!catalog || !name || !shape || !meta || ndim <= 0 || ndim > 3 ||
        !ergo_catalog_find_tensor(catalog, name, meta) || meta->ndim != ndim ||
        meta->dtype != dtype || meta->off < 0 || meta->nbytes <= 0 || meta->numel <= 0)
        return 0;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] <= 0 || (uint64_t)shape[i] > SIZE_MAX / count) return 0;
        count *= (size_t)shape[i];
        if (meta->shape[i] != shape[i]) return 0;
    }
    size_t item_size = dtype_size(dtype);
    if (!item_size || count > SIZE_MAX / item_size ||
        count != (size_t)meta->numel || count * item_size != (size_t)meta->nbytes ||
        (uint64_t)meta->off > (uint64_t)INT64_MAX - (uint64_t)meta->nbytes)
        return 0;
    return 1;
}

static int load_tensor(ergo_checkpoint_model_t *checkpoint, const char *name,
                       int ndim, const int64_t *shape, int dtype,
                       void **out, size_t *out_size) {
    st_tensor meta;
    if (!out || !out_size ||
        !find_tensor(&checkpoint->catalog, name, ndim, shape, dtype, &meta)) return 0;
    void *buffer = malloc((size_t)meta.nbytes);
    if (!buffer) return 0;
    if (!read_exact(meta.fd, buffer, (size_t)meta.nbytes, meta.off)) {
        free(buffer);
        return 0;
    }
    checkpoint->source_bytes_read += (uint64_t)meta.nbytes;
    *out = buffer;
    *out_size = (size_t)meta.nbytes;
    return 1;
}

static int load_bf16(ergo_checkpoint_model_t *checkpoint, const char *name,
                     int ndim, const int64_t *shape, uint16_t **out) {
    size_t bytes = 0;
    void *buffer = NULL;
    if (!load_tensor(checkpoint, name, ndim, shape, 0, &buffer, &bytes)) return 0;
    *out = buffer;
    return 1;
}

static int load_f32(ergo_checkpoint_model_t *checkpoint, const char *name,
                    int ndim, const int64_t *shape, float **out) {
    size_t bytes = 0;
    void *buffer = NULL;
    if (!load_tensor(checkpoint, name, ndim, shape, 2, &buffer, &bytes)) return 0;
    *out = buffer;
    return 1;
}

static void free_layer_storage(ergo_checkpoint_layer_storage_t *storage) {
    if (!storage) return;
    if (storage->read_ahead_active) {
        (void)pthread_join(storage->read_ahead_thread, NULL);
        storage->read_ahead_active = 0;
    }
    ergo_checkpoint_model_t *owner = storage->owner;
    const ergo_compute_backend_t *backend = owner ? owner->compute_backend : NULL;
#define UNPIN_CACHED(flag, tensor, in_width, out_width, layout) \
    do { \
        if (storage->flag && backend && backend->bf16_weight_cache_unpin) { \
            ergo_compute_weight_key_t key = { \
                .layer_id = storage->layer_id, .expert_id = -1, \
                .tensor_id = (tensor), \
            }; \
            (void)backend->bf16_weight_cache_unpin(backend->user, &key, \
                (in_width), (out_width), (layout)); \
        } \
    } while (0)
    UNPIN_CACHED(qkv_device_cached, ERGO_COMPUTE_TENSOR_ATTN_QKV,
        ERGO_HIDDEN, 10240, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR);
    UNPIN_CACHED(attention_out_device_cached, ERGO_COMPUTE_TENSOR_ATTN_OUT,
        ERGO_HIDDEN, ERGO_HIDDEN, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR);
    if (storage->layer_id == 0) {
        UNPIN_CACHED(dense_up_device_cached, ERGO_COMPUTE_TENSOR_DENSE_UP,
            ERGO_HIDDEN, ERGO_DENSE_INTERMEDIATE,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR);
        UNPIN_CACHED(dense_down_device_cached, ERGO_COMPUTE_TENSOR_DENSE_DOWN,
            ERGO_DENSE_INTERMEDIATE, ERGO_HIDDEN,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR);
    } else {
        UNPIN_CACHED(shared_up_device_cached, ERGO_COMPUTE_TENSOR_SHARED_UP,
            ERGO_HIDDEN, ERGO_SHARED_INTERMEDIATE,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR);
        UNPIN_CACHED(shared_down_device_cached, ERGO_COMPUTE_TENSOR_SHARED_DOWN,
            ERGO_SHARED_INTERMEDIATE, ERGO_HIDDEN,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR);
    }
#undef UNPIN_CACHED
    free(storage->qkv);
    free(storage->attention_out);
    free(storage->attention_norm);
    free(storage->q_norm);
    free(storage->k_norm);
    free(storage->post_attention_norm);
    free(storage->attention_gate);
    free(storage->dense_up);
    free(storage->dense_down);
    free(storage->dense_pre_norm);
    free(storage->dense_post_norm);
    free(storage->dense_gate);
    free(storage->router_gate);
    free(storage->router_bias);
    free(storage->shared_up);
    free(storage->shared_down);
    free(storage->shared_norm);
    free(storage->moe_pre_norm);
    free(storage->moe_post_norm);
    free(storage->moe_gate);
    free(storage);
}

static int load_bf16_or_cached(
    ergo_checkpoint_model_t *checkpoint, int layer_id,
    ergo_compute_tensor_id_t tensor_id, size_t input_width,
    size_t output_width, int layout, const char *name, int ndim,
    const int64_t *shape, uint16_t **out, uint8_t *device_cached) {
    if (!checkpoint || !name || !out || !device_cached ||
        input_width == 0 || output_width == 0 ||
        input_width > SIZE_MAX / output_width ||
        input_width * output_width > SIZE_MAX / sizeof(uint16_t)) return 0;
    size_t weight_bytes = input_width * output_width * sizeof(uint16_t);
    *out = NULL;
    *device_cached = 0;
    const ergo_compute_backend_t *backend = checkpoint->compute_backend;
    if (backend && backend->bf16_linear && backend->bf16_weight_cache_pin) {
        ergo_compute_weight_key_t key = {
            .layer_id = layer_id, .expert_id = -1,
            .tensor_id = tensor_id,
        };
        int cached = backend->bf16_weight_cache_pin(backend->user, &key,
                input_width, output_width, layout);
        if (cached < 0) return 0;
        if (cached == 1) {
            *device_cached = 1;
            checkpoint->static_weight_cache_hits++;
            checkpoint->static_weight_logical_bytes_skipped += weight_bytes;
            if (layer_id >= 0 && layer_id < 64) {
                checkpoint->layer_static_weight_cache_hits[layer_id]++;
                checkpoint->layer_static_weight_logical_bytes_skipped[layer_id] +=
                    weight_bytes;
            }
            return 1;
        }
    }
    if (!load_bf16(checkpoint, name, ndim, shape, out)) return 0;
    checkpoint->static_weight_source_reads++;
    checkpoint->static_weight_source_bytes += weight_bytes;
    if (layer_id >= 0 && layer_id < 64) {
        checkpoint->layer_static_weight_source_reads[layer_id]++;
        checkpoint->layer_static_weight_source_bytes[layer_id] += weight_bytes;
    }
    return 1;
}

static void free_host_layer_cache(ergo_checkpoint_host_layer_cache_t *host) {
    if (!host) return;
    free(host->attention_norm);
    free(host->q_norm);
    free(host->k_norm);
    free(host->post_attention_norm);
    free(host->attention_gate);
    free(host->dense_pre_norm);
    free(host->dense_post_norm);
    free(host->dense_gate);
    free(host->router_gate);
    free(host->router_bias);
    free(host->moe_pre_norm);
    free(host->shared_norm);
    free(host->moe_post_norm);
    free(host->moe_gate);
    memset(host, 0, sizeof(*host));
}

static int ensure_host_layer_cache(ergo_checkpoint_model_t *checkpoint,
                                   int layer_id) {
    if (!checkpoint || layer_id < 0 || (size_t)layer_id >= checkpoint->layers)
        return 0;
    ergo_checkpoint_host_layer_cache_t *host =
        &checkpoint->host_layers[layer_id];
    if (host->ready) return 1;
    ergo_checkpoint_host_layer_cache_t next = {0};
    char key[160];
    const int64_t hidden_shape[1] = {ERGO_HIDDEN};
    const int64_t head_shape[1] = {ERGO_HEAD_DIM};
    const int64_t router_shape[2] = {ERGO_HIDDEN, ERGO_EXPERTS};
    const int64_t router_bias_shape[1] = {ERGO_EXPERTS};
#define LOAD_HOST_F32(member, fmt, ndim, shape) \
    do { \
        snprintf(key, sizeof(key), fmt, layer_id); \
        if (!load_f32(checkpoint, key, ndim, shape, &next.member)) goto fail; \
    } while (0)
#define LOAD_HOST_BF16(member, fmt, ndim, shape) \
    do { \
        snprintf(key, sizeof(key), fmt, layer_id); \
        if (!load_bf16(checkpoint, key, ndim, shape, &next.member)) goto fail; \
    } while (0)
    LOAD_HOST_F32(attention_norm, "layers.%d.attention_norm.weight", 1,
                  hidden_shape);
    LOAD_HOST_F32(q_norm, "layers.%d.attention.q_norm.weight", 1, head_shape);
    LOAD_HOST_F32(k_norm, "layers.%d.attention.k_norm.weight", 1, head_shape);
    LOAD_HOST_F32(post_attention_norm, "layers.%d.post_attention_norm.weight",
                  1, hidden_shape);
    LOAD_HOST_F32(attention_gate, "layers.%d.post_attention_residual.scale",
                  1, hidden_shape);
    if (layer_id == 0) {
        LOAD_HOST_F32(dense_pre_norm, "layers.%d.ffn_norm.weight", 1,
                      hidden_shape);
        LOAD_HOST_F32(dense_post_norm, "layers.%d.post_ffn_norm.weight", 1,
                      hidden_shape);
        LOAD_HOST_F32(dense_gate, "layers.%d.post_ffn_residual.scale", 1,
                      hidden_shape);
    } else {
        LOAD_HOST_F32(moe_pre_norm, "layers.%d.ffn_norm.weight", 1,
                      hidden_shape);
        LOAD_HOST_BF16(router_gate, "layers.%d.feed_forward.gate_kernel", 2,
                       router_shape);
        LOAD_HOST_F32(router_bias, "layers.%d.feed_forward.router_bias", 1,
                      router_bias_shape);
        LOAD_HOST_F32(shared_norm,
                      "layers.%d.feed_forward.shared_expert_output_norm.scale",
                      1, hidden_shape);
        LOAD_HOST_F32(moe_post_norm, "layers.%d.post_ffn_norm.weight", 1,
                      hidden_shape);
        LOAD_HOST_F32(moe_gate, "layers.%d.post_ffn_residual.scale", 1,
                      hidden_shape);
    }
#undef LOAD_HOST_F32
#undef LOAD_HOST_BF16
    if (!finite_f32_data(next.attention_norm, ERGO_HIDDEN) ||
        !finite_f32_data(next.q_norm, ERGO_HEAD_DIM) ||
        !finite_f32_data(next.k_norm, ERGO_HEAD_DIM) ||
        !finite_f32_data(next.post_attention_norm, ERGO_HIDDEN) ||
        !finite_f32_data(next.attention_gate, ERGO_HIDDEN)) goto fail;
    if (layer_id == 0) {
        if (!finite_f32_data(next.dense_pre_norm, ERGO_HIDDEN) ||
            !finite_f32_data(next.dense_post_norm, ERGO_HIDDEN) ||
            !finite_f32_data(next.dense_gate, ERGO_HIDDEN)) goto fail;
    } else if (!finite_f32_data(next.moe_pre_norm, ERGO_HIDDEN) ||
        !finite_bf16_data(next.router_gate, ERGO_HIDDEN * ERGO_EXPERTS) ||
        !finite_f32_data(next.router_bias, ERGO_EXPERTS) ||
        !finite_f32_data(next.shared_norm, ERGO_HIDDEN) ||
        !finite_f32_data(next.moe_post_norm, ERGO_HIDDEN) ||
        !finite_f32_data(next.moe_gate, ERGO_HIDDEN)) goto fail;
    next.ready = 1;
    *host = next;
    size_t small_bytes = (3 * ERGO_HIDDEN + 2 * ERGO_HEAD_DIM) *
                         sizeof(float);
    if (layer_id == 0) {
        small_bytes += 3 * ERGO_HIDDEN * sizeof(float);
    } else {
        small_bytes += ERGO_HIDDEN * ERGO_EXPERTS * sizeof(uint16_t) +
            ERGO_EXPERTS * sizeof(float) +
            4 * ERGO_HIDDEN * sizeof(float);
    }
    checkpoint->host_layer_cache_bytes += small_bytes;
    return 1;

fail:
#undef LOAD_HOST_F32
#undef LOAD_HOST_BF16
    free_host_layer_cache(&next);
    return 0;
}

static void release_expert(void *opaque, ergo_moe_expert_weights_t *weights);
static int prefetch_expert(void *opaque, int layer_id, uint32_t expert_id);
static int stage_expert(void *opaque, int layer_id, uint32_t expert_id);
static int stage_experts(void *opaque, int layer_id,
                         const uint32_t *expert_ids, size_t count,
                         const ergo_ejwf_mxfp4_view_t *prefetched_views,
                         const uint8_t *prefetched_valid, uint8_t *staged);
static int prepare_read_ahead(void *opaque, int layer_id,
                              const uint32_t *expert_ids, size_t count,
                              size_t *payload_stride);
static int start_read_ahead(void *opaque, int layer_id,
                            const uint32_t *expert_ids, size_t count,
                            uint8_t *payload_slot, size_t payload_stride);
static int join_read_ahead(void *opaque, int layer_id,
                           ergo_ejwf_mxfp4_view_t *views, uint8_t *valid,
                           size_t count, uint64_t *worker_start_ns,
                           uint64_t *worker_end_ns, uint64_t *bytes_read);
static void drain_read_ahead(void *opaque, int layer_id);
static void record_read_ahead(void *opaque, int layer_id, uint64_t worker_ns,
                              uint64_t overlap_ns, uint64_t bytes_read,
                              size_t successful_reads);
static void release_staged_expert(void *opaque, int layer_id,
                                  uint32_t expert_id);
static void record_stage_batch(void *opaque, int layer_id,
                              size_t selected_experts,
                              size_t staged_experts,
                              size_t on_demand_experts,
                              int rolled_back);
static void record_route_selections(void *opaque, int layer_id,
                                    const uint32_t *per_expert_counts,
                                    size_t expert_count);

static int get_expert_norm_scale(ergo_checkpoint_model_t *checkpoint,
                                 int layer_id, uint32_t expert_id,
                                 const char *tensor_name, float **out_norm) {
    if (!checkpoint || !out_norm || layer_id < 1 || layer_id >= 64 ||
        expert_id >= ERGO_EXPERTS || !tensor_name) return -1;
    float *cached = checkpoint->expert_norm_cache[layer_id][expert_id];
    if (cached) {
        checkpoint->expert_norm_cache_hits++;
        checkpoint->layer_norm_cache_hits[layer_id]++;
        *out_norm = cached;
        return 0;
    }
    void *raw = NULL;
    size_t bytes = 0;
    st_tensor meta;
    if (ergo_weight_provider_get_bf16_slice(&checkpoint->weight_provider,
            layer_id, (int)expert_id, tensor_name, &raw, &bytes, &meta) != 0 ||
        meta.dtype != 2 || meta.ndim != 2 || meta.shape[0] != 1 ||
        meta.shape[1] != ERGO_HIDDEN || bytes != ERGO_HIDDEN * sizeof(float) ||
        !finite_f32_data((const float *)raw, ERGO_HIDDEN)) {
        free(raw);
        return -1;
    }
    checkpoint->expert_norm_cache[layer_id][expert_id] = raw;
    checkpoint->expert_norm_cache_misses++;
    checkpoint->layer_norm_cache_misses[layer_id]++;
    checkpoint->expert_norm_cache_bytes += bytes;
    checkpoint->source_bytes_read += bytes;
    *out_norm = raw;
    return 0;
}

static int load_expert_impl(void *opaque, int layer_id, uint32_t expert_id,
                            ergo_moe_expert_weights_t *out) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    if (!storage || !storage->owner || !out || layer_id != storage->layer_id ||
        layer_id < 1 || layer_id >= 64 || expert_id >= ERGO_EXPERTS) return -1;
    memset(out, 0, sizeof(*out));

    char up_key_name[128], down_key_name[128], norm_key_name[128];
    snprintf(up_key_name, sizeof(up_key_name), "layers.%d.feed_forward.up_proj", layer_id);
    snprintf(down_key_name, sizeof(down_key_name), "layers.%d.feed_forward.down_proj", layer_id);
    snprintf(norm_key_name, sizeof(norm_key_name), "layers.%d.feed_forward.expert_output_norm.scale", layer_id);
    ergo_checkpoint_model_t *owner = storage->owner;
    const ergo_compute_backend_t *backend = owner->compute_backend;
    out->expert_id = expert_id;

    if (owner->expert_source == ERGO_WEIGHT_SOURCE_EJWF) {
        char path[4096];
        ergo_ejwf_header_t header;
        ergo_ejwf_view_t view = {0};
        uint8_t *file_data = NULL;
        size_t file_bytes = 0;
        if (ergo_weight_provider_get_ejwf_header(&owner->weight_provider,
                layer_id, (int)expert_id, &header) != 0 ||
            ergo_weight_provider_ejwf_path(&owner->weight_provider, layer_id,
                (int)expert_id, path, sizeof(path)) != 0) return -1;
        view.header = header;
        int cached = 0;
        if (backend && backend->ejwf_factor_cache_pin) {
            cached = backend->ejwf_factor_cache_pin(backend->user, &header);
            if (cached < 0) return -1;
        }
        out->format = ERGO_MOE_EXPERT_EJWF;
        out->ejwf_device_cached = (uint8_t)(cached == 1);
        if (!out->ejwf_device_cached) {
            if (ergo_ejwf_v1_read_file(path, layer_id, (int)expert_id,
                    owner->config_sha256, owner->index_sha256,
                    &file_data, &file_bytes, &view) != 0) {
                release_expert(storage, out);
                return -1;
            }
            out->ejwf_file_data = file_data;
        }
        out->ejwf = view;

        float *norm = NULL;
        if (get_expert_norm_scale(owner, layer_id, expert_id, norm_key_name,
                &norm) != 0 ||
            view.header.hidden != ERGO_HIDDEN ||
            view.header.intermediate != ERGO_MOE_INTERMEDIATE ||
            view.header.rank != 512) {
            release_expert(storage, out);
            return -1;
        }
        out->norm_scale_f32 = norm;
        out->norm_elements = ERGO_HIDDEN;
        out->norm_scale_cached = 1;
        owner->source_bytes_read += (uint64_t)ERGO_EJWF_HEADER_BYTES +
            (out->ejwf_device_cached ? 0 : (uint64_t)file_bytes);
        if (out->ejwf_device_cached) owner->ejwf_payload_cache_skips++;
        else owner->ejwf_payload_reads++;
        return 0;
    }
    if (owner->expert_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4) {
        ergo_ejwf_mxfp4_header_t header;
        ergo_ejwf_mxfp4_view_t view = {0};
        uint8_t *packed_data = NULL;
        if (ergo_weight_provider_get_ejwf_mxfp4_header(
                &owner->weight_provider, layer_id, (int)expert_id,
                &header) != 0) return -1;
        view.header = header;
        int cached = 0;
        if (backend && backend->ejwf_mxfp4_factor_cache_pin) {
            cached = backend->ejwf_mxfp4_factor_cache_pin(backend->user,
                                                           &header);
            if (cached < 0) return -1;
        }
        out->format = ERGO_MOE_EXPERT_EJWF_MXFP4;
        out->ejwf_mxfp4_device_cached = (uint8_t)(cached == 1);
        out->ejwf_mxfp4 = view;
        if (!out->ejwf_mxfp4_device_cached) {
            if (ergo_weight_provider_read_ejwf_mxfp4(
                    &owner->weight_provider, layer_id, (int)expert_id,
                    &view, &packed_data) != 0) {
                release_expert(storage, out);
                return -1;
            }
            out->ejwf_mxfp4 = view;
            out->ejwf_mxfp4_file_data = packed_data;
        }

        float *norm = NULL;
        if (get_expert_norm_scale(owner, layer_id, expert_id, norm_key_name,
                &norm) != 0 ||
            out->ejwf_mxfp4.header.hidden != ERGO_HIDDEN ||
            out->ejwf_mxfp4.header.intermediate != ERGO_MOE_INTERMEDIATE ||
            out->ejwf_mxfp4.header.rank != 512) {
            release_expert(storage, out);
            return -1;
        }
        out->norm_scale_f32 = norm;
        out->norm_elements = ERGO_HIDDEN;
        out->norm_scale_cached = 1;
        if (!out->ejwf_mxfp4_device_cached) {
            owner->source_bytes_read += (uint64_t)out->ejwf_mxfp4.packed_bytes;
            owner->ejwf_mxfp4_payload_reads++;
            owner->layer_mxfp4_payload_reads[layer_id]++;
        } else {
            owner->ejwf_mxfp4_payload_cache_skips++;
            owner->layer_mxfp4_cache_skips[layer_id]++;
        }
        return 0;
    }
    if (owner->expert_source != ERGO_WEIGHT_SOURCE_BF16) return -1;

    st_tensor up_meta, down_meta;
    size_t up_bytes = 0, down_bytes = 0;
    if (ergo_weight_provider_get_bf16_slice_meta(&owner->weight_provider,
            layer_id, (int)expert_id, up_key_name, &up_meta, &up_bytes) != 0 ||
        ergo_weight_provider_get_bf16_slice_meta(&owner->weight_provider,
            layer_id, (int)expert_id, down_key_name, &down_meta, &down_bytes) != 0 ||
        up_meta.dtype != 0 || up_meta.ndim != 3 || up_meta.shape[0] != 1 ||
        up_meta.shape[1] != ERGO_HIDDEN || up_meta.shape[2] != ERGO_MOE_INTERMEDIATE ||
        down_meta.dtype != 0 || down_meta.ndim != 3 || down_meta.shape[0] != 1 ||
        down_meta.shape[1] != ERGO_MOE_INTERMEDIATE || down_meta.shape[2] != ERGO_HIDDEN ||
        up_bytes != ERGO_HIDDEN * ERGO_MOE_INTERMEDIATE * sizeof(uint16_t) ||
        down_bytes != ERGO_MOE_INTERMEDIATE * ERGO_HIDDEN * sizeof(uint16_t)) return -1;

    out->format = ERGO_MOE_EXPERT_BF16;
    out->up_elements = ERGO_HIDDEN * ERGO_MOE_INTERMEDIATE;
    out->down_elements = ERGO_MOE_INTERMEDIATE * ERGO_HIDDEN;
    ergo_compute_weight_key_t up_key = {
        .layer_id = layer_id, .expert_id = (int32_t)expert_id,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    ergo_compute_weight_key_t down_key = up_key;
    down_key.tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_DOWN;
    int up_cached = 0, down_cached = 0;
    if (backend && backend->bf16_weight_cache_pin) {
        up_cached = backend->bf16_weight_cache_pin(backend->user, &up_key,
            ERGO_HIDDEN, ERGO_MOE_INTERMEDIATE,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR);
        if (up_cached < 0) {
            release_expert(storage, out);
            return -1;
        }
        out->up_device_cached = (uint8_t)(up_cached == 1);
        down_cached = backend->bf16_weight_cache_pin(backend->user, &down_key,
            ERGO_MOE_INTERMEDIATE, ERGO_HIDDEN,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR);
        if (down_cached < 0) {
            release_expert(storage, out);
            return -1;
        }
        out->down_device_cached = (uint8_t)(down_cached == 1);
    }

    size_t loaded_up_bytes = 0, loaded_down_bytes = 0;
    st_tensor loaded_meta;
    if (!out->up_device_cached &&
        (ergo_weight_provider_get_bf16_slice(&owner->weight_provider,
            layer_id, (int)expert_id, up_key_name, (void **)&out->up_bf16,
            &loaded_up_bytes, &loaded_meta) != 0 ||
         loaded_up_bytes != up_bytes || loaded_meta.dtype != up_meta.dtype ||
         loaded_meta.ndim != up_meta.ndim ||
         memcmp(loaded_meta.shape, up_meta.shape, sizeof(up_meta.shape)) != 0)) {
        release_expert(storage, out);
        return -1;
    }
    if (!out->down_device_cached &&
        (ergo_weight_provider_get_bf16_slice(&owner->weight_provider,
            layer_id, (int)expert_id, down_key_name, (void **)&out->down_bf16,
            &loaded_down_bytes, &loaded_meta) != 0 ||
         loaded_down_bytes != down_bytes || loaded_meta.dtype != down_meta.dtype ||
         loaded_meta.ndim != down_meta.ndim ||
         memcmp(loaded_meta.shape, down_meta.shape, sizeof(down_meta.shape)) != 0)) {
        release_expert(storage, out);
        return -1;
    }

    float *norm = NULL;
    if (get_expert_norm_scale(owner, layer_id, expert_id, norm_key_name,
            &norm) != 0) {
        release_expert(storage, out);
        return -1;
    }
    out->norm_scale_f32 = norm;
    out->norm_elements = ERGO_HIDDEN;
    out->norm_scale_cached = 1;
    size_t source_slice_bytes = (out->up_device_cached ? 0 : up_bytes) +
        (out->down_device_cached ? 0 : down_bytes);
    owner->source_bytes_read += source_slice_bytes;
    owner->bf16_weight_slice_bytes += source_slice_bytes;
    owner->bf16_weight_cache_skips += (uint64_t)out->up_device_cached +
        (uint64_t)out->down_device_cached;
    owner->bf16_weight_slice_reads += (uint64_t)!out->up_device_cached +
        (uint64_t)!out->down_device_cached;
    return 0;
}

static int load_expert(void *opaque, int layer_id, uint32_t expert_id,
                       ergo_moe_expert_weights_t *out) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    uint64_t bytes_before = checkpoint ? checkpoint->source_bytes_read : 0;
    uint64_t start_ns = monotonic_ns();
    int result = load_expert_impl(opaque, layer_id, expert_id, out);
    uint64_t end_ns = monotonic_ns();
    uint64_t elapsed_ns = end_ns >= start_ns ? end_ns - start_ns : 0;
    if (checkpoint) {
        checkpoint->expert_load_wall_ns += elapsed_ns;
        checkpoint->expert_load_calls++;
        if (result == 0 && layer_id >= 0 && layer_id < 64 && expert_id < 256) {
            checkpoint->layer_expert_dispatches[layer_id]++;
        }
        if (verbose_progress_enabled() &&
            (checkpoint->expert_load_calls % 32 == 0 || result != 0)) {
            uint64_t bytes_read = checkpoint->source_bytes_read - bytes_before;
            fprintf(stderr,
                    "[ergo-progress] expert_provider layer=%d expert=%u loads=%llu bytes_read=%llu wall_ms=%.3f status=%s\n",
                    layer_id, expert_id,
                    (unsigned long long)checkpoint->expert_load_calls,
                    (unsigned long long)bytes_read,
                    (double)elapsed_ns / 1e6,
                    result == 0 ? "ok" : "failed");
            fflush(stderr);
        }
    }
    return result;
}

static void release_expert(void *opaque, ergo_moe_expert_weights_t *weights) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    if (!weights) return;
    ergo_checkpoint_model_t *owner = storage ? storage->owner : NULL;
    const ergo_compute_backend_t *backend = owner ? owner->compute_backend : NULL;
    ergo_compute_weight_key_t up_key = {
        .layer_id = storage ? storage->layer_id : -1,
        .expert_id = (int32_t)weights->expert_id,
        .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
    };
    ergo_compute_weight_key_t down_key = up_key;
    down_key.tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_DOWN;
    if (weights->up_device_cached && (!backend ||
        !backend->bf16_weight_cache_unpin ||
        backend->bf16_weight_cache_unpin(backend->user, &up_key,
            ERGO_HIDDEN, ERGO_MOE_INTERMEDIATE,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) != 0))
        fprintf(stderr, "[ergo-provider] failed to unpin BF16 up weight layer=%d expert=%u\n",
                up_key.layer_id, weights->expert_id);
    if (weights->down_device_cached && (!backend ||
        !backend->bf16_weight_cache_unpin ||
        backend->bf16_weight_cache_unpin(backend->user, &down_key,
            ERGO_MOE_INTERMEDIATE, ERGO_HIDDEN,
            ERGO_COMPUTE_WEIGHT_INPUT_MAJOR) != 0))
        fprintf(stderr, "[ergo-provider] failed to unpin BF16 down weight layer=%d expert=%u\n",
                down_key.layer_id, weights->expert_id);
    if (weights->ejwf_device_cached && (!backend ||
        !backend->ejwf_factor_cache_unpin ||
        backend->ejwf_factor_cache_unpin(backend->user,
            &weights->ejwf.header) != 0))
        fprintf(stderr, "[ergo-provider] failed to unpin EJWF factors layer=%u expert=%u\n",
                weights->ejwf.header.layer, weights->ejwf.header.expert_id);
    if (weights->ejwf_mxfp4_device_cached && (!backend ||
        !backend->ejwf_mxfp4_factor_cache_unpin ||
        backend->ejwf_mxfp4_factor_cache_unpin(backend->user,
            &weights->ejwf_mxfp4.header) != 0))
        fprintf(stderr, "[ergo-provider] failed to unpin EJWF-MXFP4 factors layer=%u expert=%u\n",
                weights->ejwf_mxfp4.header.layer,
                weights->ejwf_mxfp4.header.expert_id);
    free((void *)weights->up_bf16);
    free((void *)weights->down_bf16);
    if (!weights->norm_scale_cached)
        free((void *)weights->norm_scale_f32);
    free(weights->ejwf_file_data);
    free(weights->ejwf_mxfp4_file_data);
    memset(weights, 0, sizeof(*weights));
}

static int prefetch_expert(void *opaque, int layer_id, uint32_t expert_id) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    if (!checkpoint || layer_id != storage->layer_id || layer_id < 1 ||
        layer_id >= (int)ERGO_EJWF_MXFP4_LAYERS ||
        expert_id >= ERGO_EXPERTS) return 0;
    if (checkpoint->expert_source == ERGO_WEIGHT_SOURCE_BF16) {
        char up_key[128], down_key[128];
        snprintf(up_key, sizeof(up_key),
                 "layers.%d.feed_forward.up_proj", layer_id);
        snprintf(down_key, sizeof(down_key),
                 "layers.%d.feed_forward.down_proj", layer_id);
        uint64_t advice_start = monotonic_ns();
        size_t up_advised = 0, down_advised = 0;
        int up_status = ergo_weight_provider_advise_bf16_slice(
            &checkpoint->weight_provider, layer_id, (int)expert_id,
            up_key, &up_advised);
        int down_status = ergo_weight_provider_advise_bf16_slice(
            &checkpoint->weight_provider, layer_id, (int)expert_id,
            down_key, &down_advised);
        uint64_t advice_end = monotonic_ns();
        if (advice_end >= advice_start)
            checkpoint->prefetch_advice_wall_ns += advice_end - advice_start;
        if (up_status != 0 || down_status != 0) {
            checkpoint->prefetch_failures++;
            checkpoint->prefetch_advice_willneed_failures++;
            return 0;
        }
        size_t advised = up_advised + down_advised;
        if (advised == 0) {
            checkpoint->prefetch_failures++;
            checkpoint->prefetch_advice_willneed_failures++;
            return 0;
        }
        checkpoint->prefetch_advice_calls++;
        checkpoint->prefetch_advised_bytes += advised;
        checkpoint->layer_prefetch_advice_calls[layer_id]++;
        return 0;
    }
    if (checkpoint->expert_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4) return 0;
    ergo_ejwf_mxfp4_header_t header;
    if (ergo_weight_provider_get_ejwf_mxfp4_header(
            &checkpoint->weight_provider, layer_id, (int)expert_id,
            &header) != 0) {
        checkpoint->prefetch_failures++;
        checkpoint->prefetch_advice_header_failures++;
        return 0;
    }
    const ergo_compute_backend_t *backend = checkpoint->compute_backend;
    if (backend && backend->ejwf_mxfp4_factor_cache_ready) {
        int cached = backend->ejwf_mxfp4_factor_cache_ready(backend->user,
                                                             &header);
        if (cached < 0) {
            checkpoint->prefetch_failures++;
            checkpoint->prefetch_advice_cache_check_failures++;
            return 0;
        }
        if (cached == 1) {
            checkpoint->prefetch_cache_skips++;
            return 0;
        }
    }
    size_t advised_bytes = 0;
    uint64_t advice_start_ns = monotonic_ns();
    int advice_result = ergo_weight_provider_advise_ejwf_mxfp4(
        &checkpoint->weight_provider, layer_id, (int)expert_id,
        &advised_bytes);
    uint64_t advice_end_ns = monotonic_ns();
    if (advice_end_ns >= advice_start_ns)
        checkpoint->prefetch_advice_wall_ns +=
            advice_end_ns - advice_start_ns;
    if (advice_result != 0 || advised_bytes != header.payload_bytes) {
        checkpoint->prefetch_failures++;
        checkpoint->prefetch_advice_willneed_failures++;
        return 0;
    }
    checkpoint->prefetch_advice_calls++;
    checkpoint->layer_prefetch_advice_calls[layer_id]++;
    checkpoint->prefetch_advised_bytes += advised_bytes;
    return 0;
}

static void *read_ahead_worker(void *opaque) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    if (!storage || !checkpoint) return NULL;
    storage->read_ahead_start_ns = monotonic_ns();
    for (size_t i = 0; i < storage->read_ahead_count; ++i) {
        if (!storage->read_ahead_should_read[i]) continue;
        uint8_t *payload = storage->read_ahead_slot +
            storage->read_ahead_slot_indices[i] * storage->read_ahead_stride;
        ergo_ejwf_mxfp4_view_t view = {0};
        uint64_t read_start_ns = monotonic_ns();
        int read_status = ergo_weight_provider_read_ejwf_mxfp4_into(
            &checkpoint->weight_provider, storage->layer_id,
            (int)storage->read_ahead_ids[i], payload,
            storage->read_ahead_stride, &view);
        uint64_t read_end_ns = monotonic_ns();
        if (read_end_ns >= read_start_ns)
            storage->read_ahead_provider_read_span_sum_ns +=
                read_end_ns - read_start_ns;
        if (read_status != 0 ||
            view.header.layer != (uint32_t)storage->layer_id ||
            view.header.expert_id != storage->read_ahead_ids[i] ||
            view.packed_bytes != storage->read_ahead_stride) continue;
        storage->read_ahead_views[i] = view;
        storage->read_ahead_valid[i] = 1;
        storage->read_ahead_bytes += view.packed_bytes;
    }
    storage->read_ahead_end_ns = monotonic_ns();
    return NULL;
}

static int prepare_read_ahead(void *opaque, int layer_id,
                              const uint32_t *expert_ids, size_t count,
                              size_t *payload_stride) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    const ergo_compute_backend_t *backend = checkpoint
        ? checkpoint->compute_backend : NULL;
    if (!checkpoint || !expert_ids || !payload_stride || count == 0 ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX ||
        layer_id != storage->layer_id ||
        checkpoint->expert_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4 ||
        !backend || !backend->ejwf_mxfp4_factor_cache_ready ||
        !backend->ejwf_mxfp4_factor_cache_stage_buffer ||
        !backend->ejwf_mxfp4_factor_cache_stage_batch ||
        storage->read_ahead_active) return 0;
    memset(storage->read_ahead_should_read, 0,
           sizeof(storage->read_ahead_should_read));
    memset(storage->read_ahead_views, 0, sizeof(storage->read_ahead_views));
    memset(storage->read_ahead_valid, 0, sizeof(storage->read_ahead_valid));
    storage->read_ahead_bytes = 0;
    storage->read_ahead_provider_read_span_sum_ns = 0;
    storage->read_ahead_count = count;
    storage->read_ahead_read_count = 0;
    size_t stride = 0;
    int has_misses = 0;
    for (size_t i = 0; i < count; ++i) {
        ergo_ejwf_mxfp4_header_t header;
        if (expert_ids[i] >= ERGO_EXPERTS ||
            ergo_weight_provider_get_ejwf_mxfp4_header(
                &checkpoint->weight_provider, layer_id,
                (int)expert_ids[i], &header) != 0 ||
            header.payload_bytes == 0 || header.payload_bytes > SIZE_MAX ||
            (stride && stride != (size_t)header.payload_bytes)) return 0;
        int ready = backend->ejwf_mxfp4_factor_cache_ready(
            backend->user, &header);
        if (ready < 0) return 0;
        storage->read_ahead_ids[i] = expert_ids[i];
        storage->read_ahead_should_read[i] = (uint8_t)(ready == 0);
        if (ready == 0)
            storage->read_ahead_slot_indices[i] =
                storage->read_ahead_read_count++;
        has_misses |= ready == 0;
        stride = (size_t)header.payload_bytes;
    }
    if (!has_misses) return 0;
    *payload_stride = stride;
    storage->read_ahead_stride = stride;
    return 1;
}

static int start_read_ahead(void *opaque, int layer_id,
                            const uint32_t *expert_ids, size_t count,
                            uint8_t *payload_slot, size_t payload_stride) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    if (!storage || !expert_ids || !payload_slot || count == 0 ||
        count != storage->read_ahead_count ||
        payload_stride != storage->read_ahead_stride ||
        layer_id != storage->layer_id || storage->read_ahead_active) return -1;
    for (size_t i = 0; i < count; ++i)
        if (expert_ids[i] != storage->read_ahead_ids[i]) return -1;
    storage->read_ahead_slot = payload_slot;
    storage->read_ahead_bytes = 0;
    storage->read_ahead_start_ns = 0;
    storage->read_ahead_end_ns = 0;
    if (pthread_create(&storage->read_ahead_thread, NULL,
                       read_ahead_worker, storage) != 0) {
        storage->read_ahead_slot = NULL;
        return -1;
    }
    storage->read_ahead_active = 1;
    return 0;
}

static int join_read_ahead(void *opaque, int layer_id,
                           ergo_ejwf_mxfp4_view_t *views, uint8_t *valid,
                           size_t count, uint64_t *worker_start_ns,
                           uint64_t *worker_end_ns, uint64_t *bytes_read) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    if (!storage || !views || !valid || !worker_start_ns ||
        !worker_end_ns || !bytes_read || !storage->read_ahead_active ||
        layer_id != storage->layer_id || count != storage->read_ahead_count)
        return -1;
    if (pthread_join(storage->read_ahead_thread, NULL) != 0) return -1;
    storage->read_ahead_active = 0;
    memcpy(views, storage->read_ahead_views, count * sizeof(*views));
    memcpy(valid, storage->read_ahead_valid, count * sizeof(*valid));
    *worker_start_ns = storage->read_ahead_start_ns;
    *worker_end_ns = storage->read_ahead_end_ns;
    *bytes_read = storage->read_ahead_bytes;
    return 0;
}

static void drain_read_ahead(void *opaque, int layer_id) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    if (!storage || layer_id != storage->layer_id) return;
    if (storage->read_ahead_active) {
        (void)pthread_join(storage->read_ahead_thread, NULL);
        storage->read_ahead_active = 0;
    }
    storage->read_ahead_slot = NULL;
    storage->read_ahead_count = 0;
    storage->read_ahead_read_count = 0;
}

static void record_read_ahead(void *opaque, int layer_id, uint64_t worker_ns,
                              uint64_t overlap_ns, uint64_t bytes_read,
                              size_t successful_reads) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    if (!checkpoint || layer_id != storage->layer_id) return;
    checkpoint->provider_read_ahead_batches++;
    checkpoint->provider_read_ahead_worker_wall_ns += worker_ns;
    checkpoint->provider_read_ahead_forward_group_overlap_ns += overlap_ns;
    checkpoint->provider_read_ahead_bytes_read += bytes_read;
    checkpoint->provider_read_ahead_successful_reads += successful_reads;
    checkpoint->provider_read_ahead_provider_read_span_sum_ns +=
        storage->read_ahead_provider_read_span_sum_ns;
    checkpoint->source_bytes_read += bytes_read;
    checkpoint->ejwf_mxfp4_payload_reads += successful_reads;
    checkpoint->layer_mxfp4_payload_reads[layer_id] += successful_reads;
    size_t attempted_reads = 0;
    for (size_t i = 0; i < storage->read_ahead_count; ++i)
        attempted_reads += storage->read_ahead_should_read[i] != 0;
    if (successful_reads < attempted_reads)
        checkpoint->provider_read_ahead_failed_reads +=
            attempted_reads - successful_reads;
}

static int stage_expert(void *opaque, int layer_id, uint32_t expert_id) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    const ergo_compute_backend_t *backend = checkpoint
        ? checkpoint->compute_backend : NULL;
    if (!checkpoint || layer_id != storage->layer_id || layer_id < 1 ||
        layer_id >= (int)ERGO_EJWF_MXFP4_LAYERS || expert_id >= ERGO_EXPERTS ||
        checkpoint->expert_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4) return 0;
    if (!backend || !backend->ejwf_mxfp4_factor_cache_pin ||
        !backend->ejwf_mxfp4_factor_cache_unpin ||
        !backend->ejwf_mxfp4_factor_cache_stage) {
        checkpoint->prefetch_stage_unavailable++;
        return 0;
    }

    checkpoint->prefetch_stage_attempts++;
    checkpoint->layer_prefetch_stage_attempts[layer_id]++;
    if (verbose_progress_enabled() &&
        checkpoint->prefetch_stage_attempts % 32 == 0) {
        fprintf(stderr,
            "[ergo-progress] expert_cache_stage attempts=%llu staged=%llu failures=%llu\n",
            (unsigned long long)checkpoint->prefetch_stage_attempts,
            (unsigned long long)checkpoint->prefetch_stage_calls,
            (unsigned long long)checkpoint->prefetch_stage_failures);
        fflush(stderr);
    }

    ergo_ejwf_mxfp4_header_t header;
    ergo_ejwf_mxfp4_view_t view = {0};
    uint8_t *packed_data = NULL;
    char norm_key_name[128];
    float *norm = NULL;
    size_t hidden_rank = 0, rank_intermediate = 0, factor_bytes = 0;
    size_t rank_bytes = 0;
    if (ergo_weight_provider_get_ejwf_mxfp4_header(
            &checkpoint->weight_provider, layer_id, (int)expert_id,
            &header) != 0 ||
        !checked_mul(header.hidden, header.rank, &hidden_rank) ||
        !checked_mul(header.rank, header.intermediate, &rank_intermediate) ||
        !checked_mul(hidden_rank, 2 * sizeof(uint16_t), &factor_bytes) ||
        !checked_mul(rank_intermediate, sizeof(uint16_t), &rank_bytes) ||
        factor_bytes > SIZE_MAX - rank_bytes) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_metadata++;
        return 0;
    }
    factor_bytes += rank_bytes;
    if (factor_bytes > SIZE_MAX - storage->stage_batch_selected_factor_bytes) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_metadata++;
        return 0;
    }
    storage->stage_batch_selected_factor_bytes += factor_bytes;
    snprintf(norm_key_name, sizeof(norm_key_name),
        "layers.%d.feed_forward.expert_output_norm.scale", layer_id);
    if (get_expert_norm_scale(checkpoint, layer_id, expert_id,
            norm_key_name, &norm) != 0) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_norm++;
        return 0;
    }

    int cached = backend->ejwf_mxfp4_factor_cache_pin(backend->user, &header);
    if (cached < 0) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_cache_pin++;
        return 0;
    }
    if (cached == 1) {
        checkpoint->prefetch_stage_calls++;
        checkpoint->prefetch_stage_cache_hits++;
        checkpoint->prefetch_stage_bytes += factor_bytes;
        checkpoint->layer_prefetch_stage_calls[layer_id]++;
        checkpoint->layer_prefetch_stage_bytes[layer_id] += factor_bytes;
        if (factor_bytes > SIZE_MAX - storage->stage_batch_staged_factor_bytes)
            storage->stage_batch_staged_factor_bytes = SIZE_MAX;
        else
            storage->stage_batch_staged_factor_bytes += factor_bytes;
        return 1;
    }

    view.header = header;
    uint64_t source_read_start_ns = monotonic_ns();
    int source_read_result = ergo_weight_provider_read_ejwf_mxfp4(
        &checkpoint->weight_provider, layer_id, (int)expert_id,
        &view, &packed_data);
    uint64_t source_read_end_ns = monotonic_ns();
    if (source_read_end_ns >= source_read_start_ns)
        checkpoint->prefetch_stage_provider_read_ns +=
            source_read_end_ns - source_read_start_ns;
    if (source_read_result != 0) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_source_read++;
        return 0;
    }
    checkpoint->source_bytes_read += (uint64_t)view.packed_bytes;
    checkpoint->ejwf_mxfp4_payload_reads++;
    checkpoint->layer_mxfp4_payload_reads[layer_id]++;
    uint64_t backend_stage_start_ns = monotonic_ns();
    int staged = backend->ejwf_mxfp4_factor_cache_stage(backend->user, &view);
    uint64_t backend_stage_end_ns = monotonic_ns();
    if (backend_stage_end_ns >= backend_stage_start_ns)
        checkpoint->prefetch_stage_backend_wall_ns +=
            backend_stage_end_ns - backend_stage_start_ns;
    free(packed_data);
    if (staged != 0) {
        checkpoint->prefetch_stage_failures++;
        checkpoint->prefetch_stage_fail_gpu++;
        return 0;
    }
    checkpoint->prefetch_stage_calls++;
    checkpoint->prefetch_stage_bytes += factor_bytes;
    checkpoint->layer_prefetch_stage_calls[layer_id]++;
    checkpoint->layer_prefetch_stage_bytes[layer_id] += factor_bytes;
    if (factor_bytes > SIZE_MAX - storage->stage_batch_staged_factor_bytes)
        storage->stage_batch_staged_factor_bytes = SIZE_MAX;
    else
        storage->stage_batch_staged_factor_bytes += factor_bytes;
    return 1;
}

static int stage_experts(void *opaque, int layer_id,
                         const uint32_t *expert_ids, size_t count,
                         const ergo_ejwf_mxfp4_view_t *prefetched_views,
                         const uint8_t *prefetched_valid, uint8_t *staged) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    const ergo_compute_backend_t *backend = checkpoint
        ? checkpoint->compute_backend : NULL;
    if (!checkpoint || !expert_ids || !staged || count == 0 ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX ||
        layer_id != storage->layer_id || layer_id < 1 ||
        layer_id >= (int)ERGO_EJWF_MXFP4_LAYERS) return -1;
    memset(staged, 0, count);
    if (checkpoint->expert_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4) return 0;
    if (!backend || !backend->ejwf_mxfp4_factor_cache_pin ||
        !backend->ejwf_mxfp4_factor_cache_unpin ||
        !backend->ejwf_mxfp4_factor_cache_stage_batch) {
        if (backend && backend->ejwf_mxfp4_factor_cache_stage) {
            for (size_t i = 0; i < count; ++i)
                staged[i] = (uint8_t)(stage_expert(
                    opaque, layer_id, expert_ids[i]) == 1);
        } else {
            checkpoint->prefetch_stage_unavailable += count;
        }
        return 0;
    }

    ergo_ejwf_mxfp4_header_t miss_headers[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    size_t miss_factor_bytes[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    size_t miss_source_index[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    ergo_ejwf_mxfp4_view_t views[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    uint8_t *owned_payloads[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    size_t staged_factor_bytes[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    size_t staged_source_index[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    ergo_mxfp4_stage_result_t results[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    char norm_key_name[128];
    size_t miss_count = 0;
    size_t reference_packed_bytes = 0;
    int same_packed_shape = 1;

    for (size_t i = 0; i < count; ++i) {
        uint32_t expert_id = expert_ids[i];
        checkpoint->prefetch_stage_attempts++;
        checkpoint->layer_prefetch_stage_attempts[layer_id]++;
        if (verbose_progress_enabled() &&
            checkpoint->prefetch_stage_attempts % 32 == 0) {
            fprintf(stderr,
                "[ergo-progress] expert_cache_stage attempts=%llu staged=%llu failures=%llu\n",
                (unsigned long long)checkpoint->prefetch_stage_attempts,
                (unsigned long long)checkpoint->prefetch_stage_calls,
                (unsigned long long)checkpoint->prefetch_stage_failures);
            fflush(stderr);
        }

        ergo_ejwf_mxfp4_header_t header;
        ergo_ejwf_mxfp4_sizes_t payload_sizes;
        size_t hidden_rank = 0, rank_intermediate = 0;
        size_t current_factor_bytes = 0, rank_bytes = 0;
        if (expert_id >= ERGO_EXPERTS ||
            ergo_weight_provider_get_ejwf_mxfp4_header(
                &checkpoint->weight_provider, layer_id, (int)expert_id,
                &header) != 0 ||
            !checked_mul(header.hidden, header.rank, &hidden_rank) ||
            !checked_mul(header.rank, header.intermediate,
                         &rank_intermediate) ||
            !checked_mul(hidden_rank, 2 * sizeof(uint16_t),
                         &current_factor_bytes) ||
            !checked_mul(rank_intermediate, sizeof(uint16_t), &rank_bytes) ||
            current_factor_bytes > SIZE_MAX - rank_bytes ||
            ergo_ejwf_mxfp4_payload_sizes(header.hidden,
                header.intermediate, header.rank, &payload_sizes) != 0) {
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_fail_metadata++;
            continue;
        }
        current_factor_bytes += rank_bytes;
        if (current_factor_bytes >
            SIZE_MAX - storage->stage_batch_selected_factor_bytes) {
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_fail_metadata++;
            continue;
        }
        storage->stage_batch_selected_factor_bytes += current_factor_bytes;
        snprintf(norm_key_name, sizeof(norm_key_name),
            "layers.%d.feed_forward.expert_output_norm.scale", layer_id);
        float *norm = NULL;
        if (get_expert_norm_scale(checkpoint, layer_id, expert_id,
                norm_key_name, &norm) != 0) {
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_fail_norm++;
            continue;
        }

        int cached = backend->ejwf_mxfp4_factor_cache_pin(
            backend->user, &header);
        if (cached < 0) {
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_fail_cache_pin++;
            continue;
        }
        if (cached == 1) {
            staged[i] = 1;
            checkpoint->prefetch_stage_calls++;
            checkpoint->prefetch_stage_cache_hits++;
            checkpoint->prefetch_stage_bytes += current_factor_bytes;
            checkpoint->layer_prefetch_stage_calls[layer_id]++;
            checkpoint->layer_prefetch_stage_bytes[layer_id] +=
                current_factor_bytes;
            if (current_factor_bytes > SIZE_MAX -
                    storage->stage_batch_staged_factor_bytes)
                storage->stage_batch_staged_factor_bytes = SIZE_MAX;
            else
                storage->stage_batch_staged_factor_bytes +=
                    current_factor_bytes;
            continue;
        }
        if (miss_count == 0)
            reference_packed_bytes = payload_sizes.total_bytes;
        else if (reference_packed_bytes != payload_sizes.total_bytes)
            same_packed_shape = 0;
        miss_headers[miss_count] = header;
        miss_factor_bytes[miss_count] = current_factor_bytes;
        miss_source_index[miss_count] = i;
        miss_count++;
    }

    if (miss_count == 0) return 0;
    uint8_t *mapped_payloads = NULL;
    size_t mapped_payload_bytes = 0;
    int use_mapped_host = same_packed_shape &&
        checked_mul(miss_count, reference_packed_bytes,
                    &mapped_payload_bytes) &&
        backend->ejwf_mxfp4_factor_cache_stage_buffer &&
        backend->ejwf_mxfp4_factor_cache_stage_buffer(
            backend->user, mapped_payload_bytes, &mapped_payloads) == 0 &&
        mapped_payloads;

    int prefetched_batch_matches = prefetched_views && prefetched_valid &&
        use_mapped_host && mapped_payloads == storage->read_ahead_slot &&
        reference_packed_bytes == storage->read_ahead_stride &&
        count == storage->read_ahead_count &&
        miss_count == storage->read_ahead_read_count;
    uint8_t actual_miss[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    for (size_t i = 0; i < miss_count; ++i)
        actual_miss[miss_source_index[i]] = 1;
    if (prefetched_batch_matches) {
        size_t compact_index = 0;
        for (size_t i = 0; i < count; ++i) {
            if (actual_miss[i] != storage->read_ahead_should_read[i]) {
                prefetched_batch_matches = 0;
                break;
            }
            if (!actual_miss[i]) continue;
            const ergo_ejwf_mxfp4_view_t *view = &prefetched_views[i];
            const ergo_ejwf_mxfp4_header_t *expected =
                &miss_headers[compact_index];
            if (!prefetched_valid[i] ||
                storage->read_ahead_slot_indices[i] != compact_index ||
                view->packed_data != mapped_payloads +
                    compact_index * reference_packed_bytes ||
                view->packed_bytes != reference_packed_bytes ||
                view->header.layer != (uint32_t)layer_id ||
                view->header.expert_id != expected->expert_id ||
                view->header.hidden != expected->hidden ||
                view->header.intermediate != expected->intermediate ||
                view->header.rank != expected->rank ||
                view->header.payload_bytes != expected->payload_bytes) {
                prefetched_batch_matches = 0;
                break;
            }
            compact_index++;
        }
        if (compact_index != miss_count) prefetched_batch_matches = 0;
    }

    size_t loaded_count = 0;
    for (size_t i = 0; i < miss_count; ++i) {
        ergo_ejwf_mxfp4_view_t view = {0};
        uint8_t *data = NULL;
        int source_index = (int)miss_source_index[i];
        uint64_t read_start_ns = monotonic_ns();
        int read_status = 0;
        if (prefetched_batch_matches) {
            view = prefetched_views[source_index];
        } else if (use_mapped_host) {
            uint8_t *slot = mapped_payloads +
                loaded_count * reference_packed_bytes;
            read_status = ergo_weight_provider_read_ejwf_mxfp4_into(
                &checkpoint->weight_provider, layer_id,
                (int)miss_headers[i].expert_id, slot,
                reference_packed_bytes, &view);
        } else {
            read_status = ergo_weight_provider_read_ejwf_mxfp4(
                &checkpoint->weight_provider, layer_id,
                (int)miss_headers[i].expert_id, &view, &data);
        }
        uint64_t read_end_ns = monotonic_ns();
        if (!prefetched_batch_matches && read_end_ns >= read_start_ns)
            checkpoint->prefetch_stage_provider_read_ns +=
                read_end_ns - read_start_ns;
        if (read_status != 0) {
            free(data);
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_fail_source_read++;
            continue;
        }
        if (!prefetched_batch_matches) {
            checkpoint->source_bytes_read += (uint64_t)view.packed_bytes;
            checkpoint->ejwf_mxfp4_payload_reads++;
            checkpoint->layer_mxfp4_payload_reads[layer_id]++;
        }
        views[loaded_count] = view;
        owned_payloads[loaded_count] = data;
        staged_factor_bytes[loaded_count] = miss_factor_bytes[i];
        staged_source_index[loaded_count] = miss_source_index[i];
        loaded_count++;
    }

    if (loaded_count == 0) return 0;
    uint64_t backend_start_ns = monotonic_ns();
    int batch_status = backend->ejwf_mxfp4_factor_cache_stage_batch(
        backend->user, views, loaded_count, results);
    uint64_t backend_end_ns = monotonic_ns();
    if (backend_end_ns >= backend_start_ns)
        checkpoint->prefetch_stage_backend_wall_ns +=
            backend_end_ns - backend_start_ns;
    for (size_t j = 0; j < loaded_count; ++j) {
        free(owned_payloads[j]);
        ergo_mxfp4_stage_result_t stage_result = batch_status == 0
            ? results[j] : ERGO_MXFP4_STAGE_FAILED_DEVICE;
        size_t i = staged_source_index[j];
        if (stage_result == ERGO_MXFP4_STAGE_STAGED ||
            stage_result == ERGO_MXFP4_STAGE_CACHE_HIT) {
            staged[i] = 1;
            checkpoint->prefetch_stage_calls++;
            if (stage_result == ERGO_MXFP4_STAGE_CACHE_HIT)
                checkpoint->prefetch_stage_cache_hits++;
            checkpoint->prefetch_stage_bytes += staged_factor_bytes[j];
            checkpoint->layer_prefetch_stage_calls[layer_id]++;
            checkpoint->layer_prefetch_stage_bytes[layer_id] +=
                staged_factor_bytes[j];
            if (staged_factor_bytes[j] > SIZE_MAX -
                    storage->stage_batch_staged_factor_bytes)
                storage->stage_batch_staged_factor_bytes = SIZE_MAX;
            else
                storage->stage_batch_staged_factor_bytes +=
                    staged_factor_bytes[j];
        } else {
            checkpoint->prefetch_stage_failures++;
            if (stage_result == ERGO_MXFP4_STAGE_FAILED_CACHE)
                checkpoint->prefetch_stage_fail_cache_pin++;
            else if (stage_result == ERGO_MXFP4_STAGE_FAILED_INVALID)
                checkpoint->prefetch_stage_fail_metadata++;
            else
                checkpoint->prefetch_stage_fail_gpu++;
        }
    }
    return 0;
}

static void release_staged_expert(void *opaque, int layer_id,
                                  uint32_t expert_id) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    const ergo_compute_backend_t *backend = checkpoint
        ? checkpoint->compute_backend : NULL;
    ergo_ejwf_mxfp4_header_t header;
    if (!checkpoint || !backend || !backend->ejwf_mxfp4_factor_cache_unpin ||
        layer_id != storage->layer_id ||
        ergo_weight_provider_get_ejwf_mxfp4_header(
            &checkpoint->weight_provider, layer_id, (int)expert_id,
            &header) != 0 ||
        backend->ejwf_mxfp4_factor_cache_unpin(backend->user, &header) != 0) {
        if (checkpoint) {
            checkpoint->prefetch_stage_failures++;
            checkpoint->prefetch_stage_unpin_failures++;
        }
    }
}

static void record_stage_batch(void *opaque, int layer_id,
                              size_t selected_experts,
                              size_t staged_experts,
                              size_t on_demand_experts,
                              int rolled_back) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    if (!checkpoint || layer_id != storage->layer_id || layer_id < 1 ||
        layer_id >= (int)ERGO_EJWF_MXFP4_LAYERS) return;
    checkpoint->prefetch_stage_batches++;
    checkpoint->prefetch_stage_selected_experts += selected_experts;
    checkpoint->prefetch_stage_retained_experts += staged_experts;
    checkpoint->prefetch_stage_fallback_experts += on_demand_experts;
    if (selected_experts > checkpoint->prefetch_stage_max_selected_experts)
        checkpoint->prefetch_stage_max_selected_experts = selected_experts;
    if (staged_experts > checkpoint->prefetch_stage_max_retained_experts)
        checkpoint->prefetch_stage_max_retained_experts = staged_experts;
    if (storage->stage_batch_selected_factor_bytes >
        checkpoint->prefetch_stage_max_selected_factor_bytes)
        checkpoint->prefetch_stage_max_selected_factor_bytes =
            storage->stage_batch_selected_factor_bytes;
    if (storage->stage_batch_staged_factor_bytes >
        checkpoint->prefetch_stage_max_retained_factor_bytes)
        checkpoint->prefetch_stage_max_retained_factor_bytes =
            storage->stage_batch_staged_factor_bytes;
    storage->stage_batch_selected_factor_bytes = 0;
    storage->stage_batch_staged_factor_bytes = 0;
    if (on_demand_experts > 0) {
        checkpoint->prefetch_stage_batches_with_fallback++;
        if (staged_experts > 0)
            checkpoint->prefetch_stage_partial_batches++;
    }
    if (rolled_back) checkpoint->prefetch_stage_batch_rollbacks++;
}

static void record_route_selections(void *opaque, int layer_id,
                                    const uint32_t *per_expert_counts,
                                    size_t expert_count) {
    ergo_checkpoint_layer_storage_t *storage = opaque;
    ergo_checkpoint_model_t *checkpoint = storage ? storage->owner : NULL;
    if (!checkpoint || !per_expert_counts || layer_id != storage->layer_id ||
        layer_id < 1 || layer_id >= (int)ERGO_EJWF_MXFP4_LAYERS ||
        expert_count > ERGO_EXPERTS) return;
    for (size_t expert = 0; expert < expert_count; ++expert) {
        uint64_t selected = per_expert_counts[expert];
        checkpoint->layer_expert_route_selections[layer_id][expert] += selected;
        checkpoint->layer_route_selections_total[layer_id] += selected;
    }
}

static int embed_token(void *opaque, uint32_t token_id,
                       float *hidden_f32, size_t hidden_size) {
    ergo_checkpoint_model_t *checkpoint = opaque;
    if (!checkpoint || !hidden_f32 || hidden_size != ERGO_HIDDEN ||
        token_id >= ERGO_VOCAB) return -1;
    size_t row_bytes;
    if (!checked_mul(ERGO_HIDDEN, sizeof(float), &row_bytes) ||
        token_id > (uint64_t)(INT64_MAX - checkpoint->embeddings_meta.off) / row_bytes)
        return -1;
    int64_t offset = checkpoint->embeddings_meta.off + (int64_t)token_id * (int64_t)row_bytes;
    if (!read_exact(checkpoint->embeddings_meta.fd, hidden_f32, row_bytes, offset)) return -1;
    checkpoint->source_bytes_read += (uint64_t)row_bytes;
    return 0;
}

static int load_layer(void *opaque, int layer_id, ergo_model_cpu_layer_t *layer) {
    ergo_checkpoint_model_t *checkpoint = opaque;
    if (!checkpoint || !layer || layer_id < 0 || (size_t)layer_id >= checkpoint->layers)
        return -1;
    uint64_t load_start_ns = monotonic_ns();
    uint64_t source_bytes_before = checkpoint->source_bytes_read;
    ergo_checkpoint_layer_storage_t *storage = calloc(1, sizeof(*storage));
    if (!storage) return -1;
    storage->owner = checkpoint;
    storage->layer_id = layer_id;
    if (checkpoint->expert_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4 &&
        layer_id > 0 &&
        ergo_weight_provider_prepare_ejwf_mxfp4_layer(
            &checkpoint->weight_provider, layer_id) != 0) goto fail;

    char key[160];
    const int64_t qkv_shape[2] = {10240, ERGO_HIDDEN};
    const int64_t out_shape[2] = {ERGO_HIDDEN, ERGO_HIDDEN};
    if (!ensure_host_layer_cache(checkpoint, layer_id)) goto fail;
    const ergo_checkpoint_host_layer_cache_t *host =
        &checkpoint->host_layers[layer_id];
    snprintf(key, sizeof(key), "layers.%d.attention.wqkv.weight", layer_id);
    if (!load_bf16_or_cached(checkpoint, layer_id,
            ERGO_COMPUTE_TENSOR_ATTN_QKV, ERGO_HIDDEN, 10240,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, key, 2, qkv_shape,
            &storage->qkv, &storage->qkv_device_cached)) goto fail;
    snprintf(key, sizeof(key), "layers.%d.attention.wo.weight", layer_id);
    if (!load_bf16_or_cached(checkpoint, layer_id,
            ERGO_COMPUTE_TENSOR_ATTN_OUT, ERGO_HIDDEN, ERGO_HIDDEN,
            ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR, key, 2, out_shape,
            &storage->attention_out, &storage->attention_out_device_cached))
        goto fail;

    memset(layer, 0, sizeof(*layer));
    int sliding = checkpoint->catalog.layers[layer_id].attn_type == ERGO_ATTN_SLIDING;
    layer->attention_shape = (ergo_attention_shape_t){
        .hidden = ERGO_HIDDEN,
        .query_heads = ERGO_QUERY_HEADS,
        .kv_heads = ERGO_KV_HEADS,
        .head_dim = ERGO_HEAD_DIM,
        .sliding_window = sliding ? ERGO_SLIDING_WINDOW : 0,
        .rope_theta = ERGO_ROPE_THETA,
        .rms_norm_eps = ERGO_RMS_EPS,
        .use_rope = sliding,
    };
    layer->attention_weights = (ergo_attention_weights_t){
        .layer_id = layer_id,
        .input_norm_scale_f32 = host->attention_norm,
        .qkv_weight_bf16 = storage->qkv,
        .qkv_weight_elements = 10240u * ERGO_HIDDEN,
        .qkv_device_cached = storage->qkv_device_cached,
        .q_norm_scale_f32 = host->q_norm,
        .k_norm_scale_f32 = host->k_norm,
        .output_weight_bf16 = storage->attention_out,
        .output_weight_elements = ERGO_HIDDEN * ERGO_HIDDEN,
        .output_device_cached = storage->attention_out_device_cached,
        .small_weights_validated = host->ready,
        .post_norm_scale_f32 = host->post_attention_norm,
        .residual_gate_scale_f32 = host->attention_gate,
    };
    layer->provider_user = storage;

    if (layer_id == 0) {
        const int64_t up_shape[2] = {ERGO_DENSE_INTERMEDIATE, ERGO_HIDDEN};
        const int64_t down_shape[2] = {ERGO_HIDDEN, ERGO_DENSE_INTERMEDIATE};
        layer->mlp_type = ERGO_DECODER_MLP_DENSE;
        layer->dense_shape = (ergo_dense_ffn_shape_t){
            .hidden = ERGO_HIDDEN, .intermediate = ERGO_DENSE_INTERMEDIATE,
            .rms_norm_eps = ERGO_RMS_EPS,
        };
        snprintf(key, sizeof(key), "layers.%d.feed_forward.up.weight", layer_id);
        if (!load_bf16_or_cached(checkpoint, layer_id,
                ERGO_COMPUTE_TENSOR_DENSE_UP, ERGO_HIDDEN,
                ERGO_DENSE_INTERMEDIATE, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR,
                key, 2, up_shape, &storage->dense_up,
                &storage->dense_up_device_cached)) goto fail;
        snprintf(key, sizeof(key), "layers.%d.feed_forward.down.weight", layer_id);
        if (!load_bf16_or_cached(checkpoint, layer_id,
                ERGO_COMPUTE_TENSOR_DENSE_DOWN, ERGO_DENSE_INTERMEDIATE,
                ERGO_HIDDEN, ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR,
                key, 2, down_shape, &storage->dense_down,
                &storage->dense_down_device_cached)) goto fail;
        layer->dense_weights = (ergo_dense_ffn_weights_t){
            .layer_id = layer_id,
            .pre_ffn_norm_scale_f32 = host->dense_pre_norm,
            .up_weight_bf16 = storage->dense_up,
            .up_weight_elements = ERGO_DENSE_INTERMEDIATE * ERGO_HIDDEN,
            .up_device_cached = storage->dense_up_device_cached,
            .down_weight_bf16 = storage->dense_down,
            .down_weight_elements = ERGO_HIDDEN * ERGO_DENSE_INTERMEDIATE,
            .down_device_cached = storage->dense_down_device_cached,
            .post_ffn_norm_scale_f32 = host->dense_post_norm,
            .post_ffn_residual_scale_f32 = host->dense_gate,
            .small_weights_validated = host->ready,
        };
    } else {
        const int64_t shared_shape[2] = {ERGO_HIDDEN, ERGO_SHARED_INTERMEDIATE};
        const int64_t shared_down_shape[2] = {ERGO_SHARED_INTERMEDIATE, ERGO_HIDDEN};
        layer->mlp_type = ERGO_DECODER_MLP_MOE;
        layer->moe_shape = (ergo_moe_shape_t){
            .hidden = ERGO_HIDDEN, .intermediate = ERGO_MOE_INTERMEDIATE,
            .shared_intermediate = ERGO_SHARED_INTERMEDIATE,
            .experts = ERGO_EXPERTS, .top_k = ERGO_TOP_K,
            .rms_norm_eps = ERGO_RMS_EPS,
            .routed_scaling_factor = ERGO_ROUTED_SCALE,
        };
        snprintf(key, sizeof(key),
                 "layers.%d.feed_forward.shared_up_proj", layer_id);
        if (!load_bf16_or_cached(checkpoint, layer_id,
                ERGO_COMPUTE_TENSOR_SHARED_UP, ERGO_HIDDEN,
                ERGO_SHARED_INTERMEDIATE, ERGO_COMPUTE_WEIGHT_INPUT_MAJOR,
                key, 2, shared_shape, &storage->shared_up,
                &storage->shared_up_device_cached)) goto fail;
        snprintf(key, sizeof(key),
                 "layers.%d.feed_forward.shared_down_proj", layer_id);
        if (!load_bf16_or_cached(checkpoint, layer_id,
                ERGO_COMPUTE_TENSOR_SHARED_DOWN, ERGO_SHARED_INTERMEDIATE,
                ERGO_HIDDEN, ERGO_COMPUTE_WEIGHT_INPUT_MAJOR,
                key, 2, shared_down_shape, &storage->shared_down,
                &storage->shared_down_device_cached)) goto fail;
        layer->moe_layer = (ergo_moe_layer_weights_t){
            .layer_id = layer_id,
            .pre_ffn_norm_scale_f32 = host->moe_pre_norm,
            .router_gate_bf16 = host->router_gate,
            .router_gate_elements = ERGO_HIDDEN * ERGO_EXPERTS,
            .router_bias_f32 = host->router_bias,
            .router_bias_elements = ERGO_EXPERTS,
            .shared_up_bf16 = storage->shared_up,
            .shared_up_elements = ERGO_HIDDEN * ERGO_SHARED_INTERMEDIATE,
            .shared_up_device_cached = storage->shared_up_device_cached,
            .shared_down_bf16 = storage->shared_down,
            .shared_down_elements = ERGO_SHARED_INTERMEDIATE * ERGO_HIDDEN,
            .shared_down_device_cached = storage->shared_down_device_cached,
            .shared_norm_scale_f32 = host->shared_norm,
            .shared_norm_elements = ERGO_HIDDEN,
            .post_ffn_norm_scale_f32 = host->moe_post_norm,
            .post_ffn_residual_scale_f32 = host->moe_gate,
            .small_weights_validated = host->ready,
            .ejwf_mxfp4_complete_layer =
                checkpoint->expert_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4,
            .prefetch_expert = prefetch_expert,
            .stage_expert = stage_expert,
            .stage_experts = stage_experts,
            .prepare_read_ahead = prepare_read_ahead,
            .start_read_ahead = start_read_ahead,
            .join_read_ahead = join_read_ahead,
            .drain_read_ahead = drain_read_ahead,
            .record_read_ahead = record_read_ahead,
            .release_staged_expert = release_staged_expert,
            .record_stage_batch = record_stage_batch,
            .record_route_selections = record_route_selections,
        };
        layer->load_expert = load_expert;
        layer->release_expert = release_expert;
    }
    if (verbose_progress_enabled()) {
        uint64_t load_end_ns = monotonic_ns();
        uint64_t elapsed_ns = load_end_ns >= load_start_ns
            ? load_end_ns - load_start_ns : 0;
        fprintf(stderr,
                "[ergo-provider] layer=%d stage=weight_load bytes_read=%llu wall_ms=%.3f status=ok\n",
                layer_id,
                (unsigned long long)(checkpoint->source_bytes_read - source_bytes_before),
                (double)elapsed_ns / 1e6);
        fflush(stderr);
    }
    return 0;

fail:
    free_layer_storage(storage);
    memset(layer, 0, sizeof(*layer));
    if (verbose_progress_enabled()) {
        uint64_t load_end_ns = monotonic_ns();
        uint64_t elapsed_ns = load_end_ns >= load_start_ns
            ? load_end_ns - load_start_ns : 0;
        fprintf(stderr,
                "[ergo-provider] layer=%d stage=weight_load bytes_read=%llu wall_ms=%.3f status=failed\n",
                layer_id,
                (unsigned long long)(checkpoint->source_bytes_read - source_bytes_before),
                (double)elapsed_ns / 1e6);
        fflush(stderr);
    }
    return -1;
}

static void release_layer(void *opaque, int layer_id, ergo_model_cpu_layer_t *layer) {
    (void)opaque;
    (void)layer_id;
    if (!layer) return;
    free_layer_storage(layer->provider_user);
    memset(layer, 0, sizeof(*layer));
}

typedef struct {
    ergo_checkpoint_model_t *checkpoint;
    uint64_t chunk_reads;
    uint64_t read_time_ns;
} output_weight_reader_context_t;

static int read_output_weight_chunk(void *opaque, size_t first_vocab,
                                    size_t chunk_rows, uint16_t *destination,
                                    size_t capacity_elements) {
    output_weight_reader_context_t *context = opaque;
    ergo_checkpoint_model_t *checkpoint = context ? context->checkpoint : NULL;
    size_t row_bytes, elements, bytes, offset_bytes;
    if (!checkpoint || !destination || chunk_rows == 0 ||
        first_vocab > ERGO_VOCAB || chunk_rows > ERGO_VOCAB - first_vocab ||
        !checked_mul(ERGO_HIDDEN, sizeof(uint16_t), &row_bytes) ||
        !checked_mul(chunk_rows, ERGO_HIDDEN, &elements) ||
        !checked_mul(elements, sizeof(uint16_t), &bytes) ||
        !checked_mul(first_vocab, row_bytes, &offset_bytes) ||
        capacity_elements < elements || checkpoint->output_meta.nbytes <= 0 ||
        offset_bytes > (size_t)checkpoint->output_meta.nbytes ||
        bytes > (size_t)checkpoint->output_meta.nbytes - offset_bytes ||
        offset_bytes > (size_t)(INT64_MAX - checkpoint->output_meta.off)) return -1;
    int64_t offset = checkpoint->output_meta.off + (int64_t)offset_bytes;
    uint64_t read_start = monotonic_ns();
    if (!read_exact(checkpoint->output_meta.fd, destination, bytes, offset)) return -1;
    uint64_t read_end = monotonic_ns();
    uint64_t elapsed_ns = read_end >= read_start ? read_end - read_start : 0;
    checkpoint->output_bytes_read += (uint64_t)bytes;
    checkpoint->output_weight_read_ns += elapsed_ns;
    context->read_time_ns += elapsed_ns;
    context->chunk_reads++;
    if (verbose_progress_enabled() && context->chunk_reads % 16 == 0) {
        fprintf(stderr,
                "[ergo-progress] output_head stage=weight_read chunks=%llu vocab_rows=%zu/%u bytes_read=%llu host_read_ms=%.3f\n",
                (unsigned long long)context->chunk_reads,
                first_vocab + chunk_rows, (unsigned)ERGO_VOCAB,
                (unsigned long long)checkpoint->output_bytes_read,
                (double)context->read_time_ns / 1e6);
        fflush(stderr);
    }
    return 0;
}

static int logits(void *opaque, uint64_t first_position, const float *hidden,
                  size_t rows, size_t hidden_size,
                  const int64_t *expected_next_ids, uint32_t *greedy_ids) {
    ergo_checkpoint_model_t *checkpoint = opaque;
    if (!checkpoint || !hidden || !greedy_ids || rows == 0 ||
        rows > checkpoint->max_context || hidden_size != ERGO_HIDDEN ||
        first_position > checkpoint->max_context ||
        rows > checkpoint->max_context - (size_t)first_position) return -1;
    uint64_t output_stage_start = monotonic_ns();
    size_t hidden_count, hidden_bytes, weight_elements, weight_bytes;
    if (!checked_mul(rows, hidden_size, &hidden_count) ||
        !checked_mul(hidden_count, sizeof(float), &hidden_bytes) ||
        !checked_mul(checkpoint->output_chunk_rows, hidden_size, &weight_elements) ||
        !checked_mul(weight_elements, sizeof(uint16_t), &weight_bytes)) return -1;
    float *normalized = malloc(hidden_bytes);
    if (!normalized) return -1;
    for (size_t row = 0; row < rows; ++row) {
        if (expected_next_ids && (expected_next_ids[row] < -1 ||
            expected_next_ids[row] >= ERGO_VOCAB)) {
            free(normalized);
            return -1;
        }
        float sum_sq = 0.0f;
        for (size_t h = 0; h < ERGO_HIDDEN; ++h) {
            float value = hidden[row * ERGO_HIDDEN + h];
            sum_sq += value * value;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)ERGO_HIDDEN + ERGO_RMS_EPS);
        for (size_t h = 0; h < ERGO_HIDDEN; ++h)
            normalized[row * ERGO_HIDDEN + h] =
                round_to_bf16_f32(
                    (hidden[row * ERGO_HIDDEN + h] * inv) *
                    checkpoint->final_norm_f32[h]);
        greedy_ids[row] = 0;
        checkpoint->last_target_valid[first_position + row] = 0;
        checkpoint->last_target_logit[first_position + row] = 0.0f;
    }

    const ergo_compute_backend_t *compute = checkpoint->compute_backend;
    if (compute && compute->bf16_output_logits) {
        const ergo_compute_weight_key_t key = {
            .layer_id = 0,
            .expert_id = -1,
            .tensor_id = ERGO_COMPUTE_TENSOR_OUTPUT_HEAD,
        };
        output_weight_reader_context_t reader = {
            .checkpoint = checkpoint,
            .chunk_reads = 0,
        };
        size_t output_offset = (size_t)first_position;
        uint64_t bytes_before = checkpoint->output_bytes_read;
        int rc = compute->bf16_output_logits(
            compute->user, &key, normalized, rows, ERGO_HIDDEN, ERGO_VOCAB,
            read_output_weight_chunk, &reader, expected_next_ids, greedy_ids,
            checkpoint->last_top1_logit + output_offset,
            checkpoint->last_target_logit + output_offset,
            checkpoint->last_logsumexp + output_offset,
            checkpoint->last_target_valid + output_offset);
        if (rc != 0) {
            free(normalized);
            return -1;
        }
        uint64_t output_stage_end = monotonic_ns();
        uint64_t output_elapsed_ns = output_stage_end >= output_stage_start
            ? output_stage_end - output_stage_start : 0;
        checkpoint->output_head_wall_ns += output_elapsed_ns;
        for (size_t row = 0; row < rows; ++row)
            checkpoint->last_argmax[first_position + row] = greedy_ids[row];
        if (reader.chunk_reads == 0) checkpoint->output_head_cache_hits++;
        else checkpoint->output_head_weight_uploads++;
        if (verbose_progress_enabled()) {
            fprintf(stderr,
                    "[ergo-stage] output_head first_position=%llu rows=%zu wall_ms=%.3f host_weight_read_ms=%.3f weight_bytes_read=%llu cache=%s status=ok\n",
                    (unsigned long long)first_position, rows,
                    (double)output_elapsed_ns / 1e6,
                    (double)reader.read_time_ns / 1e6,
                    (unsigned long long)(checkpoint->output_bytes_read - bytes_before),
                    reader.chunk_reads == 0 ? "hit" : "miss");
            fflush(stderr);
        }
        checkpoint->output_passes++;
        free(normalized);
        return 0;
    }

    uint16_t *weight_chunk = malloc(weight_bytes);
    float *best_logits = malloc(rows * sizeof(float));
    double *exp_sums = calloc(rows, sizeof(double));
    if (!weight_chunk || !best_logits || !exp_sums) {
        free(normalized); free(weight_chunk); free(best_logits); free(exp_sums);
        return -1;
    }
    for (size_t row = 0; row < rows; ++row) best_logits[row] = -INFINITY;

    const size_t row_bytes = ERGO_HIDDEN * sizeof(uint16_t);
    size_t cpu_weight_chunks = 0;
    uint64_t cpu_output_bytes_before = checkpoint->output_bytes_read;
    uint64_t cpu_weight_read_ns_before = checkpoint->output_weight_read_ns;
    for (size_t first_vocab = 0; first_vocab < ERGO_VOCAB;
         first_vocab += checkpoint->output_chunk_rows) {
        size_t chunk_rows = ERGO_VOCAB - first_vocab;
        if (chunk_rows > checkpoint->output_chunk_rows)
            chunk_rows = checkpoint->output_chunk_rows;
        size_t chunk_elements, chunk_bytes;
        if (!checked_mul(chunk_rows, ERGO_HIDDEN, &chunk_elements) ||
            !checked_mul(chunk_elements, sizeof(uint16_t), &chunk_bytes) ||
            first_vocab > (uint64_t)(INT64_MAX - checkpoint->output_meta.off) / row_bytes) {
            free(normalized); free(weight_chunk); free(best_logits); free(exp_sums);
            return -1;
        }
        int64_t offset = checkpoint->output_meta.off + (int64_t)(first_vocab * row_bytes);
        uint64_t read_start = monotonic_ns();
        int read_result = read_exact(checkpoint->output_meta.fd, weight_chunk,
                                     chunk_bytes, offset);
        uint64_t read_end = monotonic_ns();
        if (!read_result) {
            free(normalized); free(weight_chunk); free(best_logits); free(exp_sums);
            return -1;
        }
        uint64_t read_elapsed_ns = read_end >= read_start
            ? read_end - read_start : 0;
        checkpoint->output_weight_read_ns += read_elapsed_ns;
        checkpoint->output_bytes_read += (uint64_t)chunk_bytes;
        cpu_weight_chunks++;
        if (verbose_progress_enabled() && cpu_weight_chunks % 256 == 0) {
            fprintf(stderr,
                    "[ergo-progress] output_head mode=cpu weight_chunks=%zu vocab_rows=%zu/%u bytes_read=%llu host_read_ms=%.3f\n",
                    cpu_weight_chunks, first_vocab + chunk_rows,
                    (unsigned)ERGO_VOCAB,
                    (unsigned long long)checkpoint->output_bytes_read,
                    (double)checkpoint->output_weight_read_ns / 1e6);
            fflush(stderr);
        }
        for (size_t v = 0; v < chunk_rows; ++v) {
            const uint16_t *weight = weight_chunk + v * ERGO_HIDDEN;
            uint32_t token_id = (uint32_t)(first_vocab + v);
            for (size_t row = 0; row < rows; ++row) {
                float sum = 0.0f;
                const float *input = normalized + row * ERGO_HIDDEN;
                for (size_t h = 0; h < ERGO_HIDDEN; ++h)
                    sum += input[h] * bf16_to_f32_fast(weight[h]);
                if ((double)sum > (double)best_logits[row]) {
                    if (isfinite(best_logits[row]))
                        exp_sums[row] = exp_sums[row] *
                            exp((double)best_logits[row] - (double)sum) + 1.0;
                    else
                        exp_sums[row] = 1.0;
                    best_logits[row] = sum;
                    greedy_ids[row] = token_id;
                } else {
                    exp_sums[row] += exp((double)sum -
                                         (double)best_logits[row]);
                }
                if (expected_next_ids && expected_next_ids[row] >= 0 &&
                    token_id == (uint32_t)expected_next_ids[row]) {
                    checkpoint->last_target_logit[first_position + row] = sum;
                    checkpoint->last_target_valid[first_position + row] = 1;
                }
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        if (!isfinite(best_logits[row]) || !(exp_sums[row] > 0.0) ||
            !isfinite(exp_sums[row])) {
            free(normalized); free(weight_chunk); free(best_logits); free(exp_sums);
            return -1;
        }
        checkpoint->last_argmax[first_position + row] = greedy_ids[row];
        checkpoint->last_top1_logit[first_position + row] = best_logits[row];
        checkpoint->last_logsumexp[first_position + row] =
            (float)((double)best_logits[row] + log(exp_sums[row]));
    }
    uint64_t output_stage_end = monotonic_ns();
    uint64_t output_elapsed_ns = output_stage_end >= output_stage_start
        ? output_stage_end - output_stage_start : 0;
    checkpoint->output_head_wall_ns += output_elapsed_ns;
    checkpoint->output_passes++;
    if (verbose_progress_enabled()) {
        fprintf(stderr,
                "[ergo-stage] output_head mode=cpu first_position=%llu rows=%zu wall_ms=%.3f host_weight_read_ms=%.3f weight_bytes_read=%llu status=ok\n",
                (unsigned long long)first_position, rows,
                (double)output_elapsed_ns / 1e6,
                (double)(checkpoint->output_weight_read_ns - cpu_weight_read_ns_before) / 1e6,
                (unsigned long long)(checkpoint->output_bytes_read - cpu_output_bytes_before));
        fflush(stderr);
    }
    free(normalized);
    free(weight_chunk);
    free(best_logits);
    free(exp_sums);
    return 0;
}

int ergo_checkpoint_model_open(ergo_checkpoint_model_t *checkpoint,
                               const char *snapshot_dir,
                               size_t layers,
                               size_t max_context,
                               size_t output_chunk_rows) {
    return ergo_checkpoint_model_open_source(checkpoint, snapshot_dir, snapshot_dir,
            ERGO_WEIGHT_SOURCE_BF16, layers, max_context, output_chunk_rows);
}

int ergo_checkpoint_model_open_source(ergo_checkpoint_model_t *checkpoint,
                                      const char *snapshot_dir,
                                      const char *overlay_dir,
                                      ergo_weight_source_t expert_source,
                                      size_t layers,
                                      size_t max_context,
                                      size_t output_chunk_rows) {
    if (!checkpoint || !snapshot_dir ||
        ((expert_source == ERGO_WEIGHT_SOURCE_EJWF ||
          expert_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4) && !overlay_dir) ||
        (expert_source != ERGO_WEIGHT_SOURCE_BF16 &&
         expert_source != ERGO_WEIGHT_SOURCE_EJWF &&
         expert_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4) ||
        layers == 0 || layers > 64 || max_context == 0) return -1;
    memset(checkpoint, 0, sizeof(*checkpoint));
    checkpoint->snapshot_dir = strdup(snapshot_dir);
    checkpoint->overlay_dir = strdup(overlay_dir ? overlay_dir : snapshot_dir);
    checkpoint->expert_source = expert_source;
    checkpoint->layers = layers;
    checkpoint->max_context = max_context;
    checkpoint->output_chunk_rows = output_chunk_rows ? output_chunk_rows : 32;
    if (!checkpoint->snapshot_dir || !checkpoint->overlay_dir ||
        checkpoint->output_chunk_rows == 0 ||
        checkpoint->output_chunk_rows > ERGO_VOCAB) goto fail;
    if (ergo_catalog_load(snapshot_dir, &checkpoint->catalog) != 0) goto fail;
    if ((int)layers > checkpoint->catalog.num_hidden_layers) goto fail;

    char config_path[4096], index_path[4096];
    int cn = snprintf(config_path, sizeof(config_path), "%s/config.json", snapshot_dir);
    int in = snprintf(index_path, sizeof(index_path), "%s/model.safetensors.index.json", snapshot_dir);
    if (cn < 0 || (size_t)cn >= sizeof(config_path) ||
        in < 0 || (size_t)in >= sizeof(index_path) ||
        ergo_sha256_file(config_path, checkpoint->config_sha256) != 0 ||
        ergo_sha256_file(index_path, checkpoint->index_sha256) != 0) goto fail;

    int64_t embedding_shape[2] = {ERGO_VOCAB, ERGO_HIDDEN};
    int64_t norm_shape[1] = {ERGO_HIDDEN};
    if (!find_tensor(&checkpoint->catalog, "tok_embeddings.weight", 2,
            embedding_shape, 2, &checkpoint->embeddings_meta) ||
        !find_tensor(&checkpoint->catalog, "output.weight", 2,
            embedding_shape, 0, &checkpoint->output_meta)) goto fail;
    if (!load_f32(checkpoint, "norm.weight", 1, norm_shape,
            &checkpoint->final_norm_f32)) goto fail;
    checkpoint->last_argmax = calloc(max_context, sizeof(uint32_t));
    checkpoint->last_top1_logit = calloc(max_context, sizeof(float));
    checkpoint->last_target_logit = calloc(max_context, sizeof(float));
    checkpoint->last_logsumexp = calloc(max_context, sizeof(float));
    checkpoint->last_target_valid = calloc(max_context, sizeof(uint8_t));
    if (!checkpoint->last_argmax || !checkpoint->last_top1_logit ||
        !checkpoint->last_target_logit || !checkpoint->last_logsumexp ||
        !checkpoint->last_target_valid) goto fail;
    if (ergo_weight_provider_init(&checkpoint->weight_provider,
            &checkpoint->catalog, checkpoint->snapshot_dir,
            checkpoint->overlay_dir, checkpoint->config_sha256,
            checkpoint->index_sha256) != 0) goto fail;
    if (expert_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4 &&
        ergo_weight_provider_validate_ejwf_mxfp4_package(
            &checkpoint->weight_provider) != 0) goto fail;
    return 0;

fail:
    ergo_checkpoint_model_close(checkpoint);
    return -1;
}

void ergo_checkpoint_model_close(ergo_checkpoint_model_t *checkpoint) {
    if (!checkpoint) return;
    for (size_t layer = 0; layer < 64; ++layer) {
        free_host_layer_cache(&checkpoint->host_layers[layer]);
        for (size_t expert = 0; expert < 256; ++expert)
            free(checkpoint->expert_norm_cache[layer][expert]);
    }
    ergo_weight_provider_close(&checkpoint->weight_provider);
    free(checkpoint->final_norm_f32);
    free(checkpoint->snapshot_dir);
    free(checkpoint->overlay_dir);
    free(checkpoint->last_argmax);
    free(checkpoint->last_top1_logit);
    free(checkpoint->last_target_logit);
    free(checkpoint->last_logsumexp);
    free(checkpoint->last_target_valid);
    ergo_catalog_free(&checkpoint->catalog);
    memset(checkpoint, 0, sizeof(*checkpoint));
}

#ifdef ERGO_CHECKPOINT_MODEL_TEST_HOOKS
int ergo_checkpoint_model_test_load_expert(ergo_checkpoint_model_t *checkpoint,
                                            int layer_id, uint32_t expert_id,
                                            ergo_moe_expert_weights_t *out) {
    if (!checkpoint || !out) return -1;
    ergo_checkpoint_layer_storage_t storage = {
        .owner = checkpoint,
        .layer_id = layer_id,
    };
    return load_expert(&storage, layer_id, expert_id, out);
}

void ergo_checkpoint_model_test_release_expert(
    ergo_checkpoint_model_t *checkpoint, int layer_id,
    ergo_moe_expert_weights_t *weights) {
    ergo_checkpoint_layer_storage_t storage = {
        .owner = checkpoint,
        .layer_id = layer_id,
    };
    release_expert(&storage, weights);
}
#endif

void ergo_checkpoint_model_set_compute_backend(
    ergo_checkpoint_model_t *checkpoint,
    const ergo_compute_backend_t *backend) {
    if (checkpoint) checkpoint->compute_backend = backend;
}

void ergo_checkpoint_model_make_config(const ergo_checkpoint_model_t *checkpoint,
                                       size_t chunk_rows,
                                       ergo_model_cpu_config_t *config) {
    if (!config) return;
    memset(config, 0, sizeof(*config));
    if (!checkpoint || !checkpoint->snapshot_dir) return;
    config->layers = checkpoint->layers;
    config->hidden = ERGO_HIDDEN;
    config->vocab_size = ERGO_VOCAB;
    config->query_heads = ERGO_QUERY_HEADS;
    config->kv_heads = ERGO_KV_HEADS;
    config->head_dim = ERGO_HEAD_DIM;
    config->max_context = checkpoint->max_context;
    config->chunk_rows = chunk_rows;
    for (size_t layer = 0; layer < checkpoint->layers; ++layer)
        config->sliding_window[layer] =
            checkpoint->catalog.layers[layer].attn_type == ERGO_ATTN_SLIDING
                ? ERGO_SLIDING_WINDOW : 0;
}

ergo_model_cpu_callbacks_t ergo_checkpoint_model_callbacks(void) {
    return (ergo_model_cpu_callbacks_t){
        .embed_token = embed_token,
        .load_layer = load_layer,
        .release_layer = release_layer,
        .logits = logits,
    };
}
