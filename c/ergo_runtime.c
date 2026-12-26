#include "ergo_runtime.h"
#include "ergo/formats/ejwf_v1.h"
#include "ergo/formats/ejwf_factor_cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#define ERGO_RUNTIME_CACHE_DEFAULT ((size_t)1024 * 1024 * 1024)
#define ERGO_RUNTIME_MAX_ROWS 64

typedef struct {
    const uint16_t *up;
    const uint16_t *down;
    const float *norm;
    ergo_ejwf_view_t ejwf;
} layer_weights_t;

static int tensor_meta(ergo_runtime_t *ctx, const char *name, st_tensor *meta) {
    return ergo_catalog_find_tensor((ergo_catalog_t *)ctx->catalog, name, meta);
}

static int get_cached_bf16_slice(ergo_runtime_t *ctx, int layer, int expert,
                                 const char *name, void **out, size_t *out_size,
                                 st_tensor *out_meta) {
    int got = ergo_cache_get(&ctx->cache, layer, expert, name,
                             ERGO_WEIGHT_SOURCE_BF16, out, out_size);
    if (got < 0) return -1;
    st_tensor full;
    if (!tensor_meta(ctx, name, &full) || full.ndim < 1 || full.shape[0] != 256 ||
        full.numel <= 0 || full.nbytes <= 0 || full.numel % 256 || full.nbytes % 256)
        return -1;
    *out_meta = full;
    out_meta->shape[0] = 1;
    out_meta->numel /= 256;
    out_meta->nbytes /= 256;
    if (got == 0) return *out_size == (size_t)out_meta->nbytes ? 0 : -1;

    void *buf = NULL;
    size_t bytes = 0;
    if (ergo_weight_provider_get_bf16_slice(&ctx->weight_provider, layer, expert,
            name, &buf, &bytes, out_meta) != 0) return -1;
    if (ergo_cache_put(&ctx->cache, layer, expert, name,
                       ERGO_WEIGHT_SOURCE_BF16, buf, bytes) != 0) {
        free(buf);
        return -1;
    }
    ctx->source_bytes_read += bytes;
    *out = buf;
    *out_size = bytes;
    return 0;
}

static int read_exact_fd(int fd, void *buf, size_t size) {
    uint8_t *p = buf;
    size_t done = 0;
    while (done < size) {
        ssize_t n = read(fd, p + done, size - done);
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

static int get_cached_ejwf(ergo_runtime_t *ctx, int layer, int expert,
                           void **out_file, size_t *out_size,
                           ergo_ejwf_view_t *view) {
    static const char key[] = "ejwf_complete_file";
    int got = ergo_cache_get(&ctx->cache, layer, expert, key,
                             ERGO_WEIGHT_SOURCE_EJWF, out_file, out_size);
    if (got < 0) return -1;
    if (got == 0) {
        return ergo_ejwf_v1_validate_buffer(*out_file, *out_size, layer, expert,
                ctx->weight_provider.config_sha256,
                ctx->weight_provider.index_sha256, view);
    }

    ergo_weight_error_t err;
    if (ergo_weight_provider_resolve(&ctx->weight_provider, layer, expert, &err) !=
        ERGO_WEIGHT_SOURCE_EJWF) return -1;
    char path[4096];
    if (ergo_weight_provider_ejwf_path(&ctx->weight_provider, layer, expert,
                                       path, sizeof(path)) != 0) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 ||
        (uint64_t)st.st_size > SIZE_MAX) { close(fd); return -1; }
    size_t bytes = (size_t)st.st_size;
    void *buf = malloc(bytes);
    if (!buf) { close(fd); return -1; }
    int ok = read_exact_fd(fd, buf, bytes);
    close(fd);
    if (!ok || ergo_ejwf_v1_validate_buffer(buf, bytes, layer, expert,
            ctx->weight_provider.config_sha256,
            ctx->weight_provider.index_sha256, view) != 0) {
        free(buf);
        return -1;
    }
    if (view->header.hidden != (uint32_t)ctx->catalog->hidden_size ||
        view->header.intermediate != 4096 || view->header.rank != 512) {
        free(buf);
        return -1;
    }
    if (ergo_cache_put(&ctx->cache, layer, expert, key,
                       ERGO_WEIGHT_SOURCE_EJWF, buf, bytes) != 0) {
        free(buf);
        return -1;
    }
    ctx->source_bytes_read += bytes;
    *out_file = buf;
    *out_size = bytes;
    return 0;
}

static int run_reference(const float *inputs, size_t rows,
                         const uint16_t *up, const uint16_t *down,
                         float *mid, float *out,
                         size_t hidden, size_t intermediate) {
    for (size_t r = 0; r < rows; ++r) {
        const float *x = inputs + r * hidden;
        float *m = mid + r * intermediate;
        for (size_t i = 0; i < intermediate; ++i) {
            double acc = 0.0;
            for (size_t h = 0; h < hidden; ++h)
                acc += (double)x[h] * ergo_math_bf16_to_f32(up[h * intermediate + i]);
            float v = (float)acc;
            m[i] = v > 0.0f ? v * v : 0.0f;
        }
        float *y = out + r * hidden;
        for (size_t h = 0; h < hidden; ++h) {
            double acc = 0.0;
            for (size_t i = 0; i < intermediate; ++i)
                acc += (double)m[i] * ergo_math_bf16_to_f32(down[i * hidden + h]);
            y[h] = (float)acc;
        }
    }
    return 0;
}

static void apply_expert_rmsnorm(float *values, const float *scale,
                                 size_t rows, size_t hidden) {
    for (size_t r = 0; r < rows; ++r) {
        float *y = values + r * hidden;
        double mean_sq = 0.0;
        for (size_t h = 0; h < hidden; ++h) mean_sq += (double)y[h] * y[h];
        mean_sq /= (double)hidden;
        double inv = 1.0 / sqrt(mean_sq + 1e-12);
        for (size_t h = 0; h < hidden; ++h) y[h] = (float)(y[h] * inv * scale[h]);
    }
}

int ergo_runtime_init(ergo_runtime_t *ctx, const ergo_catalog_t *catalog,
                      const char *bf16_snap_dir, const char *ejwf_package_path,
                      const uint8_t config_sha256[32],
                      const uint8_t index_sha256[32],
                      size_t cache_limit_bytes) {
    if (!ctx || !catalog || !bf16_snap_dir || !ejwf_package_path ||
        !config_sha256 || !index_sha256 || cache_limit_bytes == 0) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->catalog = catalog;
    if (ergo_weight_provider_init(&ctx->weight_provider, catalog, bf16_snap_dir,
            ejwf_package_path, config_sha256, index_sha256) != 0) return -1;
    if (ergo_cache_init(&ctx->cache, cache_limit_bytes) != 0) return -1;
    ctx->initialized = 1;
    return 0;
}

int ergo_runtime_compare_layer(ergo_runtime_t *ctx, int layer, int expert_id,
                               const float *inputs, size_t rows,
                               ergo_runtime_compare_report_t *report) {
    if (!ctx || !ctx->initialized || !inputs || !report || rows == 0 ||
        rows > ERGO_RUNTIME_MAX_ROWS || layer < 1 || layer >= 64 ||
        expert_id < 0 || expert_id >= 256) return -1;
    memset(report, 0, sizeof(*report));
    const size_t hidden = (size_t)ctx->catalog->hidden_size;
    const size_t intermediate = 4096;
    if (hidden != 8192) return -1;

    char up_name[128], down_name[128], norm_name[160];
    if (snprintf(up_name, sizeof(up_name), "layers.%d.feed_forward.up_proj", layer) >= (int)sizeof(up_name) ||
        snprintf(down_name, sizeof(down_name), "layers.%d.feed_forward.down_proj", layer) >= (int)sizeof(down_name) ||
        snprintf(norm_name, sizeof(norm_name), "layers.%d.feed_forward.expert_output_norm.scale", layer) >= (int)sizeof(norm_name)) return -1;

    void *up_raw = NULL, *down_raw = NULL, *norm_raw = NULL, *ejwf_raw = NULL;
    size_t up_bytes = 0, down_bytes = 0, norm_bytes = 0, ejwf_bytes = 0;
    st_tensor up_meta, down_meta, norm_meta;
    ergo_ejwf_view_t ejwf;
    int result = -1;
    if (get_cached_bf16_slice(ctx, layer, expert_id, up_name, &up_raw, &up_bytes, &up_meta) != 0 ||
        get_cached_bf16_slice(ctx, layer, expert_id, down_name, &down_raw, &down_bytes, &down_meta) != 0 ||
        get_cached_bf16_slice(ctx, layer, expert_id, norm_name, &norm_raw, &norm_bytes, &norm_meta) != 0 ||
        get_cached_ejwf(ctx, layer, expert_id, &ejwf_raw, &ejwf_bytes, &ejwf) != 0) goto done;
    if (up_meta.dtype != 0 || down_meta.dtype != 0 || norm_meta.dtype != 2 ||
        up_meta.ndim != 3 || down_meta.ndim != 3 || norm_meta.ndim != 2 ||
        up_meta.shape[1] != (int64_t)hidden || up_meta.shape[2] != (int64_t)intermediate ||
        down_meta.shape[1] != (int64_t)intermediate || down_meta.shape[2] != (int64_t)hidden ||
        norm_meta.shape[1] != (int64_t)hidden ||
        up_bytes != hidden * intermediate * 2 || down_bytes != intermediate * hidden * 2 ||
        norm_bytes != hidden * sizeof(float) || ejwf.header.hidden != hidden ||
        ejwf.header.intermediate != intermediate || ejwf.header.rank != 512) goto done;

    float *ref_mid = malloc(rows * intermediate * sizeof(float));
    float *cand_mid = malloc(rows * intermediate * sizeof(float));
    float *ref_out = malloc(rows * hidden * sizeof(float));
    float *cand_out = malloc(rows * hidden * sizeof(float));
    float *rank_scratch = malloc((size_t)ejwf.header.rank * sizeof(float));
    if (!ref_mid || !cand_mid || !ref_out || !cand_out || !rank_scratch) {
        free(ref_mid); free(cand_mid); free(ref_out); free(cand_out); free(rank_scratch);
        goto done;
    }

    run_reference(inputs, rows, (const uint16_t *)up_raw,
                  (const uint16_t *)down_raw, ref_mid, ref_out,
                  hidden, intermediate);
    if (ergo_ejwf_factor_forward(inputs, rows, &ejwf,
            cand_mid, rows * intermediate, cand_out, rows * hidden,
            rank_scratch, (size_t)ejwf.header.rank) != 0) {
        free(ref_mid); free(cand_mid); free(ref_out); free(cand_out); free(rank_scratch);
        goto done;
    }
    if (ergo_math_compare_f32(ref_out, cand_out, rows * hidden,
                              &report->pre_norm) != 0) {
        free(ref_mid); free(cand_mid); free(ref_out); free(cand_out); free(rank_scratch);
        goto done;
    }
    apply_expert_rmsnorm(ref_out, (const float *)norm_raw, rows, hidden);
    apply_expert_rmsnorm(cand_out, (const float *)norm_raw, rows, hidden);
    if (ergo_math_compare_f32(ref_out, cand_out, rows * hidden,
                              &report->post_expert_norm) != 0) {
        free(ref_mid); free(cand_mid); free(ref_out); free(cand_out); free(rank_scratch);
        goto done;
    }
    free(ref_mid); free(cand_mid); free(ref_out); free(cand_out); free(rank_scratch);
    result = 0;

done:
    report->cache_limit_bytes = ctx->cache.max_usage;
    report->cache_current_bytes = ctx->cache.current_usage;
    report->cache_peak_bytes = ctx->cache.peak_usage;
    report->cache_hits = ctx->cache.hits;
    report->cache_misses = ctx->cache.misses;
    report->cache_evictions = ctx->cache.evictions;
    report->source_bytes_read = ctx->source_bytes_read;
    return result;
}

int ergo_runtime_compare_range(ergo_runtime_t *ctx, int start_layer, int end_layer,
                               int expert_id, const float *const *layer_inputs,
                               const size_t *layer_rows,
                               ergo_runtime_compare_report_t *reports) {
    if (!ctx || start_layer < 1 || end_layer < start_layer || end_layer >= 64 ||
        expert_id < 0 || expert_id >= 256 || !layer_inputs || !layer_rows || !reports)
        return -1;
    for (int layer = start_layer; layer <= end_layer; ++layer) {
        size_t i = (size_t)(layer - start_layer);
        if (!layer_inputs[i] || ergo_runtime_compare_layer(ctx, layer, expert_id,
                layer_inputs[i], layer_rows[i], &reports[i]) != 0) return -1;
    }
    return 0;
}

void ergo_runtime_free(ergo_runtime_t *ctx) {
    if (!ctx) return;
    ergo_cache_free(&ctx->cache);
    memset(ctx, 0, sizeof(*ctx));
}
