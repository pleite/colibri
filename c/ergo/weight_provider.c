#define _POSIX_C_SOURCE 200809L
#include "weight_provider.h"
#include "formats/ejwf_v1.h"
#include "../st.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int read_exact(int fd, void *buf, size_t size, off_t offset) {
    uint8_t *p = buf;
    size_t done = 0;
    while (done < size) {
        ssize_t n = pread(fd, p + done, size - done, offset + (off_t)done);
        if (n <= 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

int ergo_weight_provider_init(ergo_weight_provider_t *provider,
                              const ergo_catalog_t *catalog,
                              const char *bf16_snap_dir,
                              const char *ejwf_package_path,
                              const uint8_t config_sha256[32],
                              const uint8_t index_sha256[32]) {
    if (!provider || !catalog || !bf16_snap_dir || !ejwf_package_path) return -1;
    memset(provider, 0, sizeof(*provider));
    provider->catalog = catalog;
    provider->bf16_snap_dir = bf16_snap_dir;
    provider->ejwf_package_path = ejwf_package_path;
    if (config_sha256 && index_sha256) {
        memcpy(provider->config_sha256, config_sha256, 32);
        memcpy(provider->index_sha256, index_sha256, 32);
        provider->has_identity = 1;
    }
    return 0;
}

void ergo_weight_provider_close(ergo_weight_provider_t *provider) {
    if (!provider) return;
    for (size_t layer = 1; layer < ERGO_EJWF_MXFP4_LAYERS; ++layer) {
        if (!provider->mxfp4_layer_file_open[layer]) continue;
        st_destroy_file(&provider->mxfp4_layer_files[layer]);
        provider->mxfp4_layer_file_open[layer] = 0;
    }
}

int ergo_weight_provider_ejwf_path(const ergo_weight_provider_t *provider,
                                   int layer, int expert_id,
                                   char *out_path, size_t out_path_size) {
    if (!provider || !provider->ejwf_package_path || !out_path ||
        out_path_size == 0 || layer < 1 || layer >= 64 ||
        expert_id < 0 || expert_id >= 256) return -1;
    int n = snprintf(out_path, out_path_size,
                     "%s/overrides/layer_%02d/expert_%03d.ejwf",
                     provider->ejwf_package_path, layer, expert_id);
    if (n < 0 || (size_t)n >= out_path_size) return -1;
    return 0;
}

static int valid_ejwf_override(const ergo_weight_provider_t *provider,
                               int layer, int expert_id,
                               ergo_weight_error_t *error,
                               ergo_ejwf_header_t *header_out) {
    char path[4096];
    if (ergo_weight_provider_ejwf_path(provider, layer, expert_id,
                                       path, sizeof(path)) != 0) {
        if (error) error->reason = "overlay path overflow";
        return 0;
    }
    ergo_ejwf_header_t header;
    if (ergo_ejwf_v1_read_header(path, &header) != 0 ||
        header.layer != (uint32_t)layer || header.expert_id != (uint32_t)expert_id ||
        header.hidden != 8192 || header.intermediate != 4096 || header.rank != 512 ||
        (provider->has_identity &&
         (memcmp(header.config_sha256, provider->config_sha256, 32) != 0 ||
          memcmp(header.index_sha256, provider->index_sha256, 32) != 0))) {
        if (error) error->reason = "EJWF override header/identity invalid";
        return 0;
    }
    if (header_out) *header_out = header;
    if (error) {
        error->source = ERGO_WEIGHT_SOURCE_EJWF;
        error->reason = "validated EJWF override";
    }
    return 1;
}

int ergo_weight_provider_get_ejwf_header(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_header_t *out_header) {
    if (!provider || !out_header || layer < 1 || layer >= 64 ||
        expert_id < 0 || expert_id >= 256 ||
        !valid_ejwf_override(provider, layer, expert_id, NULL, out_header))
        return -1;
    return 0;
}

ergo_weight_source_t ergo_weight_provider_resolve_required(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_weight_source_t required_source, ergo_weight_error_t *error) {
    if (error) {
        error->source = ERGO_WEIGHT_ERROR;
        error->reason = "invalid provider/target/source";
    }
    if (!provider || layer < 1 || layer >= 64 || expert_id < 0 || expert_id >= 256 ||
        (required_source != ERGO_WEIGHT_SOURCE_BF16 &&
         required_source != ERGO_WEIGHT_SOURCE_EJWF &&
         required_source != ERGO_WEIGHT_SOURCE_EJWF_MXFP4)) return ERGO_WEIGHT_ERROR;
    if (required_source == ERGO_WEIGHT_SOURCE_BF16) {
        if (error) {
            error->source = ERGO_WEIGHT_SOURCE_BF16;
            error->reason = "explicit BF16 source requested";
        }
        return ERGO_WEIGHT_SOURCE_BF16;
    }
    if (required_source == ERGO_WEIGHT_SOURCE_EJWF_MXFP4) {
        char path[4096];
        int n = provider->ejwf_package_path
            ? snprintf(path, sizeof(path),
                "%s/ejwf_mxfp4/layer_%02d.safetensors",
                provider->ejwf_package_path, layer) : -1;
        if (!provider->mxfp4_manifest_valid || n < 0 ||
            (size_t)n >= sizeof(path) || access(path, F_OK) != 0) {
            if (error) error->reason = "MXFP4 EJWF package/header invalid";
            return ERGO_WEIGHT_ERROR;
        }
        if (error) {
            error->source = ERGO_WEIGHT_SOURCE_EJWF_MXFP4;
            error->reason = "validated MXFP4 EJWF layer package";
        }
        return ERGO_WEIGHT_SOURCE_EJWF_MXFP4;
    }
    if (!valid_ejwf_override(provider, layer, expert_id, error, NULL))
        return ERGO_WEIGHT_ERROR;
    return ERGO_WEIGHT_SOURCE_EJWF;
}

ergo_weight_source_t ergo_weight_provider_resolve(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_weight_error_t *error) {
    ergo_weight_source_t source = ergo_weight_provider_resolve_required(
        provider, layer, expert_id, ERGO_WEIGHT_SOURCE_EJWF, error);
    if (source == ERGO_WEIGHT_SOURCE_EJWF) return source;
    if (!provider || layer < 1 || layer >= 64 || expert_id < 0 || expert_id >= 256)
        return ERGO_WEIGHT_ERROR;
    char path[4096];
    if (ergo_weight_provider_ejwf_path(provider, layer, expert_id,
                                       path, sizeof(path)) != 0) return ERGO_WEIGHT_ERROR;
    if (access(path, F_OK) == 0) return ERGO_WEIGHT_ERROR;
    if (error) {
        error->source = ERGO_WEIGHT_SOURCE_BF16;
        error->reason = "no overlay override; use BF16 source";
    }
    return ERGO_WEIGHT_SOURCE_BF16;
}

static int locate_bf16_slice(const ergo_weight_provider_t *provider,
                             int layer, int expert_id,
                             const char *tensor_name, st_tensor *out_meta,
                             size_t *out_size, off_t *out_offset) {
    if (!provider || !provider->catalog || !tensor_name || !out_meta ||
        !out_size || !out_offset || layer < 1 || layer >= 64 ||
        expert_id < 0 || expert_id >= 256) return -1;
    st_tensor meta;
    if (!ergo_catalog_find_tensor((ergo_catalog_t *)provider->catalog,
                                  tensor_name, &meta)) return -1;
    if (meta.ndim < 1 || meta.shape[0] != 256 || meta.numel <= 0 ||
        meta.nbytes <= 0 || meta.numel % 256 != 0 || meta.nbytes % 256 != 0)
        return -1;
    size_t slice_bytes = (size_t)(meta.nbytes / 256);
    size_t element_bytes;
    switch (meta.dtype) {
        case 0: case 1: element_bytes = 2; break;
        case 2: element_bytes = 4; break;
        case 3: element_bytes = 1; break;
        default: return -1;
    }
    if ((uint64_t)meta.numel > SIZE_MAX / element_bytes ||
        (size_t)meta.numel * element_bytes != (size_t)meta.nbytes ||
        slice_bytes == 0) return -1;
    if (meta.off < 0 || (uint64_t)meta.off > (uint64_t)INT64_MAX - meta.nbytes)
        return -1;
    int64_t offset_delta = (int64_t)expert_id * (int64_t)slice_bytes;
    if (offset_delta < 0 || meta.off > INT64_MAX - offset_delta) return -1;
    meta.shape[0] = 1;
    meta.numel /= 256;
    meta.nbytes = (int64_t)slice_bytes;
    *out_meta = meta;
    *out_size = slice_bytes;
    *out_offset = (off_t)(meta.off + offset_delta);
    return 0;
}

int ergo_weight_provider_get_bf16_slice_meta(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, st_tensor *out_meta, size_t *out_size) {
    off_t unused_offset;
    return locate_bf16_slice(provider, layer, expert_id, tensor_name,
                             out_meta, out_size, &unused_offset);
}

/* Best-effort page-cache advice for one selected BF16 expert slice. */
int ergo_weight_provider_advise_bf16_slice(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, size_t *advised_bytes) {
    if (!advised_bytes) return -1;
    *advised_bytes = 0;
    st_tensor meta;
    size_t bytes = 0;
    off_t offset = 0;
    if (locate_bf16_slice(provider, layer, expert_id, tensor_name,
                          &meta, &bytes, &offset) != 0 || meta.fd < 0 ||
        bytes == 0 || bytes > (size_t)INT64_MAX) return -1;
    if (posix_fadvise(meta.fd, offset, (off_t)bytes,
                      POSIX_FADV_WILLNEED) == 0)
        *advised_bytes = bytes;
    return 0;
}

int ergo_weight_provider_get_bf16_slice(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, void **out_buf, size_t *out_size,
    st_tensor *out_meta) {
    if (!out_buf || !out_size || !out_meta) return -1;
    *out_buf = NULL;
    *out_size = 0;
    off_t offset;
    if (locate_bf16_slice(provider, layer, expert_id, tensor_name,
                          out_meta, out_size, &offset) != 0) return -1;
    void *buf = malloc(*out_size);
    if (!buf) return -1;
    if (!read_exact(out_meta->fd, buf, *out_size, offset)) {
        free(buf);
        *out_size = 0;
        return -1;
    }
    *out_buf = buf;
    return 0;
}
