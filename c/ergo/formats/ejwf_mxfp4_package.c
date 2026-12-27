#define _POSIX_C_SOURCE 200809L
#include "../weight_provider.h"
#include "ejwf_mxfp4_v1.h"
#include "../sha256.h"
#include "../../st.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int parse_sha256_hex(const char *text, uint8_t digest[32]) {
    if (!text || !digest || strlen(text) != 64) return 0;
    for (size_t i = 0; i < 32; ++i) {
        unsigned value = 0;
        for (size_t j = 0; j < 2; ++j) {
            unsigned char c = (unsigned char)text[i * 2 + j];
            unsigned nibble;
            if (c >= '0' && c <= '9') nibble = (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') nibble = (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') nibble = (unsigned)(c - 'A' + 10);
            else return 0;
            value = (value << 4) | nibble;
        }
        digest[i] = (uint8_t)value;
    }
    return 1;
}

static int json_u64_value(jval *value, uint64_t *out) {
    if (!value || value->t != J_NUM || !out || value->num < 0.0 ||
        value->num > 9007199254740991.0) return 0;
    double integral = 0.0;
    if (modf(value->num, &integral) != 0.0) return 0;
    *out = (uint64_t)integral;
    return 1;
}

static int json_string_equals(jval *value, const char *expected) {
    return value && value->t == J_STR && value->str && expected &&
        strcmp(value->str, expected) == 0;
}

static int json_has_sha256(jval *value) {
    uint8_t digest[32];
    return value && value->t == J_STR &&
        parse_sha256_hex(value->str, digest);
}

int ergo_weight_provider_ejwf_mxfp4_path(
    const ergo_weight_provider_t *provider, int layer,
    char *out_path, size_t out_path_size) {
    if (!provider || !provider->ejwf_package_path || !out_path ||
        out_path_size == 0 || layer < 1 || layer >= (int)ERGO_EJWF_MXFP4_LAYERS)
        return -1;
    int n = snprintf(out_path, out_path_size,
        "%s/ejwf_mxfp4/layer_%02d.safetensors",
        provider->ejwf_package_path, layer);
    return n < 0 || (size_t)n >= out_path_size ? -1 : 0;
}

int ergo_weight_provider_validate_ejwf_mxfp4_package(
    ergo_weight_provider_t *provider) {
    if (!provider || !provider->ejwf_package_path || !provider->has_identity)
        return -1;
    provider->mxfp4_manifest_valid = 0;
    memset(provider->mxfp4_source_base_index_sha256, 0, 32);
    memset(provider->mxfp4_layer_sha256, 0,
           sizeof(provider->mxfp4_layer_sha256));
    memset(provider->mxfp4_layer_file_bytes, 0,
           sizeof(provider->mxfp4_layer_file_bytes));
    char manifest_path[4096];
    int path_len = snprintf(manifest_path, sizeof(manifest_path),
        "%s/ergo_ejwf_mxfp4_manifest.json", provider->ejwf_package_path);
    if (path_len < 0 || (size_t)path_len >= sizeof(manifest_path) ||
        ergo_sha256_file(manifest_path, provider->mxfp4_manifest_sha256) != 0)
        return -1;
    FILE *fp = fopen(manifest_path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long length = ftell(fp);
    if (length <= 0 || length > 16 * 1024 * 1024 ||
        fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    char *text = (char *)malloc((size_t)length + 1);
    if (!text) { fclose(fp); return -1; }
    int read_ok = fread(text, 1, (size_t)length, fp) == (size_t)length;
    fclose(fp);
    if (!read_ok) { free(text); return -1; }
    text[length] = '\0';
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    free(text);
    int valid = root && root->t == J_OBJ &&
        json_string_equals(json_get(root, "schema"), "ergo-ejwf-mxfp4-v1") &&
        json_string_equals(json_get(root, "status"), "complete");

    char config_hex[65];
    ergo_sha256_hex(provider->config_sha256, config_hex);
    jval *base_config = json_get(root, "base_config_sha256");
    jval *base_index = json_get(root, "base_index_sha256");
    jval *overlay_sha = json_get(root, "source_overlay_manifest_sha256");
    if (!base_config || !json_string_equals(base_config, config_hex) ||
        !base_index || !base_index->str ||
        !parse_sha256_hex(base_index->str,
                          provider->mxfp4_source_base_index_sha256) ||
        !json_has_sha256(overlay_sha)) valid = 0;

    jval *scope = json_get(root, "scope");
    jval *layers = json_get(scope, "layers");
    jval *experts_per_layer = json_get(scope, "experts_per_layer");
    jval *replaced_keys = json_get(scope, "replaced_projection_keys");
    uint64_t first_layer = 0, last_layer = 0, expert_count = 0;
    if (!layers || layers->t != J_ARR || layers->len != 2 ||
        !json_u64_value(layers->kids[0], &first_layer) || first_layer != 1 ||
        !json_u64_value(layers->kids[1], &last_layer) || last_layer != 63 ||
        !json_u64_value(experts_per_layer, &expert_count) ||
        expert_count != ERGO_EJWF_MXFP4_EXPERTS ||
        !replaced_keys || replaced_keys->t != J_ARR || replaced_keys->len != 126)
        valid = 0;

    jval *quantization = json_get(root, "quantization");
    uint64_t block_values = 0;
    if (!json_string_equals(json_get(quantization, "values"),
            "E2M1 packed two nibbles per U8") ||
        !json_string_equals(json_get(quantization, "nibble_order"),
            "low nibble first") ||
        !json_string_equals(json_get(quantization, "scale_dtype"), "U8 E8M0") ||
        !json_string_equals(json_get(quantization, "scale_multiplier"),
            "2^(scale_byte-127)") ||
        !json_u64_value(json_get(quantization, "block_values"), &block_values) ||
        block_values != ERGO_EJWF_MXFP4_BLOCK_VALUES) valid = 0;

    jval *factor_index = json_get(root, "factor_index");
    if (!factor_index || factor_index->t != J_OBJ || factor_index->len != 63)
        valid = 0;
    ergo_ejwf_mxfp4_sizes_t factor_sizes = {0};
    if (ergo_ejwf_mxfp4_payload_sizes(8192, 4096, 512, &factor_sizes) != 0)
        valid = 0;
    uint64_t expert_payload_bytes = (uint64_t)factor_sizes.total_bytes *
        ERGO_EJWF_MXFP4_EXPERTS;
    for (int layer = 1; valid && layer < (int)ERGO_EJWF_MXFP4_LAYERS; ++layer) {
        char layer_key[16], expected_file[64], full_path[4096];
        snprintf(layer_key, sizeof(layer_key), "%d", layer);
        snprintf(expected_file, sizeof(expected_file),
                 "ejwf_mxfp4/layer_%02d.safetensors", layer);
        jval *entry = json_get(factor_index, layer_key);
        jval *file_value = json_get(entry, "file");
        jval *sha_value = json_get(entry, "sha256");
        uint64_t entry_experts = 0, entry_bytes = 0;
        if (!json_string_equals(file_value, expected_file) ||
            !json_has_sha256(sha_value) ||
            !json_u64_value(json_get(entry, "experts"), &entry_experts) ||
            entry_experts != ERGO_EJWF_MXFP4_EXPERTS ||
            !json_u64_value(json_get(entry, "bytes"), &entry_bytes) ||
            entry_bytes < expert_payload_bytes ||
            !parse_sha256_hex(sha_value->str,
                provider->mxfp4_layer_sha256[layer])) {
            valid = 0;
            break;
        }
        int n = snprintf(full_path, sizeof(full_path), "%s/%s",
                         provider->ejwf_package_path, expected_file);
        struct stat st;
        if (n < 0 || (size_t)n >= sizeof(full_path) ||
            stat(full_path, &st) != 0 || st.st_size < 0 ||
            (uint64_t)st.st_size != entry_bytes) {
            valid = 0;
            break;
        }
        provider->mxfp4_layer_file_bytes[layer] = entry_bytes;
    }
    st_json_free(root);
    free(arena);
    if (!valid) {
        memset(provider->mxfp4_layer_sha256, 0,
               sizeof(provider->mxfp4_layer_sha256));
        memset(provider->mxfp4_layer_file_bytes, 0,
               sizeof(provider->mxfp4_layer_file_bytes));
        memset(provider->mxfp4_source_base_index_sha256, 0, 32);
        return -1;
    }
    provider->mxfp4_manifest_valid = 1;
    return 0;
}

int ergo_weight_provider_get_ejwf_mxfp4_header(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_mxfp4_header_t *out_header) {
    if (!provider || !out_header || !provider->mxfp4_manifest_valid ||
        !provider->has_identity || layer < 1 ||
        layer >= (int)ERGO_EJWF_MXFP4_LAYERS || expert_id < 0 ||
        expert_id >= (int)ERGO_EJWF_MXFP4_EXPERTS ||
        provider->mxfp4_layer_file_bytes[layer] == 0) return -1;
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (ergo_ejwf_mxfp4_payload_sizes(8192, 4096, 512, &sizes) != 0) return -1;
    memset(out_header, 0, sizeof(*out_header));
    out_header->version = ERGO_EJWF_MXFP4_VERSION;
    out_header->dtype = ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0;
    out_header->method = ERGO_EJWF_MXFP4_METHOD_RELU2;
    out_header->layer = (uint32_t)layer;
    out_header->expert_id = (uint32_t)expert_id;
    out_header->hidden = 8192;
    out_header->intermediate = 4096;
    out_header->rank = 512;
    out_header->payload_bytes = sizes.total_bytes;
    memcpy(out_header->config_sha256, provider->config_sha256, 32);
    memcpy(out_header->index_sha256, provider->index_sha256, 32);
    memcpy(out_header->manifest_sha256, provider->mxfp4_manifest_sha256, 32);
    memcpy(out_header->layer_sha256,
           provider->mxfp4_layer_sha256[layer], 32);
    return ergo_ejwf_mxfp4_validate_header(out_header, 0);
}

static int factor_tensor_has_shape(shards *file, const char *name,
                                   int64_t dim0, int64_t dim1, int64_t dim2) {
    st_tensor *tensor = st_find(file, name);
    return tensor && tensor->dtype == 3 && tensor->ndim == 3 &&
        tensor->shape[0] == dim0 && tensor->shape[1] == dim1 &&
        tensor->shape[2] == dim2 && tensor->nbytes == tensor->numel;
}

static int get_mxfp4_layer_file(ergo_weight_provider_t *provider, int layer,
                                shards **out_file) {
    if (!provider || !out_file || layer < 1 ||
        layer >= (int)ERGO_EJWF_MXFP4_LAYERS) return -1;
    shards *file = &provider->mxfp4_layer_files[layer];
    if (!provider->mxfp4_layer_file_open[layer]) {
        char path[4096];
        if (ergo_weight_provider_ejwf_mxfp4_path(provider, layer, path,
                sizeof(path)) != 0 || st_init_file(file, path) != 0) return -1;
        provider->mxfp4_layer_file_open[layer] = 1;
    }
    if (!factor_tensor_has_shape(file, "A_up_mxfp4", 256, 8192, 256) ||
        !factor_tensor_has_shape(file, "A_up_scale", 256, 8192, 16) ||
        !factor_tensor_has_shape(file, "B_shared_mxfp4", 256, 512, 2048) ||
        !factor_tensor_has_shape(file, "B_shared_scale", 256, 512, 128) ||
        !factor_tensor_has_shape(file, "A_downT_mxfp4", 256, 512, 4096) ||
        !factor_tensor_has_shape(file, "A_downT_scale", 256, 512, 256)) return -1;
    *out_file = file;
    return 0;
}

int ergo_weight_provider_prepare_ejwf_mxfp4_layer(
    ergo_weight_provider_t *provider, int layer) {
    shards *file = NULL;
    return get_mxfp4_layer_file(provider, layer, &file);
}

int ergo_weight_provider_advise_ejwf_mxfp4(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    size_t *advised_bytes) {
    static const char *const names[6] = {
        "A_up_mxfp4", "A_up_scale", "B_shared_mxfp4", "B_shared_scale",
        "A_downT_mxfp4", "A_downT_scale"
    };
    if (advised_bytes) *advised_bytes = 0;
    ergo_ejwf_mxfp4_header_t header;
    shards *file = NULL;
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (!provider || expert_id < 0 ||
        expert_id >= (int)ERGO_EJWF_MXFP4_EXPERTS ||
        ergo_weight_provider_get_ejwf_mxfp4_header(provider, layer, expert_id,
            &header) != 0 ||
        ergo_ejwf_mxfp4_payload_sizes(header.hidden, header.intermediate,
            header.rank, &sizes) != 0 ||
        get_mxfp4_layer_file(provider, layer, &file) != 0) return -1;
    const size_t expected[6] = {
        sizes.a_up_packed_bytes, sizes.a_up_scale_bytes,
        sizes.b_shared_packed_bytes, sizes.b_shared_scale_bytes,
        sizes.a_down_t_packed_bytes, sizes.a_down_t_scale_bytes
    };
    size_t advised = 0;
    for (size_t i = 0; i < 6; ++i) {
        st_tensor *tensor = st_find(file, names[i]);
        if (!tensor || tensor->shape[0] != (int64_t)ERGO_EJWF_MXFP4_EXPERTS ||
            tensor->nbytes <= 0 || tensor->nbytes % ERGO_EJWF_MXFP4_EXPERTS != 0 ||
            (size_t)(tensor->nbytes / ERGO_EJWF_MXFP4_EXPERTS) != expected[i])
            return -1;
        size_t slice_bytes = expected[i];
        int64_t slice_offset = tensor->off +
            (int64_t)expert_id * (int64_t)slice_bytes;
        if (tensor->fd < 0 || tensor->off < 0 || slice_offset < tensor->off ||
            slice_offset > INT64_MAX - (int64_t)slice_bytes) return -1;
        int advice = posix_fadvise(tensor->fd, (off_t)slice_offset,
                                   (off_t)slice_bytes, POSIX_FADV_WILLNEED);
        if (advice == 0) advised += slice_bytes;
    }
    if (advised_bytes) *advised_bytes = advised;
    return 0;
}

static int read_ejwf_mxfp4_payload_into(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    const ergo_ejwf_mxfp4_header_t *header,
    const ergo_ejwf_mxfp4_sizes_t *sizes, uint8_t *payload,
    size_t capacity, ergo_ejwf_mxfp4_view_t *out_view) {
    if (!provider || !header || !sizes || !payload || !out_view ||
        capacity < sizes->total_bytes) return -1;
    memset(out_view, 0, sizeof(*out_view));
    shards *file = NULL;
    if (get_mxfp4_layer_file(provider, layer, &file) != 0) return -1;
    static const char *const names[6] = {
        "A_up_mxfp4", "A_up_scale", "B_shared_mxfp4", "B_shared_scale",
        "A_downT_mxfp4", "A_downT_scale"
    };
    const size_t slice_sizes[6] = {
        sizes->a_up_packed_bytes, sizes->a_up_scale_bytes,
        sizes->b_shared_packed_bytes, sizes->b_shared_scale_bytes,
        sizes->a_down_t_packed_bytes, sizes->a_down_t_scale_bytes
    };
    size_t offset = 0;
    for (size_t i = 0; i < 6; ++i) {
        size_t bytes = 0;
        if (offset > sizes->total_bytes ||
            slice_sizes[i] > sizes->total_bytes - offset ||
            st_read_axis0_slice_raw(file, names[i], expert_id, 256,
                payload + offset, slice_sizes[i], &bytes, 1) != 0 ||
            bytes != slice_sizes[i]) {
            memset(out_view, 0, sizeof(*out_view));
            return -1;
        }
        offset += bytes;
    }
    if (offset != sizes->total_bytes) return -1;
    out_view->header = *header;
    out_view->packed_data = payload;
    out_view->packed_bytes = sizes->total_bytes;
    if (ergo_ejwf_mxfp4_validate_view_structure(out_view) != 0) {
        memset(out_view, 0, sizeof(*out_view));
        return -1;
    }
    return 0;
}

int ergo_weight_provider_read_ejwf_mxfp4_into(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    uint8_t *out_packed_data, size_t packed_capacity,
    ergo_ejwf_mxfp4_view_t *out_view) {
    if (!provider || !out_view || !out_packed_data) return -1;
    memset(out_view, 0, sizeof(*out_view));
    ergo_ejwf_mxfp4_header_t header;
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (ergo_weight_provider_get_ejwf_mxfp4_header(provider, layer, expert_id,
            &header) != 0 ||
        ergo_ejwf_mxfp4_payload_sizes(header.hidden, header.intermediate,
            header.rank, &sizes) != 0 || packed_capacity < sizes.total_bytes)
        return -1;
    return read_ejwf_mxfp4_payload_into(provider, layer, expert_id,
        &header, &sizes, out_packed_data, packed_capacity, out_view);
}

int ergo_weight_provider_read_ejwf_mxfp4(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_mxfp4_view_t *out_view, uint8_t **out_packed_data) {
    if (!provider || !out_view || !out_packed_data) return -1;
    *out_packed_data = NULL;
    memset(out_view, 0, sizeof(*out_view));
    ergo_ejwf_mxfp4_header_t header;
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (ergo_weight_provider_get_ejwf_mxfp4_header(provider, layer, expert_id,
            &header) != 0 ||
        ergo_ejwf_mxfp4_payload_sizes(header.hidden, header.intermediate,
            header.rank, &sizes) != 0) return -1;
    uint8_t *payload = (uint8_t *)malloc(sizes.total_bytes);
    if (!payload) return -1;
    if (read_ejwf_mxfp4_payload_into(provider, layer, expert_id,
            &header, &sizes, payload, sizes.total_bytes, out_view) != 0) {
        free(payload);
        return -1;
    }
    *out_packed_data = payload;
    return 0;
}
