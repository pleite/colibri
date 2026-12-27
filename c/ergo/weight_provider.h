#ifndef ERGO_WEIGHT_PROVIDER_H
#define ERGO_WEIGHT_PROVIDER_H

#include "ergo_catalog.h"
#include "formats/ejwf_v1.h"
#include "formats/ejwf_mxfp4_v1.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ERGO_WEIGHT_SOURCE_BF16 = 0,
    ERGO_WEIGHT_SOURCE_EJWF = 1,
    ERGO_WEIGHT_SOURCE_EJWF_MXFP4 = 2,
    ERGO_WEIGHT_ERROR = 3
} ergo_weight_source_t;

typedef struct {
    ergo_weight_source_t source;
    const char *reason;
} ergo_weight_error_t;

typedef struct {
    const ergo_catalog_t *catalog;
    const char *bf16_snap_dir;
    const char *ejwf_package_path;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    int has_identity;
    uint8_t mxfp4_manifest_sha256[32];
    uint8_t mxfp4_source_base_index_sha256[32];
    uint8_t mxfp4_layer_sha256[ERGO_EJWF_MXFP4_LAYERS][32];
    uint64_t mxfp4_layer_file_bytes[ERGO_EJWF_MXFP4_LAYERS];
    shards mxfp4_layer_files[ERGO_EJWF_MXFP4_LAYERS];
    uint8_t mxfp4_layer_file_open[ERGO_EJWF_MXFP4_LAYERS];
    int mxfp4_manifest_valid;
} ergo_weight_provider_t;

int ergo_weight_provider_init(ergo_weight_provider_t *provider,
                              const ergo_catalog_t *catalog,
                              const char *bf16_snap_dir,
                              const char *ejwf_package_path,
                              const uint8_t config_sha256[32],
                              const uint8_t index_sha256[32]);
void ergo_weight_provider_close(ergo_weight_provider_t *provider);

ergo_weight_source_t ergo_weight_provider_resolve_required(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_weight_source_t required_source, ergo_weight_error_t *error);

ergo_weight_source_t ergo_weight_provider_resolve(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_weight_error_t *error);

/* Read one raw, leading-expert-axis slice from a Safetensors tensor. The
 * returned buffer is malloc-owned by the caller; metadata preserves dtype. */
int ergo_weight_provider_get_bf16_slice_meta(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, st_tensor *out_meta, size_t *out_size);
/* Best-effort page-cache hint for a selected BF16 expert slice. */
int ergo_weight_provider_advise_bf16_slice(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, size_t *advised_bytes);
int ergo_weight_provider_get_bf16_slice(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    const char *tensor_name, void **out_buf, size_t *out_size,
    st_tensor *out_meta);
int ergo_weight_provider_get_ejwf_header(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_header_t *out_header);

/* Validate the standalone EJWF-MXFP4 package manifest and bind its factor
 * layer digests to this provider's model identity. */
int ergo_weight_provider_validate_ejwf_mxfp4_package(
    ergo_weight_provider_t *provider);
int ergo_weight_provider_get_ejwf_mxfp4_header(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_mxfp4_header_t *out_header);
/* Read into caller-owned storage; on success out_view->packed_data points into
 * out_packed_data, which must remain valid through the synchronous stage call. */
int ergo_weight_provider_read_ejwf_mxfp4_into(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    uint8_t *out_packed_data, size_t packed_capacity,
    ergo_ejwf_mxfp4_view_t *out_view);
/* Open and shape-check the layer file on the owner thread before any worker
 * starts raw reads from its immutable Safetensors metadata. */
int ergo_weight_provider_prepare_ejwf_mxfp4_layer(
    ergo_weight_provider_t *provider, int layer);
int ergo_weight_provider_read_ejwf_mxfp4(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    ergo_ejwf_mxfp4_view_t *out_view, uint8_t **out_packed_data);
/* Hint the kernel to read ahead one selected expert's packed factors. This is
 * advisory only; correctness must not depend on the filesystem honoring it. */
int ergo_weight_provider_advise_ejwf_mxfp4(
    ergo_weight_provider_t *provider, int layer, int expert_id,
    size_t *advised_bytes);

/* Construct the exact package-relative artifact path in caller's buffer. */
int ergo_weight_provider_ejwf_path(
    const ergo_weight_provider_t *provider, int layer, int expert_id,
    char *out_path, size_t out_path_size);
int ergo_weight_provider_ejwf_mxfp4_path(
    const ergo_weight_provider_t *provider, int layer,
    char *out_path, size_t out_path_size);

#ifdef __cplusplus
}
#endif
#endif
