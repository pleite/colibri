#ifndef ERGO_EJWF_MXFP4_V1_H
#define ERGO_EJWF_MXFP4_V1_H

#include <stddef.h>
#include <stdint.h>

#define ERGO_EJWF_MXFP4_VERSION 1u
#define ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0 1u
#define ERGO_EJWF_MXFP4_METHOD_RELU2 1u
#define ERGO_EJWF_MXFP4_BLOCK_VALUES 32u
#define ERGO_EJWF_MXFP4_EXPERTS 256u
#define ERGO_EJWF_MXFP4_LAYERS 64u

typedef struct {
    size_t a_up_packed_bytes;
    size_t a_up_scale_bytes;
    size_t b_shared_packed_bytes;
    size_t b_shared_scale_bytes;
    size_t a_down_t_packed_bytes;
    size_t a_down_t_scale_bytes;
    size_t total_bytes;
} ergo_ejwf_mxfp4_sizes_t;

typedef struct {
    uint32_t version;
    uint32_t dtype;
    uint32_t method;
    uint32_t layer;
    uint32_t expert_id;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t rank;
    uint32_t payload_crc32;
    uint8_t payload_crc_valid;
    uint64_t payload_bytes;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    uint8_t manifest_sha256[32];
    uint8_t layer_sha256[32];
} ergo_ejwf_mxfp4_header_t;

typedef struct {
    ergo_ejwf_mxfp4_header_t header;
    const uint8_t *packed_data;
    size_t packed_bytes;
} ergo_ejwf_mxfp4_view_t;

/* Serialized payload order: A_up, A_up scales, B_shared, B_shared scales,
 * A_downT, A_downT scales. Matrices are row-major; factors use E2M1 low nibble
 * first and E8M0 scales per 32 values. */
int ergo_ejwf_mxfp4_payload_sizes(uint32_t hidden, uint32_t intermediate,
                                 uint32_t rank,
                                 ergo_ejwf_mxfp4_sizes_t *out);
int ergo_ejwf_mxfp4_validate_header(
    const ergo_ejwf_mxfp4_header_t *header, int require_payload_crc);
int ergo_ejwf_mxfp4_validate_view(const ergo_ejwf_mxfp4_view_t *view);
/* Validate structure/scales against a CRC already computed over packed_data.
 * The caller is responsible for supplying that actual payload CRC. */
int ergo_ejwf_mxfp4_validate_view_crc_checked(
    const ergo_ejwf_mxfp4_view_t *view, uint32_t computed_payload_crc32);
uint32_t ergo_ejwf_mxfp4_crc32(const uint8_t *data, size_t size);

/* Test/reference-only decode. Runtime decoding is performed by the HIP path. */
int ergo_ejwf_mxfp4_decode_reference(
    const ergo_ejwf_mxfp4_view_t *view,
    uint16_t *a_up_bf16, uint16_t *b_shared_bf16,
    uint16_t *a_down_t_bf16);

#endif
