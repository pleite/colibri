#ifndef ERGO_EJWF_V1_H
#define ERGO_EJWF_V1_H

#include <stddef.h>
#include <stdint.h>

#define ERGO_EJWF_MAGIC "EJWF"
#define ERGO_EJWF_VERSION 1u
#define ERGO_EJWF_HEADER_BYTES 144u
#define ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE 1u
#define ERGO_EJWF_DTYPE_BF16 1u

typedef struct {
    uint16_t version;
    uint16_t header_size;
    uint32_t layer;
    uint32_t expert_id;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t rank;
    uint32_t method;
    uint32_t dtype;
    uint32_t flags;
    uint64_t a_up_bytes;
    uint64_t a_down_t_bytes;
    uint64_t b_shared_bytes;
    uint32_t crc32;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
} ergo_ejwf_header_t;

typedef struct {
    ergo_ejwf_header_t header;
    size_t file_size;
    const uint16_t *a_up_bf16;      /* [hidden, rank] */
    const uint16_t *a_down_t_bf16;  /* [hidden, rank] */
    const uint16_t *b_shared_bf16;  /* [rank, intermediate] */
} ergo_ejwf_view_t;

/* Parse/validate the fixed little-endian v1 header and payload layout. */
int ergo_ejwf_v1_parse_header(const uint8_t *bytes, size_t size,
                              ergo_ejwf_header_t *header);
int ergo_ejwf_v1_read_header(const char *path, ergo_ejwf_header_t *header);
int ergo_ejwf_v1_validate_buffer(const void *file_data, size_t file_size,
                                 int expected_layer, int expected_expert,
                                 const uint8_t expected_config_sha256[32],
                                 const uint8_t expected_index_sha256[32],
                                 ergo_ejwf_view_t *view);
int ergo_ejwf_v1_read_file(const char *path, int expected_layer,
                           int expected_expert,
                           const uint8_t expected_config_sha256[32],
                           const uint8_t expected_index_sha256[32],
                           uint8_t **out_file_data, size_t *out_file_size,
                           ergo_ejwf_view_t *view);
uint32_t ergo_ejwf_v1_crc32(const uint8_t *data, size_t size);

#endif
