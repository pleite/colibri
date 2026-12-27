#define _POSIX_C_SOURCE 200809L
#include "ejwf_v1.h"
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint16_t get_le16(const uint8_t *p) {
    return (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8);
}
static uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get_le64(const uint8_t *p) {
    return (uint64_t)get_le32(p) | ((uint64_t)get_le32(p + 4) << 32);
}
static int mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}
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

static const uint32_t crc32_ieee_table[256] = {
    0x00000000u, 0x77073096u, 0xee0e612cu, 0x990951bau, 0x076dc419u, 0x706af48fu, 0xe963a535u, 0x9e6495a3u,
    0x0edb8832u, 0x79dcb8a4u, 0xe0d5e91eu, 0x97d2d988u, 0x09b64c2bu, 0x7eb17cbdu, 0xe7b82d07u, 0x90bf1d91u,
    0x1db71064u, 0x6ab020f2u, 0xf3b97148u, 0x84be41deu, 0x1adad47du, 0x6ddde4ebu, 0xf4d4b551u, 0x83d385c7u,
    0x136c9856u, 0x646ba8c0u, 0xfd62f97au, 0x8a65c9ecu, 0x14015c4fu, 0x63066cd9u, 0xfa0f3d63u, 0x8d080df5u,
    0x3b6e20c8u, 0x4c69105eu, 0xd56041e4u, 0xa2677172u, 0x3c03e4d1u, 0x4b04d447u, 0xd20d85fdu, 0xa50ab56bu,
    0x35b5a8fau, 0x42b2986cu, 0xdbbbc9d6u, 0xacbcf940u, 0x32d86ce3u, 0x45df5c75u, 0xdcd60dcfu, 0xabd13d59u,
    0x26d930acu, 0x51de003au, 0xc8d75180u, 0xbfd06116u, 0x21b4f4b5u, 0x56b3c423u, 0xcfba9599u, 0xb8bda50fu,
    0x2802b89eu, 0x5f058808u, 0xc60cd9b2u, 0xb10be924u, 0x2f6f7c87u, 0x58684c11u, 0xc1611dabu, 0xb6662d3du,
    0x76dc4190u, 0x01db7106u, 0x98d220bcu, 0xefd5102au, 0x71b18589u, 0x06b6b51fu, 0x9fbfe4a5u, 0xe8b8d433u,
    0x7807c9a2u, 0x0f00f934u, 0x9609a88eu, 0xe10e9818u, 0x7f6a0dbbu, 0x086d3d2du, 0x91646c97u, 0xe6635c01u,
    0x6b6b51f4u, 0x1c6c6162u, 0x856530d8u, 0xf262004eu, 0x6c0695edu, 0x1b01a57bu, 0x8208f4c1u, 0xf50fc457u,
    0x65b0d9c6u, 0x12b7e950u, 0x8bbeb8eau, 0xfcb9887cu, 0x62dd1ddfu, 0x15da2d49u, 0x8cd37cf3u, 0xfbd44c65u,
    0x4db26158u, 0x3ab551ceu, 0xa3bc0074u, 0xd4bb30e2u, 0x4adfa541u, 0x3dd895d7u, 0xa4d1c46du, 0xd3d6f4fbu,
    0x4369e96au, 0x346ed9fcu, 0xad678846u, 0xda60b8d0u, 0x44042d73u, 0x33031de5u, 0xaa0a4c5fu, 0xdd0d7cc9u,
    0x5005713cu, 0x270241aau, 0xbe0b1010u, 0xc90c2086u, 0x5768b525u, 0x206f85b3u, 0xb966d409u, 0xce61e49fu,
    0x5edef90eu, 0x29d9c998u, 0xb0d09822u, 0xc7d7a8b4u, 0x59b33d17u, 0x2eb40d81u, 0xb7bd5c3bu, 0xc0ba6cadu,
    0xedb88320u, 0x9abfb3b6u, 0x03b6e20cu, 0x74b1d29au, 0xead54739u, 0x9dd277afu, 0x04db2615u, 0x73dc1683u,
    0xe3630b12u, 0x94643b84u, 0x0d6d6a3eu, 0x7a6a5aa8u, 0xe40ecf0bu, 0x9309ff9du, 0x0a00ae27u, 0x7d079eb1u,
    0xf00f9344u, 0x8708a3d2u, 0x1e01f268u, 0x6906c2feu, 0xf762575du, 0x806567cbu, 0x196c3671u, 0x6e6b06e7u,
    0xfed41b76u, 0x89d32be0u, 0x10da7a5au, 0x67dd4accu, 0xf9b9df6fu, 0x8ebeeff9u, 0x17b7be43u, 0x60b08ed5u,
    0xd6d6a3e8u, 0xa1d1937eu, 0x38d8c2c4u, 0x4fdff252u, 0xd1bb67f1u, 0xa6bc5767u, 0x3fb506ddu, 0x48b2364bu,
    0xd80d2bdau, 0xaf0a1b4cu, 0x36034af6u, 0x41047a60u, 0xdf60efc3u, 0xa867df55u, 0x316e8eefu, 0x4669be79u,
    0xcb61b38cu, 0xbc66831au, 0x256fd2a0u, 0x5268e236u, 0xcc0c7795u, 0xbb0b4703u, 0x220216b9u, 0x5505262fu,
    0xc5ba3bbeu, 0xb2bd0b28u, 0x2bb45a92u, 0x5cb36a04u, 0xc2d7ffa7u, 0xb5d0cf31u, 0x2cd99e8bu, 0x5bdeae1du,
    0x9b64c2b0u, 0xec63f226u, 0x756aa39cu, 0x026d930au, 0x9c0906a9u, 0xeb0e363fu, 0x72076785u, 0x05005713u,
    0x95bf4a82u, 0xe2b87a14u, 0x7bb12baeu, 0x0cb61b38u, 0x92d28e9bu, 0xe5d5be0du, 0x7cdcefb7u, 0x0bdbdf21u,
    0x86d3d2d4u, 0xf1d4e242u, 0x68ddb3f8u, 0x1fda836eu, 0x81be16cdu, 0xf6b9265bu, 0x6fb077e1u, 0x18b74777u,
    0x88085ae6u, 0xff0f6a70u, 0x66063bcau, 0x11010b5cu, 0x8f659effu, 0xf862ae69u, 0x616bffd3u, 0x166ccf45u,
    0xa00ae278u, 0xd70dd2eeu, 0x4e048354u, 0x3903b3c2u, 0xa7672661u, 0xd06016f7u, 0x4969474du, 0x3e6e77dbu,
    0xaed16a4au, 0xd9d65adcu, 0x40df0b66u, 0x37d83bf0u, 0xa9bcae53u, 0xdebb9ec5u, 0x47b2cf7fu, 0x30b5ffe9u,
    0xbdbdf21cu, 0xcabac28au, 0x53b39330u, 0x24b4a3a6u, 0xbad03605u, 0xcdd70693u, 0x54de5729u, 0x23d967bfu,
    0xb3667a2eu, 0xc4614ab8u, 0x5d681b02u, 0x2a6f2b94u, 0xb40bbe37u, 0xc30c8ea1u, 0x5a05df1bu, 0x2d02ef8du
};

uint32_t ergo_ejwf_v1_crc32(const uint8_t *data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i)
        crc = (crc >> 8) ^ crc32_ieee_table[(crc ^ data[i]) & 0xffu];
    return crc ^ 0xffffffffu;
}

static int validate_header_fields(const ergo_ejwf_header_t *h, size_t file_size) {
    if (!h || h->version != ERGO_EJWF_VERSION ||
        h->header_size != ERGO_EJWF_HEADER_BYTES ||
        h->method != ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE ||
        h->dtype != ERGO_EJWF_DTYPE_BF16 || h->flags != 0 ||
        h->hidden == 0 || h->intermediate == 0 || h->rank == 0) return 0;

    size_t hidden_rank, rank_intermediate, a_bytes, b_bytes;
    if (!mul_size((size_t)h->hidden, (size_t)h->rank, &hidden_rank) ||
        !mul_size((size_t)h->rank, (size_t)h->intermediate, &rank_intermediate) ||
        !mul_size(hidden_rank, sizeof(uint16_t), &a_bytes) ||
        !mul_size(rank_intermediate, sizeof(uint16_t), &b_bytes)) return 0;
    if (h->a_up_bytes != a_bytes || h->a_down_t_bytes != a_bytes ||
        h->b_shared_bytes != b_bytes) return 0;
    if (a_bytes > SIZE_MAX / 2 || a_bytes * 2 > SIZE_MAX - b_bytes) return 0;
    size_t payload_bytes = a_bytes * 2 + b_bytes;
    if (payload_bytes > SIZE_MAX - ERGO_EJWF_HEADER_BYTES ||
        file_size != ERGO_EJWF_HEADER_BYTES + payload_bytes) return 0;
    return 1;
}

int ergo_ejwf_v1_parse_header(const uint8_t *bytes, size_t size,
                              ergo_ejwf_header_t *h) {
    if (!bytes || !h || size < ERGO_EJWF_HEADER_BYTES ||
        memcmp(bytes, ERGO_EJWF_MAGIC, 4) != 0) return -1;
    memset(h, 0, sizeof(*h));
    h->version = get_le16(bytes + 4);
    h->header_size = get_le16(bytes + 6);
    h->layer = get_le32(bytes + 8);
    h->expert_id = get_le32(bytes + 12);
    h->hidden = get_le32(bytes + 16);
    h->intermediate = get_le32(bytes + 20);
    h->rank = get_le32(bytes + 24);
    h->method = get_le32(bytes + 28);
    h->dtype = get_le32(bytes + 32);
    h->flags = get_le32(bytes + 36);
    h->a_up_bytes = get_le64(bytes + 40);
    h->a_down_t_bytes = get_le64(bytes + 48);
    h->b_shared_bytes = get_le64(bytes + 56);
    h->crc32 = get_le32(bytes + 64);
    if (get_le32(bytes + 68) != 0) return -1;
    memcpy(h->config_sha256, bytes + 72, sizeof(h->config_sha256));
    memcpy(h->index_sha256, bytes + 104, sizeof(h->index_sha256));
    for (size_t i = 136; i < ERGO_EJWF_HEADER_BYTES; ++i)
        if (bytes[i] != 0) return -1;
    if (h->version != ERGO_EJWF_VERSION ||
        h->header_size != ERGO_EJWF_HEADER_BYTES ||
        h->method != ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE ||
        h->dtype != ERGO_EJWF_DTYPE_BF16 || h->flags != 0 ||
        h->hidden == 0 || h->intermediate == 0 || h->rank == 0) return -1;

    size_t hidden_rank, rank_intermediate, a_bytes, b_bytes;
    if (!mul_size((size_t)h->hidden, (size_t)h->rank, &hidden_rank) ||
        !mul_size((size_t)h->rank, (size_t)h->intermediate, &rank_intermediate) ||
        !mul_size(hidden_rank, sizeof(uint16_t), &a_bytes) ||
        !mul_size(rank_intermediate, sizeof(uint16_t), &b_bytes) ||
        h->a_up_bytes != a_bytes || h->a_down_t_bytes != a_bytes ||
        h->b_shared_bytes != b_bytes) return -1;
    return 0;
}

int ergo_ejwf_v1_read_header(const char *path, ergo_ejwf_header_t *header) {
    if (!path || !header) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    uint8_t bytes[ERGO_EJWF_HEADER_BYTES];
    int ok = fstat(fd, &st) == 0 && st.st_size >= ERGO_EJWF_HEADER_BYTES &&
             (uintmax_t)st.st_size <= SIZE_MAX &&
             read_exact(fd, bytes, sizeof(bytes), 0) &&
             ergo_ejwf_v1_parse_header(bytes, sizeof(bytes), header) == 0 &&
             validate_header_fields(header, (size_t)st.st_size);
    close(fd);
    return ok ? 0 : -1;
}

int ergo_ejwf_v1_validate_buffer(const void *file_data, size_t file_size,
                                 int expected_layer, int expected_expert,
                                 const uint8_t expected_config_sha256[32],
                                 const uint8_t expected_index_sha256[32],
                                 ergo_ejwf_view_t *view) {
    if (!file_data || !view || file_size < ERGO_EJWF_HEADER_BYTES) return -1;
    const uint8_t *bytes = file_data;
    ergo_ejwf_header_t h;
    if (ergo_ejwf_v1_parse_header(bytes, file_size, &h) != 0 ||
        !validate_header_fields(&h, file_size)) return -1;
    if ((expected_layer >= 0 && h.layer != (uint32_t)expected_layer) ||
        (expected_expert >= 0 && h.expert_id != (uint32_t)expected_expert)) return -1;
    if ((expected_config_sha256 && memcmp(h.config_sha256, expected_config_sha256, 32) != 0) ||
        (expected_index_sha256 && memcmp(h.index_sha256, expected_index_sha256, 32) != 0)) return -1;

    const uint8_t *payload = bytes + ERGO_EJWF_HEADER_BYTES;
    size_t payload_size = file_size - ERGO_EJWF_HEADER_BYTES;
    if (ergo_ejwf_v1_crc32(payload, payload_size) != h.crc32) return -1;

    size_t a_bytes = (size_t)h.a_up_bytes;
    size_t b_bytes = (size_t)h.b_shared_bytes;
    size_t a_count = a_bytes / sizeof(uint16_t);
    size_t b_count = b_bytes / sizeof(uint16_t);
    const uint16_t *factors = (const uint16_t *)payload;
    for (size_t i = 0; i < 2 * a_count + b_count; ++i)
        if ((factors[i] & 0x7f80u) == 0x7f80u) return -1;

    view->header = h;
    view->file_size = file_size;
    view->a_up_bf16 = (const uint16_t *)payload;
    view->a_down_t_bf16 = (const uint16_t *)(payload + a_bytes);
    view->b_shared_bf16 = (const uint16_t *)(payload + 2 * a_bytes);
    return 0;
}

int ergo_ejwf_v1_read_file(const char *path, int expected_layer,
                           int expected_expert,
                           const uint8_t expected_config_sha256[32],
                           const uint8_t expected_index_sha256[32],
                           uint8_t **out_file_data, size_t *out_file_size,
                           ergo_ejwf_view_t *view) {
    if (!path || !out_file_data || !out_file_size || !view) return -1;
    *out_file_data = NULL;
    *out_file_size = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < ERGO_EJWF_HEADER_BYTES ||
        (uintmax_t)st.st_size > SIZE_MAX) { close(fd); return -1; }
    size_t size = (size_t)st.st_size;
    uint8_t *data = malloc(size);
    if (!data) { close(fd); return -1; }
    int ok = read_exact(fd, data, size, 0);
    close(fd);
    if (!ok || ergo_ejwf_v1_validate_buffer(data, size, expected_layer,
            expected_expert, expected_config_sha256, expected_index_sha256, view) != 0) {
        free(data);
        return -1;
    }
    *out_file_data = data;
    *out_file_size = size;
    return 0;
}
