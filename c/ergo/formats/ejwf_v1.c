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

uint32_t ergo_ejwf_v1_crc32(const uint8_t *data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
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
