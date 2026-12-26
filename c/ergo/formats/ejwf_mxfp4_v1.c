#include "ejwf_mxfp4_v1.h"

#include "ejwf_v1.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (a != 0 && b > SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static int checked_add_size(size_t a, size_t b, size_t *out) {
    if (!out || b > SIZE_MAX - a) return 0;
    *out = a + b;
    return 1;
}

int ergo_ejwf_mxfp4_payload_sizes(uint32_t hidden, uint32_t intermediate,
                                 uint32_t rank,
                                 ergo_ejwf_mxfp4_sizes_t *out) {
    if (!out || hidden == 0 || intermediate == 0 || rank == 0 ||
        hidden % ERGO_EJWF_MXFP4_BLOCK_VALUES != 0 ||
        intermediate % ERGO_EJWF_MXFP4_BLOCK_VALUES != 0 ||
        rank % ERGO_EJWF_MXFP4_BLOCK_VALUES != 0) return -1;
    size_t hidden_rank, rank_intermediate;
    if (!checked_mul_size(hidden, rank, &hidden_rank) ||
        !checked_mul_size(rank, intermediate, &rank_intermediate)) return -1;
    out->a_up_packed_bytes = hidden_rank / 2;
    out->a_up_scale_bytes = hidden_rank / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    out->b_shared_packed_bytes = rank_intermediate / 2;
    out->b_shared_scale_bytes = rank_intermediate / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    out->a_down_t_packed_bytes = hidden_rank / 2;
    out->a_down_t_scale_bytes = hidden_rank / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    size_t total = 0;
    if (!checked_add_size(total, out->a_up_packed_bytes, &total) ||
        !checked_add_size(total, out->a_up_scale_bytes, &total) ||
        !checked_add_size(total, out->b_shared_packed_bytes, &total) ||
        !checked_add_size(total, out->b_shared_scale_bytes, &total) ||
        !checked_add_size(total, out->a_down_t_packed_bytes, &total) ||
        !checked_add_size(total, out->a_down_t_scale_bytes, &total)) return -1;
    out->total_bytes = total;
    return 0;
}

int ergo_ejwf_mxfp4_validate_header(
    const ergo_ejwf_mxfp4_header_t *header, int require_payload_crc) {
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (!header || header->version != ERGO_EJWF_MXFP4_VERSION ||
        header->dtype != ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0 ||
        header->method != ERGO_EJWF_MXFP4_METHOD_RELU2 ||
        header->layer == 0 || header->layer >= ERGO_EJWF_MXFP4_LAYERS ||
        header->expert_id >= ERGO_EJWF_MXFP4_EXPERTS ||
        ergo_ejwf_mxfp4_payload_sizes(header->hidden, header->intermediate,
                                      header->rank, &sizes) != 0 ||
        header->payload_bytes != sizes.total_bytes ||
        (require_payload_crc && !header->payload_crc_valid)) return -1;
    return 0;
}

uint32_t ergo_ejwf_mxfp4_crc32(const uint8_t *data, size_t size) {
    return data && size ? ergo_ejwf_v1_crc32(data, size) : 0;
}

static int validate_scale_bytes(const uint8_t *scale, size_t size) {
    if (!scale || size == 0) return -1;
    for (size_t i = 0; i < size; ++i)
        if (scale[i] == UINT8_MAX) return -1;
    return 0;
}

static int validate_view_impl(const ergo_ejwf_mxfp4_view_t *view,
                              uint32_t computed_payload_crc32,
                              int crc_already_computed) {
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (!view || ergo_ejwf_mxfp4_validate_header(&view->header, 1) != 0 ||
        !view->packed_data ||
        ergo_ejwf_mxfp4_payload_sizes(view->header.hidden,
            view->header.intermediate, view->header.rank, &sizes) != 0 ||
        view->packed_bytes != sizes.total_bytes) return -1;

    if (!crc_already_computed)
        computed_payload_crc32 =
            ergo_ejwf_mxfp4_crc32(view->packed_data, view->packed_bytes);
    if (view->header.payload_crc32 != computed_payload_crc32) return -1;

    const uint8_t *p = view->packed_data;
    p += sizes.a_up_packed_bytes;
    if (validate_scale_bytes(p, sizes.a_up_scale_bytes) != 0) return -1;
    p += sizes.a_up_scale_bytes + sizes.b_shared_packed_bytes;
    if (validate_scale_bytes(p, sizes.b_shared_scale_bytes) != 0) return -1;
    p += sizes.b_shared_scale_bytes + sizes.a_down_t_packed_bytes;
    return validate_scale_bytes(p, sizes.a_down_t_scale_bytes);
}

int ergo_ejwf_mxfp4_validate_view_crc_checked(
    const ergo_ejwf_mxfp4_view_t *view, uint32_t computed_payload_crc32) {
    return validate_view_impl(view, computed_payload_crc32, 1);
}

int ergo_ejwf_mxfp4_validate_view(const ergo_ejwf_mxfp4_view_t *view) {
    return validate_view_impl(view, 0, 0);
}

static uint16_t f32_to_bf16(float value) {
    union { uint32_t u; float f; } cvt;
    cvt.f = value;
    cvt.u += 0x7fffu + ((cvt.u >> 16) & 1u);
    return (uint16_t)(cvt.u >> 16);
}

static float e2m1_value(uint8_t code) {
    static const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                       2.0f, 3.0f, 4.0f, 6.0f};
    float value = magnitude[code & 7u];
    return (code & 8u) ? -value : value;
}

static int decode_matrix(const uint8_t *packed, const uint8_t *scales,
                         size_t rows, size_t columns, int transpose,
                         uint16_t *output) {
    if (!packed || !scales || !output || rows == 0 || columns == 0 ||
        columns % ERGO_EJWF_MXFP4_BLOCK_VALUES != 0 || (columns & 1u) != 0)
        return -1;
    size_t packed_row_bytes = columns / 2;
    size_t scale_row_bytes = columns / ERGO_EJWF_MXFP4_BLOCK_VALUES;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            size_t packed_index = row * packed_row_bytes + column / 2;
            unsigned shift = (unsigned)(column & 1u) * 4u;
            uint8_t code = (uint8_t)((packed[packed_index] >> shift) & 0x0fu);
            uint8_t scale_byte = scales[row * scale_row_bytes +
                                         column / ERGO_EJWF_MXFP4_BLOCK_VALUES];
            if (scale_byte == UINT8_MAX) return -1;
            float scale = ldexpf(1.0f, (int)scale_byte - 127);
            float value = e2m1_value(code) * scale;
            if (!isfinite(value)) return -1;
            size_t output_index = transpose
                ? column * rows + row : row * columns + column;
            output[output_index] = f32_to_bf16(value);
        }
    }
    return 0;
}

int ergo_ejwf_mxfp4_decode_reference(
    const ergo_ejwf_mxfp4_view_t *view,
    uint16_t *a_up_bf16, uint16_t *b_shared_bf16,
    uint16_t *a_down_t_bf16) {
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (!a_up_bf16 || !b_shared_bf16 || !a_down_t_bf16 ||
        ergo_ejwf_mxfp4_validate_view(view) != 0 ||
        ergo_ejwf_mxfp4_payload_sizes(view->header.hidden,
            view->header.intermediate, view->header.rank, &sizes) != 0) return -1;
    const uint8_t *p = view->packed_data;
    const uint8_t *a_up = p;
    p += sizes.a_up_packed_bytes;
    const uint8_t *a_up_scale = p;
    p += sizes.a_up_scale_bytes;
    const uint8_t *b_shared = p;
    p += sizes.b_shared_packed_bytes;
    const uint8_t *b_shared_scale = p;
    p += sizes.b_shared_scale_bytes;
    const uint8_t *a_down_t = p;
    p += sizes.a_down_t_packed_bytes;
    const uint8_t *a_down_t_scale = p;

    return decode_matrix(a_up, a_up_scale, view->header.hidden,
                view->header.rank, 0, a_up_bf16) == 0 &&
           decode_matrix(b_shared, b_shared_scale, view->header.rank,
                view->header.intermediate, 0, b_shared_bf16) == 0 &&
           decode_matrix(a_down_t, a_down_t_scale, view->header.rank,
                view->header.hidden, 1, a_down_t_bf16) == 0 ? 0 : -1;
}
