#define _POSIX_C_SOURCE 200809L
#include "../ergo/formats/ejwf_mxfp4_v1.h"
#include "../st.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const float E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static uint16_t f32_to_bf16(float value) {
    union { uint32_t u; float f; } cvt;
    cvt.f = value;
    cvt.u += 0x7fffu + ((cvt.u >> 16) & 1u);
    return (uint16_t)(cvt.u >> 16);
}

static void set_nibble(uint8_t *packed, size_t index, uint8_t code) {
    size_t byte_index = index / 2;
    unsigned shift = (unsigned)(index & 1u) * 4u;
    packed[byte_index] = (uint8_t)((packed[byte_index] & ~(0x0fu << shift)) |
                                   ((code & 0x0fu) << shift));
}

static uint8_t get_nibble(const uint8_t *packed, size_t index) {
    return (uint8_t)((packed[index / 2] >> ((index & 1u) * 4u)) & 0x0fu);
}

static uint32_t crc32_bitwise_reference(const uint8_t *data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^
                (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return crc ^ 0xffffffffu;
}

static void test_sizes_and_validation(void) {
    ergo_ejwf_mxfp4_sizes_t sizes;
    assert(ergo_ejwf_mxfp4_payload_sizes(32, 64, 32, &sizes) == 0);
    assert(sizes.a_up_packed_bytes == 512);
    assert(sizes.a_up_scale_bytes == 32);
    assert(sizes.b_shared_packed_bytes == 1024);
    assert(sizes.b_shared_scale_bytes == 64);
    assert(sizes.a_down_t_packed_bytes == 512);
    assert(sizes.a_down_t_scale_bytes == 32);
    assert(sizes.total_bytes == 2176);
    assert(ergo_ejwf_mxfp4_payload_sizes(31, 64, 32, &sizes) != 0);
    assert(ergo_ejwf_mxfp4_payload_sizes(32, 64, 0, &sizes) != 0);
    assert(ergo_ejwf_mxfp4_payload_sizes(UINT32_MAX, 64, 32, &sizes) != 0);

    ergo_ejwf_mxfp4_header_t header = {
        .version = ERGO_EJWF_MXFP4_VERSION,
        .dtype = ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0,
        .method = ERGO_EJWF_MXFP4_METHOD_RELU2,
        .layer = 1,
        .expert_id = 0,
        .hidden = 32,
        .intermediate = 64,
        .rank = 32,
        .payload_bytes = 2176,
        .payload_crc_valid = 1,
    };
    assert(ergo_ejwf_mxfp4_validate_header(&header, 1) == 0);
    header.layer = 64;
    assert(ergo_ejwf_mxfp4_validate_header(&header, 1) != 0);
    header.layer = 1;
    header.rank = 31;
    assert(ergo_ejwf_mxfp4_validate_header(&header, 1) != 0);
}

static void test_decode_and_crc(void) {
    const uint8_t crc_vector[] = "123456789";
    assert(ergo_ejwf_mxfp4_crc32(crc_vector, sizeof(crc_vector) - 1) ==
           0xcbf43926u);
    const uint32_t hidden = 32, intermediate = 64, rank = 32;
    ergo_ejwf_mxfp4_sizes_t sizes;
    assert(ergo_ejwf_mxfp4_payload_sizes(hidden, intermediate, rank, &sizes) == 0);
    uint8_t *payload = calloc(sizes.total_bytes, 1);
    uint16_t *a_up = calloc((size_t)hidden * rank, sizeof(*a_up));
    uint16_t *b_shared = calloc((size_t)rank * intermediate, sizeof(*b_shared));
    uint16_t *a_down_t = calloc((size_t)hidden * rank, sizeof(*a_down_t));
    assert(payload && a_up && b_shared && a_down_t);

    size_t off = 0;
    uint8_t *up = payload + off; off += sizes.a_up_packed_bytes;
    uint8_t *up_scale = payload + off; off += sizes.a_up_scale_bytes;
    uint8_t *shared = payload + off; off += sizes.b_shared_packed_bytes;
    uint8_t *shared_scale = payload + off; off += sizes.b_shared_scale_bytes;
    uint8_t *down = payload + off; off += sizes.a_down_t_packed_bytes;
    uint8_t *down_scale = payload + off; off += sizes.a_down_t_scale_bytes;
    assert(off == sizes.total_bytes);

    for (size_t i = 0; i < (size_t)hidden * rank; ++i) {
        set_nibble(up, i, (uint8_t)(i % 16));
        set_nibble(down, i, (uint8_t)((i + 8) % 16));
    }
    for (size_t i = 0; i < (size_t)rank * intermediate; ++i)
        set_nibble(shared, i, (uint8_t)((i + 3) % 16));
    memset(up_scale, 127, sizes.a_up_scale_bytes);
    memset(shared_scale, 127, sizes.b_shared_scale_bytes);
    memset(down_scale, 127, sizes.a_down_t_scale_bytes);
    up_scale[0] = 128; /* First 32-value block is doubled. */
    assert(ergo_ejwf_mxfp4_crc32(payload, sizes.total_bytes) ==
           crc32_bitwise_reference(payload, sizes.total_bytes));

    ergo_ejwf_mxfp4_view_t view = {0};
    view.header.version = ERGO_EJWF_MXFP4_VERSION;
    view.header.dtype = ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0;
    view.header.method = ERGO_EJWF_MXFP4_METHOD_RELU2;
    view.header.layer = 1;
    view.header.expert_id = 0;
    view.header.hidden = hidden;
    view.header.intermediate = intermediate;
    view.header.rank = rank;
    view.header.payload_bytes = sizes.total_bytes;
    view.header.payload_crc32 = ergo_ejwf_mxfp4_crc32(payload, sizes.total_bytes);
    view.header.payload_crc_valid = 1;
    view.packed_data = payload;
    view.packed_bytes = sizes.total_bytes;
    ergo_ejwf_mxfp4_view_t immutable_view = view;
    immutable_view.header.payload_crc32 = 0;
    immutable_view.header.payload_crc_valid = 0;
    assert(ergo_ejwf_mxfp4_validate_view_structure(&immutable_view) == 0);
    assert(ergo_ejwf_mxfp4_validate_view(&immutable_view) != 0);
    assert(ergo_ejwf_mxfp4_validate_view(&view) == 0);
    assert(ergo_ejwf_mxfp4_decode_reference(&view, a_up, b_shared, a_down_t) == 0);

    for (size_t h = 0; h < hidden; ++h) {
        for (size_t r = 0; r < rank; ++r) {
            size_t i = h * rank + r;
            uint8_t code = get_nibble(up, i);
            float scale = ldexpf(1.0f, (int)up_scale[h * (rank / 32) + r / 32] - 127);
            assert(a_up[i] == f32_to_bf16(E2M1[code] * scale));

            size_t packed_i = r * hidden + h;
            uint8_t down_code = get_nibble(down, packed_i);
            float down_factor = E2M1[down_code] *
                ldexpf(1.0f, (int)down_scale[r * (hidden / 32) + h / 32] - 127);
            assert(a_down_t[i] == f32_to_bf16(down_factor));
        }
    }
    assert(a_up[0] == f32_to_bf16(0.0f));
    assert(a_up[1] == f32_to_bf16(1.0f)); /* code 1 at scale 2^1 */
    assert(a_up[2] == f32_to_bf16(2.0f)); /* code 2 at scale 2^1 */
    assert(b_shared[0] == f32_to_bf16(E2M1[3]));

    payload[0] ^= 1u;
    assert(ergo_ejwf_mxfp4_validate_view(&view) != 0);
    free(payload);
    free(a_up);
    free(b_shared);
    free(a_down_t);
}

static void test_safetensors_single_file_slice(void) {
    char path[] = "tests/.ejwf_mxfp4_reader_XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const char json[] = "{\"A\":{\"dtype\":\"U8\",\"shape\":[2,4,2],\"data_offsets\":[0,16]},\"__metadata__\":{\"format\":\"test\"}}";
    size_t json_size = strlen(json);
    size_t header_size = (json_size + 7u) & ~(size_t)7u;
    char header[256];
    assert(header_size < sizeof(header));
    memset(header, ' ', header_size);
    memcpy(header, json, json_size);
    uint64_t header_size_le = (uint64_t)header_size;
    uint8_t data[16];
    for (size_t i = 0; i < sizeof(data); ++i) data[i] = (uint8_t)(i + 20);
    const void *parts[] = {&header_size_le, header, data};
    const size_t lengths[] = {sizeof(header_size_le), header_size, sizeof(data)};
    for (size_t part = 0; part < 3; ++part) {
        const uint8_t *bytes = (const uint8_t *)parts[part];
        size_t done = 0;
        while (done < lengths[part]) {
            ssize_t wrote = write(fd, bytes + done, lengths[part] - done);
            assert(wrote > 0);
            done += (size_t)wrote;
        }
    }
    assert(close(fd) == 0);

    shards file = {0};
    assert(st_init_file(&file, path) == 0);
    st_tensor *tensor = st_find(&file, "A");
    assert(tensor && tensor->dtype == 3 && tensor->ndim == 3);
    assert(tensor->shape[0] == 2 && tensor->shape[1] == 4 &&
           tensor->shape[2] == 2 && tensor->nbytes == 16);
    uint8_t slice[8] = {0};
    size_t slice_bytes = 0;
    assert(st_read_axis0_slice_raw(&file, "A", 1, 2, slice,
            sizeof(slice), &slice_bytes, 0) == 0);
    assert(slice_bytes == sizeof(slice));
    assert(memcmp(slice, data + sizeof(slice), sizeof(slice)) == 0);
    assert(st_read_axis0_slice_raw(&file, "A", 2, 2, slice,
            sizeof(slice), &slice_bytes, 0) != 0);
    st_destroy_file(&file);
    assert(unlink(path) == 0);
}

int main(void) {
    test_sizes_and_validation();
    test_decode_and_crc();
    test_safetensors_single_file_slice();
    puts("EJWF-MXFP4 format and Safetensors fixtures passed");
    return 0;
}
