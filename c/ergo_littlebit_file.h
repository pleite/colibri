#ifndef ERGO_LITTLEBIT_FILE_H
#define ERGO_LITTLEBIT_FILE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ergo_littlebit.h"

/*
 * Reader for ergo-littlebit-colibri-v1 (.elbb), a simple little-endian binary
 * export for Colibri. It is intentionally separate from the legacy NPZ v1
 * candidate bundle and from the user's unidentified original quantizer.
 *
 * 56-byte header:
 *   0..3   "ELBB"
 *   4..5   version=1 (u16 LE)       6..7   header_size=56 (u16 LE)
 *   8..11  input_width (u32 LE)     12..15 output_width (u32 LE)
 *   16..19 rank (u32 LE)           20..23 flags=0 (u32 LE)
 *   24..31 U payload bytes (u64 LE) 32..39 V payload bytes (u64 LE)
 *   40..47 scale payload bytes (u64 LE)
 *   48..51 CRC-32/ISO-HDLC of payload bytes (u32 LE)
 *   52..55 reserved=0
 * Payload, no gaps: U_bits, V_bits, scale_out FP16LE[input],
 * scale_rank FP16LE[rank], scale_in FP16LE[output].
 * U rows are [input,ceil(rank/8)]; V rows [rank,ceil(output/8)]; bit 0=+1,
 * bit 1=-1, least-significant-bit first. Unused high pad bits must be zero.
 *
 * The loader checks dimensions, exact payload sizes, pad bits, CRC, finite
 * scales, and EOF before publishing any loaded buffers. Scales are converted
 * to float32 for ergo_littlebit_matmul().
 */
#define ERGO_LITTLEBIT_FILE_HEADER_BYTES 56u
#define ERGO_LITTLEBIT_FILE_VERSION 1u
#define ERGO_LITTLEBIT_FILE_MAGIC "ELBB"

typedef struct {
    int input_width;
    int output_width;
    int rank;
    uint8_t *u_bits;
    size_t u_bytes;
    uint8_t *v_bits;
    size_t v_bytes;
    float *scale_out;
    float *scale_rank;
    float *scale_in;
} ergo_littlebit_file;

static inline uint16_t ergo_littlebit_read_le16(const uint8_t *p) {
    return (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8);
}

static inline uint32_t ergo_littlebit_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t ergo_littlebit_read_le64(const uint8_t *p) {
    return (uint64_t)ergo_littlebit_read_le32(p) |
           ((uint64_t)ergo_littlebit_read_le32(p + 4) << 32);
}

static inline uint32_t ergo_littlebit_crc32_update(uint32_t crc, const uint8_t *data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return crc;
}

static inline float ergo_littlebit_fp16_to_float(uint16_t h) {
    const int sign = (h >> 15) ? -1 : 1;
    const unsigned exponent = (h >> 10) & 0x1fu;
    const unsigned fraction = h & 0x03ffu;
    if (exponent == 0u)
        return sign * ldexpf((float)fraction, -24);
    if (exponent == 31u)
        return fraction ? NAN : (sign < 0 ? -INFINITY : INFINITY);
    return sign * ldexpf(1.0f + (float)fraction / 1024.0f, (int)exponent - 15);
}

static inline void ergo_littlebit_file_free(ergo_littlebit_file *value) {
    if (!value) return;
    free(value->u_bits);
    free(value->v_bits);
    free(value->scale_out);
    free(value->scale_rank);
    free(value->scale_in);
    memset(value, 0, sizeof(*value));
}

static inline int ergo_littlebit_file_load(const char *path, ergo_littlebit_file *out) {
    if (!path || !out) return 0;
    memset(out, 0, sizeof(*out));
    FILE *stream = fopen(path, "rb");
    if (!stream) return 0;

    uint8_t header[ERGO_LITTLEBIT_FILE_HEADER_BYTES];
    int ok = fread(header, 1, sizeof(header), stream) == sizeof(header);
    if (!ok || memcmp(header, ERGO_LITTLEBIT_FILE_MAGIC, 4) != 0 ||
        ergo_littlebit_read_le16(header + 4) != ERGO_LITTLEBIT_FILE_VERSION ||
        ergo_littlebit_read_le16(header + 6) != ERGO_LITTLEBIT_FILE_HEADER_BYTES ||
        ergo_littlebit_read_le32(header + 20) != 0u ||
        ergo_littlebit_read_le32(header + 52) != 0u) {
        fclose(stream);
        return 0;
    }

    const uint32_t input = ergo_littlebit_read_le32(header + 8);
    const uint32_t output = ergo_littlebit_read_le32(header + 12);
    const uint32_t rank = ergo_littlebit_read_le32(header + 16);
    const uint64_t u_bytes_file = ergo_littlebit_read_le64(header + 24);
    const uint64_t v_bytes_file = ergo_littlebit_read_le64(header + 32);
    const uint64_t scales_bytes_file = ergo_littlebit_read_le64(header + 40);
    const uint32_t expected_crc = ergo_littlebit_read_le32(header + 48);
    if (!input || !output || !rank || input > INT32_MAX || output > INT32_MAX || rank > INT32_MAX) {
        fclose(stream);
        return 0;
    }

    const size_t in = (size_t)input, out_width = (size_t)output, r = (size_t)rank;
    const size_t u_stride = (r + 7u) / 8u;
    const size_t v_stride = (out_width + 7u) / 8u;
    size_t u_bytes, v_bytes, scale_count, scales_bytes;
    size_t scale_out_allocation, scale_rank_allocation, scale_in_allocation;
    if (!ergo_littlebit_size_mul(in, u_stride, &u_bytes) ||
        !ergo_littlebit_size_mul(r, v_stride, &v_bytes) ||
        !ergo_littlebit_size_mul(in, sizeof(float), &scale_out_allocation) ||
        !ergo_littlebit_size_mul(r, sizeof(float), &scale_rank_allocation) ||
        !ergo_littlebit_size_mul(out_width, sizeof(float), &scale_in_allocation) ||
        in > SIZE_MAX - r || in + r > SIZE_MAX - out_width) {
        fclose(stream);
        return 0;
    }
    scale_count = in + r + out_width;
    if (!ergo_littlebit_size_mul(scale_count, sizeof(uint16_t), &scales_bytes) ||
        u_bytes_file != (uint64_t)u_bytes || v_bytes_file != (uint64_t)v_bytes ||
        scales_bytes_file != (uint64_t)scales_bytes) {
        fclose(stream);
        return 0;
    }

    uint8_t *u = (uint8_t *)malloc(u_bytes);
    uint8_t *v = (uint8_t *)malloc(v_bytes);
    uint8_t *scale_raw = (uint8_t *)malloc(scales_bytes);
    float *scale_out = (float *)malloc(scale_out_allocation);
    float *scale_rank = (float *)malloc(scale_rank_allocation);
    float *scale_in = (float *)malloc(scale_in_allocation);
    if (!u || !v || !scale_raw || !scale_out || !scale_rank || !scale_in) {
        free(u); free(v); free(scale_raw); free(scale_out); free(scale_rank); free(scale_in);
        fclose(stream);
        return 0;
    }

    ok = fread(u, 1, u_bytes, stream) == u_bytes &&
         fread(v, 1, v_bytes, stream) == v_bytes &&
         fread(scale_raw, 1, scales_bytes, stream) == scales_bytes;
    const int trailing = fgetc(stream);
    if (!ok || trailing != EOF || ferror(stream)) {
        free(u); free(v); free(scale_raw); free(scale_out); free(scale_rank); free(scale_in);
        fclose(stream);
        return 0;
    }
    fclose(stream);

    uint32_t crc = 0xffffffffu;
    crc = ergo_littlebit_crc32_update(crc, u, u_bytes);
    crc = ergo_littlebit_crc32_update(crc, v, v_bytes);
    crc = ergo_littlebit_crc32_update(crc, scale_raw, scales_bytes);
    crc ^= 0xffffffffu;
    if (crc != expected_crc) {
        free(u); free(v); free(scale_raw); free(scale_out); free(scale_rank); free(scale_in);
        return 0;
    }

    int finite = 1;
    size_t offset = 0;
    for (size_t i = 0; i < in; ++i, offset += 2) {
        scale_out[i] = ergo_littlebit_fp16_to_float(ergo_littlebit_read_le16(scale_raw + offset));
        finite = finite && isfinite(scale_out[i]);
    }
    for (size_t i = 0; i < r; ++i, offset += 2) {
        scale_rank[i] = ergo_littlebit_fp16_to_float(ergo_littlebit_read_le16(scale_raw + offset));
        finite = finite && isfinite(scale_rank[i]);
    }
    for (size_t i = 0; i < out_width; ++i, offset += 2) {
        scale_in[i] = ergo_littlebit_fp16_to_float(ergo_littlebit_read_le16(scale_raw + offset));
        finite = finite && isfinite(scale_in[i]);
    }
    free(scale_raw);
    if (!finite) {
        free(u); free(v); free(scale_out); free(scale_rank); free(scale_in);
        return 0;
    }

    const unsigned u_pad = (unsigned)(r & 7u);
    if (u_pad) {
        const uint8_t mask = (uint8_t)~((1u << u_pad) - 1u);
        for (size_t row = 0; row < in; ++row)
            if (u[row * u_stride + u_stride - 1] & mask) {
                free(u); free(v); free(scale_out); free(scale_rank); free(scale_in);
                return 0;
            }
    }
    const unsigned v_pad = (unsigned)(out_width & 7u);
    if (v_pad) {
        const uint8_t mask = (uint8_t)~((1u << v_pad) - 1u);
        for (size_t row = 0; row < r; ++row)
            if (v[row * v_stride + v_stride - 1] & mask) {
                free(u); free(v); free(scale_out); free(scale_rank); free(scale_in);
                return 0;
            }
    }

    out->input_width = (int)input;
    out->output_width = (int)output;
    out->rank = (int)rank;
    out->u_bits = u; out->u_bytes = u_bytes;
    out->v_bits = v; out->v_bytes = v_bytes;
    out->scale_out = scale_out;
    out->scale_rank = scale_rank;
    out->scale_in = scale_in;
    return 1;
}

#endif
