#define _GNU_SOURCE
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../ergo_stream.h"

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int write_all(FILE *fp, const void *buf, size_t n) {
    return fwrite(buf, 1, n, fp) == n ? 0 : -1;
}

static void free_shards(shards *s) {
    for (int i = 0; i < s->n; i++) free(s->t[i].name);
    for (int i = 0; i < s->nfd; i++) {
        if (s->fds[i] >= 0) close(s->fds[i]);
        if (s->dfds[i] >= 0) close(s->dfds[i]);
        free(s->paths[i]);
    }
    free(s->t);
    free(s->hidx);
}

static int make_fixture(char *dir, size_t dir_cap, uint8_t *payload[4], size_t bytes[4]) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = ".";
    if (snprintf(dir, dir_cap, "%s/colibri-ergo-stream-XXXXXX", tmp) >= (int)dir_cap) return -1;
    if (!mkdtemp(dir)) return -1;

    const char *names[4] = {
        "layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.up_proj_scale",
        "layers.1.feed_forward.down_proj",
        "layers.1.feed_forward.down_proj_scale",
    };
    const int shapes[4][3] = {
        {2, 32, 32}, {2, 32, 2}, {2, 64, 16}, {2, 64, 1},
    };
    for (int t = 0; t < 4; t++) {
        bytes[t] = (size_t)shapes[t][0] * (size_t)shapes[t][1] * (size_t)shapes[t][2];
        payload[t] = malloc(bytes[t]);
        if (!payload[t]) return -1;
        for (size_t i = 0; i < bytes[t]; i++) payload[t][i] = (uint8_t)(t * 53 + i % 251);
    }

    char header[2048];
    size_t offsets[4], end = 0;
    for (int t = 0; t < 4; t++) { offsets[t] = end; end += bytes[t]; }
    int n = snprintf(header, sizeof(header),
        "{\"%s\":{\"dtype\":\"U8\",\"shape\":[2,32,32],\"data_offsets\":[%zu,%zu]},"
        "\"%s\":{\"dtype\":\"U8\",\"shape\":[2,32,2],\"data_offsets\":[%zu,%zu]},"
        "\"%s\":{\"dtype\":\"U8\",\"shape\":[2,64,16],\"data_offsets\":[%zu,%zu]},"
        "\"%s\":{\"dtype\":\"U8\",\"shape\":[2,64,1],\"data_offsets\":[%zu,%zu]}}",
        names[0], offsets[0], offsets[0] + bytes[0],
        names[1], offsets[1], offsets[1] + bytes[1],
        names[2], offsets[2], offsets[2] + bytes[2],
        names[3], offsets[3], offsets[3] + bytes[3]);
    if (n <= 0 || (size_t)n >= sizeof(header)) return -1;
    size_t header_len = (size_t)n;
    while (header_len % 8) header[header_len++] = ' ';

    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/model-00001-of-00001.safetensors", dir) >= (int)sizeof(path)) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t safetensors_header_len = (uint64_t)header_len;
    int ok = write_all(fp, &safetensors_header_len, sizeof(safetensors_header_len)) == 0 &&
             write_all(fp, header, header_len) == 0;
    for (int t = 0; ok && t < 4; t++) ok = write_all(fp, payload[t], bytes[t]) == 0;
    if (fclose(fp) != 0) ok = 0;
    return ok ? 0 : -1;
}

int main(void) {
    char dir[PATH_MAX];
    uint8_t *payload[4] = {0};
    size_t bytes[4] = {0};
    CHECK(make_fixture(dir, sizeof(dir), payload, bytes) == 0);

    shards s;
    st_init(&s, dir);
    ergo_mxfp4_expert w = {0};
    CHECK(ergo_mxfp4_expert_load(&s, 1, 1, 2, 64, 32, &w) == 0);
    CHECK(w.up_bytes == bytes[0] / 2);
    CHECK(w.up_scale_bytes == bytes[1] / 2);
    CHECK(w.down_bytes == bytes[2] / 2);
    CHECK(w.down_scale_bytes == bytes[3] / 2);
    CHECK(memcmp(w.up, payload[0] + bytes[0] / 2, w.up_bytes) == 0);
    CHECK(memcmp(w.up_scale, payload[1] + bytes[1] / 2, w.up_scale_bytes) == 0);
    CHECK(memcmp(w.down, payload[2] + bytes[2] / 2, w.down_bytes) == 0);
    CHECK(memcmp(w.down_scale, payload[3] + bytes[3] / 2, w.down_scale_bytes) == 0);
    ergo_mxfp4_expert_free(&w);
    CHECK(ergo_mxfp4_expert_load(&s, 1, 2, 2, 64, 32, &w) != 0);
    CHECK(ergo_mxfp4_expert_load(&s, 0, 0, 2, 64, 32, &w) != 0);
    CHECK(ergo_mxfp4_expert_load(&s, 1, 0, 2, 128, 32, &w) != 0);

    free_shards(&s);
    for (int t = 0; t < 4; t++) free(payload[t]);
    char path[PATH_MAX];
    const char *files[] = {"model-00001-of-00001.safetensors"};
    size_t dir_len = strlen(dir), file_len = strlen(files[0]);
    CHECK(dir_len + 1 + file_len < sizeof(path));
    memcpy(path, dir, dir_len);
    path[dir_len] = '/';
    memcpy(path + dir_len + 1, files[0], file_len + 1);
    CHECK(unlink(path) == 0);
    CHECK(rmdir(dir) == 0);
    puts("Ergo MXFP4 expert streaming fixture: ok");
    return 0;
}
