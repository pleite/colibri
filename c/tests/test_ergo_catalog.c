#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../ergo_catalog.h"

static int write_config(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fprintf(f,
        "{\"model_type\":\"ergo\",\"num_hidden_layers\":64,"
        "\"hidden_size\":8192,\"vocab_size\":262144,"
        "\"num_attention_heads\":64,\"num_key_value_heads\":8,"
        "\"head_dim\":128}\n") > 0;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int write_index(const char *path, int with_tensor) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok;
    if (with_tensor) {
        ok = fprintf(f,
            "{\"metadata\":{\"total_size\":2},"
            "\"weight_map\":{\"fixture.weight\":\"model.safetensors\"}}\n") > 0;
    } else {
        ok = fprintf(f, "{\"metadata\":{\"total_size\":0},\"weight_map\":{}}\n") > 0;
    }
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int write_safetensors(const char *path) {
    static const char header[] =
        "{\"fixture.weight\":{\"dtype\":\"BF16\",\"shape\":[1],"
        "\"data_offsets\":[0,2]}}";
    uint64_t n = sizeof(header) - 1;
    uint8_t le[8];
    for (unsigned i = 0; i < 8; ++i) le[i] = (uint8_t)(n >> (8 * i));
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint8_t payload[2] = {0x80, 0x3f};
    int ok = fwrite(le, 1, sizeof(le), f) == sizeof(le) &&
             fwrite(header, 1, (size_t)n, f) == (size_t)n &&
             fwrite(payload, 1, sizeof(payload), f) == sizeof(payload);
    return fclose(f) == 0 && ok ? 0 : -1;
}

int main(void) {
    char dir[128], config_path[256], index_path[256], shard_path[256];
    snprintf(dir, sizeof(dir), "test_metadata_dir_%ld", (long)getpid());
    if (mkdir(dir, 0700) != 0) { perror("mkdir fixture"); return 1; }
    snprintf(config_path, sizeof(config_path), "%s/config.json", dir);
    snprintf(index_path, sizeof(index_path), "%s/model.safetensors.index.json", dir);
    snprintf(shard_path, sizeof(shard_path), "%s/model.safetensors", dir);

    int rc = 1;
    if (write_config(config_path) != 0 || write_index(index_path, 0) != 0) goto cleanup;
    ergo_catalog_t cat;
    if (ergo_catalog_load(dir, &cat) == 0) {
        fprintf(stderr, "empty Safetensors catalogue was incorrectly accepted\n");
        ergo_catalog_free(&cat);
        goto cleanup;
    }

    if (write_safetensors(shard_path) != 0 || write_index(index_path, 1) != 0) goto cleanup;
    if (ergo_catalog_load(dir, &cat) != 0) {
        fprintf(stderr, "valid fixture catalog failed to load\n");
        goto cleanup;
    }
    st_tensor tensor;
    if (cat.num_hidden_layers != 64 || cat.hidden_size != 8192 ||
        cat.layers[1].type != ERGO_LAYER_MOE ||
        cat.layers[3].attn_type != ERGO_ATTN_FULL ||
        cat.layers[4].attn_type != ERGO_ATTN_SLIDING ||
        !ergo_catalog_find_tensor(&cat, "fixture.weight", &tensor) ||
        tensor.dtype != 0 || tensor.ndim != 1 || tensor.shape[0] != 1 ||
        tensor.nbytes != 2 || tensor.numel != 1) {
        fprintf(stderr, "catalog configuration or tensor metadata mismatch\n");
        ergo_catalog_free(&cat);
        goto cleanup;
    }
    ergo_catalog_free(&cat);
    rc = 0;
    puts("Ergo catalog config/header fixture passed");

cleanup:
    unlink(shard_path);
    unlink(index_path);
    unlink(config_path);
    rmdir(dir);
    return rc;
}
