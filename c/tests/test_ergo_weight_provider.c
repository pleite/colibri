#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../ergo/weight_provider.h"

int main(void) {
    ergo_catalog_t catalog;
    memset(&catalog, 0, sizeof(catalog));
    uint8_t config_hash[32], index_hash[32];
    memset(config_hash, 0x11, sizeof(config_hash));
    memset(index_hash, 0x22, sizeof(index_hash));

    char package_root[128];
    char bf16_path[160];
    snprintf(package_root, sizeof(package_root), "missing-overlay-%ld", (long)getpid());
    snprintf(bf16_path, sizeof(bf16_path), "bf16-slice-advice-%ld.bin", (long)getpid());
    int bf16_fd = open(bf16_path, O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(bf16_fd >= 0);
    const off_t bf16_file_bytes = 16 + 256 * 2 * 3 * (off_t)sizeof(uint16_t);
    assert(ftruncate(bf16_fd, bf16_file_bytes) == 0);
    ergo_weight_provider_t provider;
    assert(ergo_weight_provider_init(&provider, &catalog, "read-only-base",
            package_root, config_hash, index_hash) == 0);
    assert(provider.has_identity == 1);
    assert(memcmp(provider.config_sha256, config_hash, 32) == 0);
    assert(memcmp(provider.index_sha256, index_hash, 32) == 0);

    catalog.model_shards.t = calloc(1, sizeof(*catalog.model_shards.t));
    assert(catalog.model_shards.t != NULL);
    catalog.model_shards.n = 1;
    catalog.model_shards.t[0].name = strdup("layers.1.feed_forward.up_proj");
    assert(catalog.model_shards.t[0].name != NULL);
    catalog.model_shards.t[0].fd = bf16_fd;
    catalog.model_shards.t[0].off = 16; /* metadata lookup must not read the file */
    catalog.model_shards.t[0].dtype = 0;
    catalog.model_shards.t[0].ndim = 3;
    catalog.model_shards.t[0].shape[0] = 256;
    catalog.model_shards.t[0].shape[1] = 2;
    catalog.model_shards.t[0].shape[2] = 3;
    catalog.model_shards.t[0].numel = 256 * 2 * 3;
    catalog.model_shards.t[0].nbytes = 256 * 2 * 3 * (int64_t)sizeof(uint16_t);
    st_tensor slice_meta;
    size_t slice_bytes = 0;
    assert(ergo_weight_provider_get_bf16_slice_meta(&provider, 1, 42,
            "layers.1.feed_forward.up_proj", &slice_meta, &slice_bytes) == 0);
    assert(slice_bytes == 2 * 3 * sizeof(uint16_t));
    assert(slice_meta.dtype == 0 && slice_meta.ndim == 3 &&
           slice_meta.shape[0] == 1 && slice_meta.shape[1] == 2 &&
           slice_meta.shape[2] == 3 && slice_meta.fd == bf16_fd);
    size_t advised_bytes = 0;
    assert(ergo_weight_provider_advise_bf16_slice(&provider, 1, 42,
            "layers.1.feed_forward.up_proj", &advised_bytes) == 0);
    assert(advised_bytes == slice_bytes);

    char path[512];
    assert(ergo_weight_provider_ejwf_path(&provider, 1, 42,
                                           path, sizeof(path)) == 0);
    char expected[512];
    snprintf(expected, sizeof(expected),
             "%s/overrides/layer_01/expert_042.ejwf", package_root);
    assert(strcmp(path, expected) == 0);

    ergo_weight_error_t error;
    assert(ergo_weight_provider_resolve_required(&provider, 1, 42,
            ERGO_WEIGHT_SOURCE_BF16, &error) == ERGO_WEIGHT_SOURCE_BF16);
    assert(error.source == ERGO_WEIGHT_SOURCE_BF16);
    assert(ergo_weight_provider_resolve_required(&provider, 1, 42,
            ERGO_WEIGHT_SOURCE_EJWF, &error) == ERGO_WEIGHT_ERROR);
    assert(ergo_weight_provider_resolve(&provider, 1, 42, &error) ==
           ERGO_WEIGHT_SOURCE_BF16);
    assert(error.source == ERGO_WEIGHT_SOURCE_BF16);
    assert(error.reason && strstr(error.reason, "no overlay override"));
    assert(ergo_weight_provider_resolve(&provider, 0, 42, &error) ==
           ERGO_WEIGHT_ERROR);
    assert(ergo_weight_provider_ejwf_path(&provider, 64, 0,
                                           path, sizeof(path)) == -1);

    free(catalog.model_shards.t[0].name);
    free(catalog.model_shards.t);
    close(bf16_fd);
    unlink(bf16_path);
    puts("Ergo weight-provider path/identity/metadata/advice fixture passed");
    return 0;
}
