#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../ergo/checkpoint_model.h"

#define TEST_HIDDEN 8192u
#define TEST_INTERMEDIATE 4096u
#define TEST_RANK 512u
#define TEST_LAYER 1
#define TEST_EXPERT 17

typedef struct {
    uint64_t bf16_pins;
    uint64_t bf16_unpins;
    uint64_t ejwf_pins;
    uint64_t ejwf_unpins;
} mock_cache_t;

static int mock_bf16_pin(void *user, const ergo_compute_weight_key_t *key,
                         size_t input_width, size_t output_width, int layout) {
    mock_cache_t *mock = user;
    assert(key && key->layer_id == TEST_LAYER && key->expert_id == TEST_EXPERT);
    assert(layout == ERGO_COMPUTE_WEIGHT_INPUT_MAJOR);
    if (key->tensor_id == ERGO_COMPUTE_TENSOR_EXPERT_UP) {
        assert(input_width == TEST_HIDDEN && output_width == TEST_INTERMEDIATE);
    } else {
        assert(key->tensor_id == ERGO_COMPUTE_TENSOR_EXPERT_DOWN);
        assert(input_width == TEST_INTERMEDIATE && output_width == TEST_HIDDEN);
    }
    mock->bf16_pins++;
    return 1;
}

static int mock_bf16_unpin(void *user, const ergo_compute_weight_key_t *key,
                           size_t input_width, size_t output_width, int layout) {
    mock_cache_t *mock = user;
    (void)key; (void)input_width; (void)output_width; (void)layout;
    mock->bf16_unpins++;
    return 0;
}

static int mock_ejwf_pin(void *user, const ergo_ejwf_header_t *header) {
    mock_cache_t *mock = user;
    assert(header && header->layer == TEST_LAYER && header->expert_id == TEST_EXPERT);
    assert(header->hidden == TEST_HIDDEN &&
           header->intermediate == TEST_INTERMEDIATE && header->rank == TEST_RANK);
    mock->ejwf_pins++;
    return 1;
}

static int mock_ejwf_unpin(void *user, const ergo_ejwf_header_t *header) {
    mock_cache_t *mock = user;
    assert(header && header->layer == TEST_LAYER && header->expert_id == TEST_EXPERT);
    mock->ejwf_unpins++;
    return 0;
}

static void put_le16(uint8_t *p, uint16_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
}

static void put_le32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

static void put_le64(uint8_t *p, uint64_t value) {
    put_le32(p, (uint32_t)value);
    put_le32(p + 4, (uint32_t)(value >> 32));
}

static void set_tensor(st_tensor *tensor, const char *name, int fd, int dtype,
                       int ndim, int64_t d0, int64_t d1, int64_t d2) {
    memset(tensor, 0, sizeof(*tensor));
    tensor->name = strdup(name);
    assert(tensor->name != NULL);
    tensor->fd = fd;
    tensor->dtype = dtype;
    tensor->ndim = ndim;
    tensor->shape[0] = d0;
    tensor->shape[1] = d1;
    tensor->shape[2] = d2;
    tensor->numel = d0 * (ndim > 1 ? d1 : 1) * (ndim > 2 ? d2 : 1);
    size_t element_bytes = dtype == 2 ? sizeof(float) : sizeof(uint16_t);
    tensor->nbytes = tensor->numel * (int64_t)element_bytes;
}

static void write_ejwf_header_file(const char *path,
                                  const uint8_t config_sha256[32],
                                  const uint8_t index_sha256[32]) {
    uint8_t bytes[ERGO_EJWF_HEADER_BYTES] = {0};
    memcpy(bytes, ERGO_EJWF_MAGIC, 4);
    put_le16(bytes + 4, ERGO_EJWF_VERSION);
    put_le16(bytes + 6, ERGO_EJWF_HEADER_BYTES);
    put_le32(bytes + 8, TEST_LAYER);
    put_le32(bytes + 12, TEST_EXPERT);
    put_le32(bytes + 16, TEST_HIDDEN);
    put_le32(bytes + 20, TEST_INTERMEDIATE);
    put_le32(bytes + 24, TEST_RANK);
    put_le32(bytes + 28, ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE);
    put_le32(bytes + 32, ERGO_EJWF_DTYPE_BF16);
    uint64_t a_bytes = (uint64_t)TEST_HIDDEN * TEST_RANK * sizeof(uint16_t);
    uint64_t b_bytes = (uint64_t)TEST_RANK * TEST_INTERMEDIATE * sizeof(uint16_t);
    put_le64(bytes + 40, a_bytes);
    put_le64(bytes + 48, a_bytes);
    put_le64(bytes + 56, b_bytes);
    memcpy(bytes + 72, config_sha256, 32);
    memcpy(bytes + 104, index_sha256, 32);

    uint64_t file_bytes = ERGO_EJWF_HEADER_BYTES + 2 * a_bytes + b_bytes;
    int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0);
    assert(ftruncate(fd, (off_t)file_bytes) == 0);
    assert(pwrite(fd, bytes, sizeof(bytes), 0) == (ssize_t)sizeof(bytes));
    assert(close(fd) == 0);
}

int main(void) {
    float lm_head_inputs[] = {
        1.00390625f,
        nextafterf(1.00390625f, INFINITY),
        -1.00390625f,
    };
    ergo_checkpoint_model_test_round_lm_head_input(
            lm_head_inputs, sizeof(lm_head_inputs) / sizeof(lm_head_inputs[0]));
    assert(lm_head_inputs[0] == 1.0f); /* exact midpoint rounds to even */
    assert(lm_head_inputs[1] == 1.0078125f);
    assert(lm_head_inputs[2] == -1.0f);

    char norm_path[128], package_root[128], overrides_path[160];
    char layer_path[192], ejwf_path[256];
    long pid = (long)getpid();
    snprintf(norm_path, sizeof(norm_path), "ergo_provider_norm_%ld.bin", pid);
    snprintf(package_root, sizeof(package_root), "ergo_provider_overlay_%ld", pid);
    snprintf(overrides_path, sizeof(overrides_path), "%s/overrides", package_root);
    snprintf(layer_path, sizeof(layer_path), "%s/layer_01", overrides_path);
    snprintf(ejwf_path, sizeof(ejwf_path), "%s/expert_017.ejwf", layer_path);

    int norm_fd = open(norm_path, O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(norm_fd >= 0);
    const off_t norm_file_bytes = (off_t)256 * TEST_HIDDEN * sizeof(float);
    assert(ftruncate(norm_fd, norm_file_bytes) == 0);
    assert(mkdir(package_root, 0700) == 0);
    assert(mkdir(overrides_path, 0700) == 0);
    assert(mkdir(layer_path, 0700) == 0);

    ergo_catalog_t catalog;
    memset(&catalog, 0, sizeof(catalog));
    catalog.model_shards.t = calloc(3, sizeof(*catalog.model_shards.t));
    assert(catalog.model_shards.t != NULL);
    catalog.model_shards.n = 3;
    set_tensor(&catalog.model_shards.t[0],
        "layers.1.feed_forward.up_proj", -1, 0, 3,
        256, TEST_HIDDEN, TEST_INTERMEDIATE);
    set_tensor(&catalog.model_shards.t[1],
        "layers.1.feed_forward.down_proj", -1, 0, 3,
        256, TEST_INTERMEDIATE, TEST_HIDDEN);
    set_tensor(&catalog.model_shards.t[2],
        "layers.1.feed_forward.expert_output_norm.scale", norm_fd, 2, 2,
        256, TEST_HIDDEN, 1);

    uint8_t config_sha256[32], index_sha256[32];
    memset(config_sha256, 0x31, sizeof(config_sha256));
    memset(index_sha256, 0x52, sizeof(index_sha256));
    ergo_checkpoint_model_t checkpoint;
    memset(&checkpoint, 0, sizeof(checkpoint));
    checkpoint.catalog = catalog;
    assert(ergo_weight_provider_init(&checkpoint.weight_provider,
        &checkpoint.catalog, ".", package_root,
        config_sha256, index_sha256) == 0);
    memcpy(checkpoint.config_sha256, config_sha256, 32);
    memcpy(checkpoint.index_sha256, index_sha256, 32);

    mock_cache_t mock = {0};
    ergo_compute_backend_t backend = {
        .user = &mock,
        .bf16_weight_cache_pin = mock_bf16_pin,
        .bf16_weight_cache_unpin = mock_bf16_unpin,
        .ejwf_factor_cache_pin = mock_ejwf_pin,
        .ejwf_factor_cache_unpin = mock_ejwf_unpin,
    };
    ergo_checkpoint_model_set_compute_backend(&checkpoint, &backend);
    ergo_moe_expert_weights_t weights;

    checkpoint.expert_source = ERGO_WEIGHT_SOURCE_BF16;
    assert(ergo_checkpoint_model_test_load_expert(&checkpoint,
        TEST_LAYER, TEST_EXPERT, &weights) == 0);
    assert(weights.up_device_cached && weights.down_device_cached);
    assert(weights.up_bf16 == NULL && weights.down_bf16 == NULL);
    assert(weights.norm_scale_f32 != NULL && weights.norm_elements == TEST_HIDDEN);
    assert(checkpoint.bf16_weight_cache_skips == 2);
    assert(checkpoint.bf16_weight_slice_reads == 0);
    assert(checkpoint.source_bytes_read == TEST_HIDDEN * sizeof(float));
    ergo_checkpoint_model_test_release_expert(&checkpoint, TEST_LAYER, &weights);
    assert(mock.bf16_pins == 2 && mock.bf16_unpins == 2);

    checkpoint.expert_source = ERGO_WEIGHT_SOURCE_EJWF;
    write_ejwf_header_file(ejwf_path, config_sha256, index_sha256);
    assert(ergo_checkpoint_model_test_load_expert(&checkpoint,
        TEST_LAYER, TEST_EXPERT, &weights) == 0);
    assert(weights.ejwf_device_cached && weights.ejwf_file_data == NULL);
    assert(weights.ejwf.a_up_bf16 == NULL &&
           weights.ejwf.a_down_t_bf16 == NULL &&
           weights.ejwf.b_shared_bf16 == NULL);
    assert(weights.norm_scale_f32 != NULL && weights.norm_elements == TEST_HIDDEN);
    assert(checkpoint.ejwf_payload_cache_skips == 1);
    assert(checkpoint.ejwf_payload_reads == 0);
    assert(checkpoint.source_bytes_read ==
        TEST_HIDDEN * sizeof(float) + ERGO_EJWF_HEADER_BYTES);
    assert(checkpoint.expert_norm_cache_misses == 1);
    assert(checkpoint.expert_norm_cache_hits == 1);
    ergo_checkpoint_model_test_release_expert(&checkpoint, TEST_LAYER, &weights);
    assert(mock.ejwf_pins == 1 && mock.ejwf_unpins == 1);

    close(norm_fd);
    free(checkpoint.expert_norm_cache[TEST_LAYER][TEST_EXPERT]);
    ergo_weight_provider_close(&checkpoint.weight_provider);
    unlink(ejwf_path);
    rmdir(layer_path);
    rmdir(overrides_path);
    rmdir(package_root);
    unlink(norm_path);
    for (size_t i = 0; i < 3; ++i) free(catalog.model_shards.t[i].name);
    free(catalog.model_shards.t);
    puts("Ergo device-cache provider skips passed for BF16 slices and EJWF payload");
    return 0;
}
