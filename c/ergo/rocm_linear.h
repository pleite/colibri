#ifndef ERGO_ROCM_LINEAR_H
#define ERGO_ROCM_LINEAR_H

#include <stddef.h>
#include <stdint.h>
#include "compute_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ergo_rocm_backend ergo_rocm_backend_t;

/* Single-owner, synchronous backend. max_cache_bytes is a hard ceiling; the
 * effective LRU budget is additionally limited to 80% of initial HIP free
 * memory, retaining a 20% free-memory reserve when possible. Scratch buffers
 * are tracked separately in stats. */
/* MXFP4 cache identity is bound to checkpoint config/index plus immutable
 * manifest/layer digests and layer/expert/dimension coordinates. */
ergo_rocm_backend_t *ergo_rocm_backend_create(
    size_t max_cache_bytes, const uint8_t config_sha256[32],
    const uint8_t index_sha256[32]);
void ergo_rocm_backend_destroy(ergo_rocm_backend_t *backend);
ergo_compute_backend_t ergo_rocm_backend_interface(ergo_rocm_backend_t *backend);
int ergo_rocm_backend_get_stats(ergo_rocm_backend_t *backend,
                                ergo_compute_backend_stats_t *out);
int ergo_rocm_device_available(void);
#ifdef ERGO_ROCM_TEST_HOOKS
int ergo_rocm_backend_test_set_reserve(ergo_rocm_backend_t *backend,
                                       size_t reserve_bytes);
int ergo_rocm_backend_test_fail_oldest_free(ergo_rocm_backend_t *backend);
size_t ergo_rocm_backend_test_unready_entries(ergo_rocm_backend_t *backend);
int ergo_rocm_backend_test_free_oldest(ergo_rocm_backend_t *backend);
int ergo_rocm_backend_test_set_entry_limit(ergo_rocm_backend_t *backend,
                                           size_t max_entries);
int ergo_rocm_backend_test_cache_hit_frequency(
    ergo_rocm_backend_t *backend, const ergo_compute_weight_key_t *key,
    size_t input_width, size_t output_width, int weight_layout,
    uint32_t *out_frequency);
int ergo_rocm_backend_test_mxfp4_peek_unchanged(
    ergo_rocm_backend_t *backend,
    const ergo_ejwf_mxfp4_header_t *header, int expected_ready);
int ergo_rocm_backend_test_launch_tiled_linear(
    const uint16_t *device_input, const uint16_t *device_weights,
    uint16_t *device_output, size_t rows, size_t input_width,
    size_t output_width, int weight_layout);
int ergo_rocm_backend_test_fail_mxfp4_moe_after_enqueue(
    ergo_rocm_backend_t *backend);
int ergo_rocm_backend_test_fail_mxfp4_moe_group_acquire_once(
    ergo_rocm_backend_t *backend);
uint64_t ergo_rocm_backend_test_mxfp4_moe_abort_calls(
    const ergo_rocm_backend_t *backend);
int ergo_rocm_backend_test_decode_mxfp4(
    ergo_rocm_backend_t *backend, const ergo_ejwf_mxfp4_view_t *view,
    uint16_t *a_up_bf16, size_t a_up_capacity,
    uint16_t *b_shared_bf16, size_t b_shared_capacity,
    uint16_t *a_down_t_bf16, size_t a_down_t_capacity);
#endif

#ifdef __cplusplus
}
#endif
#endif
