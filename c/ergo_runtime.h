#ifndef ERGO_RUNTIME_H
#define ERGO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include "ergo_catalog.h"
#include "ergo/weight_provider.h"
#include "ergo/cache.h"
#include "ergo_math.h"

typedef struct {
    ergo_math_metrics_t pre_norm;
    ergo_math_metrics_t post_expert_norm;
    size_t cache_limit_bytes;
    size_t cache_current_bytes;
    size_t cache_peak_bytes;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t cache_evictions;
    size_t source_bytes_read;
} ergo_runtime_compare_report_t;

typedef struct {
    const ergo_catalog_t *catalog;
    ergo_weight_provider_t weight_provider;
    ergo_cache_t cache;
    size_t source_bytes_read;
    int initialized;
} ergo_runtime_t;

int ergo_runtime_init(ergo_runtime_t *ctx, const ergo_catalog_t *catalog,
                      const char *bf16_snap_dir, const char *ejwf_package_path,
                      const uint8_t config_sha256[32],
                      const uint8_t index_sha256[32],
                      size_t cache_limit_bytes);

/* Compare one routed expert MLP operator on explicit expert-boundary inputs.
 * This is not a full decoder layer/model forward. Inputs are [rows, hidden]. */
int ergo_runtime_compare_layer(ergo_runtime_t *ctx, int layer, int expert_id,
                               const float *inputs, size_t rows,
                               ergo_runtime_compare_report_t *report);

/* Compare independent layer inputs supplied by caller; does not synthesize
 * upstream hidden states and is not an end-to-end range forward. */
int ergo_runtime_compare_range(ergo_runtime_t *ctx, int start_layer, int end_layer,
                               int expert_id, const float *const *layer_inputs,
                               const size_t *layer_rows,
                               ergo_runtime_compare_report_t *reports);
void ergo_runtime_free(ergo_runtime_t *ctx);

#endif
