#ifndef ERGO_KV_CACHE_H
#define ERGO_KV_CACHE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t kv_heads;
    size_t head_dim;
    size_t capacity;
    size_t count;
    size_t start;
    int sliding;
    int has_last_position;
    uint64_t last_position;
    uint64_t *positions;
    uint8_t *valid;
    uint16_t *keys_bf16;   /* [capacity, kv_heads, head_dim], ring order */
    uint16_t *values_bf16; /* [capacity, kv_heads, head_dim], ring order */
} ergo_kv_cache_t;

/* sliding_window > 0 selects a ring limited to that window; otherwise
 * max_tokens is a hard global-attention capacity. */
int ergo_kv_cache_init(ergo_kv_cache_t *cache, size_t kv_heads,
                       size_t head_dim, size_t max_tokens,
                       size_t sliding_window);
void ergo_kv_cache_free(ergo_kv_cache_t *cache);

/* Append BF16 K/V for one absolute position. Positions must increase. A full
 * sliding cache evicts its oldest token; a full global cache rejects append. */
int ergo_kv_cache_append(ergo_kv_cache_t *cache, uint64_t position,
                         const uint16_t *key_bf16,
                         const uint16_t *value_bf16);
int ergo_kv_cache_append_masked(ergo_kv_cache_t *cache, uint64_t position,
                                const uint16_t *key_bf16,
                                const uint16_t *value_bf16,
                                int is_valid);

/* Copy a logical chronological entry into caller buffers. position and
 * is_valid are optional. */
int ergo_kv_cache_get(const ergo_kv_cache_t *cache, size_t logical_index,
                      uint64_t *position, uint8_t *is_valid,
                      uint16_t *key_bf16,
                      uint16_t *value_bf16);

#endif
