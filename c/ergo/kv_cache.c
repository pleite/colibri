#include "kv_cache.h"
#include <stdlib.h>
#include <string.h>

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

int ergo_kv_cache_init(ergo_kv_cache_t *cache, size_t kv_heads,
                       size_t head_dim, size_t max_tokens,
                       size_t sliding_window) {
    if (!cache) return -1;
    memset(cache, 0, sizeof(*cache));
    if (kv_heads == 0 || head_dim == 0 ||
        (sliding_window == 0 && max_tokens == 0)) return -1;

    size_t capacity = sliding_window ? sliding_window : max_tokens;
    size_t row_elements, total_elements, value_bytes, position_bytes;
    if (!checked_mul(kv_heads, head_dim, &row_elements) ||
        !checked_mul(capacity, row_elements, &total_elements) ||
        !checked_mul(total_elements, sizeof(uint16_t), &value_bytes) ||
        !checked_mul(capacity, sizeof(uint64_t), &position_bytes)) return -1;

    uint64_t *positions = malloc(position_bytes);
    uint8_t *valid = malloc(capacity * sizeof(uint8_t));
    uint16_t *keys = malloc(value_bytes);
    uint16_t *values = malloc(value_bytes);
    if (!positions || !valid || !keys || !values) {
        free(positions);
        free(valid);
        free(keys);
        free(values);
        return -1;
    }
    cache->kv_heads = kv_heads;
    cache->head_dim = head_dim;
    cache->capacity = capacity;
    cache->sliding = sliding_window != 0;
    cache->positions = positions;
    cache->valid = valid;
    cache->keys_bf16 = keys;
    cache->values_bf16 = values;
    return 0;
}

void ergo_kv_cache_free(ergo_kv_cache_t *cache) {
    if (!cache) return;
    free(cache->positions);
    free(cache->valid);
    free(cache->keys_bf16);
    free(cache->values_bf16);
    memset(cache, 0, sizeof(*cache));
}

int ergo_kv_cache_append(ergo_kv_cache_t *cache, uint64_t position,
                         const uint16_t *key_bf16,
                         const uint16_t *value_bf16) {
    return ergo_kv_cache_append_masked(cache, position, key_bf16,
                                       value_bf16, 1);
}

int ergo_kv_cache_append_masked(ergo_kv_cache_t *cache, uint64_t position,
                                const uint16_t *key_bf16,
                                const uint16_t *value_bf16,
                                int is_valid) {
    if (!cache || !cache->positions || !cache->keys_bf16 ||
        !cache->valid || !cache->values_bf16 || !key_bf16 || !value_bf16 ||
        cache->capacity == 0 ||
        (is_valid != 0 && is_valid != 1) ||
        (cache->has_last_position && position <= cache->last_position)) return -1;

    size_t physical;
    if (cache->count < cache->capacity) {
        physical = (cache->start + cache->count) % cache->capacity;
        cache->count++;
    } else {
        if (!cache->sliding) return -1;
        physical = cache->start;
        cache->start = (cache->start + 1) % cache->capacity;
    }
    size_t row_elements = cache->kv_heads * cache->head_dim;
    memcpy(cache->keys_bf16 + physical * row_elements, key_bf16,
           row_elements * sizeof(uint16_t));
    memcpy(cache->values_bf16 + physical * row_elements, value_bf16,
           row_elements * sizeof(uint16_t));
    cache->positions[physical] = position;
    cache->valid[physical] = (uint8_t)is_valid;
    cache->last_position = position;
    cache->has_last_position = 1;
    return 0;
}

int ergo_kv_cache_get(const ergo_kv_cache_t *cache, size_t logical_index,
                      uint64_t *position, uint8_t *is_valid,
                      uint16_t *key_bf16,
                      uint16_t *value_bf16) {
    if (!cache || !cache->positions || !cache->valid || !cache->keys_bf16 ||
        !cache->values_bf16 || logical_index >= cache->count ||
        !key_bf16 || !value_bf16) return -1;
    size_t physical = (cache->start + logical_index) % cache->capacity;
    size_t row_elements = cache->kv_heads * cache->head_dim;
    memcpy(key_bf16, cache->keys_bf16 + physical * row_elements,
           row_elements * sizeof(uint16_t));
    memcpy(value_bf16, cache->values_bf16 + physical * row_elements,
           row_elements * sizeof(uint16_t));
    if (position) *position = cache->positions[physical];
    if (is_valid) *is_valid = cache->valid[physical];
    return 0;
}
