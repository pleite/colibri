#include "cache.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int key_matches(const ergo_cache_entry_t *e, int layer, int expert,
                       const char *name, ergo_weight_source_t source) {
    return e->layer == layer && e->expert == expert && e->source == source &&
           strcmp(e->tensor_name, name) == 0;
}

static void remove_entry(ergo_cache_t *cache, size_t i) {
    ergo_cache_entry_t *e = &cache->entries[i];
    cache->current_usage -= e->size;
    free(e->data);
    if (i + 1 < cache->count) {
        memmove(&cache->entries[i], &cache->entries[i + 1],
                (cache->count - i - 1) * sizeof(*cache->entries));
    }
    cache->count--;
    cache->evictions++;
}

int ergo_cache_init(ergo_cache_t *cache, size_t max_usage) {
    if (!cache || max_usage == 0) return -1;
    memset(cache, 0, sizeof(*cache));
    cache->max_usage = max_usage;
    cache->capacity = 16;
    cache->entries = calloc(cache->capacity, sizeof(*cache->entries));
    if (!cache->entries) {
        memset(cache, 0, sizeof(*cache));
        return -1;
    }
    return 0;
}

int ergo_cache_get(ergo_cache_t *cache, int layer, int expert,
                   const char *tensor_name, ergo_weight_source_t source,
                   void **out_buf, size_t *out_size) {
    if (!cache || !tensor_name || !out_buf || !out_size) return -1;
    for (size_t i = 0; i < cache->count; ++i) {
        ergo_cache_entry_t *e = &cache->entries[i];
        if (key_matches(e, layer, expert, tensor_name, source)) {
            e->last_access = ++cache->timer;
            *out_buf = e->data;
            *out_size = e->size;
            cache->hits++;
            return 0;
        }
    }
    cache->misses++;
    return 1;
}

int ergo_cache_put(ergo_cache_t *cache, int layer, int expert,
                   const char *tensor_name, ergo_weight_source_t source,
                   void *data, size_t size) {
    if (!cache || !cache->entries || !tensor_name || !data || size == 0 ||
        strlen(tensor_name) >= sizeof(cache->entries[0].tensor_name) ||
        size > cache->max_usage) return -1;

    for (size_t i = 0; i < cache->count; ++i) {
        ergo_cache_entry_t *e = &cache->entries[i];
        if (!key_matches(e, layer, expert, tensor_name, source)) continue;
        if (e->data == data && e->size == size) {
            e->last_access = ++cache->timer;
            return 0;
        }
        remove_entry(cache, i);
        break;
    }

    while (cache->current_usage > cache->max_usage - size) {
        if (cache->count == 0) return -1;
        size_t lru = 0;
        for (size_t i = 1; i < cache->count; ++i) {
            if (cache->entries[i].last_access < cache->entries[lru].last_access)
                lru = i;
        }
        remove_entry(cache, lru);
    }

    if (cache->count == cache->capacity) {
        if (cache->capacity > SIZE_MAX / 2 / sizeof(*cache->entries)) return -1;
        size_t new_capacity = cache->capacity * 2;
        ergo_cache_entry_t *new_entries = realloc(
            cache->entries, new_capacity * sizeof(*cache->entries));
        if (!new_entries) return -1;
        cache->entries = new_entries;
        cache->capacity = new_capacity;
    }

    ergo_cache_entry_t *e = &cache->entries[cache->count++];
    memset(e, 0, sizeof(*e));
    e->data = data;
    e->size = size;
    e->last_access = ++cache->timer;
    e->source = source;
    e->layer = layer;
    e->expert = expert;
    memcpy(e->tensor_name, tensor_name, strlen(tensor_name) + 1);
    cache->current_usage += size;
    if (cache->current_usage > cache->peak_usage)
        cache->peak_usage = cache->current_usage;
    return 0;
}

void ergo_cache_free(ergo_cache_t *cache) {
    if (!cache) return;
    for (size_t i = 0; i < cache->count; ++i) free(cache->entries[i].data);
    free(cache->entries);
    memset(cache, 0, sizeof(*cache));
}
