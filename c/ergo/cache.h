#ifndef ERGO_CACHE_H
#define ERGO_CACHE_H

#include <stddef.h>
#include <stdint.h>
#include "weight_provider.h"

typedef struct {
    void *data;
    size_t size;
    uint64_t last_access;
    ergo_weight_source_t source;
    int layer;
    int expert;
    char tensor_name[128];
} ergo_cache_entry_t;

typedef struct {
    ergo_cache_entry_t *entries;
    size_t capacity;
    size_t count;
    size_t current_usage;
    size_t max_usage;
    size_t peak_usage;
    uint64_t timer;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
} ergo_cache_t;

/* Single-owner, synchronous cache. Returned get pointers are borrowed until an
 * insertion/eviction/free; callers must not retain them across those operations. */
int ergo_cache_init(ergo_cache_t *cache, size_t max_usage);
int ergo_cache_get(ergo_cache_t *cache, int layer, int expert,
                   const char *tensor_name, ergo_weight_source_t source,
                   void **out_buf, size_t *out_size);
/* On success ownership of data transfers to cache; on failure caller retains it. */
int ergo_cache_put(ergo_cache_t *cache, int layer, int expert,
                   const char *tensor_name, ergo_weight_source_t source,
                   void *data, size_t size);
void ergo_cache_free(ergo_cache_t *cache);

#endif
