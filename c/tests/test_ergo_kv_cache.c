#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/kv_cache.h"

int main(void) {
    ergo_kv_cache_t sliding;
    assert(ergo_kv_cache_init(&sliding, 2, 2, 0, 2) == 0);
    uint16_t k0[4] = {1, 2, 3, 4}, v0[4] = {11, 12, 13, 14};
    uint16_t k1[4] = {5, 6, 7, 8}, v1[4] = {15, 16, 17, 18};
    uint16_t k2[4] = {9, 10, 11, 12}, v2[4] = {19, 20, 21, 22};
    assert(ergo_kv_cache_append(&sliding, 10, k0, v0) == 0);
    assert(ergo_kv_cache_append(&sliding, 11, k1, v1) == 0);
    assert(ergo_kv_cache_append(&sliding, 12, k2, v2) == 0);
    assert(sliding.count == 2 && sliding.capacity == 2);
    uint16_t got_k[4], got_v[4];
    uint64_t position = 0;
    uint8_t is_valid = 0;
    assert(ergo_kv_cache_get(&sliding, 0, &position, &is_valid, got_k, got_v) == 0);
    assert(position == 11 && is_valid == 1 && memcmp(got_k, k1, sizeof(k1)) == 0 &&
           memcmp(got_v, v1, sizeof(v1)) == 0);
    assert(ergo_kv_cache_get(&sliding, 1, &position, &is_valid, got_k, got_v) == 0);
    assert(position == 12 && is_valid == 1 && memcmp(got_k, k2, sizeof(k2)) == 0 &&
           memcmp(got_v, v2, sizeof(v2)) == 0);
    assert(ergo_kv_cache_append(&sliding, 12, k0, v0) != 0);
    assert(sliding.count == 2);
    ergo_kv_cache_free(&sliding);

    ergo_kv_cache_t full;
    assert(ergo_kv_cache_init(&full, 1, 2, 3, 0) == 0);
    assert(ergo_kv_cache_append(&full, 0, k0, v0) == 0);
    assert(ergo_kv_cache_append(&full, 1, k1, v1) == 0);
    assert(ergo_kv_cache_append(&full, 2, k2, v2) == 0);
    assert(full.count == 3 && full.capacity == 3);
    assert(ergo_kv_cache_append(&full, 3, k0, v0) != 0);
    assert(full.count == 3);
    ergo_kv_cache_free(&full);

    assert(ergo_kv_cache_init(&sliding, 1, 2, 0, 3) == 0);
    assert(ergo_kv_cache_append_masked(&sliding, 0, k0, v0, 0) == 0);
    assert(ergo_kv_cache_get(&sliding, 0, &position, &is_valid, got_k, got_v) == 0);
    assert(position == 0 && is_valid == 0);
    assert(ergo_kv_cache_append_masked(&sliding, 1, k1, v1, 2) != 0);
    ergo_kv_cache_free(&sliding);

    assert(ergo_kv_cache_init(&full, 0, 2, 3, 0) != 0);
    assert(ergo_kv_cache_init(&full, 1, 0, 3, 0) != 0);
    assert(ergo_kv_cache_init(&full, 1, 2, 0, 0) != 0);
    puts("Ergo KV cache ring/global fixtures passed");
    return 0;
}
