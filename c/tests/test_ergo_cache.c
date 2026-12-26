#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../ergo/cache.h"

static void *blob(size_t n, unsigned char value) {
    unsigned char *p = malloc(n);
    assert(p != NULL);
    memset(p, value, n);
    return p;
}

int main(void) {
    ergo_cache_t c;
    assert(ergo_cache_init(&c, 10) == 0);

    void *a = blob(4, 0x11), *b = blob(4, 0x22), *d = blob(4, 0x33);
    assert(ergo_cache_put(&c, 1, 1, "up", ERGO_WEIGHT_SOURCE_BF16, a, 4) == 0);
    assert(ergo_cache_put(&c, 1, 2, "up", ERGO_WEIGHT_SOURCE_BF16, b, 4) == 0);

    void *got = NULL;
    size_t got_size = 0;
    assert(ergo_cache_get(&c, 1, 1, "up", ERGO_WEIGHT_SOURCE_BF16,
                          &got, &got_size) == 0);
    assert(got == a && got_size == 4 && ((unsigned char *)got)[0] == 0x11);

    /* Touch A, then insertion must evict B (the least-recently-used entry). */
    assert(ergo_cache_put(&c, 1, 3, "up", ERGO_WEIGHT_SOURCE_BF16, d, 4) == 0);
    assert(c.current_usage == 8 && c.current_usage <= c.max_usage);
    assert(c.evictions == 1);
    assert(ergo_cache_get(&c, 1, 1, "up", ERGO_WEIGHT_SOURCE_BF16,
                          &got, &got_size) == 0 && got == a);
    assert(ergo_cache_get(&c, 1, 2, "up", ERGO_WEIGHT_SOURCE_BF16,
                          &got, &got_size) == 1);

    /* Oversize insert is rejected and leaves ownership with the caller. */
    void *too_big = blob(11, 0x44);
    assert(ergo_cache_put(&c, 1, 4, "up", ERGO_WEIGHT_SOURCE_BF16,
                          too_big, 11) == -1);
    free(too_big);
    assert(c.current_usage <= c.max_usage);

    /* Cache key includes source, expert, layer, and tensor name. */
    assert(ergo_cache_get(&c, 1, 1, "up", ERGO_WEIGHT_SOURCE_EJWF,
                          &got, &got_size) == 1);
    assert(c.hits == 2 && c.misses == 2);
    assert(c.peak_usage == 8);

    ergo_cache_free(&c);
    assert(c.entries == NULL && c.count == 0 && c.current_usage == 0);
    return 0;
}
