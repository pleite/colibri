#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "../ergo/sha256.h"

int main(void) {
    static const char expected[] =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    uint8_t digest[32];
    char hex[65];
    ergo_sha256_ctx ctx;
    ergo_sha256_init(&ctx);
    ergo_sha256_update(&ctx, "abc", 3);
    ergo_sha256_final(&ctx, digest);
    ergo_sha256_hex(digest, hex);
    assert(strcmp(hex, expected) == 0);

    char path[96];
    snprintf(path, sizeof(path), "ergo_sha256_fixture_%ld", (long)getpid());
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite("abc", 1, 3, f) == 3);
    assert(fclose(f) == 0);
    assert(ergo_sha256_file(path, digest) == 0);
    ergo_sha256_hex(digest, hex);
    assert(strcmp(hex, expected) == 0);
    assert(unlink(path) == 0);
    puts("Ergo SHA-256 known-vector/file tests passed");
    return 0;
}
