#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../ergo_stream.h"

static int parse_int(const char *text, int *out) {
    char *end = NULL;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || !end || *end || value < 0 || value > INT_MAX) return -1;
    *out = (int)value;
    return 0;
}

static void close_shards(shards *s) {
    for (int i = 0; i < s->n; i++) free(s->t[i].name);
    for (int i = 0; i < s->nfd; i++) {
        if (s->fds[i] >= 0) close(s->fds[i]);
        if (s->dfds[i] >= 0) close(s->dfds[i]);
        free(s->paths[i]);
    }
    free(s->t);
    free(s->hidx);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "usage: %s MODEL_DIR [LAYER [EXPERT_ID]]\n", argv[0]);
        return 2;
    }
    int layer = 1, expert_id = 0;
    if ((argc > 2 && parse_int(argv[2], &layer) != 0) ||
        (argc > 3 && parse_int(argv[3], &expert_id) != 0) || layer < 1 || expert_id >= 256) {
        fprintf(stderr, "invalid sparse layer or expert id\n");
        return 2;
    }

    shards S;
    st_init(&S, argv[1]);
    ergo_mxfp4_expert weights = {0};
    if (ergo_mxfp4_expert_load(&S, layer, expert_id, 256, 8192, 4096, &weights) != 0) {
        fprintf(stderr, "Ergo MXFP4 expert tensor schema/read failed for layer %d expert %d\n", layer, expert_id);
        close_shards(&S);
        return 1;
    }
    printf("Ergo sparse expert slice read OK: layer=%d expert=%d up=%zu up_scale=%zu down=%zu down_scale=%zu total=%zu bytes\n",
           layer, expert_id, weights.up_bytes, weights.up_scale_bytes,
           weights.down_bytes, weights.down_scale_bytes,
           weights.up_bytes + weights.up_scale_bytes + weights.down_bytes + weights.down_scale_bytes);
    ergo_mxfp4_expert_free(&weights);
    close_shards(&S);
    return 0;
}
