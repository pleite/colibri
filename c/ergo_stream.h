#ifndef ERGO_STREAM_H
#define ERGO_STREAM_H

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "st.h"

typedef struct {
    uint8_t *up;
    size_t up_bytes;
    uint8_t *up_scale;
    size_t up_scale_bytes;
    uint8_t *down;
    size_t down_bytes;
    uint8_t *down_scale;
    size_t down_scale_bytes;
} ergo_mxfp4_expert;

static void ergo_mxfp4_expert_free(ergo_mxfp4_expert *w) {
    if (!w) return;
    free(w->up);
    free(w->up_scale);
    free(w->down);
    free(w->down_scale);
    memset(w, 0, sizeof(*w));
}

static int ergo_check_mxfp4_tensor(shards *S, const char *name, int64_t experts,
                                   int64_t d1, int64_t d2) {
    st_tensor *t = st_find(S, name);
    return t && t->dtype == 3 && t->ndim == 3 &&
           t->shape[0] == experts && t->shape[1] == d1 && t->shape[2] == d2 &&
           t->numel == experts * d1 * d2 && t->nbytes == t->numel;
}

/* Load only one Ergo routed expert's packed MXFP4 matrices and U8 block scales.
 * Checkpoint layout: up [E, inter, hidden/2], up scales [E, inter, hidden/32],
 * down [E, hidden, inter/2], down scales [E, hidden, inter/32].
 * `out` must be zero-initialized or previously freed. */
static int ergo_mxfp4_expert_load(shards *S, int layer, int expert_id,
                                  int num_experts, int hidden_size,
                                  int moe_intermediate_size,
                                  ergo_mxfp4_expert *out) {
    if (!S || !out || layer <= 0 || expert_id < 0 || expert_id >= num_experts ||
        num_experts <= 0 || hidden_size <= 0 || moe_intermediate_size <= 0 ||
        hidden_size % 32 || moe_intermediate_size % 32) return -1;
    memset(out, 0, sizeof(*out));

    char up_name[128], up_scale_name[144], down_name[128], down_scale_name[144];
    snprintf(up_name, sizeof(up_name), "layers.%d.feed_forward.up_proj", layer);
    snprintf(up_scale_name, sizeof(up_scale_name), "layers.%d.feed_forward.up_proj_scale", layer);
    snprintf(down_name, sizeof(down_name), "layers.%d.feed_forward.down_proj", layer);
    snprintf(down_scale_name, sizeof(down_scale_name), "layers.%d.feed_forward.down_proj_scale", layer);

    if (!ergo_check_mxfp4_tensor(S, up_name, num_experts,
                                 moe_intermediate_size, hidden_size / 2) ||
        !ergo_check_mxfp4_tensor(S, up_scale_name, num_experts,
                                 moe_intermediate_size, hidden_size / 32) ||
        !ergo_check_mxfp4_tensor(S, down_name, num_experts,
                                 hidden_size, moe_intermediate_size / 2) ||
        !ergo_check_mxfp4_tensor(S, down_scale_name, num_experts,
                                 hidden_size, moe_intermediate_size / 32)) return -1;

    st_tensor *tup = st_find(S, up_name);
    st_tensor *tups = st_find(S, up_scale_name);
    st_tensor *tdn = st_find(S, down_name);
    st_tensor *tdns = st_find(S, down_scale_name);
    out->up_bytes = (size_t)(tup->numel / num_experts);
    out->up_scale_bytes = (size_t)(tups->numel / num_experts);
    out->down_bytes = (size_t)(tdn->numel / num_experts);
    out->down_scale_bytes = (size_t)(tdns->numel / num_experts);
    out->up = malloc(out->up_bytes);
    out->up_scale = malloc(out->up_scale_bytes);
    out->down = malloc(out->down_bytes);
    out->down_scale = malloc(out->down_scale_bytes);
    if (!out->up || !out->up_scale || !out->down || !out->down_scale) goto fail;

    size_t got = 0;
    if (st_read_axis0_slice_raw(S, up_name, expert_id, num_experts,
                                out->up, out->up_bytes, &got, 0) != 0 || got != out->up_bytes) goto fail;
    if (st_read_axis0_slice_raw(S, up_scale_name, expert_id, num_experts,
                                out->up_scale, out->up_scale_bytes, &got, 0) != 0 || got != out->up_scale_bytes) goto fail;
    if (st_read_axis0_slice_raw(S, down_name, expert_id, num_experts,
                                out->down, out->down_bytes, &got, 0) != 0 || got != out->down_bytes) goto fail;
    if (st_read_axis0_slice_raw(S, down_scale_name, expert_id, num_experts,
                                out->down_scale, out->down_scale_bytes, &got, 0) != 0 || got != out->down_scale_bytes) goto fail;
    return 0;

fail:
    ergo_mxfp4_expert_free(out);
    return -1;
}

#endif
