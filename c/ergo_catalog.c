#define _POSIX_C_SOURCE 200809L
#include "ergo_catalog.h"
#include "json.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void jval_free_recursive(jval *v) {
    if (!v) return;
    if (v->t == J_STR) {
        free(v->str);
    } else if (v->t == J_ARR || v->t == J_OBJ) {
        for (int i = 0; i < v->len; ++i) {
            jval_free_recursive(v->kids[i]);
            if (v->t == J_OBJ) free(v->keys[i]);
        }
        free(v->kids);
        if (v->t == J_OBJ) free(v->keys);
    }
    free(v);
}

static int json_integer(jval *root, const char *name, int expected, int *out) {
    jval *v = json_get(root, name);
    if (!v || v->t != J_NUM || !isfinite(v->num) || v->num != (double)expected)
        return 0;
    if (out) *out = expected;
    return 1;
}

static void free_shards(shards *s) {
    if (!s) return;
    for (int i = 0; i < s->n; ++i) free(s->t[i].name);
    for (int i = 0; i < s->nfd; ++i) {
        if (s->fds[i] >= 0) close(s->fds[i]);
        if (s->dfds[i] >= 0 && s->dfds[i] != s->fds[i]) close(s->dfds[i]);
        free(s->paths[i]);
    }
    free(s->hidx);
    free(s->t);
    memset(s, 0, sizeof(*s));
}

int ergo_catalog_load(const char *snap_dir, ergo_catalog_t *cat) {
    if (!snap_dir || !cat) return -1;
    memset(cat, 0, sizeof(*cat));

    char config_path[4096];
    int n = snprintf(config_path, sizeof(config_path), "%s/config.json", snap_dir);
    if (n < 0 || (size_t)n >= sizeof(config_path)) return -1;
    FILE *f = fopen(config_path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long file_size = ftell(f);
    if (file_size <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    char *buf = malloc((size_t)file_size + 1);
    if (!buf) { fclose(f); return -1; }
    size_t read_size = fread(buf, 1, (size_t)file_size, f);
    fclose(f);
    if (read_size != (size_t)file_size) { free(buf); return -1; }
    buf[file_size] = '\0';

    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    free(buf);
    if (!root || root->t != J_OBJ) {
        jval_free_recursive(root);
        free(arena);
        return -1;
    }

    jval *model_type = json_get(root, "model_type");
    int valid = model_type && model_type->t == J_STR &&
                model_type->str && strcmp(model_type->str, "ergo") == 0 &&
                json_integer(root, "num_hidden_layers", 64, &cat->num_hidden_layers) &&
                json_integer(root, "hidden_size", 8192, &cat->hidden_size) &&
                json_integer(root, "vocab_size", 262144, &cat->vocab_size) &&
                json_integer(root, "num_attention_heads", 64, &cat->num_attention_heads) &&
                json_integer(root, "num_key_value_heads", 8, &cat->num_key_value_heads) &&
                json_integer(root, "head_dim", 128, &cat->head_dim);
    jval_free_recursive(root);
    free(arena);
    if (!valid) {
        memset(cat, 0, sizeof(*cat));
        return -1;
    }

    st_init(&cat->model_shards, snap_dir);
    if (cat->model_shards.n <= 0 || cat->model_shards.nfd <= 0 ||
        !cat->model_shards.t || !cat->model_shards.hidx) {
        free_shards(&cat->model_shards);
        memset(cat, 0, sizeof(*cat));
        return -1;
    }
    for (int i = 0; i < cat->num_hidden_layers; ++i) {
        cat->layers[i].type = (i == 0) ? ERGO_LAYER_DENSE : ERGO_LAYER_MOE;
        cat->layers[i].attn_type = (i % 4 == 3) ? ERGO_ATTN_FULL : ERGO_ATTN_SLIDING;
    }
    return 0;
}

void ergo_catalog_free(ergo_catalog_t *cat) {
    if (!cat) return;
    free_shards(&cat->model_shards);
    memset(cat, 0, sizeof(*cat));
}

int ergo_catalog_find_tensor(ergo_catalog_t *cat, const char *name, st_tensor *out_tensor) {
    if (!cat || !name || !out_tensor || !cat->model_shards.t) return 0;
    st_tensor *t = st_find(&cat->model_shards, name);
    if (!t) return 0;
    *out_tensor = *t;
    return 1;
}
