#ifndef ERGO_CATALOG_H
#define ERGO_CATALOG_H

#include <stddef.h>
#include <stdint.h>
#include "st.h"

typedef enum {
    ERGO_LAYER_DENSE = 0,
    ERGO_LAYER_MOE = 1,
} ergo_layer_type_t;

typedef enum {
    ERGO_ATTN_FULL = 0,
    ERGO_ATTN_SLIDING = 1,
} ergo_attn_type_t;

typedef struct {
    ergo_layer_type_t type;
    ergo_attn_type_t attn_type;
} ergo_layer_info_t;

typedef struct {
    shards model_shards;
    int num_hidden_layers;
    int hidden_size;
    int vocab_size;
    int num_attention_heads;
    int num_key_value_heads;
    int head_dim;
    ergo_layer_info_t layers[64];
} ergo_catalog_t;

/* Load metadata from a checkpoint directory (must contain config.json and model.safetensors.index.json). */
int ergo_catalog_load(const char *snap_dir, ergo_catalog_t *cat);

/* Free resources used by the catalog. */
void ergo_catalog_free(ergo_catalog_t *cat);

/* Find a tensor by name. */
int ergo_catalog_find_tensor(ergo_catalog_t *cat, const char *name, st_tensor *out_tensor);

#endif /* ERGO_CATALOG_H */
