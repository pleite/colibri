#ifndef ERGO_MODEL_CPU_H
#define ERGO_MODEL_CPU_H

#include <stddef.h>
#include <stdint.h>
#include "attention_cpu.h"
#include "dense_cpu.h"
#include "layer_cpu.h"
#include "kv_cache.h"
#include "moe_cpu.h"

#define ERGO_MODEL_CPU_MAX_LAYERS 64
#define ERGO_MODEL_CPU_MAX_ROWS 64

typedef struct {
    size_t layers;
    size_t hidden;
    size_t vocab_size;
    size_t query_heads;
    size_t kv_heads;
    size_t head_dim;
    size_t max_context;
    size_t chunk_rows;
    size_t sliding_window[ERGO_MODEL_CPU_MAX_LAYERS]; /* 0 = full attention */
} ergo_model_cpu_config_t;

typedef struct {
    ergo_attention_shape_t attention_shape;
    ergo_attention_weights_t attention_weights;
    ergo_decoder_mlp_type_t mlp_type;
    ergo_dense_ffn_shape_t dense_shape;
    ergo_dense_ffn_weights_t dense_weights;
    ergo_moe_shape_t moe_shape;
    ergo_moe_layer_weights_t moe_layer;
    ergo_moe_load_expert_fn load_expert;
    ergo_moe_release_expert_fn release_expert;
    void *provider_user;
} ergo_model_cpu_layer_t;

typedef int (*ergo_model_cpu_embed_fn)(void *user, uint32_t token_id,
                                      float *hidden_f32, size_t hidden_size);
typedef int (*ergo_model_cpu_load_layer_fn)(void *user, int layer_id,
                                            ergo_model_cpu_layer_t *layer);
typedef void (*ergo_model_cpu_release_layer_fn)(void *user, int layer_id,
                                                ergo_model_cpu_layer_t *layer);
/* Compute final-norm/logit handling for a contiguous position range. expected_next_ids
 * may be null or contain -1 where no teacher-forced target is supplied. Return
 * one greedy token ID per row; stream full logits/metrics inside the callback. */
typedef int (*ergo_model_cpu_logits_fn)(void *user, uint64_t first_position,
                                        const float *hidden_f32,
                                        size_t rows, size_t hidden_size,
                                        const int64_t *expected_next_ids,
                                        uint32_t *greedy_token_ids);

/* Called once for every emitted greedy token, including EOS; token_index is
 * zero-based. Return CONTINUE to proceed, CANCEL to stop after this token, or
 * any other nonzero value to report an error. */
typedef int (*ergo_model_cpu_token_fn)(void *user, uint32_t token_id,
                                       size_t token_index);

enum {
    ERGO_MODEL_CPU_STREAM_CONTINUE = 0,
    ERGO_MODEL_CPU_STREAM_CANCEL = 1
};

typedef struct {
    ergo_model_cpu_embed_fn embed_token;
    ergo_model_cpu_load_layer_fn load_layer;
    ergo_model_cpu_release_layer_fn release_layer;
    ergo_model_cpu_logits_fn logits;
} ergo_model_cpu_callbacks_t;

typedef enum {
    ERGO_MODEL_CPU_UNINITIALIZED = 0,
    ERGO_MODEL_CPU_FRESH = 1,
    ERGO_MODEL_CPU_READY = 2,
    ERGO_MODEL_CPU_FAILED = 3
} ergo_model_cpu_state_t;

typedef int (*ergo_model_cpu_layer_trace_fn)(void *trace_user, size_t layer_id,
                                             const uint64_t *positions,
                                             const float *hidden_f32,
                                             size_t rows, size_t hidden_size,
                                             const ergo_moe_trace_t *moe_trace);

typedef struct {
    ergo_model_cpu_config_t config;
    ergo_model_cpu_callbacks_t callbacks;
    const ergo_compute_backend_t *compute_backend;
    void *user;
    ergo_model_cpu_layer_trace_fn layer_trace;
    void *layer_trace_user;
    ergo_kv_cache_t kv[ERGO_MODEL_CPU_MAX_LAYERS];
    uint64_t next_position;
    ergo_model_cpu_state_t state;
} ergo_model_cpu_t;

int ergo_model_cpu_init(ergo_model_cpu_t *model,
                        const ergo_model_cpu_config_t *config,
                        const ergo_model_cpu_callbacks_t *callbacks,
                        void *user);
/* Non-owning compute backend. Set only while fresh; session reset keeps this
 * pointer so prefill and subsequent decode stages can reuse backend caches. */
void ergo_model_cpu_set_compute_backend(ergo_model_cpu_t *model,
                                        const ergo_compute_backend_t *backend);
void ergo_model_cpu_reset(ergo_model_cpu_t *model);
void ergo_model_cpu_free(ergo_model_cpu_t *model);
void ergo_model_cpu_set_layer_trace(ergo_model_cpu_t *model,
                                    ergo_model_cpu_layer_trace_fn trace,
                                    void *trace_user);

/* Prefill a fresh session. Emits one final output callback per input position;
 * the input array may be longer than chunk_rows and is streamed layerwise. */
int ergo_model_cpu_prefill(ergo_model_cpu_t *model,
                           const uint32_t *input_ids, size_t input_count,
                           const int64_t *expected_next_ids,
                           uint32_t *last_greedy_token_id);

/* Append one teacher-forced token to a ready session. */
int ergo_model_cpu_decode_one(ergo_model_cpu_t *model, uint32_t token_id,
                              int64_t expected_next_id,
                              uint32_t *greedy_token_id);

/* Prefill prompt, then process every continuation token with teacher forcing.
 * expected next IDs are aligned to the position whose logits predict them. */
int ergo_model_cpu_teacher_forced(ergo_model_cpu_t *model,
                                  const uint32_t *prompt_ids, size_t prompt_count,
                                  const uint32_t *continuation_ids,
                                  size_t continuation_count);

/* Greedy generation calls on_token as each ID is emitted, including EOS.
 * output_count includes the token delivered to a callback requesting CANCEL.
 * That request stops after the token and returns STREAM_CANCEL; model state
 * remains READY and resettable. EOS is never fed back into KV. Returns 0 when
 * generation finishes normally and -1 on error. */
int ergo_model_cpu_greedy_stream(ergo_model_cpu_t *model,
                                 const uint32_t *prompt_ids, size_t prompt_count,
                                 size_t max_new_tokens,
                                 const uint32_t *eos_token_ids, size_t eos_count,
                                 ergo_model_cpu_token_fn on_token,
                                 void *callback_user, size_t *output_count);

/* Diagnostic variant: same argmax choices and stop behavior, while scoring
 * expected_next_id at each position. Pass -1 to disable target scoring. */
int ergo_model_cpu_greedy_stream_with_target_logit(
                                 ergo_model_cpu_t *model,
                                 const uint32_t *prompt_ids, size_t prompt_count,
                                 size_t max_new_tokens,
                                 const uint32_t *eos_token_ids, size_t eos_count,
                                 int64_t expected_next_id,
                                 ergo_model_cpu_token_fn on_token,
                                 void *callback_user, size_t *output_count);

/* Greedy generation returns generated IDs, including any configured EOS ID;
 * an EOS is never fed back into KV. output_capacity must cover max_new_tokens. */
int ergo_model_cpu_greedy(ergo_model_cpu_t *model,
                          const uint32_t *prompt_ids, size_t prompt_count,
                          size_t max_new_tokens,
                          const uint32_t *eos_token_ids, size_t eos_count,
                          uint32_t *output_ids, size_t output_capacity,
                          size_t *output_count);

#endif
