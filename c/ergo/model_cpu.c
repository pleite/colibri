#define _POSIX_C_SOURCE 200809L
#include "model_cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int verbose_progress_enabled(void) {
    const char *value = getenv("ERGO_VERBOSE_PROGRESS");
    return value && value[0] && strcmp(value, "0") != 0;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static int valid_expected(const ergo_model_cpu_t *model, int64_t token_id) {
    return token_id == -1 ||
           (token_id >= 0 && (uint64_t)token_id < model->config.vocab_size);
}

static int valid_token(const ergo_model_cpu_t *model, uint32_t token_id) {
    return (size_t)token_id < model->config.vocab_size;
}

static int token_is_eos(uint32_t token_id, const uint32_t *eos_token_ids,
                        size_t eos_count) {
    for (size_t i = 0; i < eos_count; ++i)
        if (token_id == eos_token_ids[i]) return 1;
    return 0;
}

static void free_caches(ergo_model_cpu_t *model) {
    if (!model) return;
    for (size_t layer = 0; layer < ERGO_MODEL_CPU_MAX_LAYERS; ++layer)
        ergo_kv_cache_free(&model->kv[layer]);
}

static int init_caches(ergo_model_cpu_t *model) {
    for (size_t layer = 0; layer < model->config.layers; ++layer) {
        if (ergo_kv_cache_init(&model->kv[layer], model->config.kv_heads,
                model->config.head_dim, model->config.max_context,
                model->config.sliding_window[layer]) != 0) {
            free_caches(model);
            return -1;
        }
    }
    return 0;
}

int ergo_model_cpu_init(ergo_model_cpu_t *model,
                        const ergo_model_cpu_config_t *config,
                        const ergo_model_cpu_callbacks_t *callbacks,
                        void *user) {
    if (!model) return -1;
    memset(model, 0, sizeof(*model));
    if (!config || !callbacks || !callbacks->embed_token ||
        !callbacks->load_layer || !callbacks->release_layer || !callbacks->logits ||
        config->layers == 0 || config->layers > ERGO_MODEL_CPU_MAX_LAYERS ||
        config->hidden == 0 || config->vocab_size == 0 ||
        config->query_heads == 0 || config->kv_heads == 0 ||
        config->head_dim == 0 || config->max_context == 0 ||
        config->chunk_rows == 0 || config->chunk_rows > ERGO_MODEL_CPU_MAX_ROWS ||
        config->query_heads % config->kv_heads != 0 ||
        config->query_heads > SIZE_MAX / config->head_dim ||
        config->query_heads * config->head_dim != config->hidden) return -1;

    model->config = *config;
    model->callbacks = *callbacks;
    model->user = user;
    if (init_caches(model) != 0) {
        memset(model, 0, sizeof(*model));
        return -1;
    }
    model->state = ERGO_MODEL_CPU_FRESH;
    return 0;
}

void ergo_model_cpu_set_compute_backend(ergo_model_cpu_t *model,
                                        const ergo_compute_backend_t *backend) {
    if (!model || model->state != ERGO_MODEL_CPU_FRESH) return;
    model->compute_backend = backend;
}

void ergo_model_cpu_reset(ergo_model_cpu_t *model) {
    if (!model || model->state == ERGO_MODEL_CPU_UNINITIALIZED) return;
    free_caches(model);
    model->next_position = 0;
    if (init_caches(model) != 0) {
        model->state = ERGO_MODEL_CPU_FAILED;
        return;
    }
    model->state = ERGO_MODEL_CPU_FRESH;
}

void ergo_model_cpu_free(ergo_model_cpu_t *model) {
    if (!model) return;
    free_caches(model);
    memset(model, 0, sizeof(*model));
}

void ergo_model_cpu_set_layer_trace(ergo_model_cpu_t *model,
                                    ergo_model_cpu_layer_trace_fn trace,
                                    void *trace_user) {
    if (!model || model->state == ERGO_MODEL_CPU_UNINITIALIZED) return;
    model->layer_trace = trace;
    model->layer_trace_user = trace_user;
}

static int validate_layer(const ergo_model_cpu_t *model, size_t layer_id,
                          const ergo_model_cpu_layer_t *layer) {
    if (!model || !layer || layer_id >= model->config.layers ||
        layer->attention_shape.hidden != model->config.hidden ||
        layer->attention_shape.query_heads != model->config.query_heads ||
        layer->attention_shape.kv_heads != model->config.kv_heads ||
        layer->attention_shape.head_dim != model->config.head_dim ||
        layer->attention_shape.sliding_window != model->config.sliding_window[layer_id])
        return 0;
    if ((layer_id == 0 && layer->mlp_type != ERGO_DECODER_MLP_DENSE) ||
        (layer_id != 0 && layer->mlp_type != ERGO_DECODER_MLP_MOE)) return 0;
    return 1;
}

static int forward_layer_rows(ergo_model_cpu_t *model, size_t layer_id,
                              const float *input, size_t rows,
                              uint64_t first_position, float *output) {
    ergo_model_cpu_layer_t layer;
    memset(&layer, 0, sizeof(layer));
    uint64_t layer_load_start = monotonic_ns();
    int load_result = model->callbacks.load_layer(model->user, (int)layer_id, &layer);
    uint64_t layer_load_end = monotonic_ns();
    if (verbose_progress_enabled() &&
        (rows > 1 || (first_position % 16u) == 0)) {
        uint64_t elapsed_ns = layer_load_end >= layer_load_start
            ? layer_load_end - layer_load_start : 0;
        fprintf(stderr,
                "[ergo-provider] layer=%zu first_position=%llu rows=%zu load_ms=%.3f status=%s\n",
                layer_id, (unsigned long long)first_position, rows,
                (double)elapsed_ns / 1e6,
                load_result == 0 ? "ok" : "failed");
        fflush(stderr);
    }
    if (load_result != 0) return -1;

    int result = -1;
    if (!validate_layer(model, layer_id, &layer)) goto cleanup;

    size_t offset = 0;
    while (offset < rows) {
        size_t chunk = rows - offset;
        if (chunk > model->config.chunk_rows) chunk = model->config.chunk_rows;
        uint64_t positions[ERGO_MODEL_CPU_MAX_ROWS];
        for (size_t i = 0; i < chunk; ++i) {
            if (first_position > UINT64_MAX - offset - i) goto cleanup;
            positions[i] = first_position + offset + i;
        }
        size_t elements;
        if (!checked_mul(chunk, model->config.hidden, &elements)) goto cleanup;
        uint32_t *trace_ids = NULL;
        float *trace_weights = NULL;
        float *trace_pre_ffn_residual = NULL;
        ergo_moe_trace_t moe_trace = {0};
        ergo_moe_trace_t *moe_trace_ptr = NULL;
        if (model->layer_trace && layer.mlp_type == ERGO_DECODER_MLP_MOE) {
            size_t route_count, ids_bytes, weights_bytes, pre_ffn_bytes;
            if (!checked_mul(chunk, layer.moe_shape.top_k, &route_count) ||
                !checked_mul(route_count, sizeof(uint32_t), &ids_bytes) ||
                !checked_mul(route_count, sizeof(float), &weights_bytes) ||
                !checked_mul(elements, sizeof(float), &pre_ffn_bytes)) goto cleanup;
            trace_ids = malloc(ids_bytes);
            trace_weights = malloc(weights_bytes);
            trace_pre_ffn_residual = malloc(pre_ffn_bytes);
            if (!trace_ids || !trace_weights || !trace_pre_ffn_residual) {
                free(trace_ids); free(trace_weights); free(trace_pre_ffn_residual);
                goto cleanup;
            }
            moe_trace = (ergo_moe_trace_t){
                .expert_ids = trace_ids, .expert_ids_capacity = route_count,
                .route_weights_f32 = trace_weights,
                .route_weights_capacity = route_count,
                .pre_ffn_residual_f32 = trace_pre_ffn_residual,
                .pre_ffn_residual_capacity = elements,
            };
            moe_trace_ptr = &moe_trace;
        }

        const ergo_dense_ffn_shape_t *dense_shape =
            layer.mlp_type == ERGO_DECODER_MLP_DENSE ? &layer.dense_shape : NULL;
        const ergo_dense_ffn_weights_t *dense_weights =
            layer.mlp_type == ERGO_DECODER_MLP_DENSE ? &layer.dense_weights : NULL;
        const ergo_moe_shape_t *moe_shape =
            layer.mlp_type == ERGO_DECODER_MLP_MOE ? &layer.moe_shape : NULL;
        const ergo_moe_layer_weights_t *moe_layer =
            layer.mlp_type == ERGO_DECODER_MLP_MOE ? &layer.moe_layer : NULL;
        result = ergo_decoder_layer_forward_with_backend(
            &layer.attention_shape, &layer.attention_weights, layer.mlp_type,
            (int)layer_id, dense_shape, dense_weights, moe_shape, moe_layer,
            input + offset * model->config.hidden,
            positions, positions, NULL, chunk, &model->kv[layer_id],
            layer.load_expert, layer.release_expert, layer.provider_user,
            output + offset * model->config.hidden, elements, moe_trace_ptr,
            model->compute_backend);
        if (result != 0) {
            free(trace_ids); free(trace_weights); free(trace_pre_ffn_residual);
            goto cleanup;
        }
        if (model->layer_trace &&
            model->layer_trace(model->layer_trace_user, layer_id, positions,
                    output + offset * model->config.hidden, chunk,
                    model->config.hidden, moe_trace_ptr) != 0) {
            free(trace_ids); free(trace_weights); free(trace_pre_ffn_residual);
            goto cleanup;
        }
        free(trace_ids);
        free(trace_weights);
        free(trace_pre_ffn_residual);
        offset += chunk;
    }
    result = 0;

cleanup:
    model->callbacks.release_layer(model->user, (int)layer_id, &layer);
    return result;
}

static int emit_logits_batch(ergo_model_cpu_t *model, uint64_t first_position,
                             const float *hidden, size_t rows,
                             const int64_t *expected_next_ids,
                             uint32_t *greedy_token_ids) {
    if (!model || !hidden || rows == 0 || !greedy_token_ids) return -1;
    if (expected_next_ids)
        for (size_t i = 0; i < rows; ++i)
            if (!valid_expected(model, expected_next_ids[i])) return -1;
    if (model->callbacks.logits(model->user, first_position, hidden, rows,
            model->config.hidden, expected_next_ids, greedy_token_ids) != 0)
        return -1;
    for (size_t i = 0; i < rows; ++i)
        if (!valid_token(model, greedy_token_ids[i])) return -1;
    return 0;
}

static int validate_token_sequence(const ergo_model_cpu_t *model,
                                   const uint32_t *tokens, size_t count) {
    if (!model || (count && !tokens)) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!valid_token(model, tokens[i])) return 0;
    return 1;
}

int ergo_model_cpu_prefill(ergo_model_cpu_t *model,
                           const uint32_t *input_ids, size_t input_count,
                           const int64_t *expected_next_ids,
                           uint32_t *last_greedy_token_id) {
    if (!model || model->state != ERGO_MODEL_CPU_FRESH || input_count == 0 ||
        !validate_token_sequence(model, input_ids, input_count) ||
        input_count > model->config.max_context) return -1;
    if (expected_next_ids)
        for (size_t i = 0; i < input_count; ++i)
            if (!valid_expected(model, expected_next_ids[i])) return -1;

    size_t elements, bytes;
    if (!checked_mul(input_count, model->config.hidden, &elements) ||
        !checked_mul(elements, sizeof(float), &bytes)) return -1;
    float *hidden = malloc(bytes);
    float *next = malloc(bytes);
    if (!hidden || !next) {
        free(hidden);
        free(next);
        return -1;
    }

    for (size_t row = 0; row < input_count; ++row) {
        if (model->callbacks.embed_token(model->user, input_ids[row],
                hidden + row * model->config.hidden, model->config.hidden) != 0) {
            free(hidden);
            free(next);
            return -1;
        }
    }

    model->state = ERGO_MODEL_CPU_FAILED;
    for (size_t layer = 0; layer < model->config.layers; ++layer) {
        if (forward_layer_rows(model, layer, hidden, input_count, 0, next) != 0) {
            free(hidden);
            free(next);
            return -1;
        }
        float *swap = hidden;
        hidden = next;
        next = swap;
    }

    size_t greedy_bytes;
    if (!checked_mul(input_count, sizeof(uint32_t), &greedy_bytes)) {
        free(hidden);
        free(next);
        return -1;
    }
    uint32_t *greedy_tokens = malloc(greedy_bytes);
    if (!greedy_tokens) {
        free(hidden);
        free(next);
        return -1;
    }
    if (emit_logits_batch(model, 0, hidden, input_count, expected_next_ids,
            greedy_tokens) != 0) {
        free(greedy_tokens);
        free(hidden);
        free(next);
        return -1;
    }
    uint32_t final_greedy = greedy_tokens[input_count - 1];
    free(greedy_tokens);
    free(hidden);
    free(next);
    model->next_position = input_count;
    model->state = ERGO_MODEL_CPU_READY;
    if (last_greedy_token_id) *last_greedy_token_id = final_greedy;
    return 0;
}

int ergo_model_cpu_decode_one(ergo_model_cpu_t *model, uint32_t token_id,
                              int64_t expected_next_id,
                              uint32_t *greedy_token_id) {
    if (!model || model->state != ERGO_MODEL_CPU_READY ||
        !valid_token(model, token_id) || !valid_expected(model, expected_next_id) ||
        model->next_position >= model->config.max_context) return -1;

    size_t bytes;
    if (!checked_mul(model->config.hidden, sizeof(float), &bytes)) return -1;
    float *hidden = malloc(bytes);
    float *next = malloc(bytes);
    if (!hidden || !next) {
        free(hidden);
        free(next);
        return -1;
    }
    if (model->callbacks.embed_token(model->user, token_id, hidden,
            model->config.hidden) != 0) {
        free(hidden);
        free(next);
        return -1;
    }

    uint64_t position = model->next_position;
    model->state = ERGO_MODEL_CPU_FAILED;
    for (size_t layer = 0; layer < model->config.layers; ++layer) {
        if (forward_layer_rows(model, layer, hidden, 1, position, next) != 0) {
            free(hidden);
            free(next);
            return -1;
        }
        float *swap = hidden;
        hidden = next;
        next = swap;
    }
    int64_t expected_array[1] = {expected_next_id};
    uint32_t greedy_array[1] = {0};
    if (emit_logits_batch(model, position, hidden, 1, expected_array,
            greedy_array) != 0) {
        free(hidden);
        free(next);
        return -1;
    }
    free(hidden);
    free(next);
    model->next_position++;
    model->state = ERGO_MODEL_CPU_READY;
    if (greedy_token_id) *greedy_token_id = greedy_array[0];
    return 0;
}

int ergo_model_cpu_teacher_forced(ergo_model_cpu_t *model,
                                  const uint32_t *prompt_ids, size_t prompt_count,
                                  const uint32_t *continuation_ids,
                                  size_t continuation_count) {
    if (!model || prompt_count == 0 ||
        !validate_token_sequence(model, prompt_ids, prompt_count) ||
        !validate_token_sequence(model, continuation_ids, continuation_count) ||
        prompt_count > model->config.max_context ||
        continuation_count > model->config.max_context - prompt_count) return -1;

    size_t bytes;
    if (!checked_mul(prompt_count, sizeof(int64_t), &bytes)) return -1;
    int64_t *expected = malloc(bytes);
    if (!expected) return -1;
    for (size_t i = 0; i < prompt_count; ++i) {
        if (i + 1 < prompt_count) expected[i] = prompt_ids[i + 1];
        else expected[i] = continuation_count ? (int64_t)continuation_ids[0] : -1;
    }
    int result = ergo_model_cpu_prefill(model, prompt_ids, prompt_count,
                                        expected, NULL);
    free(expected);
    if (result != 0) return result;
    for (size_t i = 0; i < continuation_count; ++i) {
        int64_t target = i + 1 < continuation_count
            ? (int64_t)continuation_ids[i + 1] : -1;
        if (ergo_model_cpu_decode_one(model, continuation_ids[i], target, NULL) != 0)
            return -1;
    }
    return 0;
}

static int greedy_stream_impl(ergo_model_cpu_t *model,
                              const uint32_t *prompt_ids, size_t prompt_count,
                              size_t max_new_tokens,
                              const uint32_t *eos_token_ids, size_t eos_count,
                              int64_t expected_next_id,
                              ergo_model_cpu_token_fn on_token,
                              void *callback_user, size_t *output_count) {
    if (output_count) *output_count = 0;
    if (!model || !output_count || !on_token || prompt_count == 0 ||
        !validate_token_sequence(model, prompt_ids, prompt_count) ||
        (eos_count && !eos_token_ids) ||
        !valid_expected(model, expected_next_id) ||
        prompt_count > model->config.max_context ||
        max_new_tokens > model->config.max_context - prompt_count) return -1;
    for (size_t i = 0; i < eos_count; ++i)
        if (!valid_token(model, eos_token_ids[i])) return -1;

    int64_t *prompt_targets = NULL;
    if (expected_next_id >= 0) {
        size_t bytes;
        if (!checked_mul(prompt_count, sizeof(*prompt_targets), &bytes)) return -1;
        prompt_targets = malloc(bytes);
        if (!prompt_targets) return -1;
        for (size_t i = 0; i < prompt_count; ++i)
            prompt_targets[i] = expected_next_id;
    }

    uint32_t next_token = 0;
    int prefill_result = ergo_model_cpu_prefill(model, prompt_ids, prompt_count,
            prompt_targets, &next_token);
    free(prompt_targets);
    if (prefill_result != 0) return -1;
    for (size_t step = 0; step < max_new_tokens; ++step) {
        (*output_count)++;
        int callback_result = on_token(callback_user, next_token, step);
        if (callback_result == ERGO_MODEL_CPU_STREAM_CANCEL)
            return ERGO_MODEL_CPU_STREAM_CANCEL;
        if (callback_result != ERGO_MODEL_CPU_STREAM_CONTINUE) return -1;
        if (token_is_eos(next_token, eos_token_ids, eos_count) ||
            step + 1 == max_new_tokens) break;
        if (ergo_model_cpu_decode_one(model, next_token, expected_next_id,
                &next_token) != 0) return -1;
    }
    return 0;
}

int ergo_model_cpu_greedy_stream(ergo_model_cpu_t *model,
                                 const uint32_t *prompt_ids, size_t prompt_count,
                                 size_t max_new_tokens,
                                 const uint32_t *eos_token_ids, size_t eos_count,
                                 ergo_model_cpu_token_fn on_token,
                                 void *callback_user, size_t *output_count) {
    return greedy_stream_impl(model, prompt_ids, prompt_count, max_new_tokens,
            eos_token_ids, eos_count, -1, on_token, callback_user, output_count);
}

int ergo_model_cpu_greedy_stream_with_target_logit(
                                 ergo_model_cpu_t *model,
                                 const uint32_t *prompt_ids, size_t prompt_count,
                                 size_t max_new_tokens,
                                 const uint32_t *eos_token_ids, size_t eos_count,
                                 int64_t expected_next_id,
                                 ergo_model_cpu_token_fn on_token,
                                 void *callback_user, size_t *output_count) {
    return greedy_stream_impl(model, prompt_ids, prompt_count, max_new_tokens,
            eos_token_ids, eos_count, expected_next_id, on_token, callback_user,
            output_count);
}

typedef struct {
    uint32_t *output_ids;
    size_t output_capacity;
} greedy_output_t;

static int store_greedy_token(void *opaque, uint32_t token_id,
                              size_t token_index) {
    greedy_output_t *output = opaque;
    if (!output || token_index >= output->output_capacity) return -1;
    output->output_ids[token_index] = token_id;
    return ERGO_MODEL_CPU_STREAM_CONTINUE;
}

int ergo_model_cpu_greedy(ergo_model_cpu_t *model,
                          const uint32_t *prompt_ids, size_t prompt_count,
                          size_t max_new_tokens,
                          const uint32_t *eos_token_ids, size_t eos_count,
                          uint32_t *output_ids, size_t output_capacity,
                          size_t *output_count) {
    if (output_count) *output_count = 0;
    if (!output_count || max_new_tokens > output_capacity ||
        (max_new_tokens && !output_ids)) return -1;
    greedy_output_t output = {
        .output_ids = output_ids,
        .output_capacity = output_capacity,
    };
    return ergo_model_cpu_greedy_stream(model, prompt_ids, prompt_count,
            max_new_tokens, eos_token_ids, eos_count, store_greedy_token,
            &output, output_count);
}
