#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/model_cpu.h"
#include "ergo_token_fixture.h"
#include "../ergo/sha256.h"
#ifdef ERGO_TEST_ROCM
#include "../ergo/rocm_linear.h"
#endif

enum { H = 2, I = 3, S = 2, EXPERTS = 3, TOP_K = 2, VOCAB = 262144, LAYERS = 2, MAX_CALLS = 128, EJWF_RANK = 2 };

typedef struct {
    uint16_t qkv[LAYERS][6 * H];
    uint16_t attention_out[LAYERS][H * H];
    float attention_norm[LAYERS][H];
    float q_norm[LAYERS][H];
    float k_norm[LAYERS][H];
    float post_attention_norm[LAYERS][H];
    float attention_gate[LAYERS][H];
    uint16_t dense_up[H * I];
    uint16_t dense_down[I * H];
    float dense_pre_norm[H];
    float dense_post_norm[H];
    float dense_gate[H];
    uint16_t router_gate[H * EXPERTS];
    float router_bias[EXPERTS];
    uint16_t shared_up[H * S];
    uint16_t shared_down[S * H];
    float shared_norm[H];
    float moe_pre_norm[H];
    float moe_post_norm[H];
    float moe_gate[H];
    uint16_t expert_up[EXPERTS][H * I];
    uint16_t expert_down[EXPERTS][I * H];
    float expert_norm[EXPERTS][H];
#ifdef ERGO_TEST_ROCM
    int use_ejwf;
    uint8_t config_sha256[32];
    uint8_t index_sha256[32];
    uint16_t ejwf_a_up[EXPERTS][H * EJWF_RANK];
    uint16_t ejwf_a_down_t[EXPERTS][H * EJWF_RANK];
    uint16_t ejwf_b_shared[EXPERTS][EJWF_RANK * I];
#endif
    ergo_attention_shape_t attention_shape[LAYERS];
    unsigned layer_loads[LAYERS];
    unsigned layer_releases[LAYERS];
    unsigned expert_loads[EXPERTS];
    unsigned expert_releases[EXPERTS];
    unsigned expert_load_calls_total;
    unsigned cache_stage_calls;
    unsigned cache_stage_releases;
    unsigned stages_before_first_expert_load;
    unsigned stage_failure_injected;
    uint32_t stage_failed_expert_id;
    unsigned staged_expert_pins[EXPERTS];
    unsigned unstaged_expert_loads;
    unsigned stage_batches;
    unsigned stage_partial_batches;
    unsigned stage_batches_with_fallback;
    unsigned stage_selected_experts;
    unsigned stage_retained_experts;
    unsigned stage_fallback_experts;
    unsigned stage_batch_rollbacks;
    uint64_t route_selections[EXPERTS];
    uint64_t route_selection_total;
    struct {
        uint64_t position;
        int64_t expected;
        uint32_t greedy;
        float hidden[H];
    } output[MAX_CALLS];
    size_t output_count;
    uint64_t force_eos_position;
    uint32_t eos_token_id;
} fixture_t;

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static void verify_token_ids_hash(const uint32_t *ids, size_t count,
                                  const char *expected_sha256) {
    ergo_sha256_ctx ctx;
    uint8_t digest[32];
    char hex[65];
    ergo_sha256_init(&ctx);
    for (size_t i = 0; i < count; ++i) {
        uint8_t little_endian[4] = {
            (uint8_t)ids[i], (uint8_t)(ids[i] >> 8),
            (uint8_t)(ids[i] >> 16), (uint8_t)(ids[i] >> 24),
        };
        ergo_sha256_update(&ctx, little_endian, sizeof(little_endian));
    }
    ergo_sha256_final(&ctx, digest);
    ergo_sha256_hex(digest, hex);
    assert(strcmp(hex, expected_sha256) == 0);
}

static int embed_token(void *opaque, uint32_t token, float *hidden, size_t width) {
    (void)opaque;
    if (!hidden || width != H || token >= VOCAB) return -1;
    float compact_token = (float)(token % 17u);
    hidden[0] = 0.125f * (compact_token + 1.0f);
    hidden[1] = 0.25f - 0.0625f * (float)(token % 13u);
    return 0;
}

static int load_expert(void *opaque, int layer_id, uint32_t expert_id,
                       ergo_moe_expert_weights_t *out) {
    fixture_t *fixture = opaque;
    if (!fixture || !out || layer_id != 1 || expert_id >= EXPERTS) return -1;
    if (fixture->stage_failure_injected &&
        expert_id == fixture->stage_failed_expert_id &&
        fixture->staged_expert_pins[expert_id] == 0)
        fixture->unstaged_expert_loads++;
    fixture->expert_loads[expert_id]++;
    if (fixture->expert_load_calls_total == 0)
        fixture->stages_before_first_expert_load =
            fixture->cache_stage_calls;
    fixture->expert_load_calls_total++;
#ifdef ERGO_TEST_ROCM
    if (fixture->use_ejwf) {
        ergo_ejwf_view_t view = {0};
        view.header.version = ERGO_EJWF_VERSION;
        view.header.layer = (uint32_t)layer_id;
        view.header.expert_id = expert_id;
        view.header.hidden = H;
        view.header.intermediate = I;
        view.header.rank = EJWF_RANK;
        view.header.method = ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE;
        view.header.dtype = ERGO_EJWF_DTYPE_BF16;
        view.header.a_up_bytes = H * EJWF_RANK * sizeof(uint16_t);
        view.header.a_down_t_bytes = H * EJWF_RANK * sizeof(uint16_t);
        view.header.b_shared_bytes = EJWF_RANK * I * sizeof(uint16_t);
        view.header.crc32 = 0xe0000000u | expert_id;
        memcpy(view.header.config_sha256, fixture->config_sha256, 32);
        memcpy(view.header.index_sha256, fixture->index_sha256, 32);
        view.a_up_bf16 = fixture->ejwf_a_up[expert_id];
        view.a_down_t_bf16 = fixture->ejwf_a_down_t[expert_id];
        view.b_shared_bf16 = fixture->ejwf_b_shared[expert_id];
        *out = (ergo_moe_expert_weights_t){
            .expert_id = expert_id,
            .format = ERGO_MOE_EXPERT_EJWF,
            .norm_scale_f32 = fixture->expert_norm[expert_id],
            .norm_elements = H,
            .ejwf = view,
        };
        return 0;
    }
#endif
    *out = (ergo_moe_expert_weights_t){
        .expert_id = expert_id,
        .up_bf16 = fixture->expert_up[expert_id],
        .up_elements = H * I,
        .down_bf16 = fixture->expert_down[expert_id],
        .down_elements = I * H,
        .norm_scale_f32 = fixture->expert_norm[expert_id],
        .norm_elements = H,
    };
    return 0;
}

static void release_expert(void *opaque, ergo_moe_expert_weights_t *weights) {
    fixture_t *fixture = opaque;
    assert(fixture && weights && weights->expert_id < EXPERTS);
    fixture->expert_releases[weights->expert_id]++;
}

static int stage_expert(void *opaque, int layer_id, uint32_t expert_id) {
    fixture_t *fixture = opaque;
    if (!fixture || layer_id != 1 || expert_id >= EXPERTS) return 0;
    if (!fixture->stage_failure_injected) {
        fixture->stage_failure_injected = 1;
        fixture->stage_failed_expert_id = expert_id;
        return 0;
    }
    fixture->cache_stage_calls++;
    fixture->staged_expert_pins[expert_id]++;
    return 1;
}

static void release_staged_expert(void *opaque, int layer_id,
                                  uint32_t expert_id) {
    fixture_t *fixture = opaque;
    assert(fixture && layer_id == 1 && expert_id < EXPERTS);
    assert(fixture->staged_expert_pins[expert_id] > 0);
    fixture->staged_expert_pins[expert_id]--;
    fixture->cache_stage_releases++;
}

static void record_stage_batch(void *opaque, int layer_id,
                               size_t selected, size_t staged,
                               size_t on_demand, int rolled_back) {
    fixture_t *fixture = opaque;
    assert(fixture && layer_id == 1);
    fixture->stage_batches++;
    fixture->stage_selected_experts += (unsigned)selected;
    fixture->stage_retained_experts += (unsigned)staged;
    fixture->stage_fallback_experts += (unsigned)on_demand;
    if (on_demand) {
        fixture->stage_batches_with_fallback++;
        if (staged) fixture->stage_partial_batches++;
    }
    if (rolled_back) fixture->stage_batch_rollbacks++;
}

static void record_route_selections(void *opaque, int layer_id,
                                    const uint32_t *per_expert_counts,
                                    size_t expert_count) {
    fixture_t *fixture = opaque;
    assert(fixture && layer_id == 1 && per_expert_counts &&
           expert_count == EXPERTS);
    for (size_t expert = 0; expert < expert_count; ++expert) {
        fixture->route_selections[expert] += per_expert_counts[expert];
        fixture->route_selection_total += per_expert_counts[expert];
    }
}

static int load_layer(void *opaque, int layer_id, ergo_model_cpu_layer_t *layer) {
    fixture_t *fixture = opaque;
    if (!fixture || !layer || layer_id < 0 || layer_id >= LAYERS) return -1;
    fixture->layer_loads[layer_id]++;
    memset(layer, 0, sizeof(*layer));
    layer->attention_shape = fixture->attention_shape[layer_id];
    layer->attention_weights = (ergo_attention_weights_t){
        .input_norm_scale_f32 = fixture->attention_norm[layer_id],
        .qkv_weight_bf16 = fixture->qkv[layer_id],
        .qkv_weight_elements = 6 * H,
        .q_norm_scale_f32 = fixture->q_norm[layer_id],
        .k_norm_scale_f32 = fixture->k_norm[layer_id],
        .output_weight_bf16 = fixture->attention_out[layer_id],
        .output_weight_elements = H * H,
        .post_norm_scale_f32 = fixture->post_attention_norm[layer_id],
        .residual_gate_scale_f32 = fixture->attention_gate[layer_id],
    };
    if (layer_id == 0) {
        layer->mlp_type = ERGO_DECODER_MLP_DENSE;
        layer->dense_shape = (ergo_dense_ffn_shape_t){
            .hidden = H, .intermediate = I, .rms_norm_eps = 1e-12f,
        };
        layer->dense_weights = (ergo_dense_ffn_weights_t){
            .pre_ffn_norm_scale_f32 = fixture->dense_pre_norm,
            .up_weight_bf16 = fixture->dense_up,
            .up_weight_elements = H * I,
            .down_weight_bf16 = fixture->dense_down,
            .down_weight_elements = I * H,
            .post_ffn_norm_scale_f32 = fixture->dense_post_norm,
            .post_ffn_residual_scale_f32 = fixture->dense_gate,
        };
    } else {
        layer->mlp_type = ERGO_DECODER_MLP_MOE;
        layer->moe_shape = (ergo_moe_shape_t){
            .hidden = H, .intermediate = I, .shared_intermediate = S,
            .experts = EXPERTS, .top_k = TOP_K, .rms_norm_eps = 1e-12f,
            .routed_scaling_factor = 1.41421356237f,
        };
        layer->moe_layer = (ergo_moe_layer_weights_t){
            .layer_id = 1,
            .pre_ffn_norm_scale_f32 = fixture->moe_pre_norm,
            .router_gate_bf16 = fixture->router_gate,
            .router_gate_elements = H * EXPERTS,
            .router_bias_f32 = fixture->router_bias,
            .router_bias_elements = EXPERTS,
            .shared_up_bf16 = fixture->shared_up,
            .shared_up_elements = H * S,
            .shared_down_bf16 = fixture->shared_down,
            .shared_down_elements = S * H,
            .shared_norm_scale_f32 = fixture->shared_norm,
            .shared_norm_elements = H,
            .post_ffn_norm_scale_f32 = fixture->moe_post_norm,
            .post_ffn_residual_scale_f32 = fixture->moe_gate,
            .prefetch_expert = NULL,
            .stage_expert = stage_expert,
            .release_staged_expert = release_staged_expert,
            .record_stage_batch = record_stage_batch,
            .record_route_selections = record_route_selections,
        };
        layer->load_expert = load_expert;
        layer->release_expert = release_expert;
        layer->provider_user = fixture;
    }
    return 0;
}

static void release_layer(void *opaque, int layer_id, ergo_model_cpu_layer_t *layer) {
    fixture_t *fixture = opaque;
    assert(fixture && layer && layer_id >= 0 && layer_id < LAYERS);
    fixture->layer_releases[layer_id]++;
}

/* Fixture-only output head: deterministic position-based argmax, not model logits. */
static int project_logits(void *opaque, uint64_t first_position,
                          const float *hidden, size_t rows, size_t width,
                          const int64_t *expected_next_ids,
                          uint32_t *greedy_token_ids) {
    fixture_t *fixture = opaque;
    if (!fixture || !hidden || rows == 0 || width != H || !greedy_token_ids ||
        rows > MAX_CALLS - fixture->output_count) return -1;
    for (size_t row = 0; row < rows; ++row) {
        int64_t expected = expected_next_ids ? expected_next_ids[row] : -1;
        if (expected < -1 || expected >= VOCAB) return -1;
        uint64_t position = first_position + row;
        uint32_t best = (uint32_t)((position + 1) % VOCAB);
        if (position == fixture->force_eos_position) best = fixture->eos_token_id;
        size_t i = fixture->output_count++;
        fixture->output[i].position = position;
        fixture->output[i].expected = expected;
        fixture->output[i].greedy = best;
        fixture->output[i].hidden[0] = hidden[row * width];
        fixture->output[i].hidden[1] = hidden[row * width + 1];
        greedy_token_ids[row] = best;
    }
    return 0;
}

static void reset_observations(fixture_t *fixture) {
    fixture->output_count = 0;
    memset(fixture->layer_loads, 0, sizeof(fixture->layer_loads));
    memset(fixture->layer_releases, 0, sizeof(fixture->layer_releases));
    memset(fixture->expert_loads, 0, sizeof(fixture->expert_loads));
    memset(fixture->expert_releases, 0, sizeof(fixture->expert_releases));
}

static void init_fixture(fixture_t *fixture) {
    memset(fixture, 0, sizeof(*fixture));
    fixture->force_eos_position = UINT64_MAX;
    fixture->eos_token_id = 1;
    for (size_t layer = 0; layer < LAYERS; ++layer) {
        for (size_t i = 0; i < 6 * H; ++i)
            fixture->qkv[layer][i] = to_bf16((float)((int)(i % 5) - 2) * 0.25f);
        fixture->attention_out[layer][0] = to_bf16(0.75f);
        fixture->attention_out[layer][1] = to_bf16(-0.25f);
        fixture->attention_out[layer][2] = to_bf16(0.125f);
        fixture->attention_out[layer][3] = to_bf16(0.5f);
        fixture->attention_norm[layer][0] = 0.9f;
        fixture->attention_norm[layer][1] = 1.1f;
        fixture->q_norm[layer][0] = 1.0f;
        fixture->q_norm[layer][1] = 0.8f;
        fixture->k_norm[layer][0] = 0.9f;
        fixture->k_norm[layer][1] = 1.0f;
        fixture->post_attention_norm[layer][0] = 1.1f;
        fixture->post_attention_norm[layer][1] = 0.8f;
        fixture->attention_gate[layer][0] = 0.2f;
        fixture->attention_gate[layer][1] = -0.3f;
    }
    for (size_t i = 0; i < H * I; ++i) {
        fixture->dense_up[i] = to_bf16((float)((int)(i % 5) - 2) * 0.25f);
        fixture->expert_up[0][i] = to_bf16((float)((int)(i % 7) - 3) * 0.2f);
        fixture->expert_up[1][i] = to_bf16((float)((int)(i % 5) - 2) * 0.15f);
        fixture->expert_up[2][i] = to_bf16((float)((int)(i % 3) - 1) * 0.3f);
    }
    for (size_t i = 0; i < I * H; ++i) {
        fixture->dense_down[i] = to_bf16((float)((int)(i % 7) - 3) * 0.125f);
        fixture->expert_down[0][i] = to_bf16((float)((int)(i % 5) - 2) * 0.25f);
        fixture->expert_down[1][i] = to_bf16((float)((int)(i % 7) - 3) * 0.1f);
        fixture->expert_down[2][i] = to_bf16((float)((int)(i % 3) - 1) * 0.2f);
    }
    fixture->dense_pre_norm[0] = 1.0f; fixture->dense_pre_norm[1] = 0.8f;
    fixture->dense_post_norm[0] = 1.1f; fixture->dense_post_norm[1] = 0.9f;
    fixture->dense_gate[0] = 0.2f; fixture->dense_gate[1] = -0.2f;
    fixture->moe_pre_norm[0] = 0.9f; fixture->moe_pre_norm[1] = 1.0f;
    fixture->moe_post_norm[0] = 1.2f; fixture->moe_post_norm[1] = 0.7f;
    fixture->moe_gate[0] = -0.1f; fixture->moe_gate[1] = 0.25f;
    for (size_t i = 0; i < H * EXPERTS; ++i)
        fixture->router_gate[i] = to_bf16((float)((int)(i % 5) - 2) * 0.4f);
    fixture->router_bias[0] = 0.0f; fixture->router_bias[1] = 0.2f; fixture->router_bias[2] = -0.1f;
    fixture->shared_up[0] = to_bf16(0.5f); fixture->shared_up[1] = to_bf16(-0.25f);
    fixture->shared_up[2] = to_bf16(0.75f); fixture->shared_up[3] = to_bf16(0.5f);
    fixture->shared_down[0] = to_bf16(0.5f); fixture->shared_down[1] = to_bf16(0.25f);
    fixture->shared_down[2] = to_bf16(-0.5f); fixture->shared_down[3] = to_bf16(0.75f);
    fixture->shared_norm[0] = 0.8f; fixture->shared_norm[1] = 1.2f;
    for (size_t e = 0; e < EXPERTS; ++e) {
        fixture->expert_norm[e][0] = 0.75f + 0.1f * (float)e;
        fixture->expert_norm[e][1] = 1.0f + 0.05f * (float)e;
#ifdef ERGO_TEST_ROCM
        for (size_t i = 0; i < H * EJWF_RANK; ++i) {
            fixture->ejwf_a_up[e][i] = to_bf16((float)((int)(i % 3) - 1) * 0.25f);
            fixture->ejwf_a_down_t[e][i] = to_bf16((float)((int)(i % 4) - 1) * 0.125f);
        }
        for (size_t i = 0; i < EJWF_RANK * I; ++i)
            fixture->ejwf_b_shared[e][i] = to_bf16((float)((int)(i % 5) - 2) * 0.2f);
#endif
    }
    fixture->attention_shape[0] = (ergo_attention_shape_t){
        .hidden = H, .query_heads = 1, .kv_heads = 1, .head_dim = H,
        .sliding_window = 0, .rope_theta = 10000.0,
        .rms_norm_eps = 1e-12f, .use_rope = 0,
    };
    fixture->attention_shape[1] = (ergo_attention_shape_t){
        .hidden = H, .query_heads = 1, .kv_heads = 1, .head_dim = H,
        .sliding_window = 2, .rope_theta = 10000.0,
        .rms_norm_eps = 1e-12f, .use_rope = 1,
    };
}

static ergo_model_cpu_config_t model_config(void) {
    ergo_model_cpu_config_t config = {
        .layers = LAYERS, .hidden = H, .vocab_size = VOCAB,
        .query_heads = 1, .kv_heads = 1, .head_dim = H,
        .max_context = 64, .chunk_rows = 16,
    };
    config.sliding_window[0] = 0;
    config.sliding_window[1] = 2;
    return config;
}

static ergo_model_cpu_callbacks_t model_callbacks(void) {
    return (ergo_model_cpu_callbacks_t){
        .embed_token = embed_token,
        .load_layer = load_layer,
        .release_layer = release_layer,
        .logits = project_logits,
    };
}

static void assert_cache_equal(const ergo_kv_cache_t *a, const ergo_kv_cache_t *b) {
    assert(a->count == b->count);
    assert(a->capacity == b->capacity);
    for (size_t i = 0; i < a->count; ++i) {
        uint64_t pa, pb;
        uint8_t va, vb;
        uint16_t ka[H], kb[H], xa[H], xb[H];
        assert(ergo_kv_cache_get(a, i, &pa, &va, ka, xa) == 0);
        assert(ergo_kv_cache_get(b, i, &pb, &vb, kb, xb) == 0);
        assert(pa == pb && va == vb);
        assert(memcmp(ka, kb, sizeof(ka)) == 0);
        assert(memcmp(xa, xb, sizeof(xa)) == 0);
    }
}

typedef struct {
    unsigned calls[LAYERS];
    unsigned route_calls[LAYERS];
    uint64_t first[LAYERS];
    uint64_t last[LAYERS];
    float checksum[LAYERS];
} layer_trace_fixture_t;

typedef struct {
    uint32_t ids[8];
    size_t count;
    size_t cancel_after;
} token_stream_fixture_t;

static int collect_stream_token(void *opaque, uint32_t token_id,
                                size_t token_index) {
    token_stream_fixture_t *stream = opaque;
    if (!stream || token_index != stream->count ||
        stream->count >= sizeof(stream->ids) / sizeof(stream->ids[0]))
        return -1;
    stream->ids[stream->count++] = token_id;
    if (stream->cancel_after && stream->count == stream->cancel_after)
        return ERGO_MODEL_CPU_STREAM_CANCEL;
    return ERGO_MODEL_CPU_STREAM_CONTINUE;
}

static int trace_layer(void *opaque, size_t layer, const uint64_t *positions,
                       const float *hidden, size_t rows, size_t width,
                       const ergo_moe_trace_t *moe_trace) {
    layer_trace_fixture_t *trace = opaque;
    if (!trace || layer >= LAYERS || !positions || !hidden || width != H || !rows)
        return -1;
    if (layer == 0) {
        if (moe_trace) return -1;
    } else {
        if (!moe_trace || !moe_trace->expert_ids || !moe_trace->route_weights_f32 ||
            !moe_trace->pre_ffn_residual_f32 ||
            moe_trace->pre_ffn_residual_capacity < rows * H ||
            moe_trace->expert_ids_capacity < rows * TOP_K ||
            moe_trace->route_weights_capacity < rows * TOP_K) return -1;
        for (size_t i = 0; i < rows * H; ++i)
            if (!isfinite(moe_trace->pre_ffn_residual_f32[i])) return -1;
        for (size_t i = 0; i < rows * TOP_K; ++i)
            if (moe_trace->expert_ids[i] >= EXPERTS ||
                !isfinite(moe_trace->route_weights_f32[i])) return -1;
        trace->route_calls[layer]++;
    }
    if (!trace->calls[layer]) trace->first[layer] = positions[0];
    trace->last[layer] = positions[rows - 1];
    for (size_t i = 0; i < rows * width; ++i) {
        if (!isfinite(hidden[i])) return -1;
        trace->checksum[layer] += hidden[i];
    }
    trace->calls[layer]++;
    return 0;
}

#ifdef ERGO_TEST_ROCM
static void test_rocm_prefill_decode_cache(void) {
    fixture_t fixture;
    init_fixture(&fixture);
    fixture.use_ejwf = 1;
    memset(fixture.router_gate, 0, sizeof(fixture.router_gate));
    fixture.router_bias[0] = 1.0f;
    fixture.router_bias[1] = 0.0f;
    fixture.router_bias[2] = -1.0f;

    ergo_model_cpu_config_t config = model_config();
    config.chunk_rows = 2;
    ergo_model_cpu_callbacks_t callbacks = model_callbacks();
    ergo_rocm_backend_t *gpu = ergo_rocm_backend_create(
            4096, fixture.config_sha256, fixture.index_sha256);
    assert(gpu != NULL);
    ergo_compute_backend_t compute = ergo_rocm_backend_interface(gpu);
    ergo_model_cpu_t model;
    assert(ergo_model_cpu_init(&model, &config, &callbacks, &fixture) == 0);
    ergo_model_cpu_set_compute_backend(&model, &compute);
    assert(model.compute_backend == &compute);

    const uint32_t prompt[] = {7, 8, 9, 10};
    const int64_t targets[] = {8, 9, 10, -1};
    assert(ergo_model_cpu_prefill(&model, prompt, 4, targets, NULL) == 0);
    ergo_compute_backend_stats_t after_prefill;
    assert(ergo_rocm_backend_get_stats(gpu, &after_prefill) == 0);
    assert(after_prefill.ejwf_misses >= 2 && after_prefill.ejwf_hits > 0);
    size_t cached_bytes = after_prefill.current_bytes;
    assert(cached_bytes > 0 && cached_bytes <= after_prefill.max_bytes);

    ergo_model_cpu_reset(&model);
    assert(model.state == ERGO_MODEL_CPU_FRESH);
    ergo_compute_backend_stats_t after_reset;
    assert(ergo_rocm_backend_get_stats(gpu, &after_reset) == 0);
    assert(after_reset.current_bytes == cached_bytes);
    assert(ergo_model_cpu_prefill(&model, prompt, 4, targets, NULL) == 0);
    ergo_compute_backend_stats_t after_second_prefill;
    assert(ergo_rocm_backend_get_stats(gpu, &after_second_prefill) == 0);
    assert(after_second_prefill.ejwf_hits > after_reset.ejwf_hits);

    assert(ergo_model_cpu_decode_one(&model, 11, -1, NULL) == 0);
    ergo_compute_backend_stats_t after_decode;
    assert(ergo_rocm_backend_get_stats(gpu, &after_decode) == 0);
    assert(after_decode.ejwf_hits > after_second_prefill.ejwf_hits);
    assert(after_decode.current_bytes <= after_decode.max_bytes);

    printf("ROCm modular prefill/reset/decode reused EJWF cache; teacher_hits=%llu decode_hits=%llu cache=%zu/%zu bytes\n",
           (unsigned long long)(after_second_prefill.ejwf_hits - after_reset.ejwf_hits),
           (unsigned long long)(after_decode.ejwf_hits - after_second_prefill.ejwf_hits),
           after_decode.current_bytes, after_decode.max_bytes);
    ergo_model_cpu_free(&model);
    ergo_rocm_backend_destroy(gpu);
}
#endif

int main(void) {
    fixture_t fixture;
    init_fixture(&fixture);
    ergo_model_cpu_config_t config = model_config();
    ergo_model_cpu_callbacks_t callbacks = model_callbacks();
    const uint32_t *prompt = ergo_token_fixture_prompt;
    const size_t prompt_count = ERGO_TOKEN_FIXTURE_PROMPT_COUNT;
    config.chunk_rows = prompt_count;
    const uint32_t *continuation = ergo_token_fixture_continuation;
    const size_t continuation_count = ERGO_TOKEN_FIXTURE_CONTINUATION_COUNT;
    verify_token_ids_hash(prompt, prompt_count, ERGO_TOKEN_FIXTURE_PROMPT_SHA256);
    verify_token_ids_hash(continuation, continuation_count,
                          ERGO_TOKEN_FIXTURE_CONTINUATION_SHA256);
    int64_t prompt_targets[ERGO_TOKEN_FIXTURE_PROMPT_COUNT];
    for (size_t i = 0; i < prompt_count; ++i)
        prompt_targets[i] = i + 1 < prompt_count ? (int64_t)prompt[i + 1]
                                                 : (int64_t)continuation[0];

    ergo_model_cpu_t prefill, incremental;
    assert(ergo_model_cpu_init(&prefill, &config, &callbacks, &fixture) == 0);
    layer_trace_fixture_t layer_trace = {0};
    ergo_model_cpu_set_layer_trace(&prefill, trace_layer, &layer_trace);
    uint32_t last_greedy = UINT32_MAX;
    assert(ergo_model_cpu_prefill(&prefill, prompt, prompt_count,
            prompt_targets, &last_greedy) == 0);
    assert(prefill.state == ERGO_MODEL_CPU_READY && prefill.next_position == prompt_count);
    assert(last_greedy == prompt_count);
    assert(fixture.output_count == prompt_count);
    for (size_t layer = 0; layer < LAYERS; ++layer) {
        assert(layer_trace.calls[layer] == 1);
        assert(layer_trace.first[layer] == 0 && layer_trace.last[layer] == prompt_count - 1);
        assert(isfinite(layer_trace.checksum[layer]));
        assert(layer_trace.route_calls[layer] == (layer == 0 ? 0u : 1u));
    }
    for (size_t i = 0; i < prompt_count; ++i) {
        assert(fixture.output[i].position == i);
        assert(fixture.output[i].expected == prompt_targets[i]);
    }
    assert(prefill.kv[0].count == prompt_count && prefill.kv[1].count == 2);
    assert(fixture.layer_loads[0] == 1 && fixture.layer_loads[1] == 1);
    assert(fixture.layer_releases[0] == 1 && fixture.layer_releases[1] == 1);
    for (size_t e = 0; e < EXPERTS; ++e)
        assert(fixture.expert_loads[e] == fixture.expert_releases[e]);
    assert(fixture.expert_load_calls_total > 0);
    assert(fixture.stages_before_first_expert_load > 0);
    assert(fixture.cache_stage_calls == fixture.cache_stage_releases);
    assert(fixture.stage_failure_injected == 1);
    assert(fixture.unstaged_expert_loads > 0);
    assert(fixture.stage_batches > 0);
    assert(fixture.stage_partial_batches > 0);
    assert(fixture.stage_batches_with_fallback > 0);
    assert(fixture.stage_selected_experts == fixture.stage_retained_experts +
                                               fixture.stage_fallback_experts);
    assert(fixture.stage_batch_rollbacks == 0);
    assert(fixture.route_selection_total == prompt_count * TOP_K);
    for (size_t expert = 0; expert < EXPERTS; ++expert)
        assert(fixture.staged_expert_pins[expert] == 0);
    assert(ergo_model_cpu_prefill(&prefill, prompt, prompt_count, NULL, NULL) != 0);
    assert(prefill.next_position == prompt_count);

    /* Full prefill and token-at-a-time execution preserve hidden outputs and KV. */
    float full_hidden[ERGO_TOKEN_FIXTURE_PROMPT_COUNT][H];
    for (size_t i = 0; i < prompt_count; ++i)
        memcpy(full_hidden[i], fixture.output[i].hidden, sizeof(full_hidden[i]));
    reset_observations(&fixture);
    assert(ergo_model_cpu_init(&incremental, &config, &callbacks, &fixture) == 0);
    assert(ergo_model_cpu_prefill(&incremental, prompt, 1, prompt_targets, NULL) == 0);
    for (size_t i = 1; i < prompt_count; ++i) {
        int64_t expected = i + 1 < prompt_count ? (int64_t)prompt[i + 1]
                                                : (int64_t)continuation[0];
        assert(ergo_model_cpu_decode_one(&incremental, prompt[i], expected, NULL) == 0);
    }
    assert(fixture.output_count == prompt_count);
    for (size_t i = 0; i < prompt_count; ++i) {
        assert(fixture.output[i].position == i);
        assert(fabsf(fixture.output[i].hidden[0] - full_hidden[i][0]) < 1e-6f);
        assert(fabsf(fixture.output[i].hidden[1] - full_hidden[i][1]) < 1e-6f);
    }
    assert_cache_equal(&prefill.kv[0], &incremental.kv[0]);
    assert_cache_equal(&prefill.kv[1], &incremental.kv[1]);
    ergo_model_cpu_free(&incremental);
    ergo_model_cpu_free(&prefill);

    /* Teacher-forced labels are aligned with the preceding position's logits. */
    reset_observations(&fixture);
    ergo_model_cpu_t teacher;
    assert(ergo_model_cpu_init(&teacher, &config, &callbacks, &fixture) == 0);
    assert(ergo_model_cpu_teacher_forced(&teacher, prompt, prompt_count,
            continuation, continuation_count) == 0);
    assert(fixture.output_count == prompt_count + continuation_count);
    assert(teacher.next_position == prompt_count + continuation_count);
    for (size_t i = 0; i < prompt_count; ++i) {
        int64_t expected = i + 1 < prompt_count ? (int64_t)prompt[i + 1]
            : (int64_t)continuation[0];
        assert(fixture.output[i].position == i);
        assert(fixture.output[i].expected == expected);
    }
    for (size_t i = 0; i < continuation_count; ++i) {
        size_t row = prompt_count + i;
        int64_t expected = i + 1 < continuation_count
            ? (int64_t)continuation[i + 1] : -1;
        assert(fixture.output[row].position == row);
        assert(fixture.output[row].expected == expected);
    }
    assert(teacher.kv[0].count == prompt_count + continuation_count);
    assert(teacher.kv[1].count == 2);
    ergo_model_cpu_free(&teacher);

    /* EOS is emitted but never fed back into KV during greedy generation. */
    reset_observations(&fixture);
    fixture.force_eos_position = prompt_count + 1;
    fixture.eos_token_id = ergo_token_fixture_eos_ids[1];
    ergo_model_cpu_t greedy;
    assert(ergo_model_cpu_init(&greedy, &config, &callbacks, &fixture) == 0);
    uint32_t generated[4];
    size_t generated_count = 0;
    assert(ergo_model_cpu_greedy(&greedy, prompt, prompt_count, 4,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            generated, 4, &generated_count) == 0);
    assert(generated_count == 3);
    assert(generated[0] == prompt_count && generated[1] == prompt_count + 1);
    assert(generated[2] == fixture.eos_token_id);
    assert(greedy.next_position == prompt_count + 2);
    assert(greedy.kv[0].count == prompt_count + 2 && greedy.kv[1].count == 2);
    assert(fixture.output_count == prompt_count + 2);
    for (size_t i = 0; i < fixture.output_count; ++i)
        assert(fixture.output[i].expected == -1);
    ergo_model_cpu_free(&greedy);

    reset_observations(&fixture);
    fixture.force_eos_position = prompt_count + 1;
    fixture.eos_token_id = ergo_token_fixture_eos_ids[0];
    ergo_model_cpu_t eos_token;
    assert(ergo_model_cpu_init(&eos_token, &config, &callbacks, &fixture) == 0);
    uint32_t eos_generated[4];
    size_t eos_generated_count = 0;
    assert(ergo_model_cpu_greedy(&eos_token, prompt, prompt_count, 4,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            eos_generated, 4, &eos_generated_count) == 0);
    assert(eos_generated_count == 3);
    assert(eos_generated[2] == ergo_token_fixture_eos_ids[0]);
    assert(eos_token.next_position == prompt_count + 2);
    ergo_model_cpu_free(&eos_token);

    reset_observations(&fixture);
    fixture.force_eos_position = prompt_count + 1;
    fixture.eos_token_id = ergo_token_fixture_eos_ids[1];
    ergo_model_cpu_t streamed;
    assert(ergo_model_cpu_init(&streamed, &config, &callbacks, &fixture) == 0);
    token_stream_fixture_t stream = {0};
    size_t streamed_count = 0;
    assert(ergo_model_cpu_greedy_stream(&streamed, prompt, prompt_count, 4,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            collect_stream_token, &stream, &streamed_count) == 0);
    assert(streamed_count == generated_count && stream.count == generated_count);
    assert(memcmp(stream.ids, generated, generated_count * sizeof(generated[0])) == 0);
    assert(stream.ids[generated_count - 1] == fixture.eos_token_id);
    assert(streamed.next_position == prompt_count + 2);
    assert(streamed.kv[0].count == prompt_count + 2 && streamed.kv[1].count == 2);
    ergo_model_cpu_free(&streamed);

    /* Scoring an expected EOS candidate must not alter greedy argmax output. */
    reset_observations(&fixture);
    fixture.force_eos_position = prompt_count + 1;
    fixture.eos_token_id = ergo_token_fixture_eos_ids[1];
    ergo_model_cpu_t scored;
    assert(ergo_model_cpu_init(&scored, &config, &callbacks, &fixture) == 0);
    token_stream_fixture_t scored_stream = {0};
    size_t scored_count = 0;
    int64_t eos_score_id = (int64_t)ergo_token_fixture_eos_ids[1];
    assert(ergo_model_cpu_greedy_stream_with_target_logit(
            &scored, prompt, prompt_count, 4,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            eos_score_id, collect_stream_token, &scored_stream,
            &scored_count) == 0);
    assert(scored_count == generated_count && scored_stream.count == generated_count);
    assert(memcmp(scored_stream.ids, generated,
                  generated_count * sizeof(generated[0])) == 0);
    assert(scored_stream.ids[generated_count - 1] == fixture.eos_token_id);
    assert(fixture.output_count == prompt_count + 2);
    for (size_t i = 0; i < fixture.output_count; ++i)
        assert(fixture.output[i].expected == eos_score_id);
    ergo_model_cpu_free(&scored);

    /* Cancellation is reported after the emitted token; reset permits reuse. */
    reset_observations(&fixture);
    fixture.force_eos_position = UINT64_MAX;
    ergo_model_cpu_t cancelled;
    assert(ergo_model_cpu_init(&cancelled, &config, &callbacks, &fixture) == 0);
    token_stream_fixture_t cancel_stream = {.cancel_after = 3};
    size_t cancelled_count = 0;
    assert(ergo_model_cpu_greedy_stream(&cancelled, prompt, prompt_count, 6,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            collect_stream_token, &cancel_stream, &cancelled_count) ==
            ERGO_MODEL_CPU_STREAM_CANCEL);
    assert(cancelled_count == 3 && cancel_stream.count == 3);
    assert(cancel_stream.ids[0] == prompt_count &&
           cancel_stream.ids[1] == prompt_count + 1 &&
           cancel_stream.ids[2] == prompt_count + 2);
    assert(cancelled.state == ERGO_MODEL_CPU_READY);
    assert(cancelled.next_position == prompt_count + 2);
    assert(cancelled.kv[0].count == prompt_count + 2 && cancelled.kv[1].count == 2);

    ergo_model_cpu_reset(&cancelled);
    assert(cancelled.state == ERGO_MODEL_CPU_FRESH && cancelled.next_position == 0);
    reset_observations(&fixture);
    cancel_stream.count = 0;
    cancel_stream.cancel_after = 0;
    size_t reused_count = 0;
    assert(ergo_model_cpu_greedy_stream(&cancelled, prompt, prompt_count, 3,
            ergo_token_fixture_eos_ids, ERGO_TOKEN_FIXTURE_EOS_COUNT,
            collect_stream_token, &cancel_stream, &reused_count) == 0);
    assert(reused_count == 3 && cancel_stream.count == 3);
    assert(cancel_stream.ids[0] == prompt_count &&
           cancel_stream.ids[1] == prompt_count + 1 &&
           cancel_stream.ids[2] == prompt_count + 2);
    assert(cancelled.state == ERGO_MODEL_CPU_READY);
    assert(cancelled.next_position == prompt_count + 2);
    ergo_model_cpu_free(&cancelled);

    reset_observations(&fixture);
    ergo_model_cpu_t rejected;
    assert(ergo_model_cpu_init(&rejected, &config, &callbacks, &fixture) == 0);
    const uint32_t bad_prompt[] = {1, VOCAB};
    assert(ergo_model_cpu_prefill(&rejected, bad_prompt, 2, NULL, NULL) != 0);
    assert(rejected.state == ERGO_MODEL_CPU_FRESH && rejected.next_position == 0);
    assert(fixture.output_count == 0);
    ergo_model_cpu_free(&rejected);

#ifdef ERGO_TEST_ROCM
    test_rocm_prefill_decode_cache();
#endif
    printf("Ergo prefill/teacher-forced/greedy fixtures passed (tokens=%u, sha256=%s)\n",
           ERGO_TOKEN_FIXTURE_PROMPT_COUNT, ERGO_TOKEN_FIXTURE_PROMPT_SHA256);
    return 0;
}
