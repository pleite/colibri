#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../ergo/attention_cpu.h"
#include "../ergo/layer_cpu.h"
#include "../ergo/moe_cpu.h"
#include "../ergo/formats/ejwf_factor_cpu.h"

enum { H = 2, I = 3, S = 2, E = 3, K = 2, ROWS = 2, EJWF_RANK = 512 };

typedef struct {
    ergo_moe_expert_weights_t expert[E];
    unsigned loads[E];
    unsigned releases[E];
    unsigned prefetches[E];
    unsigned stages[E];
    unsigned stage_releases[E];
    unsigned stage_batch_calls;
    int fail_expert;
} fixture_provider_t;

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int load_expert(void *opaque, int layer, uint32_t expert_id,
                       ergo_moe_expert_weights_t *out) {
    fixture_provider_t *provider = opaque;
    if (layer != 1 || expert_id >= E || (int)expert_id == provider->fail_expert)
        return -1;
    provider->loads[expert_id]++;
    *out = provider->expert[expert_id];
    return 0;
}

static void release_expert(void *opaque, ergo_moe_expert_weights_t *weights) {
    fixture_provider_t *provider = opaque;
    if (weights->expert_id < E) provider->releases[weights->expert_id]++;
}

static int record_prefetch(void *opaque, int layer, uint32_t expert_id) {
    fixture_provider_t *provider = opaque;
    if (layer != 1 || expert_id >= E) return -1;
    provider->prefetches[expert_id]++;
    return 0;
}

typedef struct {
    size_t calls;
    size_t multirow_calls;
    size_t max_rows;
} linear_backend_stats_t;

static int record_stage(void *opaque, int layer, uint32_t expert_id) {
    fixture_provider_t *provider = opaque;
    if (layer != 1 || expert_id >= E) return -1;
    provider->stages[expert_id]++;
    return 1;
}

static int record_stage_experts(void *opaque, int layer,
                                const uint32_t *expert_ids, size_t count,
                                const ergo_ejwf_mxfp4_view_t *prefetched_views,
                                const uint8_t *prefetched_valid,
                                uint8_t *staged) {
    fixture_provider_t *provider = opaque;
    (void)prefetched_views;
    (void)prefetched_valid;
    if (layer != 1 || !expert_ids || !staged ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX) return -1;
    provider->stage_batch_calls++;
    for (size_t i = 0; i < count; ++i) {
        if (expert_ids[i] >= E) return -1;
        provider->stages[expert_ids[i]]++;
        staged[i] = 1;
    }
    return 0;
}

static void record_stage_release(void *opaque, int layer, uint32_t expert_id) {
    fixture_provider_t *provider = opaque;
    assert(layer == 1 && expert_id < E);
    provider->stage_releases[expert_id]++;
}

static int mock_bf16_linear(void *user, const ergo_compute_weight_key_t *key,
                            const uint16_t *input, size_t rows,
                            size_t input_width, const uint16_t *weights,
                            size_t output_width, int layout, uint16_t *output) {
    linear_backend_stats_t *stats = user;
    if (!key || !input || !weights || !output || rows == 0) return -1;
    if (layout != ERGO_COMPUTE_WEIGHT_INPUT_MAJOR &&
        layout != ERGO_COMPUTE_WEIGHT_OUTPUT_MAJOR) return -1;
    stats->calls++;
    if (rows > 1) stats->multirow_calls++;
    if (rows > stats->max_rows) stats->max_rows = rows;
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float acc = 0.0f;
            for (size_t in = 0; in < input_width; ++in) {
                size_t wi = layout == ERGO_COMPUTE_WEIGHT_INPUT_MAJOR
                    ? in * output_width + out : out * input_width + in;
                acc += from_bf16(input[row * input_width + in]) *
                       from_bf16(weights[wi]);
            }
            output[row * output_width + out] = to_bf16(acc);
        }
    return 0;
}

static float sigmoid_ref(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float ex = expf(x);
    return ex / (1.0f + ex);
}

static float softplus_ref(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static void rms_pre_ref(const float *x, const float *scale, uint16_t *out) {
    float sum = 0.0f;
    for (size_t h = 0; h < H; ++h) sum += x[h] * x[h];
    float inv = 1.0f / sqrtf(sum / (float)H + 1e-12f);
    for (size_t h = 0; h < H; ++h) out[h] = to_bf16((x[h] * inv) * scale[h]);
}

static void route_reference(const uint16_t *x, const uint16_t *gate,
                            const float *bias, float scale,
                            uint32_t ids[K], float weights[K]) {
    float scores[E], adjusted[E];
    for (size_t e = 0; e < E; ++e) {
        float logit = 0.0f;
        for (size_t h = 0; h < H; ++h)
            logit += from_bf16(x[h]) * from_bf16(gate[h * E + e]);
        scores[e] = sigmoid_ref(logit);
        adjusted[e] = scores[e] + bias[e];
    }
    uint32_t order[E] = {0, 1, 2};
    for (size_t i = 0; i < E; ++i)
        for (size_t j = i + 1; j < E; ++j)
            if (adjusted[order[j]] > adjusted[order[i]] ||
                (adjusted[order[j]] == adjusted[order[i]] && order[j] < order[i])) {
                uint32_t t = order[i]; order[i] = order[j]; order[j] = t;
            }
    float denom = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        ids[k] = order[k];
        denom += scores[ids[k]];
    }
    for (size_t k = 0; k < K; ++k)
        weights[k] = from_bf16(to_bf16((scores[ids[k]] / (denom + 1e-20f)) * scale));
}

static void linear_bf16_ref(const uint16_t *x, size_t rows, size_t in,
                            const uint16_t *w, size_t out, uint16_t *y) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t j = 0; j < out; ++j) {
            float acc = 0.0f;
            for (size_t i = 0; i < in; ++i)
                acc += from_bf16(x[r * in + i]) * from_bf16(w[i * out + j]);
            y[r * out + j] = to_bf16(acc);
        }
}

static void relu2_bf16_ref(uint16_t *x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = from_bf16(x[i]);
        x[i] = to_bf16(v > 0.0f ? v * v : 0.0f);
    }
}

static void norm_bf16_ref(uint16_t *x, size_t rows, size_t hidden,
                          const float *scale) {
    for (size_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (size_t h = 0; h < hidden; ++h) {
            float v = from_bf16(x[r * hidden + h]);
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum / (float)hidden + 1e-12f);
        for (size_t h = 0; h < hidden; ++h) {
            float v = from_bf16(x[r * hidden + h]);
            x[r * hidden + h] = to_bf16((v * inv) * scale[h]);
        }
    }
}

static void expert_ref(const uint16_t *x, const ergo_moe_expert_weights_t *w,
                       uint16_t *out) {
    if (w->format == ERGO_MOE_EXPERT_EJWF) {
        float input[H], mid[I], factor_output[H], rank_scratch[EJWF_RANK];
        for (size_t h = 0; h < H; ++h) input[h] = from_bf16(x[h]);
        assert(ergo_ejwf_factor_forward(input, 1, &w->ejwf,
                mid, I, factor_output, H, rank_scratch,
                EJWF_RANK) == 0);
        for (size_t h = 0; h < H; ++h) out[h] = to_bf16(factor_output[h]);
    } else {
        uint16_t mid[I];
        linear_bf16_ref(x, 1, H, w->up_bf16, I, mid);
        relu2_bf16_ref(mid, I);
        linear_bf16_ref(mid, 1, I, w->down_bf16, H, out);
    }
    norm_bf16_ref(out, 1, H, w->norm_scale_f32);
}

static void shared_ref(const uint16_t *x, const uint16_t *up,
                       const uint16_t *down, const float *scale,
                       uint16_t *out) {
    uint16_t mid[S];
    linear_bf16_ref(x, 1, H, up, S, mid);
    relu2_bf16_ref(mid, S);
    linear_bf16_ref(mid, 1, S, down, H, out);
    norm_bf16_ref(out, 1, H, scale);
}

static void reference_forward(const ergo_moe_layer_weights_t *layer,
                              const ergo_moe_shape_t *shape,
                              const float *residual, size_t rows,
                              fixture_provider_t *provider,
                              uint32_t *ids, float *route_weights,
                              uint16_t *branch_bf16, float *output) {
    for (size_t r = 0; r < rows; ++r) {
        uint16_t x[H];
        rms_pre_ref(residual + r * H, layer->pre_ffn_norm_scale_f32, x);
        route_reference(x, layer->router_gate_bf16, layer->router_bias_f32,
                        shape->routed_scaling_factor,
                        ids + r * K, route_weights + r * K);
        float routed[E][H] = {{0}};
        for (size_t k = 0; k < K; ++k) {
            uint32_t e = ids[r * K + k];
            uint16_t expert_out[H];
            expert_ref(x, &provider->expert[e], expert_out);
            for (size_t h = 0; h < H; ++h)
                routed[k][h] = from_bf16(expert_out[h]) * route_weights[r * K + k];
        }
        uint16_t routed_bf16[H];
        for (size_t h = 0; h < H; ++h) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) sum += routed[k][h];
            routed_bf16[h] = to_bf16(sum);
        }
        uint16_t shared[H];
        shared_ref(x, layer->shared_up_bf16, layer->shared_down_bf16,
                   layer->shared_norm_scale_f32, shared);
        for (size_t h = 0; h < H; ++h)
            branch_bf16[r * H + h] = to_bf16(from_bf16(routed_bf16[h]) + from_bf16(shared[h]));
        float sum_sq = 0.0f;
        for (size_t h = 0; h < H; ++h) {
            float v = from_bf16(branch_bf16[r * H + h]);
            sum_sq += v * v;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)H + shape->rms_norm_eps);
        for (size_t h = 0; h < H; ++h) {
            float branch = (from_bf16(branch_bf16[r * H + h]) * inv) *
                           layer->post_ffn_norm_scale_f32[h];
            float gate = sigmoid_ref(layer->post_ffn_residual_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                                  expf(-0.5f * softplus_ref(layer->post_ffn_residual_scale_f32[h]));
            output[r * H + h] = gate * branch + residual_gate * residual[r * H + h];
        }
    }
}

enum { BATCH_STAGE_EXPERTS = 9, BATCH_STAGE_HIDDEN = 9 };

typedef struct {
    ergo_moe_expert_weights_t experts[BATCH_STAGE_EXPERTS];
    uint16_t up[BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN];
    uint16_t down[BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN];
    float norms[BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN];
    size_t stage_batch_calls;
    size_t stage_batch_sizes[2];
    size_t stage_successes;
    size_t stage_releases[BATCH_STAGE_EXPERTS];
    size_t expert_loads[BATCH_STAGE_EXPERTS];
    size_t expert_releases[BATCH_STAGE_EXPERTS];
    size_t recorded_batches;
    size_t recorded_selected;
    size_t recorded_staged;
    size_t recorded_fallback;
} stage_batch_fixture_t;

static int load_stage_batch_expert(void *opaque, int layer_id,
                                   uint32_t expert_id,
                                   ergo_moe_expert_weights_t *out) {
    stage_batch_fixture_t *p = opaque;
    if (layer_id != 1 || expert_id >= BATCH_STAGE_EXPERTS || !out) return -1;
    p->expert_loads[expert_id]++;
    *out = p->experts[expert_id];
    return 0;
}

static void release_stage_batch_expert(void *opaque,
                                       ergo_moe_expert_weights_t *weights) {
    stage_batch_fixture_t *p = opaque;
    assert(weights->expert_id < BATCH_STAGE_EXPERTS);
    p->expert_releases[weights->expert_id]++;
}

static int stage_batch_experts_fixture(void *opaque, int layer_id,
                                       const uint32_t *expert_ids,
                                       size_t count,
                                       const ergo_ejwf_mxfp4_view_t *prefetched_views,
                                       const uint8_t *prefetched_valid,
                                       uint8_t *staged) {
    stage_batch_fixture_t *p = opaque;
    (void)prefetched_views;
    (void)prefetched_valid;
    if (layer_id != 1 || !expert_ids || !staged || count == 0 ||
        count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX ||
        p->stage_batch_calls >= 2) return -1;
    p->stage_batch_sizes[p->stage_batch_calls++] = count;
    for (size_t i = 0; i < count; ++i) {
        if (expert_ids[i] >= BATCH_STAGE_EXPERTS) return -1;
        staged[i] = expert_ids[i] == BATCH_STAGE_EXPERTS - 1 ? 0 : 1;
        p->stage_successes += staged[i] != 0;
    }
    return 0;
}

static void release_stage_batch_fixture(void *opaque, int layer_id,
                                        uint32_t expert_id) {
    stage_batch_fixture_t *p = opaque;
    assert(layer_id == 1 && expert_id < BATCH_STAGE_EXPERTS);
    p->stage_releases[expert_id]++;
}

static void record_stage_batch_fixture(void *opaque, int layer_id,
                                       size_t selected, size_t staged,
                                       size_t fallback, int rolled_back) {
    stage_batch_fixture_t *p = opaque;
    assert(layer_id == 1 && rolled_back == 0);
    p->recorded_batches++;
    p->recorded_selected = selected;
    p->recorded_staged = staged;
    p->recorded_fallback = fallback;
}

static void test_stage_microbatch_groups(void) {
    stage_batch_fixture_t provider = {0};
    const size_t hidden = BATCH_STAGE_HIDDEN;
    uint16_t router_gate[BATCH_STAGE_HIDDEN * BATCH_STAGE_EXPERTS];
    float router_bias[BATCH_STAGE_EXPERTS] = {0};
    float pre_norm[BATCH_STAGE_HIDDEN], shared_norm[BATCH_STAGE_HIDDEN];
    float post_norm[BATCH_STAGE_HIDDEN], post_gate[BATCH_STAGE_HIDDEN] = {0};
    uint16_t shared_up[BATCH_STAGE_HIDDEN] = {0};
    uint16_t shared_down[BATCH_STAGE_HIDDEN] = {0};
    float residual[BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN] = {0};
    float output[BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN];
    uint32_t routes[BATCH_STAGE_EXPERTS];
    for (size_t h = 0; h < hidden; ++h) {
        pre_norm[h] = shared_norm[h] = post_norm[h] = 1.0f;
        residual[h * hidden + h] = 1.0f;
    }
    for (size_t h = 0; h < hidden; ++h)
        for (size_t e = 0; e < BATCH_STAGE_EXPERTS; ++e)
            router_gate[h * BATCH_STAGE_EXPERTS + e] = to_bf16(h == e ? 1.0f : 0.0f);
    for (size_t e = 0; e < BATCH_STAGE_EXPERTS; ++e) {
        for (size_t h = 0; h < hidden; ++h) {
            provider.up[e * hidden + h] = to_bf16(0.125f);
            provider.down[e * hidden + h] = to_bf16(0.25f);
            provider.norms[e * hidden + h] = 1.0f;
        }
        provider.experts[e] = (ergo_moe_expert_weights_t){
            .expert_id = (uint32_t)e,
            .format = ERGO_MOE_EXPERT_BF16,
            .up_bf16 = provider.up + e * hidden,
            .up_elements = hidden,
            .down_bf16 = provider.down + e * hidden,
            .down_elements = hidden,
            .norm_scale_f32 = provider.norms + e * hidden,
            .norm_elements = hidden,
        };
    }
    ergo_moe_shape_t shape = {
        .hidden = hidden, .intermediate = 1, .shared_intermediate = 1,
        .experts = BATCH_STAGE_EXPERTS, .top_k = 1,
        .rms_norm_eps = 1e-12f, .routed_scaling_factor = 1.0f,
    };
    ergo_moe_layer_weights_t layer = {
        .layer_id = 1,
        .pre_ffn_norm_scale_f32 = pre_norm,
        .router_gate_bf16 = router_gate,
        .router_gate_elements = BATCH_STAGE_HIDDEN * BATCH_STAGE_EXPERTS,
        .router_bias_f32 = router_bias,
        .router_bias_elements = BATCH_STAGE_EXPERTS,
        .shared_up_bf16 = shared_up,
        .shared_up_elements = BATCH_STAGE_HIDDEN,
        .shared_down_bf16 = shared_down,
        .shared_down_elements = BATCH_STAGE_HIDDEN,
        .shared_norm_scale_f32 = shared_norm,
        .shared_norm_elements = BATCH_STAGE_HIDDEN,
        .post_ffn_norm_scale_f32 = post_norm,
        .post_ffn_residual_scale_f32 = post_gate,
        .stage_experts = stage_batch_experts_fixture,
        .release_staged_expert = release_stage_batch_fixture,
        .record_stage_batch = record_stage_batch_fixture,
    };
    ergo_moe_trace_t trace = {
        .expert_ids = routes,
        .expert_ids_capacity = BATCH_STAGE_EXPERTS,
    };
    assert(ergo_moe_forward(&shape, &layer, residual, BATCH_STAGE_EXPERTS,
            load_stage_batch_expert, release_stage_batch_expert, &provider,
            output, BATCH_STAGE_EXPERTS * BATCH_STAGE_HIDDEN, &trace) == 0);
    assert(provider.stage_batch_calls == 2);
    assert(provider.stage_batch_sizes[0] == ERGO_EJWF_MXFP4_STAGE_BATCH_MAX);
    assert(provider.stage_batch_sizes[1] == 1);
    assert(provider.stage_successes == BATCH_STAGE_EXPERTS - 1);
    assert(provider.recorded_batches == 1);
    assert(provider.recorded_selected == BATCH_STAGE_EXPERTS);
    assert(provider.recorded_staged == BATCH_STAGE_EXPERTS - 1);
    assert(provider.recorded_fallback == 1);
    for (size_t e = 0; e < BATCH_STAGE_EXPERTS; ++e) {
        assert(routes[e] == e);
        assert(provider.expert_loads[e] == 1 && provider.expert_releases[e] == 1);
        assert(provider.stage_releases[e] == (e < BATCH_STAGE_EXPERTS - 1));
    }
}

#include "ergo_moe_resident_mxfp4_fixture.h"

int main(void) {
    test_stage_microbatch_groups();
    resident_mxfp4_cpu_test();
    const float pre_scale[H] = {1.0f, 0.75f};
    uint16_t gate_bf16[H * E];
    const float gate_values[H * E] = {
        1.0f, -0.5f, 0.25f,
        0.5f, 1.0f, -1.0f
    };
    for (size_t i = 0; i < H * E; ++i) gate_bf16[i] = to_bf16(gate_values[i]);
    const float bias[E] = {0.0f, 0.6f, -0.5f};
    const uint16_t shared_up_values[H * S] = {
        0x3f80, 0x3f00, 0xbf00, 0x3f80
    };
    const uint16_t shared_down_values[S * H] = {
        0x3f80, 0xbf00, 0x3e80, 0x3f00
    };
    const float shared_norm[H] = {0.8f, 1.2f};
    const float post_norm[H] = {1.1f, 0.7f};
    const float post_gate[H] = {0.2f, -0.7f};
    const float residual[ROWS * H] = {0.5f, -1.25f, 2.0f, 0.25f};

    uint16_t expert_up[E][H * I], expert_down[E][I * H];
    float expert_norm[E][H];
    for (size_t e = 0; e < E; ++e) {
        for (size_t i = 0; i < H * I; ++i)
            expert_up[e][i] = to_bf16((float)((int)(e + i) % 5 - 2) * 0.5f);
        for (size_t i = 0; i < I * H; ++i)
            expert_down[e][i] = to_bf16((float)((int)(2 * e + i) % 7 - 3) * 0.25f);
        for (size_t h = 0; h < H; ++h)
            expert_norm[e][h] = 0.75f + 0.25f * (float)(e + h);
    }

    fixture_provider_t provider;
    memset(&provider, 0, sizeof(provider));
    provider.fail_expert = -1;
    for (size_t e = 0; e < E; ++e) {
        provider.expert[e].expert_id = (uint32_t)e;
        provider.expert[e].up_bf16 = expert_up[e];
        provider.expert[e].up_elements = H * I;
        provider.expert[e].down_bf16 = expert_down[e];
        provider.expert[e].down_elements = I * H;
        provider.expert[e].norm_scale_f32 = expert_norm[e];
        provider.expert[e].norm_elements = H;
    }

    ergo_moe_shape_t shape = {
        .hidden = H, .intermediate = I, .shared_intermediate = S,
        .experts = E, .top_k = K, .rms_norm_eps = 1e-12f,
        .routed_scaling_factor = 1.5f
    };
    ergo_moe_layer_weights_t layer = {
        .layer_id = 1,
        .pre_ffn_norm_scale_f32 = pre_scale,
        .router_gate_bf16 = gate_bf16, .router_gate_elements = H * E,
        .router_bias_f32 = bias, .router_bias_elements = E,
        .shared_up_bf16 = shared_up_values, .shared_up_elements = H * S,
        .shared_down_bf16 = shared_down_values, .shared_down_elements = S * H,
        .shared_norm_scale_f32 = shared_norm, .shared_norm_elements = H,
        .post_ffn_norm_scale_f32 = post_norm,
        .post_ffn_residual_scale_f32 = post_gate,
        .prefetch_expert = record_prefetch,
        .stage_expert = record_stage,
        .stage_experts = record_stage_experts,
        .release_staged_expert = record_stage_release
    };

    uint32_t ids[ROWS * K], ref_ids[ROWS * K];
    float weights[ROWS * K], ref_weights[ROWS * K];
    uint16_t branch[ROWS * H], ref_branch[ROWS * H];
    float output[ROWS * H], ref_output[ROWS * H];
    float traced_pre_ffn[ROWS * H], traced_post_norm[ROWS * H];
    uint16_t traced_norm_input[ROWS * H], traced_expert_outputs[ROWS * K * H];
    uint16_t traced_routed[ROWS * H], traced_shared[ROWS * H];
    ergo_moe_trace_t trace = {
        .expert_ids = ids, .expert_ids_capacity = ROWS * K,
        .route_weights_f32 = weights, .route_weights_capacity = ROWS * K,
        .pre_ffn_residual_f32 = traced_pre_ffn,
        .pre_ffn_residual_capacity = ROWS * H,
        .normalized_input_bf16 = traced_norm_input,
        .normalized_input_capacity = ROWS * H,
        .expert_outputs_bf16 = traced_expert_outputs,
        .expert_outputs_capacity = ROWS * K * H,
        .routed_branch_bf16 = traced_routed,
        .routed_branch_capacity = ROWS * H,
        .shared_branch_bf16 = traced_shared,
        .shared_branch_capacity = ROWS * H,
        .branch_bf16 = branch, .branch_capacity = ROWS * H,
        .post_ffn_normalized_f32 = traced_post_norm,
        .post_ffn_normalized_capacity = ROWS * H
    };

    assert(ergo_moe_forward(&shape, &layer, residual, ROWS,
            load_expert, release_expert, &provider,
            output, ROWS * H, &trace) == 0);
    assert(trace.timing.total_ns > 0);
    assert(trace.timing.preprocess_router_ns > 0);
    assert(trace.timing.prefetch_ns > 0);
    assert(trace.timing.stage_ns > 0);
    assert(provider.stage_batch_calls > 0);
    assert(trace.timing.active_expert_gather_ns > 0);
    assert(trace.timing.expert_load_ns > 0);
    assert(trace.timing.expert_forward_ns > 0);
    assert(trace.timing.expert_scatter_ns > 0);
    assert(trace.timing.shared_forward_ns > 0);
    assert(trace.timing.routed_mix_post_norm_ns > 0);
    unsigned prefetch_total = 0;
    for (size_t expert = 0; expert < E; ++expert) {
        int selected = 0;
        for (size_t route = 0; route < ROWS * K; ++route)
            if (ids[route] == expert) selected = 1;
        assert(provider.prefetches[expert] <= 1);
        assert(provider.stages[expert] <= 1);
        assert(provider.stage_releases[expert] == provider.stages[expert]);
        if (provider.prefetches[expert] || provider.stages[expert])
            assert(selected);
        prefetch_total += provider.prefetches[expert];
    }
    assert(prefetch_total <= 2);
    for (size_t r = 0; r < ROWS; ++r) {
        uint16_t expected_norm[H];
        rms_pre_ref(residual + r * H, pre_scale, expected_norm);
        assert(memcmp(traced_pre_ffn + r * H, residual + r * H, H * sizeof(float)) == 0);
        assert(memcmp(traced_norm_input + r * H, expected_norm, sizeof(expected_norm)) == 0);
        for (size_t h = 0; h < H; ++h) assert(isfinite(traced_post_norm[r * H + h]));
    }
    for (size_t i = 0; i < ROWS * K * H; ++i)
        assert((traced_expert_outputs[i] & 0x7f80u) != 0x7f80u);
    reference_forward(&layer, &shape, residual, ROWS, &provider,
                      ref_ids, ref_weights, ref_branch, ref_output);
    for (size_t i = 0; i < ROWS * K; ++i) {
        assert(ids[i] == ref_ids[i]);
        assert(fabsf(weights[i] - ref_weights[i]) < 1e-7f);
    }
    int bias_changed_selection = 0;
    const float zero_bias[E] = {0.0f, 0.0f, 0.0f};
    for (size_t row = 0; row < ROWS; ++row) {
        uint16_t normalized[H];
        uint32_t unbiased_ids[K];
        float unbiased_weights[K];
        rms_pre_ref(residual + row * H, pre_scale, normalized);
        route_reference(normalized, gate_bf16, zero_bias, shape.routed_scaling_factor,
                        unbiased_ids, unbiased_weights);
        for (size_t slot = 0; slot < K; ++slot)
            if (unbiased_ids[slot] != ids[row * K + slot]) bias_changed_selection = 1;
        assert(fabsf(weights[row * K] + weights[row * K + 1] -
                     shape.routed_scaling_factor) < 0.01f);
    }
    assert(bias_changed_selection);
    for (size_t i = 0; i < ROWS * H; ++i) {
        assert(branch[i] == ref_branch[i]);
        assert(fabsf(output[i] - ref_output[i]) < 1e-6f);
    }

    /* Fixed-route replay must reproduce the naturally routed BF16 block. */
    uint32_t forced_ids[ROWS * K];
    float forced_weights[ROWS * K];
    uint16_t forced_norm[ROWS * H], forced_expert_outputs[ROWS * K * H];
    uint16_t forced_routed[ROWS * H], forced_shared[ROWS * H], forced_branch[ROWS * H];
    float forced_pre_ffn[ROWS * H], forced_post_norm[ROWS * H], forced_output[ROWS * H];
    ergo_moe_trace_t forced_trace = {
        .expert_ids = forced_ids, .expert_ids_capacity = ROWS * K,
        .route_weights_f32 = forced_weights, .route_weights_capacity = ROWS * K,
        .pre_ffn_residual_f32 = forced_pre_ffn,
        .pre_ffn_residual_capacity = ROWS * H,
        .normalized_input_bf16 = forced_norm, .normalized_input_capacity = ROWS * H,
        .expert_outputs_bf16 = forced_expert_outputs,
        .expert_outputs_capacity = ROWS * K * H,
        .routed_branch_bf16 = forced_routed, .routed_branch_capacity = ROWS * H,
        .shared_branch_bf16 = forced_shared, .shared_branch_capacity = ROWS * H,
        .branch_bf16 = forced_branch, .branch_capacity = ROWS * H,
        .post_ffn_normalized_f32 = forced_post_norm,
        .post_ffn_normalized_capacity = ROWS * H
    };
    memset(provider.loads, 0, sizeof(provider.loads));
    memset(provider.releases, 0, sizeof(provider.releases));
    assert(ergo_moe_forward_forced_routes(&shape, &layer, residual, ROWS,
            ids, ROWS * K, weights, ROWS * K, load_expert, release_expert,
            &provider, forced_output, ROWS * H, &forced_trace) == 0);
    assert(memcmp(forced_ids, ids, sizeof(ids)) == 0);
    assert(memcmp(forced_weights, weights, sizeof(weights)) == 0);
    assert(memcmp(forced_pre_ffn, traced_pre_ffn, sizeof(forced_pre_ffn)) == 0);
    assert(memcmp(forced_norm, traced_norm_input, sizeof(forced_norm)) == 0);
    assert(memcmp(forced_expert_outputs, traced_expert_outputs,
                  sizeof(forced_expert_outputs)) == 0);
    assert(memcmp(forced_routed, traced_routed, sizeof(forced_routed)) == 0);
    assert(memcmp(forced_shared, traced_shared, sizeof(forced_shared)) == 0);
    assert(memcmp(forced_branch, branch, sizeof(forced_branch)) == 0);
    assert(memcmp(forced_post_norm, traced_post_norm, sizeof(forced_post_norm)) == 0);
    assert(memcmp(forced_output, output, sizeof(forced_output)) == 0);
    uint32_t duplicate_ids[ROWS * K];
    memcpy(duplicate_ids, ids, sizeof(ids));
    duplicate_ids[1] = duplicate_ids[0];
    assert(ergo_moe_forward_forced_routes(&shape, &layer, residual, ROWS,
            duplicate_ids, ROWS * K, weights, ROWS * K, load_expert,
            release_expert, &provider, forced_output, ROWS * H, NULL) != 0);
    for (size_t e = 0; e < E; ++e)
        assert(provider.loads[e] == provider.releases[e]);

    for (size_t e = 0; e < E; ++e) {
        int selected = 0;
        for (size_t i = 0; i < ROWS * K; ++i) if (ids[i] == e) selected = 1;
        assert(provider.loads[e] == (unsigned)selected);
        assert(provider.loads[e] == provider.releases[e]);
    }

    uint16_t zero_router[H * E] = {0};
    const float same_routes_bias[E] = {1.0f, 0.5f, -1.0f};
    ergo_moe_layer_weights_t batch_layer = layer;
    batch_layer.router_gate_bf16 = zero_router;
    batch_layer.router_bias_f32 = same_routes_bias;
    fixture_provider_t batch_provider = provider;
    memset(batch_provider.loads, 0, sizeof(batch_provider.loads));
    memset(batch_provider.releases, 0, sizeof(batch_provider.releases));
    float batch_cpu_output[ROWS * H], batch_backend_output[ROWS * H];
    assert(ergo_moe_forward(&shape, &batch_layer, residual, ROWS,
            load_expert, release_expert, &batch_provider,
            batch_cpu_output, ROWS * H, NULL) == 0);
    memset(batch_provider.loads, 0, sizeof(batch_provider.loads));
    memset(batch_provider.releases, 0, sizeof(batch_provider.releases));
    linear_backend_stats_t linear_stats = {0};
    ergo_compute_backend_t batch_backend = {
        .user = &linear_stats,
        .bf16_linear = mock_bf16_linear,
    };
    assert(ergo_moe_forward_with_backend(&shape, &batch_layer, residual, ROWS,
            load_expert, release_expert, &batch_provider,
            batch_backend_output, ROWS * H, NULL, &batch_backend) == 0);
    assert(memcmp(batch_cpu_output, batch_backend_output,
                  sizeof(batch_cpu_output)) == 0);
    assert(linear_stats.multirow_calls == 6 && linear_stats.max_rows == ROWS);
    assert(batch_provider.loads[0] == 1 && batch_provider.releases[0] == 1);
    assert(batch_provider.loads[1] == 1 && batch_provider.releases[1] == 1);
    assert(batch_provider.loads[2] == 0 && batch_provider.releases[2] == 0);

    /* EJWF factors enter the same routed/shared block, retaining base norms. */
    uint16_t a_up[E][H], a_down_t[E][H], b_shared[E][I];
    ergo_ejwf_view_t views[E];
    fixture_provider_t candidate_provider = provider;
    memset(candidate_provider.loads, 0, sizeof(candidate_provider.loads));
    memset(candidate_provider.releases, 0, sizeof(candidate_provider.releases));
    for (size_t e = 0; e < E; ++e) {
        for (size_t h = 0; h < H; ++h) {
            a_up[e][h] = to_bf16(0.25f * (float)(e + h + 1));
            a_down_t[e][h] = to_bf16(0.2f * (float)(2 * e + h + 1));
        }
        for (size_t i = 0; i < I; ++i)
            b_shared[e][i] = to_bf16(0.15f * (float)(e + i + 1));
        views[e] = (ergo_ejwf_view_t){
            .header = {
                .version = ERGO_EJWF_VERSION,
                .header_size = ERGO_EJWF_HEADER_BYTES,
                .layer = 1, .expert_id = (uint32_t)e,
                .hidden = H, .intermediate = I, .rank = 1,
                .method = ERGO_EJWF_METHOD_RELU2_EXPECTED_DERIVATIVE,
                .dtype = ERGO_EJWF_DTYPE_BF16,
                .a_up_bytes = H * sizeof(uint16_t),
                .a_down_t_bytes = H * sizeof(uint16_t),
                .b_shared_bytes = I * sizeof(uint16_t),
            },
            .file_size = ERGO_EJWF_HEADER_BYTES + 2 * H * sizeof(uint16_t) +
                         I * sizeof(uint16_t),
            .a_up_bf16 = a_up[e], .a_down_t_bf16 = a_down_t[e],
            .b_shared_bf16 = b_shared[e],
        };
        candidate_provider.expert[e].format = ERGO_MOE_EXPERT_EJWF;
        candidate_provider.expert[e].up_bf16 = NULL;
        candidate_provider.expert[e].up_elements = 0;
        candidate_provider.expert[e].down_bf16 = NULL;
        candidate_provider.expert[e].down_elements = 0;
        candidate_provider.expert[e].ejwf = views[e];
    }
    uint32_t candidate_ids[ROWS * K], candidate_ref_ids[ROWS * K];
    float candidate_weights[ROWS * K], candidate_ref_weights[ROWS * K];
    uint16_t candidate_branch[ROWS * H], candidate_ref_branch[ROWS * H];
    float candidate_output[ROWS * H], candidate_ref_output[ROWS * H];
    ergo_moe_trace_t candidate_trace = {
        .expert_ids = candidate_ids, .expert_ids_capacity = ROWS * K,
        .route_weights_f32 = candidate_weights, .route_weights_capacity = ROWS * K,
        .branch_bf16 = candidate_branch, .branch_capacity = ROWS * H
    };
    assert(ergo_moe_forward(&shape, &layer, residual, ROWS,
            load_expert, release_expert, &candidate_provider,
            candidate_output, ROWS * H, &candidate_trace) == 0);
    reference_forward(&layer, &shape, residual, ROWS, &candidate_provider,
            candidate_ref_ids, candidate_ref_weights, candidate_ref_branch,
            candidate_ref_output);
    assert(memcmp(candidate_ids, candidate_ref_ids, sizeof(candidate_ids)) == 0);
    for (size_t i = 0; i < ROWS * K; ++i)
        assert(fabsf(candidate_weights[i] - candidate_ref_weights[i]) < 1e-7f);
    assert(memcmp(candidate_branch, candidate_ref_branch, sizeof(candidate_branch)) == 0);
    for (size_t i = 0; i < ROWS * H; ++i)
        assert(fabsf(candidate_output[i] - candidate_ref_output[i]) < 1e-6f);
    assert(memcmp(candidate_branch, branch, sizeof(branch)) != 0);
    uint32_t candidate_fixed_ids[ROWS * K];
    float candidate_fixed_weights[ROWS * K];
    uint16_t candidate_natural_branch[ROWS * H];
    float candidate_natural_output[ROWS * H], candidate_forced_output[ROWS * H];
    memcpy(candidate_fixed_ids, candidate_ids, sizeof(candidate_ids));
    memcpy(candidate_fixed_weights, candidate_weights, sizeof(candidate_weights));
    memcpy(candidate_natural_branch, candidate_branch, sizeof(candidate_branch));
    memcpy(candidate_natural_output, candidate_output, sizeof(candidate_output));
    assert(ergo_moe_forward_forced_routes(&shape, &layer, residual, ROWS,
            candidate_fixed_ids, ROWS * K, candidate_fixed_weights, ROWS * K,
            load_expert, release_expert, &candidate_provider,
            candidate_forced_output, ROWS * H, &candidate_trace) == 0);
    assert(memcmp(candidate_ids, candidate_fixed_ids, sizeof(candidate_ids)) == 0);
    assert(memcmp(candidate_weights, candidate_fixed_weights, sizeof(candidate_weights)) == 0);
    assert(memcmp(candidate_branch, candidate_natural_branch, sizeof(candidate_branch)) == 0);
    assert(memcmp(candidate_forced_output, candidate_natural_output,
                  sizeof(candidate_forced_output)) == 0);
    for (size_t e = 0; e < E; ++e)
        assert(candidate_provider.loads[e] == candidate_provider.releases[e]);

    assert(ergo_moe_forward(&shape, &layer, residual, 0,
            load_expert, release_expert, &provider,
            output, ROWS * H, &trace) != 0);
    trace.expert_ids_capacity = 1;
    assert(ergo_moe_forward(&shape, &layer, residual, ROWS,
            load_expert, release_expert, &provider,
            output, ROWS * H, &trace) != 0);

    provider.fail_expert = (int)ids[0];
    assert(ergo_moe_forward(&shape, &layer, residual, ROWS,
            load_expert, release_expert, &provider,
            output, ROWS * H, NULL) != 0);
    for (size_t e = 0; e < E; ++e) assert(provider.loads[e] == provider.releases[e]);

    uint16_t nonfinite_gate[H * E];
    memcpy(nonfinite_gate, gate_bf16, sizeof(nonfinite_gate));
    nonfinite_gate[0] = 0x7f80u;
    ergo_moe_layer_weights_t invalid_layer = layer;
    invalid_layer.router_gate_bf16 = nonfinite_gate;
    assert(ergo_moe_forward(&shape, &invalid_layer, residual, ROWS,
            load_expert, release_expert, &provider,
            output, ROWS * H, NULL) != 0);

    /* Verify the sparse-layer dispatcher composes attention then MoE and
     * carries the same per-layer KV state through the combined call. */
    uint16_t attention_qkv[3 * H * H], attention_out[H * H];
    for (size_t i = 0; i < 3 * H * H; ++i)
        attention_qkv[i] = to_bf16((float)((int)(i % 7) - 3) * 0.125f);
    for (size_t i = 0; i < H * H; ++i)
        attention_out[i] = to_bf16((float)((int)(i % 5) - 2) * 0.25f);
    const float attention_norm[H] = {1.0f, 0.8f};
    const float attention_head_norm[H] = {0.9f, 1.1f};
    const float attention_post_norm[H] = {0.75f, 1.25f};
    const float attention_gate[H] = {-0.25f, 0.5f};
    ergo_attention_shape_t attention_shape = {
        .hidden = H, .query_heads = 1, .kv_heads = 1, .head_dim = H,
        .sliding_window = 0, .rope_theta = 10000.0,
        .rms_norm_eps = 1e-12f, .use_rope = 0
    };
    ergo_attention_weights_t attention_weights = {
        .input_norm_scale_f32 = attention_norm,
        .qkv_weight_bf16 = attention_qkv,
        .qkv_weight_elements = 3 * H * H,
        .q_norm_scale_f32 = attention_head_norm,
        .k_norm_scale_f32 = attention_head_norm,
        .output_weight_bf16 = attention_out,
        .output_weight_elements = H * H,
        .post_norm_scale_f32 = attention_post_norm,
        .residual_gate_scale_f32 = attention_gate
    };
    const uint64_t layer_positions[ROWS] = {0, 1};
    const uint8_t layer_valid[ROWS] = {1, 1};
    ergo_kv_cache_t expected_cache, actual_cache;
    assert(ergo_kv_cache_init(&expected_cache, 1, H, ROWS, 0) == 0);
    assert(ergo_kv_cache_init(&actual_cache, 1, H, ROWS, 0) == 0);
    float after_attention[ROWS * H], expected_layer[ROWS * H], actual_layer[ROWS * H];
    uint32_t expected_ids[ROWS * K], actual_ids[ROWS * K];
    float expected_weights[ROWS * K], actual_weights[ROWS * K];
    uint16_t expected_branch[ROWS * H], actual_branch[ROWS * H];
    ergo_moe_trace_t expected_trace = {
        .expert_ids = expected_ids, .expert_ids_capacity = ROWS * K,
        .route_weights_f32 = expected_weights, .route_weights_capacity = ROWS * K,
        .branch_bf16 = expected_branch, .branch_capacity = ROWS * H
    };
    ergo_moe_trace_t actual_trace = {
        .expert_ids = actual_ids, .expert_ids_capacity = ROWS * K,
        .route_weights_f32 = actual_weights, .route_weights_capacity = ROWS * K,
        .branch_bf16 = actual_branch, .branch_capacity = ROWS * H
    };
    fixture_provider_t expected_provider = provider, actual_provider = provider;
    expected_provider.fail_expert = actual_provider.fail_expert = -1;
    memset(expected_provider.loads, 0, sizeof(expected_provider.loads));
    memset(expected_provider.releases, 0, sizeof(expected_provider.releases));
    memset(actual_provider.loads, 0, sizeof(actual_provider.loads));
    memset(actual_provider.releases, 0, sizeof(actual_provider.releases));
    assert(ergo_attention_forward(&attention_shape, &attention_weights,
            residual, layer_positions, layer_positions, layer_valid,
            ROWS, &expected_cache,
            after_attention, ROWS * H) == 0);
    assert(ergo_moe_forward(&shape, &layer, after_attention, ROWS,
            load_expert, release_expert, &expected_provider,
            expected_layer, ROWS * H, &expected_trace) == 0);
    assert(ergo_sparse_decoder_layer_forward(&attention_shape, &attention_weights,
            &shape, &layer, residual, layer_positions, layer_positions,
            layer_valid, ROWS,
            &actual_cache, load_expert, release_expert, &actual_provider,
            actual_layer, ROWS * H, &actual_trace) == 0);
    assert(memcmp(expected_layer, actual_layer, sizeof(actual_layer)) == 0);
    assert(memcmp(expected_ids, actual_ids, sizeof(actual_ids)) == 0);
    assert(memcmp(expected_weights, actual_weights, sizeof(actual_weights)) == 0);
    assert(memcmp(expected_branch, actual_branch, sizeof(actual_branch)) == 0);
    assert(expected_cache.count == actual_cache.count);
    for (size_t i = 0; i < ROWS; ++i) {
        uint16_t expected_k[H], expected_v[H], actual_k[H], actual_v[H];
        uint64_t expected_pos, actual_pos;
        uint8_t expected_valid, actual_valid;
        assert(ergo_kv_cache_get(&expected_cache, i, &expected_pos,
                &expected_valid, expected_k, expected_v) == 0);
        assert(ergo_kv_cache_get(&actual_cache, i, &actual_pos,
                &actual_valid, actual_k, actual_v) == 0);
        assert(expected_pos == actual_pos && expected_valid == actual_valid);
        assert(memcmp(expected_k, actual_k, sizeof(actual_k)) == 0);
        assert(memcmp(expected_v, actual_v, sizeof(actual_v)) == 0);
    }
    ergo_kv_cache_free(&expected_cache);
    ergo_kv_cache_free(&actual_cache);

    puts("Ergo sparse MoE and decoder-layer fixtures passed");
    return 0;
}
