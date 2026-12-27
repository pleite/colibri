#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "moe_cpu.h"
#include "formats/ejwf_factor_cpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ERGO_MOE_EJWF_RANK_MAX 512

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t elapsed_ns(uint64_t start, uint64_t end) {
    return end >= start ? end - start : 0;
}


static int checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int all_finite_f32(const float *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(values[i])) return 0;
    return 1;
}

static int all_finite_bf16(const uint16_t *values, size_t count) {
    if (!values) return 0;
    for (size_t i = 0; i < count; ++i)
        if ((values[i] & 0x7f80u) == 0x7f80u) return 0;
    return 1;
}

static float sigmoid_f32(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    float exp_value = expf(value);
    return exp_value / (1.0f + exp_value);
}

static float softplus_f32(float value) {
    return fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
}

static void rms_norm_f32_to_bf16(const float *input, const float *scale,
                                 size_t hidden, float eps, uint16_t *output) {
    float sum_sq = 0.0f;
    for (size_t h = 0; h < hidden; ++h) sum_sq += input[h] * input[h];
    float inv = 1.0f / sqrtf(sum_sq / (float)hidden + eps);
    for (size_t h = 0; h < hidden; ++h)
        output[h] = f32_to_bf16((input[h] * inv) * scale[h]);
}

static void rms_norm_bf16_to_bf16(const uint16_t *input, const float *scale,
                                  size_t hidden, float eps, uint16_t *output) {
    float sum_sq = 0.0f;
    for (size_t h = 0; h < hidden; ++h) {
        float value = bf16_to_f32(input[h]);
        sum_sq += value * value;
    }
    float inv = 1.0f / sqrtf(sum_sq / (float)hidden + eps);
    for (size_t h = 0; h < hidden; ++h) {
        float value = bf16_to_f32(input[h]);
        output[h] = f32_to_bf16((value * inv) * scale[h]);
    }
}

static int linear_bf16_rows(const ergo_compute_backend_t *backend,
                             const ergo_compute_weight_key_t *key,
                             const uint16_t *input, size_t rows,
                             size_t input_width, const uint16_t *weights,
                             size_t output_width, uint16_t *output) {
    if (backend && backend->bf16_linear)
        return backend->bf16_linear(backend->user, key, input, rows, input_width,
                weights, output_width, ERGO_COMPUTE_WEIGHT_INPUT_MAJOR, output);
    if (!weights) return -1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t out = 0; out < output_width; ++out) {
            float acc = 0.0f;
            for (size_t in = 0; in < input_width; ++in)
                acc += bf16_to_f32(input[row * input_width + in]) *
                       bf16_to_f32(weights[in * output_width + out]);
            output[row * output_width + out] = f32_to_bf16(acc);
        }
    return 0;
}

static void relu2_bf16(uint16_t *values, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        float value = bf16_to_f32(values[i]);
        values[i] = f32_to_bf16(value > 0.0f ? value * value : 0.0f);
    }
}

static int expert_forward_rows(const ergo_moe_shape_t *shape, int layer_id,
                               const ergo_compute_backend_t *backend,
                               const uint16_t *input, size_t rows,
                               const ergo_moe_expert_weights_t *expert,
                               uint16_t *intermediate, uint16_t *output,
                               float *factor_input, float *factor_mid,
                               float *factor_output, float *rank_scratch) {
    size_t input_count, intermediate_count;
    if (!shape || !input || !expert || !intermediate || !output || rows == 0 ||
        !checked_mul(rows, shape->hidden, &input_count) ||
        !checked_mul(rows, shape->intermediate, &intermediate_count)) return -1;
    if (expert->format == ERGO_MOE_EXPERT_BF16) {
        ergo_compute_weight_key_t up_key = {
            .layer_id = layer_id, .expert_id = (int32_t)expert->expert_id,
            .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_UP,
        };
        ergo_compute_weight_key_t down_key = {
            .layer_id = layer_id, .expert_id = (int32_t)expert->expert_id,
            .tensor_id = ERGO_COMPUTE_TENSOR_EXPERT_DOWN,
        };
        if (linear_bf16_rows(backend, &up_key, input, rows, shape->hidden,
                expert->up_bf16, shape->intermediate, intermediate) != 0 ||
            !all_finite_bf16(intermediate, intermediate_count)) return -1;
        relu2_bf16(intermediate, intermediate_count);
        if (!all_finite_bf16(intermediate, intermediate_count) ||
            linear_bf16_rows(backend, &down_key, intermediate, rows,
                shape->intermediate, expert->down_bf16, shape->hidden, output) != 0 ||
            !all_finite_bf16(output, input_count)) return -1;
    } else if (expert->format == ERGO_MOE_EXPERT_EJWF ||
               expert->format == ERGO_MOE_EXPERT_EJWF_MXFP4) {
        if (expert->format == ERGO_MOE_EXPERT_EJWF_MXFP4) {
            if (!backend || !backend->ejwf_mxfp4_factor_forward ||
                backend->ejwf_mxfp4_factor_forward(backend->user,
                    &expert->ejwf_mxfp4, input, rows, factor_output,
                    input_count) != 0) return -1;
        } else if (backend && backend->ejwf_factor_forward) {
            if (backend->ejwf_factor_forward(backend->user, &expert->ejwf,
                    input, rows, factor_output, input_count) != 0) return -1;
        } else {
            if (!factor_input || !factor_mid || !factor_output || !rank_scratch)
                return -1;
            for (size_t i = 0; i < input_count; ++i)
                factor_input[i] = bf16_to_f32(input[i]);
            if (ergo_ejwf_factor_forward(factor_input, rows, &expert->ejwf,
                    factor_mid, intermediate_count, factor_output, input_count,
                    rank_scratch, ERGO_MOE_EJWF_RANK_MAX) != 0) return -1;
        }
        for (size_t i = 0; i < input_count; ++i) {
            if (!isfinite(factor_output[i])) return -1;
            output[i] = f32_to_bf16(factor_output[i]);
        }
    } else {
        return -1;
    }
    for (size_t row = 0; row < rows; ++row)
        rms_norm_bf16_to_bf16(output + row * shape->hidden,
            expert->norm_scale_f32, shape->hidden,
            shape->rms_norm_eps, output + row * shape->hidden);
    return 0;
}

static int shared_forward_rows(const ergo_moe_shape_t *shape, int layer_id,
                               const ergo_compute_backend_t *backend,
                               const ergo_moe_layer_weights_t *layer,
                               const uint16_t *input, size_t rows,
                               uint16_t *intermediate, uint16_t *output) {
    size_t hidden_count, intermediate_count;
    if (!checked_mul(rows, shape->hidden, &hidden_count) ||
        !checked_mul(rows, shape->shared_intermediate, &intermediate_count)) return -1;
    ergo_compute_weight_key_t up_key = {
        .layer_id = layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_SHARED_UP,
    };
    ergo_compute_weight_key_t down_key = {
        .layer_id = layer_id, .expert_id = -1,
        .tensor_id = ERGO_COMPUTE_TENSOR_SHARED_DOWN,
    };
    if (linear_bf16_rows(backend, &up_key, input, rows, shape->hidden,
            layer->shared_up_bf16, shape->shared_intermediate, intermediate) != 0 ||
        !all_finite_bf16(intermediate, intermediate_count)) return -1;
    relu2_bf16(intermediate, intermediate_count);
    if (!all_finite_bf16(intermediate, intermediate_count) ||
        linear_bf16_rows(backend, &down_key, intermediate, rows,
            shape->shared_intermediate, layer->shared_down_bf16,
            shape->hidden, output) != 0 || !all_finite_bf16(output, hidden_count))
        return -1;
    for (size_t row = 0; row < rows; ++row)
        rms_norm_bf16_to_bf16(output + row * shape->hidden,
            layer->shared_norm_scale_f32, shape->hidden,
            shape->rms_norm_eps, output + row * shape->hidden);
    return 0;
}

static int route_row(const ergo_moe_shape_t *shape,
                     const ergo_moe_layer_weights_t *layer,
                     const uint16_t *input,
                     uint32_t *ids, float *weights) {
    float scores[256];
    float adjusted[256];
    uint8_t selected[256] = {0};
    if (shape->experts > sizeof(scores) / sizeof(scores[0])) return -1;
    int invalid_score = 0;
#pragma omp parallel for schedule(static) reduction(|:invalid_score)
    for (int expert_index = 0; expert_index < (int)shape->experts; ++expert_index) {
        size_t expert = (size_t)expert_index;
        float logit = 0.0f;
        for (size_t h = 0; h < shape->hidden; ++h)
            logit += bf16_to_f32(input[h]) *
                     bf16_to_f32(layer->router_gate_bf16[h * shape->experts + expert]);
        scores[expert] = sigmoid_f32(logit);
        adjusted[expert] = scores[expert] + layer->router_bias_f32[expert];
        if (!isfinite(scores[expert]) || !isfinite(adjusted[expert]))
            invalid_score = 1;
    }
    if (invalid_score) return -1;
    for (size_t slot = 0; slot < shape->top_k; ++slot) {
        size_t best = shape->experts;
        for (size_t expert = 0; expert < shape->experts; ++expert) {
            if (selected[expert]) continue;
            if (best == shape->experts || adjusted[expert] > adjusted[best] ||
                (adjusted[expert] == adjusted[best] && expert < best)) best = expert;
        }
        if (best == shape->experts) return -1;
        ids[slot] = (uint32_t)best;
        selected[best] = 1;
    }
    float denominator = 0.0f;
    for (size_t slot = 0; slot < shape->top_k; ++slot)
        denominator += scores[ids[slot]];
    if (!isfinite(denominator) || denominator <= 0.0f) return -1;
    for (size_t slot = 0; slot < shape->top_k; ++slot) {
        float raw_weight = (scores[ids[slot]] / (denominator + 1e-20f)) *
                           shape->routed_scaling_factor;
        if (!isfinite(raw_weight)) return -1;
        /* The model casts top-k weights to the BF16 branch dtype, then back to FP32. */
        weights[slot] = bf16_to_f32(f32_to_bf16(raw_weight));
    }
    return 0;
}

static int validate_expert(const ergo_moe_shape_t *shape, int layer_id,
                           uint32_t expert_id,
                           const ergo_moe_expert_weights_t *weights) {
    size_t up_count, down_count, hidden_rank, rank_intermediate;
    if (!weights || weights->expert_id != expert_id || !weights->norm_scale_f32 ||
        !checked_mul(shape->hidden, shape->intermediate, &up_count) ||
        !checked_mul(shape->intermediate, shape->hidden, &down_count) ||
        weights->norm_elements != shape->hidden ||
        !all_finite_f32(weights->norm_scale_f32, shape->hidden)) return 0;
    if (weights->format == ERGO_MOE_EXPERT_BF16) {
        int up_valid = weights->up_bf16
            ? weights->up_elements == up_count &&
              all_finite_bf16(weights->up_bf16, up_count)
            : weights->up_device_cached && weights->up_elements == up_count;
        int down_valid = weights->down_bf16
            ? weights->down_elements == down_count &&
              all_finite_bf16(weights->down_bf16, down_count)
            : weights->down_device_cached && weights->down_elements == down_count;
        return up_valid && down_valid;
    }
    if (weights->format == ERGO_MOE_EXPERT_EJWF_MXFP4) {
        const ergo_ejwf_mxfp4_view_t *view = &weights->ejwf_mxfp4;
        const ergo_ejwf_mxfp4_header_t *header = &view->header;
        if (header->layer != (uint32_t)layer_id ||
            header->expert_id != expert_id || header->hidden != shape->hidden ||
            header->intermediate != shape->intermediate || header->rank != 512 ||
            ergo_ejwf_mxfp4_validate_header(header, 0) != 0) return 0;
        if (weights->ejwf_mxfp4_device_cached)
            return view->packed_data == NULL && view->packed_bytes == 0;
        return ergo_ejwf_mxfp4_validate_view_structure(view) == 0;
    }
    if (weights->format != ERGO_MOE_EXPERT_EJWF) return 0;

    const ergo_ejwf_view_t *view = &weights->ejwf;
    size_t rank = view->header.rank;
    if (view->header.layer != (uint32_t)layer_id ||
        view->header.expert_id != expert_id ||
        view->header.hidden != shape->hidden ||
        view->header.intermediate != shape->intermediate ||
        rank == 0 || rank > ERGO_MOE_EJWF_RANK_MAX ||
        !checked_mul(shape->hidden, rank, &hidden_rank) ||
        !checked_mul(rank, shape->intermediate, &rank_intermediate) ||
        ((!view->a_up_bf16 || !view->a_down_t_bf16 || !view->b_shared_bf16) &&
         !weights->ejwf_device_cached) ||
        ((!weights->ejwf_device_cached) &&
         (!all_finite_bf16(view->a_up_bf16, hidden_rank) ||
          !all_finite_bf16(view->a_down_t_bf16, hidden_rank) ||
          !all_finite_bf16(view->b_shared_bf16, rank_intermediate)))) return 0;
    return 1;
}

static int ejwf_mxfp4_moe_forward_resident(
    const ergo_moe_shape_t *shape, const ergo_moe_layer_weights_t *layer,
    const uint16_t *normalized_inputs, size_t rows,
    const uint32_t *route_ids, const float *route_weights,
    const uint8_t *active_experts, ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    uint16_t *routed_output, uint16_t *route_outputs,
    ergo_moe_trace_t *trace, const ergo_compute_backend_t *backend) {
    uint32_t selected[256];
    size_t selected_count = 0;
    for (uint32_t expert_id = 0; expert_id < shape->experts; ++expert_id)
        if (active_experts[expert_id]) selected[selected_count++] = expert_id;

    uint64_t begin = backend->ejwf_mxfp4_moe_begin(backend->user,
        normalized_inputs, rows, shape->hidden, shape->top_k,
        shape->rms_norm_eps, route_weights);
    if (begin == 1) return 1;
    if (begin != 0) {
        (void)backend->ejwf_mxfp4_moe_abort(backend->user);
        return -1;
    }

    size_t route_count = rows * shape->top_k;
    ergo_ejwf_mxfp4_view_t prefetched_views[
        ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    uint8_t prefetched_valid[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
    size_t prefetched_count = 0;
    int have_prefetched = 0;
    for (size_t offset = 0; offset < selected_count;) {
        size_t count = selected_count - offset;
        if (count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX)
            count = ERGO_EJWF_MXFP4_STAGE_BATCH_MAX;
        uint64_t stage_group_start = trace ? monotonic_ns() : 0;
        uint8_t staged[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
        if (layer->release_staged_expert) {
            int stage_status = 0;
            if (layer->stage_experts) {
                stage_status = layer->stage_experts(provider_user,
                    layer->layer_id, selected + offset, count,
                    have_prefetched && prefetched_count == count
                        ? prefetched_views : NULL,
                    have_prefetched && prefetched_count == count
                        ? prefetched_valid : NULL,
                    staged);
            } else if (layer->stage_expert) {
                for (size_t i = 0; i < count; ++i)
                    staged[i] = layer->stage_expert(provider_user,
                        layer->layer_id, selected[offset + i]) == 1;
            }
            if (stage_status != 0) memset(staged, 0, count);
        }
        have_prefetched = 0;
        prefetched_count = 0;
        size_t staged_count = 0;
        for (size_t i = 0; i < count; ++i) staged_count += staged[i] != 0;
        if (layer->record_stage_batch &&
            (layer->stage_experts || layer->stage_expert))
            layer->record_stage_batch(provider_user, layer->layer_id, count,
                                      staged_count, count - staged_count, 0);
        if (trace)
            trace->timing.stage_ns +=
                elapsed_ns(stage_group_start, monotonic_ns());

        uint32_t next_ids[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
        size_t next_count = selected_count - offset - count;
        if (next_count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX)
            next_count = ERGO_EJWF_MXFP4_STAGE_BATCH_MAX;
        int read_ahead_active = 0;
        size_t payload_stride = 0, payload_bytes = 0;
        uint8_t *payload_slot = NULL;
        if (next_count > 0 && layer->prepare_read_ahead &&
            layer->start_read_ahead && layer->join_read_ahead &&
            layer->drain_read_ahead && backend->ejwf_mxfp4_factor_cache_stage_buffer) {
            memcpy(next_ids, selected + offset + count,
                   next_count * sizeof(next_ids[0]));
            if (layer->prepare_read_ahead(provider_user, layer->layer_id,
                    next_ids, next_count, &payload_stride) == 1 &&
                checked_mul(next_count, payload_stride, &payload_bytes) &&
                payload_bytes > 0 &&
                backend->ejwf_mxfp4_factor_cache_stage_buffer(
                    backend->user, payload_bytes, &payload_slot) == 0 &&
                payload_slot &&
                layer->start_read_ahead(provider_user, layer->layer_id,
                    next_ids, next_count, payload_slot, payload_stride) == 0) {
                read_ahead_active = 1;
            } else {
                layer->drain_read_ahead(provider_user, layer->layer_id);
            }
        }

        ergo_moe_expert_weights_t loaded[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
        ergo_ejwf_mxfp4_moe_expert_t group[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX];
        uint32_t group_route_indices[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX]
                                    [ERGO_MOE_MAX_ROWS];
        uint8_t loaded_ok[ERGO_EJWF_MXFP4_STAGE_BATCH_MAX] = {0};
        memset(loaded, 0, sizeof(loaded));
        memset(group, 0, sizeof(group));
        int group_ok = 1;
        uint64_t forward_group_start = 0, forward_group_end = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t expert_id = selected[offset + i];
            uint64_t load_start = trace ? monotonic_ns() : 0;
            if (load_expert(provider_user, layer->layer_id, expert_id,
                            &loaded[i]) != 0) {
                group_ok = 0;
            } else {
                loaded_ok[i] = 1;
                if (!validate_expert(shape, layer->layer_id, expert_id,
                                     &loaded[i]) ||
                    loaded[i].format != ERGO_MOE_EXPERT_EJWF_MXFP4)
                    group_ok = 0;
            }
            if (trace)
                trace->timing.expert_load_ns +=
                    elapsed_ns(load_start, monotonic_ns());
            if (!group_ok) break;

            uint64_t gather_start = trace ? monotonic_ns() : 0;
            size_t expert_routes = 0;
            for (size_t row = 0; row < rows; ++row)
                for (size_t slot = 0; slot < shape->top_k; ++slot) {
                    size_t route = row * shape->top_k + slot;
                    if (route_ids[route] == expert_id) {
                        if (expert_routes >= ERGO_MOE_MAX_ROWS) {
                            group_ok = 0;
                            break;
                        }
                        group_route_indices[i][expert_routes++] = (uint32_t)route;
                    }
                }
            if (trace)
                trace->timing.active_expert_gather_ns +=
                    elapsed_ns(gather_start, monotonic_ns());
            if (!group_ok || expert_routes == 0) {
                group_ok = 0;
                break;
            }
            group[i].view = &loaded[i].ejwf_mxfp4;
            group[i].norm_scale_f32 = loaded[i].norm_scale_f32;
            group[i].route_indices = group_route_indices[i];
            group[i].route_count = expert_routes;
        }

        if (group_ok) {
            forward_group_start = monotonic_ns();
            group_ok = backend->ejwf_mxfp4_moe_forward_group(backend->user,
                                                             group, count) == 0;
            forward_group_end = monotonic_ns();
            if (trace)
                trace->timing.expert_forward_ns +=
                    elapsed_ns(forward_group_start, forward_group_end);
        }
        if (read_ahead_active) {
            uint64_t worker_start_ns = 0, worker_end_ns = 0, bytes_read = 0;
            int join_status = layer->join_read_ahead(provider_user,
                layer->layer_id, prefetched_views, prefetched_valid,
                next_count, &worker_start_ns, &worker_end_ns, &bytes_read);
            if (join_status == 0) {
                uint64_t worker_ns = elapsed_ns(worker_start_ns, worker_end_ns);
                uint64_t overlap_start = worker_start_ns > forward_group_start
                    ? worker_start_ns : forward_group_start;
                uint64_t overlap_end = worker_end_ns < forward_group_end
                    ? worker_end_ns : forward_group_end;
                uint64_t overlap_ns = elapsed_ns(overlap_start, overlap_end);
                size_t successful_reads = 0;
                for (size_t i = 0; i < next_count; ++i)
                    successful_reads += prefetched_valid[i] != 0;
                if (trace) {
                    trace->timing.provider_read_ahead_ns += worker_ns;
                    trace->timing.provider_read_ahead_forward_group_overlap_ns +=
                        overlap_ns;
                }
                if (layer->record_read_ahead)
                    layer->record_read_ahead(provider_user, layer->layer_id,
                        worker_ns, overlap_ns, bytes_read, successful_reads);
                have_prefetched = 1;
                prefetched_count = next_count;
            } else {
                layer->drain_read_ahead(provider_user, layer->layer_id);
            }
        }
        if (!group_ok) {
            /* The group callback guarantees that its outstanding work is
             * drained before returning; abort also drains earlier groups. */
            (void)backend->ejwf_mxfp4_moe_abort(backend->user);
            for (size_t i = 0; i < count; ++i) {
                if (loaded_ok[i]) release_expert(provider_user, &loaded[i]);
                if (staged[i])
                    layer->release_staged_expert(provider_user,
                        layer->layer_id, selected[offset + i]);
            }
            return -1;
        }
        /* forward_group is synchronous at this boundary, so provider and
         * staging pins may now be released before the next group is staged. */
        for (size_t i = 0; i < count; ++i) {
            release_expert(provider_user, &loaded[i]);
            if (staged[i])
                layer->release_staged_expert(provider_user, layer->layer_id,
                                             selected[offset + i]);
        }
        offset += count;
    }

    uint64_t finish_start = trace ? monotonic_ns() : 0;
    int finish_status = backend->ejwf_mxfp4_moe_finish(backend->user,
        routed_output, rows * shape->hidden, route_outputs,
        trace && trace->expert_outputs_bf16 ? route_count * shape->hidden : 0);
    if (trace)
        trace->timing.routed_mix_post_norm_ns +=
            elapsed_ns(finish_start, monotonic_ns());
    if (finish_status != 0) {
        (void)backend->ejwf_mxfp4_moe_abort(backend->user);
        return -1;
    }
    return 0;
}

static int ergo_moe_forward_impl(const ergo_moe_shape_t *shape,
                                 const ergo_moe_layer_weights_t *layer,
                                 const float *residual_f32, size_t rows,
                                 const uint32_t *forced_expert_ids,
                                 size_t forced_ids_capacity,
                                 const float *forced_route_weights_f32,
                                 size_t forced_weights_capacity,
                                 ergo_moe_load_expert_fn load_expert,
                                 ergo_moe_release_expert_fn release_expert,
                                 void *provider_user,
                                 float *output_f32, size_t output_capacity,
                                 ergo_moe_trace_t *trace,
                                 const ergo_compute_backend_t *backend) {
    int timing_enabled = trace != NULL;
    uint64_t timing_total_start_ns = 0;
    if (!shape || !layer || !residual_f32 || !load_expert || !release_expert ||
        !output_f32 || rows == 0 || rows > ERGO_MOE_MAX_ROWS ||
        layer->layer_id < 1 || layer->layer_id >= 64 ||
        shape->hidden == 0 || shape->intermediate == 0 ||
        shape->shared_intermediate == 0 || shape->experts == 0 ||
        shape->experts > 256 || shape->top_k == 0 ||
        shape->top_k > shape->experts || !(shape->rms_norm_eps > 0.0f) ||
        !(shape->routed_scaling_factor > 0.0f) ||
        !isfinite(shape->rms_norm_eps) || !isfinite(shape->routed_scaling_factor)) return -1;

    size_t gate_count, shared_up_count, shared_down_count;
    size_t rows_hidden, route_count, route_output_count, output_bytes;
    if (!checked_mul(shape->hidden, shape->experts, &gate_count) ||
        !checked_mul(shape->hidden, shape->shared_intermediate, &shared_up_count) ||
        !checked_mul(shape->shared_intermediate, shape->hidden, &shared_down_count) ||
        !checked_mul(rows, shape->hidden, &rows_hidden) ||
        !checked_mul(rows, shape->top_k, &route_count) ||
        !checked_mul(route_count, shape->hidden, &route_output_count) ||
        !checked_mul(rows_hidden, sizeof(float), &output_bytes) ||
        rows_hidden > output_capacity ||
        layer->router_gate_elements != gate_count ||
        layer->router_bias_elements != shape->experts ||
        layer->shared_up_elements != shared_up_count ||
        layer->shared_down_elements != shared_down_count ||
        layer->shared_norm_elements != shape->hidden ||
        !layer->pre_ffn_norm_scale_f32 ||
        !layer->router_gate_bf16 ||
        !layer->router_bias_f32 ||
        (!layer->shared_up_bf16 && !layer->shared_up_device_cached) ||
        (!layer->shared_down_bf16 && !layer->shared_down_device_cached) ||
        !layer->shared_norm_scale_f32 ||
        ((layer->shared_up_device_cached || layer->shared_down_device_cached) &&
         (!backend || !backend->bf16_linear)) ||
        !layer->post_ffn_norm_scale_f32 || !layer->post_ffn_residual_scale_f32 ||
        !all_finite_f32(residual_f32, rows_hidden) ||
        (!layer->small_weights_validated &&
         (!all_finite_f32(layer->pre_ffn_norm_scale_f32, shape->hidden) ||
          !all_finite_f32(layer->router_bias_f32, shape->experts) ||
          !all_finite_bf16(layer->router_gate_bf16, gate_count) ||
          !all_finite_f32(layer->shared_norm_scale_f32, shape->hidden) ||
          !all_finite_f32(layer->post_ffn_norm_scale_f32, shape->hidden) ||
          !all_finite_f32(layer->post_ffn_residual_scale_f32, shape->hidden))) ||
        (layer->shared_up_bf16 &&
         !all_finite_bf16(layer->shared_up_bf16, shared_up_count)) ||
        (layer->shared_down_bf16 &&
         !all_finite_bf16(layer->shared_down_bf16, shared_down_count))) return -1;
    (void)output_bytes;
    int forced_routes = forced_expert_ids != NULL || forced_route_weights_f32 != NULL;
    if (forced_routes && (!forced_expert_ids || !forced_route_weights_f32 ||
        forced_ids_capacity < route_count || forced_weights_capacity < route_count)) return -1;
    if (forced_routes) {
        for (size_t row = 0; row < rows; ++row) {
            for (size_t slot = 0; slot < shape->top_k; ++slot) {
                size_t index = row * shape->top_k + slot;
                uint32_t id = forced_expert_ids[index];
                float weight = forced_route_weights_f32[index];
                if (id >= shape->experts || !isfinite(weight) || weight < 0.0f)
                    return -1;
                for (size_t prior = 0; prior < slot; ++prior)
                    if (forced_expert_ids[row * shape->top_k + prior] == id) return -1;
            }
        }
    }

    if (trace && ((trace->expert_ids && trace->expert_ids_capacity < route_count) ||
                  (trace->route_weights_f32 && trace->route_weights_capacity < route_count) ||
                  (trace->pre_ffn_residual_f32 && trace->pre_ffn_residual_capacity < rows_hidden) ||
                  (trace->normalized_input_bf16 && trace->normalized_input_capacity < rows_hidden) ||
                  (trace->expert_outputs_bf16 && trace->expert_outputs_capacity < route_output_count) ||
                  (trace->routed_branch_bf16 && trace->routed_branch_capacity < rows_hidden) ||
                  (trace->shared_branch_bf16 && trace->shared_branch_capacity < rows_hidden) ||
                  (trace->branch_bf16 && trace->branch_capacity < rows_hidden) ||
                  (trace->post_ffn_normalized_f32 && trace->post_ffn_normalized_capacity < rows_hidden))) return -1;
    if (timing_enabled) {
        trace->timing = (ergo_moe_timing_t){0};
        timing_total_start_ns = monotonic_ns();
    }

    size_t max_intermediate = shape->intermediate > shape->shared_intermediate ?
                              shape->intermediate : shape->shared_intermediate;
    size_t route_ids_bytes, route_weights_bytes, route_outputs_bytes;
    size_t norm_inputs_bytes, scratch_intermediate_bytes, scratch_hidden_bytes;
    size_t expert_route_ids_bytes, factor_input_bytes;
    size_t factor_mid_bytes, factor_output_bytes, rank_scratch_bytes;
    size_t scratch_intermediate_count, factor_mid_count;
    if (!checked_mul(route_count, sizeof(uint32_t), &route_ids_bytes) ||
        !checked_mul(route_count, sizeof(float), &route_weights_bytes) ||
        !checked_mul(route_output_count, sizeof(uint16_t), &route_outputs_bytes) ||
        !checked_mul(rows_hidden, sizeof(uint16_t), &norm_inputs_bytes) ||
        !checked_mul(rows, max_intermediate, &scratch_intermediate_count) ||
        !checked_mul(scratch_intermediate_count, sizeof(uint16_t), &scratch_intermediate_bytes) ||
        !checked_mul(shape->hidden, sizeof(uint16_t), &scratch_hidden_bytes) ||
        !checked_mul(rows, sizeof(size_t), &expert_route_ids_bytes) ||
        !checked_mul(rows_hidden, sizeof(float), &factor_input_bytes) ||
        !checked_mul(rows, shape->intermediate, &factor_mid_count) ||
        !checked_mul(factor_mid_count, sizeof(float), &factor_mid_bytes) ||
        !checked_mul(rows_hidden, sizeof(float), &factor_output_bytes) ||
        !checked_mul(ERGO_MOE_EJWF_RANK_MAX, sizeof(float), &rank_scratch_bytes)) return -1;

    int needs_cpu_ejwf = !(backend &&
        (backend->ejwf_factor_forward || backend->ejwf_mxfp4_factor_forward));
    uint64_t scratch_alloc_start_ns = timing_enabled ? monotonic_ns() : 0;
    uint32_t *route_ids = calloc(route_count, sizeof(uint32_t));
    float *route_weights = malloc(route_weights_bytes);
    uint16_t *route_outputs = malloc(route_outputs_bytes);
    uint16_t *norm_inputs = malloc(norm_inputs_bytes);
    uint16_t *expert_inputs = malloc(norm_inputs_bytes);
    uint16_t *branch = malloc(norm_inputs_bytes);
    uint16_t *intermediate = malloc(scratch_intermediate_bytes);
    uint16_t *expert_output = malloc(norm_inputs_bytes);
    uint16_t *shared_output = malloc(norm_inputs_bytes);
    size_t *expert_route_ids = malloc(expert_route_ids_bytes);
    float *factor_input = needs_cpu_ejwf ? malloc(factor_input_bytes) : NULL;
    float *factor_mid = needs_cpu_ejwf ? malloc(factor_mid_bytes) : NULL;
    float *factor_output = malloc(factor_output_bytes);
    float *rank_scratch = needs_cpu_ejwf ? malloc(rank_scratch_bytes) : NULL;
    if (!route_ids || !route_weights || !route_outputs || !norm_inputs ||
        !expert_inputs || !branch || !intermediate || !expert_output ||
        !shared_output || !expert_route_ids || !factor_output ||
        (needs_cpu_ejwf && (!factor_input || !factor_mid || !rank_scratch))) {
        uint64_t timing_end_ns = timing_enabled ? monotonic_ns() : 0;
        if (timing_enabled) {
            trace->timing.scratch_alloc_ns =
                elapsed_ns(scratch_alloc_start_ns, timing_end_ns);
            trace->timing.total_ns =
                elapsed_ns(timing_total_start_ns, timing_end_ns);
        }
        free(route_ids); free(route_weights); free(route_outputs); free(norm_inputs); free(expert_inputs);
        free(branch); free(intermediate); free(expert_output); free(shared_output); free(expert_route_ids);
        free(factor_input); free(factor_mid); free(factor_output); free(rank_scratch);
        return -1;
    }
    if (timing_enabled)
        trace->timing.scratch_alloc_ns =
            elapsed_ns(scratch_alloc_start_ns, monotonic_ns());

    int result = -1;
    uint8_t staged_experts[256] = {0};
    uint64_t preprocess_start_ns = timing_enabled ? monotonic_ns() : 0;
    if (trace && trace->pre_ffn_residual_f32)
        memcpy(trace->pre_ffn_residual_f32, residual_f32, rows_hidden * sizeof(float));
    for (size_t row = 0; row < rows; ++row)
        rms_norm_f32_to_bf16(residual_f32 + row * shape->hidden,
                layer->pre_ffn_norm_scale_f32, shape->hidden,
                shape->rms_norm_eps, norm_inputs + row * shape->hidden);
    if (trace && trace->normalized_input_bf16)
        memcpy(trace->normalized_input_bf16, norm_inputs, norm_inputs_bytes);
    for (size_t row = 0; row < rows; ++row) {
        if (forced_routes) {
            memcpy(route_ids + row * shape->top_k,
                   forced_expert_ids + row * shape->top_k,
                   shape->top_k * sizeof(uint32_t));
            memcpy(route_weights + row * shape->top_k,
                   forced_route_weights_f32 + row * shape->top_k,
                   shape->top_k * sizeof(float));
        } else if (route_row(shape, layer, norm_inputs + row * shape->hidden,
                route_ids + row * shape->top_k,
                route_weights + row * shape->top_k) != 0) goto cleanup;
    }

    uint8_t active_experts[256] = {0};
    uint32_t route_selections[256] = {0};
    for (size_t route = 0; route < route_count; ++route) {
        uint32_t expert_id = route_ids[route];
        if (expert_id >= shape->experts) goto cleanup;
        active_experts[expert_id] = 1;
        route_selections[expert_id]++;
    }
    if (layer->record_route_selections)
        layer->record_route_selections(provider_user, layer->layer_id,
                                       route_selections, shape->experts);
    if (timing_enabled)
        trace->timing.preprocess_router_ns =
            elapsed_ns(preprocess_start_ns, monotonic_ns());

    /* The selected set for these rows is known. Advise all selected experts,
     * then keep each successful stage pinned while failed experts use the
     * normal on-demand path. */
    uint64_t prefetch_start_ns = timing_enabled ? monotonic_ns() : 0;
    for (uint32_t expert_id = 0; expert_id < shape->experts; ++expert_id)
        if (active_experts[expert_id] && layer->prefetch_expert)
            (void)layer->prefetch_expert(provider_user, layer->layer_id,
                                         expert_id);
    if (timing_enabled)
        trace->timing.prefetch_ns = elapsed_ns(prefetch_start_ns, monotonic_ns());

    int resident_mxfp4 = 0;
    if (layer->ejwf_mxfp4_complete_layer && backend &&
        backend->ejwf_mxfp4_moe_begin &&
        backend->ejwf_mxfp4_moe_forward_group &&
        backend->ejwf_mxfp4_moe_finish &&
        backend->ejwf_mxfp4_moe_abort) {
        int resident_status = ejwf_mxfp4_moe_forward_resident(shape, layer,
            norm_inputs, rows, route_ids, route_weights, active_experts,
            load_expert, release_expert, provider_user, expert_output,
            trace && trace->expert_outputs_bf16
                ? trace->expert_outputs_bf16 : NULL,
            trace, backend);
        if (resident_status < 0) goto cleanup;
        resident_mxfp4 = resident_status == 0;
    }

    if (!resident_mxfp4) {
    int stage_enabled = (layer->stage_experts || layer->stage_expert) &&
                        layer->release_staged_expert;
    uint64_t stage_start_ns = timing_enabled && stage_enabled
        ? monotonic_ns() : 0;
    if (stage_enabled) {
        size_t staged_count = 0;
        size_t on_demand_count = 0;
        size_t selected_count = 0;
        if (layer->stage_experts) {
            uint32_t selected_ids[256];
            uint8_t stage_results[256] = {0};
            for (uint32_t expert_id = 0; expert_id < shape->experts;
                 ++expert_id)
                if (active_experts[expert_id])
                    selected_ids[selected_count++] = expert_id;
            for (size_t offset = 0; offset < selected_count;) {
                size_t batch_count = selected_count - offset;
                if (batch_count > ERGO_EJWF_MXFP4_STAGE_BATCH_MAX)
                    batch_count = ERGO_EJWF_MXFP4_STAGE_BATCH_MAX;
                memset(stage_results + offset, 0, batch_count);
                if (layer->stage_experts(provider_user, layer->layer_id,
                        selected_ids + offset, batch_count, NULL, NULL,
                        stage_results + offset) != 0)
                    memset(stage_results + offset, 0, batch_count);
                offset += batch_count;
            }
            for (size_t i = 0; i < selected_count; ++i) {
                uint32_t expert_id = selected_ids[i];
                if (stage_results[i]) {
                    staged_experts[expert_id] = 1;
                    staged_count++;
                } else {
                    on_demand_count++;
                }
            }
        } else {
            for (uint32_t expert_id = 0; expert_id < shape->experts;
                 ++expert_id) {
                if (!active_experts[expert_id]) continue;
                selected_count++;
                if (layer->stage_expert(provider_user, layer->layer_id,
                                        expert_id) == 1) {
                    staged_experts[expert_id] = 1;
                    staged_count++;
                } else {
                    on_demand_count++;
                }
            }
        }
        if (layer->record_stage_batch)
            layer->record_stage_batch(provider_user, layer->layer_id,
                    selected_count, staged_count, on_demand_count, 0);
    }
    if (timing_enabled && stage_enabled)
        trace->timing.stage_ns = elapsed_ns(stage_start_ns, monotonic_ns());

    for (uint32_t expert_id = 0; expert_id < shape->experts; ++expert_id) {
        size_t active_count = 0;
        uint64_t gather_start_ns =
            timing_enabled && active_experts[expert_id] ? monotonic_ns() : 0;
        for (size_t row = 0; row < rows; ++row)
            for (size_t slot = 0; slot < shape->top_k; ++slot) {
                size_t route_index = row * shape->top_k + slot;
                if (route_ids[route_index] != expert_id) continue;
                expert_route_ids[active_count] = route_index;
                memcpy(expert_inputs + active_count * shape->hidden,
                       norm_inputs + row * shape->hidden, scratch_hidden_bytes);
                active_count++;
            }
        if (timing_enabled && active_experts[expert_id])
            trace->timing.active_expert_gather_ns +=
                elapsed_ns(gather_start_ns, monotonic_ns());
        if (active_count == 0) continue;

        ergo_moe_expert_weights_t expert;
        memset(&expert, 0, sizeof(expert));
        uint64_t load_start_ns = timing_enabled ? monotonic_ns() : 0;
        int load_status = load_expert(provider_user, layer->layer_id,
                                      expert_id, &expert);
        if (load_status != 0) {
            if (timing_enabled)
                trace->timing.expert_load_ns +=
                    elapsed_ns(load_start_ns, monotonic_ns());
            goto cleanup;
        }
        if (!validate_expert(shape, layer->layer_id, expert_id, &expert)) {
            if (timing_enabled)
                trace->timing.expert_load_ns +=
                    elapsed_ns(load_start_ns, monotonic_ns());
            release_expert(provider_user, &expert);
            goto cleanup;
        }
        if (timing_enabled)
            trace->timing.expert_load_ns +=
                elapsed_ns(load_start_ns, monotonic_ns());
        uint64_t forward_start_ns = timing_enabled ? monotonic_ns() : 0;
        int forward_status = expert_forward_rows(shape, layer->layer_id, backend,
                expert_inputs, active_count, &expert, intermediate,
                expert_output, factor_input, factor_mid, factor_output,
                rank_scratch);
        if (timing_enabled)
            trace->timing.expert_forward_ns +=
                elapsed_ns(forward_start_ns, monotonic_ns());
        if (forward_status != 0) {
            release_expert(provider_user, &expert);
            goto cleanup;
        }
        uint64_t scatter_start_ns = timing_enabled ? monotonic_ns() : 0;
        for (size_t i = 0; i < active_count; ++i)
            memcpy(route_outputs + expert_route_ids[i] * shape->hidden,
                   expert_output + i * shape->hidden, scratch_hidden_bytes);
        if (timing_enabled)
            trace->timing.expert_scatter_ns +=
                elapsed_ns(scatter_start_ns, monotonic_ns());
        release_expert(provider_user, &expert);
    }
    if (!resident_mxfp4 && trace && trace->expert_outputs_bf16)
        memcpy(trace->expert_outputs_bf16, route_outputs, route_outputs_bytes);
    }

    uint64_t shared_start_ns = timing_enabled ? monotonic_ns() : 0;
    int shared_status = shared_forward_rows(shape, layer->layer_id, backend, layer,
            norm_inputs, rows, intermediate, shared_output);
    if (timing_enabled)
        trace->timing.shared_forward_ns =
            elapsed_ns(shared_start_ns, monotonic_ns());
    if (shared_status != 0) goto cleanup;

    uint64_t mix_start_ns = timing_enabled ? monotonic_ns() : 0;
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *shared_row = shared_output + row * shape->hidden;
        if (trace && trace->shared_branch_bf16)
            memcpy(trace->shared_branch_bf16 + row * shape->hidden,
                   shared_row, scratch_hidden_bytes);
        for (size_t h = 0; h < shape->hidden; ++h) {
            uint16_t routed_bf16;
            if (resident_mxfp4) {
                routed_bf16 = expert_output[row * shape->hidden + h];
            } else {
                float routed_sum = 0.0f;
                for (size_t slot = 0; slot < shape->top_k; ++slot) {
                    size_t route_index = row * shape->top_k + slot;
                    routed_sum += bf16_to_f32(
                        route_outputs[route_index * shape->hidden + h]) *
                        route_weights[route_index];
                }
                routed_bf16 = f32_to_bf16(routed_sum);
            }
            if (trace && trace->routed_branch_bf16)
                trace->routed_branch_bf16[row * shape->hidden + h] = routed_bf16;
            branch[row * shape->hidden + h] = f32_to_bf16(
                bf16_to_f32(routed_bf16) + bf16_to_f32(shared_row[h]));
        }

        float sum_sq = 0.0f;
        for (size_t h = 0; h < shape->hidden; ++h) {
            float value = bf16_to_f32(branch[row * shape->hidden + h]);
            sum_sq += value * value;
        }
        float inv = 1.0f / sqrtf(sum_sq / (float)shape->hidden + shape->rms_norm_eps);
        for (size_t h = 0; h < shape->hidden; ++h) {
            float normalized = (bf16_to_f32(branch[row * shape->hidden + h]) * inv) *
                               layer->post_ffn_norm_scale_f32[h];
            if (trace && trace->post_ffn_normalized_f32)
                trace->post_ffn_normalized_f32[row * shape->hidden + h] = normalized;
            float gate = sigmoid_f32(layer->post_ffn_residual_scale_f32[h]);
            float residual_gate = sqrtf(1.0f + gate) *
                                  expf(-0.5f * softplus_f32(layer->post_ffn_residual_scale_f32[h]));
            output_f32[row * shape->hidden + h] = gate * normalized +
                    residual_gate * residual_f32[row * shape->hidden + h];
            if (!isfinite(output_f32[row * shape->hidden + h])) goto cleanup;
        }
    }
    if (timing_enabled)
        trace->timing.routed_mix_post_norm_ns +=
            elapsed_ns(mix_start_ns, monotonic_ns());

    if (trace) {
        if (trace->expert_ids) memcpy(trace->expert_ids, route_ids, route_ids_bytes);
        if (trace->route_weights_f32) memcpy(trace->route_weights_f32, route_weights, route_weights_bytes);
        if (trace->branch_bf16) memcpy(trace->branch_bf16, branch, norm_inputs_bytes);
    }
    result = 0;

cleanup:
    {
        uint64_t cleanup_start_ns = timing_enabled ? monotonic_ns() : 0;
        if (layer->release_staged_expert)
            for (uint32_t expert_id = 0; expert_id < shape->experts; ++expert_id)
                if (staged_experts[expert_id])
                    layer->release_staged_expert(provider_user, layer->layer_id,
                                                  expert_id);
        free(route_ids); free(route_weights); free(route_outputs); free(norm_inputs); free(expert_inputs);
        free(branch); free(intermediate); free(expert_output); free(shared_output); free(expert_route_ids);
        free(factor_input); free(factor_mid); free(factor_output); free(rank_scratch);
        if (timing_enabled) {
            uint64_t timing_end_ns = monotonic_ns();
            trace->timing.cleanup_ns =
                elapsed_ns(cleanup_start_ns, timing_end_ns);
            trace->timing.total_ns =
                elapsed_ns(timing_total_start_ns, timing_end_ns);
        }
    }
    return result;
}

int ergo_moe_forward(const ergo_moe_shape_t *shape,
                     const ergo_moe_layer_weights_t *layer,
                     const float *residual_f32, size_t rows,
                     ergo_moe_load_expert_fn load_expert,
                     ergo_moe_release_expert_fn release_expert,
                     void *provider_user,
                     float *output_f32, size_t output_capacity,
                     ergo_moe_trace_t *trace) {
    return ergo_moe_forward_with_backend(shape, layer, residual_f32, rows,
            load_expert, release_expert, provider_user, output_f32,
            output_capacity, trace, NULL);
}

int ergo_moe_forward_with_backend(
    const ergo_moe_shape_t *shape, const ergo_moe_layer_weights_t *layer,
    const float *residual_f32, size_t rows, ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *trace,
    const ergo_compute_backend_t *backend) {
    return ergo_moe_forward_impl(shape, layer, residual_f32, rows,
            NULL, 0, NULL, 0, load_expert, release_expert, provider_user,
            output_f32, output_capacity, trace, backend);
}

int ergo_moe_forward_forced_routes(const ergo_moe_shape_t *shape,
                                   const ergo_moe_layer_weights_t *layer,
                                   const float *residual_f32, size_t rows,
                                   const uint32_t *forced_expert_ids,
                                   size_t expert_ids_capacity,
                                   const float *forced_route_weights_f32,
                                   size_t route_weights_capacity,
                                   ergo_moe_load_expert_fn load_expert,
                                   ergo_moe_release_expert_fn release_expert,
                                   void *provider_user,
                                   float *output_f32, size_t output_capacity,
                                   ergo_moe_trace_t *trace) {
    return ergo_moe_forward_forced_routes_with_backend(shape, layer, residual_f32,
            rows, forced_expert_ids, expert_ids_capacity,
            forced_route_weights_f32, route_weights_capacity,
            load_expert, release_expert, provider_user, output_f32,
            output_capacity, trace, NULL);
}

int ergo_moe_forward_forced_routes_with_backend(
    const ergo_moe_shape_t *shape, const ergo_moe_layer_weights_t *layer,
    const float *residual_f32, size_t rows,
    const uint32_t *forced_expert_ids, size_t expert_ids_capacity,
    const float *forced_route_weights_f32, size_t route_weights_capacity,
    ergo_moe_load_expert_fn load_expert,
    ergo_moe_release_expert_fn release_expert, void *provider_user,
    float *output_f32, size_t output_capacity, ergo_moe_trace_t *trace,
    const ergo_compute_backend_t *backend) {
    if (!forced_expert_ids || !forced_route_weights_f32) return -1;
    return ergo_moe_forward_impl(shape, layer, residual_f32, rows,
            forced_expert_ids, expert_ids_capacity,
            forced_route_weights_f32, route_weights_capacity,
            load_expert, release_expert, provider_user,
            output_f32, output_capacity, trace, backend);
}
