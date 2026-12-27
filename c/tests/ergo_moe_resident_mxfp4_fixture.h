#ifndef ERGO_MOE_RESIDENT_MXFP4_FIXTURE_H
#define ERGO_MOE_RESIDENT_MXFP4_FIXTURE_H

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../ergo/moe_cpu.h"

#ifdef ERGO_TEST_ROCM
#include "../ergo/rocm_linear.h"
#endif

enum {
    RM_HIDDEN = 32,
    RM_INTERMEDIATE = 64,
    RM_SHARED = 32,
    RM_RANK = 512,
    RM_MXFP4_PACKED_BYTES =
        RM_HIDDEN * RM_RANK / 2 + RM_HIDDEN * RM_RANK / 32 +
        RM_RANK * RM_INTERMEDIATE / 2 + RM_RANK * RM_INTERMEDIATE / 32 +
        RM_RANK * RM_HIDDEN / 2 + RM_RANK * RM_HIDDEN / 32,
    RM_EXPERTS = 16,
    RM_SELECTED_EXPERTS = 14,
    RM_TOP_K = 8,
    RM_ROWS = 2,
    RM_ROUTES = RM_ROWS * RM_TOP_K,
    RM_GROUP_MAX = ERGO_EJWF_MXFP4_STAGE_BATCH_MAX
};

typedef struct {
    ergo_moe_expert_weights_t experts[RM_EXPERTS];
    uint8_t *payloads[RM_EXPERTS];
    float norms[RM_EXPERTS][RM_HIDDEN];
    unsigned loads[RM_EXPERTS];
    unsigned releases[RM_EXPERTS];
    unsigned stage_releases[RM_EXPERTS];
    size_t stage_calls;
    size_t stage_sizes[RM_EXPERTS];
    size_t stage_count;
    pthread_t read_thread;
    int read_active;
    int fail_read_create;
    int inject_read_failure;
    uint32_t fail_read_expert;
    uint32_t cache_ready_mask;
    uint8_t *read_slot;
    size_t read_stride;
    size_t read_count;
    uint32_t read_ids[RM_GROUP_MAX];
    uint8_t read_should_read[RM_GROUP_MAX];
    size_t read_slot_indices[RM_GROUP_MAX];
    size_t read_read_count;
    ergo_ejwf_mxfp4_view_t read_views[RM_GROUP_MAX];
    uint8_t read_valid[RM_GROUP_MAX];
    size_t read_start_calls;
    size_t read_join_calls;
    size_t read_record_calls;
    size_t read_max_active;
    size_t read_consumed;
    size_t read_sync_fallbacks;
    uint64_t read_start_ns;
    uint64_t read_end_ns;
    uint64_t read_bytes;
    size_t *backend_group_calls;
} resident_mxfp4_provider_t;

typedef struct {
    const uint16_t *inputs;
    float weights[RM_ROUTES];
    uint16_t route_outputs[RM_ROUTES * RM_HIDDEN];
    size_t rows;
    size_t hidden;
    size_t top_k;
    float epsilon;
    int active;
    size_t begin_calls;
    size_t group_calls;
    size_t group_experts;
    size_t max_group_size;
    size_t finish_calls;
    size_t abort_calls;
    size_t legacy_forward_calls;
    int fail_group_once;
    size_t ahead_started_before_first_group;
    size_t *ahead_started_counter;
    uint32_t *provider_cache_ready_mask;
    int evict_after_current_group;
    uint8_t *host_stage;
    size_t host_stage_capacity;
} resident_mxfp4_mock_backend_t;

static uint16_t resident_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float resident_from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void resident_set_nibble(uint8_t *data, size_t index, uint8_t value) {
    unsigned shift = (unsigned)(index & 1u) * 4u;
    uint8_t mask = (uint8_t)(15u << shift);
    data[index / 2] = (uint8_t)((data[index / 2] & (uint8_t)~mask) |
                                 ((value & 15u) << shift));
}

static int resident_fill_mxfp4(resident_mxfp4_provider_t *provider,
                               uint32_t expert_id) {
    ergo_ejwf_mxfp4_sizes_t sizes;
    if (expert_id >= RM_EXPERTS ||
        ergo_ejwf_mxfp4_payload_sizes(RM_HIDDEN, RM_INTERMEDIATE,
            RM_RANK, &sizes) != 0) return -1;
    uint8_t *payload = calloc(sizes.total_bytes, 1);
    if (!payload) return -1;
    uint8_t *a_up = payload;
    uint8_t *a_up_scale = a_up + sizes.a_up_packed_bytes;
    uint8_t *b_shared = a_up_scale + sizes.a_up_scale_bytes;
    uint8_t *b_shared_scale = b_shared + sizes.b_shared_packed_bytes;
    uint8_t *a_down = b_shared_scale + sizes.b_shared_scale_bytes;
    uint8_t *a_down_scale = a_down + sizes.a_down_t_packed_bytes;
    for (size_t i = 0; i < (size_t)RM_HIDDEN * RM_RANK; ++i) {
        resident_set_nibble(a_up, i, (uint8_t)((i + expert_id + 2) % 16));
        resident_set_nibble(a_down, i, (uint8_t)((i + 9 + expert_id) % 16));
    }
    for (size_t i = 0; i < (size_t)RM_RANK * RM_INTERMEDIATE; ++i)
        resident_set_nibble(b_shared, i,
                            (uint8_t)((i + 4 + 3 * expert_id) % 16));
    memset(a_up_scale, 127, sizes.a_up_scale_bytes);
    memset(b_shared_scale, 127, sizes.b_shared_scale_bytes);
    memset(a_down_scale, 127, sizes.a_down_t_scale_bytes);
    ergo_moe_expert_weights_t *expert = &provider->experts[expert_id];
    memset(expert, 0, sizeof(*expert));
    expert->expert_id = expert_id;
    expert->format = ERGO_MOE_EXPERT_EJWF_MXFP4;
    expert->norm_scale_f32 = provider->norms[expert_id];
    expert->norm_elements = RM_HIDDEN;
    expert->ejwf_mxfp4.header.version = ERGO_EJWF_MXFP4_VERSION;
    expert->ejwf_mxfp4.header.dtype = ERGO_EJWF_MXFP4_DTYPE_E2M1_E8M0;
    expert->ejwf_mxfp4.header.method = ERGO_EJWF_MXFP4_METHOD_RELU2;
    expert->ejwf_mxfp4.header.layer = 1;
    expert->ejwf_mxfp4.header.expert_id = expert_id;
    expert->ejwf_mxfp4.header.hidden = RM_HIDDEN;
    expert->ejwf_mxfp4.header.intermediate = RM_INTERMEDIATE;
    expert->ejwf_mxfp4.header.rank = RM_RANK;
    expert->ejwf_mxfp4.header.payload_bytes = sizes.total_bytes;
    memset(expert->ejwf_mxfp4.header.config_sha256, 0x31, 32);
    memset(expert->ejwf_mxfp4.header.index_sha256, 0x42, 32);
    memset(expert->ejwf_mxfp4.header.manifest_sha256, 0x53, 32);
    memset(expert->ejwf_mxfp4.header.layer_sha256, 0x64, 32);
    expert->ejwf_mxfp4.packed_data = payload;
    expert->ejwf_mxfp4.packed_bytes = sizes.total_bytes;
    expert->ejwf_mxfp4.header.payload_crc32 =
        ergo_ejwf_mxfp4_crc32(payload, sizes.total_bytes);
    expert->ejwf_mxfp4.header.payload_crc_valid = 1;
    provider->payloads[expert_id] = payload;
    for (size_t h = 0; h < RM_HIDDEN; ++h)
        provider->norms[expert_id][h] =
            0.75f + 0.01f * (float)(expert_id + (h % 7));
    return ergo_ejwf_mxfp4_validate_view_structure(&expert->ejwf_mxfp4);
}

static int resident_load_expert(void *opaque, int layer_id,
                                uint32_t expert_id,
                                ergo_moe_expert_weights_t *out) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || !out || layer_id != 1 || expert_id >= RM_EXPERTS ||
        !p->payloads[expert_id]) return -1;
    p->loads[expert_id]++;
    *out = p->experts[expert_id];
    return 0;
}

static void resident_release_expert(void *opaque,
                                    ergo_moe_expert_weights_t *weights) {
    resident_mxfp4_provider_t *p = opaque;
    if (p && weights && weights->expert_id < RM_EXPERTS)
        p->releases[weights->expert_id]++;
}

static int resident_stage_experts(void *opaque, int layer_id,
                                  const uint32_t *expert_ids, size_t count,
                                  const ergo_ejwf_mxfp4_view_t *prefetched_views,
                                  const uint8_t *prefetched_valid,
                                  uint8_t *staged) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || layer_id != 1 || !expert_ids || !staged || count == 0 ||
        count > RM_GROUP_MAX || p->stage_calls >= RM_EXPERTS) return -1;
    if (p->stage_calls > 0) {
        if (p->backend_group_calls && *p->backend_group_calls == 0) return -1;
        size_t actual_misses = 0;
        for (size_t i = 0; i < count; ++i)
            actual_misses += (p->cache_ready_mask & (UINT32_C(1) << expert_ids[i])) == 0;
        int prefetched_matches = prefetched_views && prefetched_valid &&
            p->read_join_calls > 0 && actual_misses == p->read_read_count;
        size_t compact_index = 0;
        for (size_t i = 0; prefetched_matches && i < count; ++i) {
            int miss = (p->cache_ready_mask &
                        (UINT32_C(1) << expert_ids[i])) == 0;
            if (!miss) continue;
            const ergo_ejwf_mxfp4_view_t *view = &prefetched_views[i];
            if (!prefetched_valid[i] ||
                p->read_ids[i] != expert_ids[i] ||
                !p->read_should_read[i] ||
                p->read_slot_indices[i] != compact_index ||
                view->header.expert_id != expert_ids[i] ||
                view->packed_data != p->read_slot +
                    compact_index * p->read_stride ||
                view->packed_bytes != p->read_stride) {
                prefetched_matches = 0;
                break;
            }
            compact_index++;
        }
        if (compact_index != actual_misses) prefetched_matches = 0;
        if (prefetched_matches) p->read_consumed += actual_misses;
        else p->read_sync_fallbacks += actual_misses;
    }
    p->stage_sizes[p->stage_calls++] = count;
    for (size_t i = 0; i < count; ++i) {
        if (expert_ids[i] >= RM_EXPERTS) return -1;
        staged[i] = 1;
        p->stage_count++;
    }
    return 0;
}

static void resident_release_staged(void *opaque, int layer_id,
                                    uint32_t expert_id) {
    resident_mxfp4_provider_t *p = opaque;
    assert(p && layer_id == 1 && expert_id < RM_EXPERTS);
    p->stage_releases[expert_id]++;
}

static uint64_t resident_clock_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) +
           (uint64_t)ts.tv_nsec;
}

static void *resident_read_worker(void *opaque) {
    resident_mxfp4_provider_t *p = opaque;
    p->read_start_ns = resident_clock_ns();
    for (size_t i = 0; i < p->read_count; ++i) {
        uint32_t expert_id = p->read_ids[i];
        if (!p->read_should_read[i]) continue;
        if (p->inject_read_failure && expert_id == p->fail_read_expert)
            continue;
        ergo_moe_expert_weights_t *expert = &p->experts[expert_id];
        size_t slot_index = p->read_slot_indices[i];
        memcpy(p->read_slot + slot_index * p->read_stride, p->payloads[expert_id],
               p->read_stride);
        p->read_views[i] = expert->ejwf_mxfp4;
        p->read_views[i].packed_data = p->read_slot + slot_index * p->read_stride;
        p->read_valid[i] = ergo_ejwf_mxfp4_validate_view_structure(
            &p->read_views[i]) == 0;
        if (p->read_valid[i]) p->read_bytes += p->read_stride;
    }
    p->read_end_ns = resident_clock_ns();
    return NULL;
}

static int resident_read_ahead_prepare(void *opaque, int layer_id,
                                       const uint32_t *ids, size_t count,
                                       size_t *stride) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || layer_id != 1 || !ids || !stride || count == 0 ||
        count > RM_GROUP_MAX || ids[0] >= RM_EXPERTS || p->read_active)
        return 0;
    size_t bytes = p->experts[ids[0]].ejwf_mxfp4.packed_bytes;
    size_t read_count = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= RM_EXPERTS || !p->payloads[ids[i]] ||
            p->experts[ids[i]].ejwf_mxfp4.packed_bytes != bytes) return 0;
        p->read_ids[i] = ids[i];
        p->read_should_read[i] =
            (uint8_t)((p->cache_ready_mask & (UINT32_C(1) << ids[i])) == 0);
        if (p->read_should_read[i])
            p->read_slot_indices[i] = read_count++;
    }
    p->read_count = count;
    p->read_read_count = read_count;
    p->read_stride = bytes;
    *stride = bytes;
    return read_count != 0;
}

static int resident_read_ahead_start(void *opaque, int layer_id,
                                     const uint32_t *ids, size_t count,
                                     uint8_t *slot, size_t stride) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || layer_id != 1 || !ids || !slot || p->read_active ||
        count != p->read_count || stride != p->read_stride) return -1;
    if (p->fail_read_create) {
        p->fail_read_create = 0;
        return -1;
    }
    for (size_t i = 0; i < count; ++i)
        if (ids[i] != p->read_ids[i]) return -1;
    memset(p->read_views, 0, sizeof(p->read_views));
    memset(p->read_valid, 0, sizeof(p->read_valid));
    p->read_bytes = 0;
    p->read_slot = slot;
    p->read_start_calls++;
    p->read_active = 1;
    if (p->read_max_active < 1) p->read_max_active = 1;
    if (pthread_create(&p->read_thread, NULL, resident_read_worker, p) != 0) {
        p->read_active = 0;
        return -1;
    }
    return 0;
}

static int resident_read_ahead_join(void *opaque, int layer_id,
                                    ergo_ejwf_mxfp4_view_t *views,
                                    uint8_t *valid, size_t count,
                                    uint64_t *start_ns, uint64_t *end_ns,
                                    uint64_t *bytes_read) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || layer_id != 1 || !views || !valid || !start_ns || !end_ns ||
        !bytes_read || !p->read_active || count != p->read_count) return -1;
    if (pthread_join(p->read_thread, NULL) != 0) return -1;
    memcpy(views, p->read_views, count * sizeof(*views));
    memcpy(valid, p->read_valid, count * sizeof(*valid));
    *start_ns = p->read_start_ns;
    *end_ns = p->read_end_ns;
    *bytes_read = p->read_bytes;
    p->read_active = 0;
    p->read_join_calls++;
    return 0;
}

static void resident_read_ahead_drain(void *opaque, int layer_id) {
    resident_mxfp4_provider_t *p = opaque;
    if (!p || layer_id != 1 || !p->read_active) return;
    (void)pthread_join(p->read_thread, NULL);
    p->read_active = 0;
}

static void resident_record_read_ahead(void *opaque, int layer_id,
                                       uint64_t worker_ns, uint64_t overlap_ns,
                                       uint64_t bytes_read,
                                       size_t successful_reads) {
    resident_mxfp4_provider_t *p = opaque;
    (void)worker_ns;
    (void)overlap_ns;
    (void)bytes_read;
    (void)successful_reads;
    assert(p && layer_id == 1 && !p->read_active);
    p->read_record_calls++;
}

static int resident_cache_ready(void *opaque,
                                const ergo_ejwf_mxfp4_header_t *header) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (!b || !header || header->expert_id >= RM_EXPERTS) return -1;
    return (b->provider_cache_ready_mask &&
            (*b->provider_cache_ready_mask &
             (UINT32_C(1) << header->expert_id))) ? 1 : 0;
}

static int resident_stage_buffer(void *opaque, size_t payload_bytes,
                                 uint8_t **host_payloads) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (!b || !host_payloads || payload_bytes == 0) return -1;
    if (b->host_stage_capacity < payload_bytes) {
        uint8_t *replacement = realloc(b->host_stage, payload_bytes);
        if (!replacement) return -1;
        b->host_stage = replacement;
        b->host_stage_capacity = payload_bytes;
    }
    *host_payloads = b->host_stage;
    return 0;
}

static int resident_factor_reference(const ergo_ejwf_mxfp4_view_t *view,
                                     const uint16_t *inputs, size_t rows,
                                     float *outputs, size_t output_capacity) {
    if (!view || !inputs || !outputs || rows == 0 ||
        rows * RM_HIDDEN > output_capacity) return -1;
    uint16_t *a_up = malloc((size_t)RM_HIDDEN * RM_RANK * sizeof(uint16_t));
    uint16_t *b_shared = malloc((size_t)RM_RANK * RM_INTERMEDIATE * sizeof(uint16_t));
    uint16_t *a_down = malloc((size_t)RM_HIDDEN * RM_RANK * sizeof(uint16_t));
    float *up_rank = malloc(rows * (size_t)RM_RANK * sizeof(float));
    float *mid = malloc(rows * (size_t)RM_INTERMEDIATE * sizeof(float));
    float *down_rank = malloc(rows * (size_t)RM_RANK * sizeof(float));
    if (!a_up || !b_shared || !a_down || !up_rank || !mid || !down_rank ||
        ergo_ejwf_mxfp4_decode_reference(view, a_up, b_shared, a_down) != 0) {
        free(a_up); free(b_shared); free(a_down);
        free(up_rank); free(mid); free(down_rank);
        return -1;
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < RM_RANK; ++k) {
            float sum = 0.0f;
            for (size_t h = 0; h < RM_HIDDEN; ++h)
                sum += resident_from_bf16(inputs[row * RM_HIDDEN + h]) *
                       resident_from_bf16(a_up[h * RM_RANK + k]);
            up_rank[row * RM_RANK + k] = sum;
        }
        for (size_t i = 0; i < RM_INTERMEDIATE; ++i) {
            float sum = 0.0f;
            for (size_t k = 0; k < RM_RANK; ++k)
                sum += up_rank[row * RM_RANK + k] *
                       resident_from_bf16(b_shared[k * RM_INTERMEDIATE + i]);
            mid[row * RM_INTERMEDIATE + i] = sum > 0.0f ? sum * sum : 0.0f;
        }
        for (size_t k = 0; k < RM_RANK; ++k) {
            float sum = 0.0f;
            for (size_t i = 0; i < RM_INTERMEDIATE; ++i)
                sum += mid[row * RM_INTERMEDIATE + i] *
                       resident_from_bf16(b_shared[k * RM_INTERMEDIATE + i]);
            down_rank[row * RM_RANK + k] = sum;
        }
        for (size_t h = 0; h < RM_HIDDEN; ++h) {
            float sum = 0.0f;
            for (size_t k = 0; k < RM_RANK; ++k)
                sum += down_rank[row * RM_RANK + k] *
                       resident_from_bf16(a_down[h * RM_RANK + k]);
            outputs[row * RM_HIDDEN + h] = sum;
        }
    }
    free(a_up); free(b_shared); free(a_down);
    free(up_rank); free(mid); free(down_rank);
    return 0;
}

static int resident_legacy_factor_forward(
    void *opaque, const ergo_ejwf_mxfp4_view_t *view,
    const uint16_t *inputs, size_t rows, float *outputs,
    size_t output_capacity) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (b) b->legacy_forward_calls++;
    return resident_factor_reference(view, inputs, rows, outputs,
                                     output_capacity);
}

static int resident_moe_begin(void *opaque, const uint16_t *inputs,
                              size_t rows, size_t hidden, size_t top_k,
                              float epsilon, const float *weights) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (!b || !inputs || !weights || rows != RM_ROWS ||
        hidden != RM_HIDDEN || top_k != RM_TOP_K || !(epsilon > 0.0f) ||
        b->active) return -1;
    b->inputs = inputs;
    b->rows = rows;
    b->hidden = hidden;
    b->top_k = top_k;
    b->epsilon = epsilon;
    memcpy(b->weights, weights, rows * top_k * sizeof(float));
    memset(b->route_outputs, 0, rows * top_k * hidden * sizeof(uint16_t));
    b->active = 1;
    b->begin_calls++;
    return 0;
}

static int resident_moe_forward_group(
    void *opaque, const ergo_ejwf_mxfp4_moe_expert_t *group,
    size_t count) {
    resident_mxfp4_mock_backend_t *b = opaque;
    uint16_t inputs[RM_ROWS * RM_HIDDEN];
    float outputs[RM_ROWS * RM_HIDDEN];
    uint16_t output_bf16[RM_HIDDEN];
    if (!b || !b->active || !group || count == 0 || count > RM_GROUP_MAX)
        return -1;
    b->group_calls++;
    if (b->group_calls == 1 && b->ahead_started_counter)
        b->ahead_started_before_first_group = *b->ahead_started_counter;
    if (b->group_calls == 1 && b->fail_group_once) {
        b->fail_group_once = 0;
        return -1;
    }
    b->group_experts += count;
    if (count > b->max_group_size) b->max_group_size = count;
    for (size_t i = 0; i < count; ++i) {
        if (!group[i].view || !group[i].norm_scale_f32 ||
            !group[i].route_indices || group[i].route_count == 0 ||
            group[i].route_count > b->rows) return -1;
        for (size_t r = 0; r < group[i].route_count; ++r) {
            uint32_t route = group[i].route_indices[r];
            if (route >= b->rows * b->top_k) return -1;
            memcpy(inputs + r * b->hidden,
                   b->inputs + (route / b->top_k) * b->hidden,
                   b->hidden * sizeof(uint16_t));
        }
        if (resident_factor_reference(group[i].view, inputs,
                group[i].route_count, outputs,
                group[i].route_count * b->hidden) != 0) return -1;
        for (size_t r = 0; r < group[i].route_count; ++r) {
            float sum_sq = 0.0f;
            for (size_t h = 0; h < b->hidden; ++h) {
                uint16_t value = resident_to_bf16(outputs[r * b->hidden + h]);
                output_bf16[h] = value;
                float x = resident_from_bf16(value);
                sum_sq += x * x;
            }
            float inv = 1.0f / sqrtf(sum_sq / (float)b->hidden + b->epsilon);
            uint32_t route = group[i].route_indices[r];
            for (size_t h = 0; h < b->hidden; ++h) {
                float value = resident_from_bf16(output_bf16[h]);
                b->route_outputs[(size_t)route * b->hidden + h] =
                    resident_to_bf16((value * inv) * group[i].norm_scale_f32[h]);
            }
        }
    }
    if (b->group_calls == 1 && b->evict_after_current_group &&
        b->provider_cache_ready_mask)
        *b->provider_cache_ready_mask = 0;
    return 0;
}

static int resident_moe_finish(void *opaque, uint16_t *routed_output,
                               size_t output_capacity,
                               uint16_t *route_outputs,
                               size_t route_output_capacity) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (!b || !b->active || !routed_output ||
        output_capacity < b->rows * b->hidden ||
        (route_outputs && route_output_capacity < b->rows * b->top_k * b->hidden))
        return -1;
    for (size_t row = 0; row < b->rows; ++row)
        for (size_t h = 0; h < b->hidden; ++h) {
            float sum = 0.0f;
            for (size_t slot = 0; slot < b->top_k; ++slot) {
                size_t route = row * b->top_k + slot;
                sum += resident_from_bf16(
                           b->route_outputs[route * b->hidden + h]) *
                       b->weights[route];
            }
            routed_output[row * b->hidden + h] = resident_to_bf16(sum);
        }
    if (route_outputs)
        memcpy(route_outputs, b->route_outputs,
               b->rows * b->top_k * b->hidden * sizeof(uint16_t));
    b->active = 0;
    b->finish_calls++;
    return 0;
}

static int resident_moe_abort(void *opaque) {
    resident_mxfp4_mock_backend_t *b = opaque;
    if (!b) return -1;
    b->active = 0;
    b->abort_calls++;
    return 0;
}

static void resident_reset_provider_counts(resident_mxfp4_provider_t *p) {
    memset(p->loads, 0, sizeof(p->loads));
    memset(p->releases, 0, sizeof(p->releases));
    memset(p->stage_releases, 0, sizeof(p->stage_releases));
    memset(p->stage_sizes, 0, sizeof(p->stage_sizes));
    p->stage_calls = 0;
    p->stage_count = 0;
    assert(!p->read_active);
    p->fail_read_create = 0;
    p->inject_read_failure = 0;
    p->read_count = 0;
    p->read_read_count = 0;
    p->cache_ready_mask = 0;
    p->read_start_calls = 0;
    p->read_join_calls = 0;
    p->read_record_calls = 0;
    p->read_max_active = 0;
    p->read_consumed = 0;
    p->read_sync_fallbacks = 0;
    p->read_bytes = 0;
}

static void resident_reset_mock_backend(
    resident_mxfp4_mock_backend_t *backend,
    resident_mxfp4_provider_t *provider) {
    uint8_t *host_stage = backend->host_stage;
    size_t host_stage_capacity = backend->host_stage_capacity;
    *backend = (resident_mxfp4_mock_backend_t){
        .ahead_started_counter = &provider->read_start_calls,
        .provider_cache_ready_mask = &provider->cache_ready_mask,
        .host_stage = host_stage,
        .host_stage_capacity = host_stage_capacity,
    };
    provider->backend_group_calls = &backend->group_calls;
}

static void resident_mxfp4_cpu_test(void) {
    resident_mxfp4_provider_t provider = {0};
    resident_mxfp4_mock_backend_t oracle_backend = {0};
    resident_mxfp4_mock_backend_t resident_backend = {0};
    uint16_t router_gate[RM_HIDDEN * RM_EXPERTS] = {0};
    float router_bias[RM_EXPERTS] = {0};
    float pre_norm[RM_HIDDEN], shared_norm[RM_HIDDEN];
    float post_norm[RM_HIDDEN], post_gate[RM_HIDDEN] = {0};
    uint16_t shared_up[RM_HIDDEN * RM_SHARED] = {0};
    uint16_t shared_down[RM_SHARED * RM_HIDDEN] = {0};
    float residual[RM_ROWS * RM_HIDDEN];
    uint32_t route_ids[RM_ROUTES] = {
        0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 8, 9, 10, 11, 12, 13,
    };
    float route_weights[RM_ROUTES];
    for (size_t h = 0; h < RM_HIDDEN; ++h)
        pre_norm[h] = shared_norm[h] = post_norm[h] = 1.0f;
    for (size_t i = 0; i < RM_ROWS * RM_HIDDEN; ++i)
        residual[i] = (float)((int)(i % 13) - 6) * 0.125f;
    for (size_t i = 0; i < RM_ROUTES; ++i)
        route_weights[i] = resident_from_bf16(
            resident_to_bf16(0.03f * (float)(i + 1)));
    for (size_t e = 0; e < RM_EXPERTS; ++e)
        assert(resident_fill_mxfp4(&provider, (uint32_t)e) == 0);

    ergo_moe_shape_t shape = {
        .hidden = RM_HIDDEN,
        .intermediate = RM_INTERMEDIATE,
        .shared_intermediate = RM_SHARED,
        .experts = RM_EXPERTS,
        .top_k = RM_TOP_K,
        .rms_norm_eps = 1e-12f,
        .routed_scaling_factor = 2.8284271247461903f,
    };
    ergo_moe_layer_weights_t layer = {
        .layer_id = 1,
        .pre_ffn_norm_scale_f32 = pre_norm,
        .router_gate_bf16 = router_gate,
        .router_gate_elements = RM_HIDDEN * RM_EXPERTS,
        .router_bias_f32 = router_bias,
        .router_bias_elements = RM_EXPERTS,
        .shared_up_bf16 = shared_up,
        .shared_up_elements = RM_HIDDEN * RM_SHARED,
        .shared_down_bf16 = shared_down,
        .shared_down_elements = RM_SHARED * RM_HIDDEN,
        .shared_norm_scale_f32 = shared_norm,
        .shared_norm_elements = RM_HIDDEN,
        .post_ffn_norm_scale_f32 = post_norm,
        .post_ffn_residual_scale_f32 = post_gate,
        .ejwf_mxfp4_complete_layer = 1,
        .stage_experts = resident_stage_experts,
        .release_staged_expert = resident_release_staged,
    };
    ergo_compute_backend_t cpu_backend = {
        .user = &oracle_backend,
        .ejwf_mxfp4_factor_forward = resident_legacy_factor_forward,
    };
    ergo_compute_backend_t resident_api = {
        .user = &resident_backend,
        .ejwf_mxfp4_factor_forward = resident_legacy_factor_forward,
        .ejwf_mxfp4_moe_begin = resident_moe_begin,
        .ejwf_mxfp4_moe_forward_group = resident_moe_forward_group,
        .ejwf_mxfp4_moe_finish = resident_moe_finish,
        .ejwf_mxfp4_moe_abort = resident_moe_abort,
    };
    uint32_t oracle_ids[RM_ROUTES], resident_ids[RM_ROUTES];
    float oracle_weights[RM_ROUTES], resident_weights[RM_ROUTES];
    uint16_t oracle_experts[RM_ROUTES * RM_HIDDEN];
    uint16_t resident_experts[RM_ROUTES * RM_HIDDEN];
    uint16_t oracle_routed[RM_ROWS * RM_HIDDEN];
    uint16_t resident_routed[RM_ROWS * RM_HIDDEN];
    uint16_t oracle_branch[RM_ROWS * RM_HIDDEN];
    uint16_t resident_branch[RM_ROWS * RM_HIDDEN];
    float oracle_output[RM_ROWS * RM_HIDDEN];
    float resident_output[RM_ROWS * RM_HIDDEN];
    ergo_moe_trace_t oracle_trace = {
        .expert_ids = oracle_ids, .expert_ids_capacity = RM_ROUTES,
        .route_weights_f32 = oracle_weights,
        .route_weights_capacity = RM_ROUTES,
        .expert_outputs_bf16 = oracle_experts,
        .expert_outputs_capacity = RM_ROUTES * RM_HIDDEN,
        .routed_branch_bf16 = oracle_routed,
        .routed_branch_capacity = RM_ROWS * RM_HIDDEN,
        .branch_bf16 = oracle_branch,
        .branch_capacity = RM_ROWS * RM_HIDDEN,
    };
    ergo_moe_trace_t resident_trace = {
        .expert_ids = resident_ids, .expert_ids_capacity = RM_ROUTES,
        .route_weights_f32 = resident_weights,
        .route_weights_capacity = RM_ROUTES,
        .expert_outputs_bf16 = resident_experts,
        .expert_outputs_capacity = RM_ROUTES * RM_HIDDEN,
        .routed_branch_bf16 = resident_routed,
        .routed_branch_capacity = RM_ROWS * RM_HIDDEN,
        .branch_bf16 = resident_branch,
        .branch_capacity = RM_ROWS * RM_HIDDEN,
    };
    assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
            residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
            resident_load_expert, resident_release_expert, &provider,
            oracle_output, RM_ROWS * RM_HIDDEN, &oracle_trace,
            &cpu_backend) == 0);
    resident_reset_provider_counts(&provider);
    assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
            residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
            resident_load_expert, resident_release_expert, &provider,
            resident_output, RM_ROWS * RM_HIDDEN, &resident_trace,
            &resident_api) == 0);
    assert(memcmp(oracle_ids, resident_ids, sizeof(oracle_ids)) == 0);
    assert(memcmp(oracle_weights, resident_weights, sizeof(oracle_weights)) == 0);
    assert(memcmp(oracle_experts, resident_experts, sizeof(oracle_experts)) == 0);
    assert(memcmp(oracle_routed, resident_routed, sizeof(oracle_routed)) == 0);
    assert(memcmp(oracle_branch, resident_branch, sizeof(oracle_branch)) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(resident_backend.begin_calls == 1 && resident_backend.group_calls == 2);
    assert(resident_backend.group_experts == 14 &&
           resident_backend.max_group_size == RM_GROUP_MAX);
    assert(resident_backend.finish_calls == 1 && resident_backend.abort_calls == 0);
    assert(resident_backend.legacy_forward_calls == 0);
    assert(provider.stage_calls == 2 && provider.stage_sizes[0] == 8 &&
           provider.stage_sizes[1] == 6 && provider.stage_count == 14);
    for (size_t e = 0; e < RM_EXPERTS; ++e) {
        int active = e < 8 || (e >= 8 && e < 14);
        assert(provider.loads[e] == (unsigned)active);
        assert(provider.releases[e] == (unsigned)active);
        assert(provider.stage_releases[e] == (unsigned)active);
    }

    /* An incomplete/non-MXFP4 layer uses the old synchronous path before the
     * resident operation starts. */
    ergo_moe_layer_weights_t fallback_layer = layer;
    fallback_layer.ejwf_mxfp4_complete_layer = 0;
    resident_reset_provider_counts(&provider);
    resident_backend = (resident_mxfp4_mock_backend_t){0};
    memset(&resident_trace, 0, sizeof(resident_trace));
    resident_trace.expert_outputs_bf16 = resident_experts;
    resident_trace.expert_outputs_capacity = RM_ROUTES * RM_HIDDEN;
    resident_trace.routed_branch_bf16 = resident_routed;
    resident_trace.routed_branch_capacity = RM_ROWS * RM_HIDDEN;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape, &fallback_layer,
            residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
            resident_load_expert, resident_release_expert, &provider,
            resident_output, RM_ROWS * RM_HIDDEN, &resident_trace,
            &resident_api) == 0);
    assert(resident_backend.begin_calls == 0 &&
           resident_backend.legacy_forward_calls == 14);
    assert(memcmp(oracle_experts, resident_experts, sizeof(oracle_experts)) == 0);
    assert(memcmp(oracle_routed, resident_routed, sizeof(oracle_routed)) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);

    ergo_moe_layer_weights_t read_ahead_layer = layer;
    read_ahead_layer.prepare_read_ahead = resident_read_ahead_prepare;
    read_ahead_layer.start_read_ahead = resident_read_ahead_start;
    read_ahead_layer.join_read_ahead = resident_read_ahead_join;
    read_ahead_layer.drain_read_ahead = resident_read_ahead_drain;
    read_ahead_layer.record_read_ahead = resident_record_read_ahead;
    ergo_compute_backend_t read_ahead_api = resident_api;
    read_ahead_api.ejwf_mxfp4_factor_cache_ready = resident_cache_ready;
    read_ahead_api.ejwf_mxfp4_factor_cache_stage_buffer =
        resident_stage_buffer;

    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) == 0);
    assert(memcmp(oracle_experts, resident_experts, sizeof(oracle_experts)) == 0);
    assert(memcmp(oracle_routed, resident_routed, sizeof(oracle_routed)) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(provider.read_start_calls == 1 && provider.read_join_calls == 1 &&
           provider.read_record_calls == 1 && !provider.read_active &&
           provider.read_max_active == 1 && provider.read_consumed == 6 &&
           provider.read_sync_fallbacks == 0);
    assert(resident_backend.ahead_started_before_first_group == 1 &&
           provider.stage_calls == 2 && resident_backend.group_calls == 2);
    assert(resident_trace.timing.provider_read_ahead_ns > 0);

    /* A stable cache hit amid misses keeps the remaining payloads compact and
     * directly consumable from the same mapped slot. */
    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    provider.cache_ready_mask = UINT32_C(1) << 9;
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(provider.read_read_count == 5 && provider.read_join_calls == 1 &&
           provider.read_consumed == 5 && provider.read_sync_fallbacks == 0 &&
           !provider.read_active);

    /* If that hit is evicted while the current group runs, refill every next
     * miss contiguously instead of consuming a stale sparse mapped layout. */
    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    provider.cache_ready_mask = UINT32_C(1) << 9;
    resident_backend.evict_after_current_group = 1;
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(provider.read_read_count == 5 && provider.read_join_calls == 1 &&
           provider.read_consumed == 0 && provider.read_sync_fallbacks == 6 &&
           !provider.read_active);

    /* A partial worker read is drained, and the owner reads only missing
     * entries synchronously before staging the next group. */
    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    provider.inject_read_failure = 1;
    provider.fail_read_expert = 10;
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(provider.read_join_calls == 1 && provider.read_consumed == 0 &&
           provider.read_sync_fallbacks == 6 && !provider.read_active);

    /* Worker creation failure falls back to a fully synchronous next group. */
    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    provider.fail_read_create = 1;
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) == 0);
    assert(memcmp(oracle_output, resident_output, sizeof(oracle_output)) == 0);
    assert(provider.read_start_calls == 0 && provider.read_join_calls == 0 &&
           provider.read_sync_fallbacks == 6 && !provider.read_active &&
           resident_backend.ahead_started_before_first_group == 0);

    /* A current-group forward error still joins the pending worker before
     * transaction abort and layer cleanup. */
    resident_reset_provider_counts(&provider);
    resident_reset_mock_backend(&resident_backend, &provider);
    resident_backend.fail_group_once = 1;
    read_ahead_api.user = &resident_backend;
    assert(ergo_moe_forward_forced_routes_with_backend(&shape,
            &read_ahead_layer, residual, RM_ROWS, route_ids, RM_ROUTES,
            route_weights, RM_ROUTES, resident_load_expert,
            resident_release_expert, &provider, resident_output,
            RM_ROWS * RM_HIDDEN, &resident_trace, &read_ahead_api) != 0);
    assert(provider.read_join_calls == 1 && provider.read_record_calls == 1 &&
           !provider.read_active && resident_backend.abort_calls == 1);

#ifdef ERGO_TEST_ROCM
    {
        const uint8_t identity[32] = {0x19};
        ergo_rocm_backend_t *rocm = ergo_rocm_backend_create(
            8u * RM_MXFP4_PACKED_BYTES, identity, identity);
        assert(rocm);
        ergo_compute_backend_t gpu_api = ergo_rocm_backend_interface(rocm);
        ergo_compute_backend_stats_t stats;
        for (size_t e = 0; e < RM_EXPERTS; ++e) {
            memset(provider.experts[e].ejwf_mxfp4.header.config_sha256, 0, 32);
            memset(provider.experts[e].ejwf_mxfp4.header.index_sha256, 0, 32);
            provider.experts[e].ejwf_mxfp4.header.config_sha256[0] = 0x19;
            provider.experts[e].ejwf_mxfp4.header.index_sha256[0] = 0x19;
        }
        resident_reset_provider_counts(&provider);
        ergo_moe_trace_t gpu_trace = {
            .expert_ids = resident_ids, .expert_ids_capacity = RM_ROUTES,
            .route_weights_f32 = resident_weights,
            .route_weights_capacity = RM_ROUTES,
            .expert_outputs_bf16 = resident_experts,
            .expert_outputs_capacity = RM_ROUTES * RM_HIDDEN,
            .routed_branch_bf16 = resident_routed,
            .routed_branch_capacity = RM_ROWS * RM_HIDDEN,
            .branch_bf16 = resident_branch,
            .branch_capacity = RM_ROWS * RM_HIDDEN,
        };
        assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
                residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
                resident_load_expert, resident_release_expert, &provider,
                resident_output, RM_ROWS * RM_HIDDEN, &gpu_trace,
                &gpu_api) == 0);
        assert(memcmp(oracle_experts, resident_experts,
                      sizeof(oracle_experts)) == 0);
        assert(memcmp(oracle_routed, resident_routed,
                      sizeof(oracle_routed)) == 0);
        for (size_t i = 0; i < RM_ROWS * RM_HIDDEN; ++i)
            assert(fabsf(oracle_output[i] - resident_output[i]) < 1e-6f);
        assert(ergo_rocm_backend_get_stats(rocm, &stats) == 0);
        assert(stats.ejwf_mxfp4_moe_group_calls == 2 &&
               stats.ejwf_mxfp4_moe_group_experts == 14 &&
               stats.ejwf_mxfp4_moe_finish_calls == 1 &&
               stats.ejwf_mxfp4_forward_calls == 14 &&
               stats.ejwf_kernel_launches == 13 &&
               stats.current_bytes <= stats.max_bytes &&
               stats.transient_bytes_current == 0 &&
               stats.device_accounting_errors == 0);
        printf("ROCm resident-MoE batched oracle passed groups=%llu experts=%llu launches=%llu\n",
               (unsigned long long)stats.ejwf_mxfp4_moe_group_calls,
               (unsigned long long)stats.ejwf_mxfp4_moe_group_experts,
               (unsigned long long)stats.ejwf_kernel_launches);
        ergo_rocm_backend_destroy(rocm);

        /* One packed factor fits in the cache. Group preflight must roll back
         * its pins and execute the bounded synchronous subpath without losing
         * the device-resident route outputs. */
        ergo_rocm_backend_t *pressure = ergo_rocm_backend_create(
            RM_MXFP4_PACKED_BYTES, identity, identity);
        assert(pressure);
        gpu_api = ergo_rocm_backend_interface(pressure);
        resident_reset_provider_counts(&provider);
        assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
                residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
                resident_load_expert, resident_release_expert, &provider,
                resident_output, RM_ROWS * RM_HIDDEN, &gpu_trace,
                &gpu_api) == 0);
        assert(memcmp(oracle_experts, resident_experts,
                      sizeof(oracle_experts)) == 0);
        assert(memcmp(oracle_routed, resident_routed,
                      sizeof(oracle_routed)) == 0);
        for (size_t i = 0; i < RM_ROWS * RM_HIDDEN; ++i)
            assert(fabsf(oracle_output[i] - resident_output[i]) < 1e-6f);
        assert(ergo_rocm_backend_get_stats(pressure, &stats) == 0);
        assert(stats.ejwf_mxfp4_moe_group_calls == 2 &&
               stats.ejwf_mxfp4_moe_sync_fallback_experts == 14 &&
               stats.ejwf_mxfp4_moe_group_wait_calls >= 14 &&
               stats.ejwf_kernel_launches == 85 &&
               stats.current_bytes <= stats.max_bytes &&
               stats.transient_bytes_current == 0 &&
               stats.device_accounting_errors == 0);
        printf("ROCm resident-MoE pressure fallback passed experts=%llu launches=%llu\n",
               (unsigned long long)stats.ejwf_mxfp4_moe_sync_fallback_experts,
               (unsigned long long)stats.ejwf_kernel_launches);
        ergo_rocm_backend_destroy(pressure);

        /* Fail one grouped cache acquisition, then require the subsequent
         * serial fallback to use each expert's own route/norm metadata. */
        ergo_rocm_backend_t *acquire_fallback = ergo_rocm_backend_create(
            8u * RM_MXFP4_PACKED_BYTES, identity, identity);
        assert(acquire_fallback);
        gpu_api = ergo_rocm_backend_interface(acquire_fallback);
        assert(ergo_rocm_backend_test_fail_mxfp4_moe_group_acquire_once(
                   acquire_fallback) == 0);
        resident_reset_provider_counts(&provider);
        assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
                residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
                resident_load_expert, resident_release_expert, &provider,
                resident_output, RM_ROWS * RM_HIDDEN, &gpu_trace,
                &gpu_api) == 0);
        assert(memcmp(oracle_experts, resident_experts,
                      sizeof(oracle_experts)) == 0);
        assert(memcmp(oracle_routed, resident_routed,
                      sizeof(oracle_routed)) == 0);
        for (size_t i = 0; i < RM_ROWS * RM_HIDDEN; ++i)
            assert(fabsf(oracle_output[i] - resident_output[i]) < 1e-6f);
        assert(ergo_rocm_backend_get_stats(acquire_fallback, &stats) == 0);
        assert(stats.ejwf_mxfp4_moe_group_calls == 2 &&
               stats.ejwf_mxfp4_moe_sync_fallback_experts == RM_GROUP_MAX &&
               stats.ejwf_mxfp4_forward_calls == RM_SELECTED_EXPERTS &&
               stats.ejwf_mxfp4_moe_finish_calls == 1 &&
               stats.transient_bytes_current == 0 &&
               stats.device_accounting_errors == 0);
        printf("ROCm resident-MoE transient-acquire fallback passed experts=%llu\n",
               (unsigned long long)stats.ejwf_mxfp4_moe_sync_fallback_experts);
        ergo_rocm_backend_destroy(acquire_fallback);

        /* Fail after the first batched projection kernel is queued. The callback
         * must drain work and release cache leases; the MoE caller must then abort
         * the transaction, release provider pins, and permit a clean retry. */
        ergo_rocm_backend_t *fault = ergo_rocm_backend_create(
            8u * RM_MXFP4_PACKED_BYTES, identity, identity);
        assert(fault);
        gpu_api = ergo_rocm_backend_interface(fault);
        assert(ergo_rocm_backend_test_fail_mxfp4_moe_after_enqueue(fault) == 0);
        resident_reset_provider_counts(&provider);
        assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
                residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
                resident_load_expert, resident_release_expert, &provider,
                resident_output, RM_ROWS * RM_HIDDEN, &gpu_trace,
                &gpu_api) != 0);
        assert(ergo_rocm_backend_test_mxfp4_moe_abort_calls(fault) == 1);
        for (size_t e = 0; e < RM_EXPERTS; ++e) {
            unsigned loaded = e < RM_GROUP_MAX;
            assert(provider.loads[e] == loaded);
            assert(provider.releases[e] == loaded);
            assert(provider.stage_releases[e] == loaded);
        }
        assert(ergo_rocm_backend_get_stats(fault, &stats) == 0);
        assert(stats.ejwf_mxfp4_moe_group_wait_calls == 1 &&
               stats.ejwf_mxfp4_moe_finish_calls == 0 &&
               stats.ejwf_kernel_launches == 1 &&
               stats.current_bytes <= stats.max_bytes &&
               stats.transient_bytes_current == 0 &&
               stats.device_accounting_errors == 0);

        resident_reset_provider_counts(&provider);
        assert(ergo_moe_forward_forced_routes_with_backend(&shape, &layer,
                residual, RM_ROWS, route_ids, RM_ROUTES, route_weights, RM_ROUTES,
                resident_load_expert, resident_release_expert, &provider,
                resident_output, RM_ROWS * RM_HIDDEN, &gpu_trace,
                &gpu_api) == 0);
        assert(memcmp(oracle_experts, resident_experts,
                      sizeof(oracle_experts)) == 0);
        assert(memcmp(oracle_routed, resident_routed,
                      sizeof(oracle_routed)) == 0);
        for (size_t i = 0; i < RM_ROWS * RM_HIDDEN; ++i)
            assert(fabsf(oracle_output[i] - resident_output[i]) < 1e-6f);
        assert(ergo_rocm_backend_get_stats(fault, &stats) == 0);
        assert(ergo_rocm_backend_test_mxfp4_moe_abort_calls(fault) == 1 &&
               stats.ejwf_mxfp4_moe_finish_calls == 1 &&
               stats.ejwf_mxfp4_forward_calls == 14 &&
               stats.ejwf_kernel_launches == 14 &&
               stats.current_bytes <= stats.max_bytes &&
               stats.transient_bytes_current == 0 &&
               stats.device_accounting_errors == 0);
        puts("ROCm resident-MoE queued-failure cleanup/retry fixture passed");
        ergo_rocm_backend_destroy(fault);
    }
#endif
    free(resident_backend.host_stage);
    for (size_t e = 0; e < RM_EXPERTS; ++e) free(provider.payloads[e]);
    puts("EJWF-MXFP4 resident MoE route/group fixtures passed");
}

#endif
