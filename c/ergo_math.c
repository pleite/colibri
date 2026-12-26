#include "ergo_math.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

float ergo_math_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

double ergo_math_mse(const void *a, const void *b, size_t size) {
    if (!a || !b || size == 0 || size % sizeof(float) != 0) return -1.0;
    const float *fa = a, *fb = b;
    size_t n = size / sizeof(float);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)fa[i] - (double)fb[i];
        sum += d * d;
    }
    return sum / (double)n;
}

double ergo_math_max_diff(const void *a, const void *b, size_t size) {
    if (!a || !b || size == 0 || size % sizeof(float) != 0) return -1.0;
    const float *fa = a, *fb = b;
    size_t n = size / sizeof(float);
    double max_diff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)fa[i] - (double)fb[i]);
        if (d > max_diff) max_diff = d;
    }
    return max_diff;
}

int ergo_math_compare_f32(const float *reference, const float *candidate,
                          size_t elements, ergo_math_metrics_t *m) {
    if (!reference || !candidate || !m || elements == 0) return -1;
    double sum_d2 = 0.0, sum_r2 = 0.0, sum_c2 = 0.0, dot = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < elements; ++i) {
        if (!isfinite(reference[i]) || !isfinite(candidate[i])) return -1;
        double r = reference[i], c = candidate[i], d = c - r;
        sum_d2 += d * d;
        sum_r2 += r * r;
        sum_c2 += c * c;
        dot += r * c;
        if (fabs(d) > max_abs) max_abs = fabs(d);
    }
    double r_norm = sqrt(sum_r2), c_norm = sqrt(sum_c2);
    double denom = r_norm > 0.0 ? r_norm : 1.0;
    double cosine = (r_norm > 0.0 && c_norm > 0.0) ? dot / (r_norm * c_norm) : 0.0;
    if (cosine > 1.0) cosine = 1.0;
    if (cosine < -1.0) cosine = -1.0;
    m->elements = elements;
    m->max_abs = max_abs;
    m->mse = sum_d2 / (double)elements;
    m->relative_l2 = sqrt(sum_d2) / denom;
    m->cosine = cosine;
    m->reference_l2 = r_norm;
    m->candidate_l2 = c_norm;
    return 0;
}
