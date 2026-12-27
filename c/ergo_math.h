#ifndef ERGO_MATH_H
#define ERGO_MATH_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    size_t elements;
    double max_abs;
    double mse;
    double relative_l2;
    double cosine;
    double reference_l2;
    double candidate_l2;
} ergo_math_metrics_t;

double ergo_math_mse(const void *a, const void *b, size_t size);
double ergo_math_max_diff(const void *a, const void *b, size_t size);
float ergo_math_bf16_to_f32(uint16_t b);
int ergo_math_compare_f32(const float *reference, const float *candidate,
                          size_t elements, ergo_math_metrics_t *metrics);

#endif
