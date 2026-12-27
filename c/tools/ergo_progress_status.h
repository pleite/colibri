#ifndef ERGO_PROGRESS_STATUS_H
#define ERGO_PROGRESS_STATUS_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *path;
    const char *run_status;
    const char *variant;
    const char *phase;
    const char *event;
    uint64_t sequence;
    size_t prompt_tokens_total;
    size_t prompt_tokens_processed;
    size_t continuation_inputs_total;
    size_t continuation_inputs_processed;
    size_t phase_position_limit;
    int has_position;
    uint64_t last_position_zero_based;
    size_t current_layer_one_based;
    size_t layers_total;
    size_t positions_completed_in_current_layer;
    uint64_t token_layer_steps_completed;
    uint64_t token_layer_steps_expected;
    size_t greedy_tokens_emitted;
    size_t greedy_token_cap;
} ergo_progress_status_t;

/* Atomically replaces one JSON status snapshot. Labels must be simple tokens. */
int ergo_progress_status_write(const ergo_progress_status_t *status);

#endif
