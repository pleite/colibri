#define _POSIX_C_SOURCE 200809L
#include "ergo_progress_status.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int valid_label(const char *value) {
    if (!value || !value[0]) return 0;
    for (const unsigned char *p = (const unsigned char *)value; *p; ++p)
        if (!isalnum(*p) && *p != '_' && *p != '-') return 0;
    return 1;
}

int ergo_progress_status_write(const ergo_progress_status_t *status) {
    if (!status || !status->path || !status->path[0] ||
        !valid_label(status->run_status) || !valid_label(status->variant) ||
        !valid_label(status->phase) || !valid_label(status->event)) return -1;
    char temporary[4096];
    int n = snprintf(temporary, sizeof(temporary), "%s.tmp.XXXXXX", status->path);
    if (n < 0 || (size_t)n >= sizeof(temporary)) return -1;
    int fd = mkstemp(temporary);
    if (fd < 0) return -1;
    FILE *file = fdopen(fd, "wb");
    if (!file) {
        (void)close(fd);
        (void)unlink(temporary);
        return -1;
    }
    time_t now = time(NULL);
    int ok = fprintf(file,
        "{\"schema_version\":1,\"progress_seq\":%llu,\"updated_unix_seconds\":%lld,"
        "\"run_status\":\"%s\",\"variant\":\"%s\",\"phase\":\"%s\",\"event\":\"%s\","
        "\"prompt_tokens_total\":%zu,\"prompt_tokens_processed\":%zu,"
        "\"continuation_inputs_total\":%zu,\"continuation_inputs_processed\":%zu,"
        "\"phase_position_limit\":%zu,\"last_position_zero_based\":",
        (unsigned long long)status->sequence, (long long)now,
        status->run_status, status->variant, status->phase, status->event,
        status->prompt_tokens_total, status->prompt_tokens_processed,
        status->continuation_inputs_total, status->continuation_inputs_processed,
        status->phase_position_limit) >= 0;
    if (ok) {
        if (status->has_position)
            ok = fprintf(file, "%llu", (unsigned long long)status->last_position_zero_based) >= 0;
        else
            ok = fputs("null", file) >= 0;
    }
    if (ok)
        ok = fprintf(file,
            ",\"current_layer_one_based\":%zu,\"layers_total\":%zu,"
            "\"positions_completed_in_current_layer\":%zu,"
            "\"token_layer_steps_completed\":%llu,\"token_layer_steps_expected\":%llu,"
            "\"greedy_tokens_emitted\":%zu,\"greedy_token_cap\":%zu}\n",
            status->current_layer_one_based, status->layers_total,
            status->positions_completed_in_current_layer,
            (unsigned long long)status->token_layer_steps_completed,
            (unsigned long long)status->token_layer_steps_expected,
            status->greedy_tokens_emitted, status->greedy_token_cap) >= 0;
    if (fflush(file) != 0) ok = 0;
    if (fclose(file) != 0) ok = 0;
    if (ok && rename(temporary, status->path) == 0) return 0;
    (void)unlink(temporary);
    return -1;
}
