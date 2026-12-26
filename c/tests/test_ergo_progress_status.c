#define _POSIX_C_SOURCE 200809L
#include "../tools/ergo_progress_status.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int read_status(const char *path, char *buffer, size_t capacity) {
    FILE *file = fopen(path, "rb");
    if (!file) return -1;
    size_t count = fread(buffer, 1, capacity - 1, file);
    int ok = !ferror(file) && feof(file);
    fclose(file);
    if (!ok) return -1;
    buffer[count] = '\0';
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 || access(argv[1], F_OK) == 0) return 2;
    ergo_progress_status_t status = {
        .path = argv[1],
        .run_status = "running",
        .variant = "BF16",
        .phase = "teacher_forced",
        .event = "layer_progress",
        .sequence = 1,
        .prompt_tokens_total = 52,
        .prompt_tokens_processed = 52,
        .continuation_inputs_total = 1,
        .continuation_inputs_processed = 1,
        .phase_position_limit = 53,
        .has_position = 1,
        .last_position_zero_based = 52,
        .current_layer_one_based = 51,
        .layers_total = 64,
        .positions_completed_in_current_layer = 53,
        .token_layer_steps_completed = 2703,
        .token_layer_steps_expected = 3392,
        .greedy_tokens_emitted = 0,
        .greedy_token_cap = 128,
    };
    if (ergo_progress_status_write(&status) != 0) return 3;
    char json[4096];
    if (read_status(argv[1], json, sizeof(json)) != 0 ||
        !strstr(json, "\"run_status\":\"running\"") ||
        !strstr(json, "\"prompt_tokens_total\":52") ||
        !strstr(json, "\"last_position_zero_based\":52") ||
        !strstr(json, "\"current_layer_one_based\":51") ||
        !strstr(json, "\"token_layer_steps_completed\":2703")) return 4;

    status.run_status = "completed";
    status.phase = "complete";
    status.event = "run_complete";
    status.sequence = 2;
    status.has_position = 0;
    status.last_position_zero_based = 0;
    status.current_layer_one_based = 0;
    status.positions_completed_in_current_layer = 0;
    status.token_layer_steps_completed = 0;
    status.token_layer_steps_expected = 0;
    status.greedy_tokens_emitted = 128;
    if (ergo_progress_status_write(&status) != 0 ||
        read_status(argv[1], json, sizeof(json)) != 0 ||
        !strstr(json, "\"run_status\":\"completed\"") ||
        !strstr(json, "\"progress_seq\":2") ||
        !strstr(json, "\"last_position_zero_based\":null")) return 5;
    printf("Ergo atomic progress-status sidecar tests passed\n");
    return 0;
}
