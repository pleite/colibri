# Ergo inference handoff

Colibri-based workspace for an Ergo runner that streams weights from disk and uses bounded packed/expanded expert caches. It now includes an initial CPU factor-space operator for the separate LittleBit candidate; it is **not** a completed artifact loader, model executor, or end-to-end inference engine.

## Start here

1. [`docs/ergo-inference/MODEL_ARCHITECTURE.md`](docs/ergo-inference/MODEL_ARCHITECTURE.md) — checkpoint identity, exact model operations, tensor names/shapes/dtypes, and topology.
2. [`docs/ergo-inference/WEIGHT_FORMAT_CONTRACT.md`](docs/ergo-inference/WEIGHT_FORMAT_CONTRACT.md) — BF16 reference, MXFP4 candidate, LittleBit candidate, adapter overlay, and the unresolved original sub-bit method.
3. [`docs/ergo-inference/INFERENCE_DESIGN.md`](docs/ergo-inference/INFERENCE_DESIGN.md) — Colibri reuse boundary, disk streaming, cache tiers, memory accounting, and runtime flow.
4. [`docs/ergo-inference/IMPLEMENTATION_PLAN.md`](docs/ergo-inference/IMPLEMENTATION_PLAN.md) — ordered implementation work packages and acceptance gates.
5. [`docs/ergo-inference/AI_MAX_395_RUN_PLAN.md`](docs/ergo-inference/AI_MAX_395_RUN_PLAN.md) — AI Max+ 395 target plan and exact machine/artifact information needed for hardware validation.
6. [`docs/ergo-inference/IMPLEMENTATION_PROMPT.md`](docs/ergo-inference/IMPLEMENTATION_PROMPT.md) — ready-to-send prompt for the implementing agent.

## State and limits

- Colibri base: upstream `main` at `bfa71fcafa0cb11b0a8873b1fe72ec956244bd50`.
- Ergo checkpoint: `Amazon-FMR-Ergo-bf16`, revision `f47e685ec4b5095a0880e05cc514a4026859f9ed`.
- The original user sub-1-bit method is **not identified**. Do not silently call LittleBit the original method or replace it with a convenient quantizer. The LittleBit artifact is a separately labeled candidate.
- The current `c/ergo_stream.h` path is an experimental raw MXFP4 slice loader with a synthetic fixture—not a validated target-artifact decoder, cache, model executor, or end-to-end inference path.
- `c/ergo_littlebit.h` evaluates the v1 LittleBit candidate directly in factor space; its synthetic dense-oracle fixture passes. Independent batch rows now use OpenMP when available, with one rank-sized scratch buffer per worker. It expects packed factors and already-decoded float scale vectors. There is still no NPZ parser, real artifact/header test, adapter loader, or full Ergo execution.
- Local CPU build/test: `make -B test-c` passed, including `tests/test_ergo_littlebit` and `tests/test_ergo_stream`. The scratch Python NPZ/operator suite was attempted with CPU/offline settings and failed before tests ran: `ModuleNotFoundError: No module named 'numpy'`. The active host `python3` also lacks `safetensors` and `transformers`; no serialized-artifact test pass is claimed.
- Source audit found no Ergo LittleBit NPZ/manifest or Ergo checkpoint index in the allowed local repository/scratch locations. The separate Strix run's outputs were not inspected.
- NPU/GPU feasibility findings and the factor-space recommendation are recorded in [`docs/ergo-inference/INFERENCE_DESIGN.md`](docs/ergo-inference/INFERENCE_DESIGN.md). The checked-in candidate rank estimator gives rank 2160 and analytic 0.7979049683 bpw for 8192×4096 projections; the older 0.8109504451 bpw note is not reproducible from that formula and is marked unverified. No accelerator benchmark or active-run access occurred.
- The target hardware is AI Max+ 395 with 64 GB RAM. This checkout/session does not expose that hardware or the source/quantized artifacts; the exact sanitized data requests and staged acceptance gates are in `docs/ergo-inference/AI_MAX_395_RUN_PLAN.md`.
- Contributor skill: [`skills/ergo-inference/SKILL.md`](skills/ergo-inference/SKILL.md); a corresponding Hermes skill is installed in the active profile.
- No checkpoint weights, quantized weight files, traces, prompts, adapters, or run outputs belong in Git. Keep them outside the repository and record only sanitized manifests/hashes when needed.
- The separate user-managed Strix Halo quantization/tuning run may be active; this inference branch must not inspect its artifacts/outputs, alter them, restart services, or score its test split.

## Repository intent

Use Colibri as the C/runtime and Safetensors foundation. Add an Ergo-specific executor and weight-format adapters; do not graft Ergo semantics into the existing GLM/Qwen model paths. Report fixture tests, real-slice reads, format decode, layer parity, full decode, and performance as separate gates.
