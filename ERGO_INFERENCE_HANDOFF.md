# Ergo inference handoff

Colibri-based implementation workspace for an Ergo runner that streams weights from disk and uses bounded packed/expanded expert caches. This repository is a **design + handoff**, not a completed Ergo inference engine.

## Start here

1. [`docs/ergo-inference/MODEL_ARCHITECTURE.md`](docs/ergo-inference/MODEL_ARCHITECTURE.md) — checkpoint identity, exact model operations, tensor names/shapes/dtypes, and topology.
2. [`docs/ergo-inference/WEIGHT_FORMAT_CONTRACT.md`](docs/ergo-inference/WEIGHT_FORMAT_CONTRACT.md) — BF16 reference, MXFP4 candidate, LittleBit candidate, adapter overlay, and the unresolved original sub-bit method.
3. [`docs/ergo-inference/INFERENCE_DESIGN.md`](docs/ergo-inference/INFERENCE_DESIGN.md) — Colibri reuse boundary, disk streaming, cache tiers, memory accounting, and runtime flow.
4. [`docs/ergo-inference/IMPLEMENTATION_PLAN.md`](docs/ergo-inference/IMPLEMENTATION_PLAN.md) — ordered implementation work packages and acceptance gates.
5. [`docs/ergo-inference/IMPLEMENTATION_PROMPT.md`](docs/ergo-inference/IMPLEMENTATION_PROMPT.md) — ready-to-send prompt for the implementing agent.

## State and limits

- Colibri base: upstream `main` at `bfa71fcafa0cb11b0a8873b1fe72ec956244bd50`.
- Ergo checkpoint: `Amazon-FMR-Ergo-bf16`, revision `f47e685ec4b5095a0880e05cc514a4026859f9ed`.
- The original user sub-1-bit method is **not identified**. Do not silently call LittleBit the original method or replace it with a convenient quantizer. The LittleBit artifact is a separately labeled candidate.
- The current `c/ergo_stream.h` path is an experimental raw MXFP4 slice loader with a synthetic fixture—not a validated target-artifact decoder, cache, model executor, or end-to-end inference path.
- No checkpoint weights, quantized weight files, traces, prompts, adapters, or run outputs belong in Git. Keep them outside the repository and record only sanitized manifests/hashes when needed.
- Layer-1 tuning is a separate running task and must not be modified, restarted, or scored on test before validation choices are frozen.

## Repository intent

Use Colibri as the C/runtime and Safetensors foundation. Add an Ergo-specific executor and weight-format adapters; do not graft Ergo semantics into the existing GLM/Qwen model paths. Report fixture tests, real-slice reads, format decode, layer parity, full decode, and performance as separate gates.
