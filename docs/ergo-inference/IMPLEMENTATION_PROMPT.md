# Prompt for the implementing agent

You are implementing the Ergo disk-streamed inference runtime in this private Colibri clone. Read these files first and treat them as the design contract:

- `ERGO_INFERENCE_HANDOFF.md`
- `docs/ergo-inference/MODEL_ARCHITECTURE.md`
- `docs/ergo-inference/WEIGHT_FORMAT_CONTRACT.md`
- `docs/ergo-inference/INFERENCE_DESIGN.md`
- `docs/ergo-inference/IMPLEMENTATION_PLAN.md`

## Mission

Implement the engine end to end: metadata/header catalogue, bounded disk slice reads, byte-accounted expert cache with correct LRU/eviction/reload, exact CPU Ergo execution, serialized weight-format adapters, cache-integrated routed/shared MoE inference, deterministic short full-model decode, and measured bounded cold/warm inference. Add accelerator and server paths only after their prerequisite correctness gates pass. Do not stop at scaffolding, a synthetic loader test, or a single-layer demo.

## Critical format rule

The user's original sub-1-bit tensor quantization method is not identified in this handoff. First search only authorized repo/session sources for a pinned implementation/spec. LittleBit (`2d4c9f5bdcae75ff3971904bc2df6f59fad39f79`) and MXFP4 (`368c86648a928e769539f3f720a42aa85450d1eb`) are separate candidates and must remain explicitly named as such. If the original method cannot be identified, stop before claiming or implementing it and request its source/spec pointer; continue only with BF16 reference and separately authorized/labeled candidates. Never silently substitute.

## Non-negotiable constraints

- Preserve the pinned checkpoint `f47e685ec4b5095a0880e05cc514a4026859f9ed` and its exact model semantics: 64 layers, dense layer 0, 63 MoE layers, every-fourth full attention, sliding 512 otherwise, Q/K norms, RoPE only for sliding layers, sigmoid top-8 router with correction bias used for selection, routed scaling `sqrt(8)`, expert-specific RMSNorm, always-active shared expert, squared-ReLU, per-branch postnorm and learned residual gates, final RMSNorm, untied LM head.
- Confirm every tensor name/shape/dtype from the full Safetensors index and all shard headers. In Ergo expert math use the actual `X @ W` axis order; do not use `nn.Linear` naming assumptions.
- Never load the full model or all routed experts into RAM. Use bounded queues and one expert at a time initially. Do not write to source checkpoints.
- Keep disk bytes, packed-cache bytes, expanded bytes, adapter bytes, KV, activations, staging, and runtime headroom separate. Measure RSS/GTT; do not infer runtime memory from bpw.
- Keep BF16 reference quality and quantized-output quality separate. Select on validation; test once only after format/adapter choices freeze.
- Do not touch the separate layer-1 tuning process/results, restart any service, or include weights/traces/prompts/adapters in Git.

## Work method

Follow the work-package order in `IMPLEMENTATION_PLAN.md`. Implement one package at a time with a failing test, minimal change, targeted pass, full relevant regression, and a commit. Keep architecture-specific Ergo code out of GLM/Qwen paths. Inspect the cache cold-load, resident-hit, eviction, and reload transitions and exact byte accounting. Synthetic fixtures, a real shard slice, a real quantized artifact decode, model-layer parity, full inference, and performance are distinct milestones; report them separately and never promote an earlier gate as proof of a later one.

At completion, provide exact commit(s), changed files, commands/results, checkpoint and format revisions, measured cold/warm runtime, peak RSS/GTT, byte accounting, output-fidelity metrics and sample scope, and every remaining unverified behavior. Push only the implementation branch to this private repo and verify the remote ref SHA. Do not claim production readiness unless the full acceptance criteria pass.
