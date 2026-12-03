# Ergo disk-streamed inference design

## Objective and scope

Build a C Ergo executor on Colibri’s existing Safetensors, backend, and runtime foundation. Load metadata at startup; stream only the active layer and requested expert slices; never require the complete model or full routed-expert stack in RAM. The first implementation is CPU-first and uses BF16/F32 as an oracle. Quantized formats are plug-ins. This document is a design/handoff; it does not claim a completed engine.

Exact model operations and checkpoint tensor keys are in [`MODEL_ARCHITECTURE.md`](MODEL_ARCHITECTURE.md). Serialized representation contract and candidate variants are in [`WEIGHT_FORMAT_CONTRACT.md`](WEIGHT_FORMAT_CONTRACT.md).

## Colibri assessment

**Colibri is the starting codebase, not an Ergo model runner.** Keep the GLM/Qwen implementations model-specific and add Ergo modules separately. Reuse/audit:

- Safetensors header catalogue, shard FD pool, bounded `pread` slices, utility tests;
- model-neutral backend dispatch/allocator interfaces where their contracts fit;
- expert-paging lessons (one expert per slot, asynchronous bounded reads, LRU metrics, warm/cold benchmarks).

The upstream checkout used as base is Colibri `main` at `bfa71fcafa0cb11b0a8873b1fe72ec956244bd50`. This clone also includes an experimental Ergo MXFP4 slice helper and fixture copied from the pre-existing working tree; these changes are prototype-only. The synthetic fixture proves that the helper reads its own specified bytes, not that those shape assumptions match an actual MXFP4 artifact.

Before reusing the existing Qwen expert cache, fix and test its lifecycle: an `EVICTED` entry must reload; resident hits must update LRU recency; in-flight entries cannot be evicted; freed bytes must equal real allocations. Do not directly port the current model-specific cache state machine.

## Runtime modules

1. **Ergo catalog** — parse config, tokenizer metadata, Safetensors index and all headers without reading tensor payloads. Validate every mapped key/shard/shape/dtype. Build exact tensor descriptors and layer topology. Checkpoint revision/hash and format ID belong in every cache key.
2. **Tensor store** — bounded file descriptors; raw U8 and typed BF16/F16/F32 range reads; axis-0 expert slices only when headers prove contiguous axis 0, expected byte length, safe arithmetic, and valid expert ID. Fail closed on missing key, invalid shape/range, short read, or checksum mismatch. No silent zeros.
3. **Format registry** — format-specific layout/manifest validation, effective bpw, packed read, factor/fused matmul or bounded expand/tile. Keep BF16 reference, MXFP4 candidate, LittleBit candidate, user-original method, and optional adapter logically separate.
4. **Expert cache** — independent packed and expanded byte budgets plus working slots. Key by source revision, format/version, layer/expert/projection, compute dtype, and adapter hash. Deduplicate concurrent misses, publish only complete entries, pin only explicitly budgeted entries, use reference counts for in-flight work, update LRU on actual hits, and permit eviction/reload.
5. **Ergo executor** — implement exact per-layer attention, routing, shared/routed MLP, norms, residual gates, and final head from the pinned Transformers source. Full model architecture is specified in `MODEL_ARCHITECTURE.md`.
6. **Backend** — first a deterministic CPU reference path. Add ROCm/other backend matmuls only after CPU layer parity. Strix Halo host RAM/GTT views overlap; measure real allocations and staging, never infer memory from theoretical GPU copies.
7. **CLI first** — metadata validation, tokenizer, prefill, decode, and a deterministic generation CLI/library. Add an OpenAI-compatible server only after the local full-sequence path passes.

## LittleBit candidate CPU slice now present

`c/ergo_littlebit.h` implements a bounded CPU reference operator for the separate `ergo-littlebit-expert-v1` candidate. It consumes row-major packed `U_bits` `[input,rank]`, `V_bits` `[rank,output]`, and FP32 scale vectors after the caller has parsed/validated the serialized FP16 arrays. It computes the two factor-space products directly and allocates only one rank-sized scratch row; it does not construct dense `W`. `c/tests/test_ergo_littlebit.c` compares it against an independently reconstructed tiny dense oracle and exercises short-buffer rejection. Both this fixture and the existing synthetic MXFP4 stream fixture passed forced rebuilds. This does not validate NPZ loading, a real artifact, model-layer parity, or a full Ergo runtime.

The repository currently has no LittleBit NPZ parser/loader or adapter loader. Local searches of the allowed scratch/repository trees found no Ergo `.npz` candidate artifact or Ergo checkpoint index; no active Strix Halo output was inspected. The recorded candidate quantizer formula uses the `D0=input,D1=output` matrix orientation, confirmed by the pinned Ergo forward expression `X @ up_proj[e]` / `X @ down_proj[e]`.

## Accelerator feasibility — source audit, not device validation

- `c/backend_rocm.hip` currently accepts format IDs 0–3 (F32, I8, packed signed I4, packed signed I2), stores ordinary weight rows as `[output,input]`, and applies one float scale per output. It does not implement LittleBit's two packed factors or its three scale axes. The GPU backend has a mapped-host allocation path on integrated GPUs, but no demonstrated XDNA↔ROCm shared-buffer contract.
- `c/backend_npu.c` exposes ordinary matrix calls through an optional native plugin and can execute a CPU fallback; it has no LittleBit factor/operator API. Separately, `vnni-int8-matmul` builds exact-shape AIE2P INT8 kernels. Its current Qwen shape set does not include LittleBit factor dimensions. The scheduler advertises a row tile of 1, but `npu/aie/README.md` documents that the AIE2P build has no valid one-row kernel artifact; the separate VNNI runtime reports a missing kernel (`-ENOENT`) rather than proving NPU decode. The generic `backend_npu.c` CPU fallback is not evidence that an NPU kernel ran.
- The documented LittleBit command requests target 0.8 bpw. The checked-in estimator yields rank 2160 for 8192×4096 and 4096×8192 projections. With the source formula, the analytic payload is 0.7979049683 bpw (26,773,248 bits / 33,554,432 weights); no real NPZ exists here to measure file-level bpw. The earlier 0.8109504451 bpw note is unreproduced. The resulting factor matmul pairs are (inner=8192,out=2160) then (inner=2160,out=4096) for up, and (4096,2160) then (2160,8192) for down—none match the existing AIE2P projection list. These are source-derived candidate shapes, not evidence from an active run or inspected artifact.
- **Recommendation:** do not expand a full dense matrix on the NPU and then hand it to the GPU. First validate factor-space CPU output; then add a dedicated ROCm factor-space kernel that decodes/fuses packed signs and scales for the two products, without materializing dense `W`. Consider NPU only for batched prefill after compiling exact factor shapes, adding/validating activation quantization, and proving memory visibility, ownership, synchronization, and end-to-end benefit. One-token decode has no verified NPU path. No accelerator benchmark was run.

## Cache contract

Track these separately: disk bytes, packed resident bytes, expanded bytes, adapter bytes, I/O staging, temporary activations, KV bytes, and runtime headroom. OS page cache is a helpful but nondeterministic extra tier, never a hard budget.

Suggested projection-level state machine:

`DISK_ONLY → QUEUED → READING → PACKED_READY → [EXPANDING → EXPANDED_READY] → EVICTING → DISK_ONLY`

Errors return to `DISK_ONLY` with a diagnostic; partial reads never become ready. Cache hits update true LRU recency. An entry with active users is pinned until its reference count reaches zero. Eviction releases its recorded allocation bytes exactly. If a batch routes to more experts than fit, process each expert sequentially through a bounded working slot and apply backpressure; do not overcommit RAM.

Start with a single expert/projection working slot. Optional double buffering may read expert N+1 while computing N, but every queue is bounded by bytes. For a batch, group hidden rows by expert, then process the union sequentially; the number of unique experts can exceed top-8 and can reach all 256.

## Per-token execution

1. Parse/checkpoint/tokenizer validation; no full weight load.
2. Token embeddings and bounded prefill. For each layer, stream that layer’s attention weights, compute attention and update the correct KV tier.
3. Apply pre-FFN norm. At layer 0 stream dense up/down matrices. At sparse layers compute exact router outputs; identify route groups, compute the shared branch, then load one expert at a time.
4. For each expert, compute up → squared-ReLU → down, per-expert output RMSNorm, route weight, and accumulate. Drop working references before moving on; packed LRU retention is optional and separately budgeted.
5. Apply post-FFN norm/residual gate; continue. Final RMSNorm + untied LM head; return logits/sample according to the caller’s declared policy.

Avoid speculative next-layer expert prefetch initially: that layer’s route depends on the next hidden state. Add lookahead only as a separate measured feature.

## Memory and performance gates

Admission rule:

`M_nonrouted + M_KV + M_activations + M_packed + M_expanded + M_current + M_prefetch + M_runtime_headroom <= M_process_cap`.

KV state is request/context dependent and has a separate limit. The current layer’s in-use tensors cannot be evicted to satisfy an admission request. Enforce a process cap/cgroup in addition to internal accounting; shared disk I/O and host-wide OOM remain possible.

Architecture-derived analytic payload estimates only (not measured files, cache, or RSS): one routed up/down expert pair is 128 MiB BF16; top-8 across one MoE layer is 1 GiB BF16, 256 MiB ideal raw 4-bit, or about 51.06 MiB at the distinct candidate’s 0.7979049683-bpw analytic rate. Across all 63 MoE layers, top-8 payload sums to 63 GiB BF16 / 15.75 GiB ideal raw FP4 / about 3.142 GiB at that candidate rate; this is a sum across model depth, not a simultaneous resident set. Dense/shared/attention/KV, NPZ container overhead, and scale metadata not in the simple estimate are separate. Any sub-bit extrapolation to dense/shared weights is unvalidated.

Record per run: checkpoint/format revisions, backend, cold/warm status, per-layer routes, bytes read, p50/p95 I/O, packed/expanded hits/misses, cache evictions and exact byte deltas, queue bytes/depth, KV and activation peaks, peak RSS/GTT where available, TTFT, prefill rate, decode rate, and the complete failing log. Report cold and warm runs separately.

## Ordered validation

1. Metadata-only index/header reconciliation and exact config/topology validation.
2. Synthetic reader tests: dtype, shape, offsets, short read, expert index, scale dimensions, invalid orientation.
3. Real BF16 slice probe for one expert/projection from a real shard—record hash and bytes without loading peers.
4. Real quantized artifact header validation, then reference decode from serialized/reloaded factors/scales. Synthetic fixtures do not substitute for this.
5. Cache lifecycle tests: cold miss, same-key hit/no I/O, deduped in-flight miss, eviction, reload, budget, cancellation, version-key separation, byte accounting.
6. BF16 model parity: embedding, attention, router logits/top-k/weights, one routed expert, shared branch, residual/norm, layer output, logits; then short deterministic full decode.
7. Quantized parity on the same captured activations, selected method/version, held-out validation. Report weight reconstruction error separately from output relative L2/MSE, cosine, norm ratio, route stability, true serialized bpw, resident bytes, and runtime.
8. Bounded cold/warm full inference with one request and explicit memory cap. Measure full run; do not infer performance from helper or synthetic tests.
9. Batch/microbatch, cache-budget, and optional backend sweeps. Server/API and concurrency come last.

The separate Strix Halo quantization/tuning run is user-managed and may be active; this inference branch must not inspect its artifacts, modify outputs, restart services, or score its test split. Keep it independent.
