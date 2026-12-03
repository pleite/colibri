# Ergo streaming inference implementation plan

> For the implementing agent: use this as the task order and acceptance contract. The repo contains a design and experimental slice-loader fixture, not a finished model runtime.

**Goal:** Implement an Ergo C runtime in Colibri that streams tensors/experts from disk with correct cache behavior, validated BF16 reference semantics, and pluggable LittleBit/MXFP4 variants without loading the complete model. `c/ergo_littlebit.h` now contains a CPU in-memory factor-space reference slice plus a synthetic dense-oracle fixture; the repository still has no NPZ loader, real-artifact compatibility test, or full model runtime.

**Architecture:** Keep `glm.c`/`qwen35_moe.c` unchanged as architecture-specific engines. Add a dedicated Ergo implementation and model catalogue, a tested slice-reader/cache layer, and format adapters. CPU reference first; optional accelerator kernels and HTTP serving only after correctness.

**Tech Stack:** C11/POSIX Colibri runtime; Safetensors; existing test/build conventions; optional ROCm only after CPU parity. Transformers 5.25.0 Ergo source is the current numerical reference.

---

## Hard constraints

- Source checkpoint `Amazon-FMR-Ergo-bf16` revision `f47e685ec4b5095a0880e05cc514a4026859f9ed`; LittleBit reference revision `2d4c9f5bdcae75ff3971904bc2df6f59fad39f79`; MXFP4 reference revision `368c86648a928e769539f3f720a42aa85450d1eb`.
- The user's original sub-1-bit method is unidentified. **Do not substitute LittleBit or MXFP4 and call it the original method.** If the exact source/spec is not found in authorized context, ask the user before implementing that format. The architecture/cache may proceed with BF16 and separately named candidate plug-ins.
- Never load the full checkpoint or all routed experts into memory. Use bounded queues and one expert at a time initially. Do not write to source checkpoints.
- Model weights, quantized artifacts, traces, prompts, adapters, caches, and tokens are outside Git. Keep BF16 sources read-only.
- Preserve the exact Ergo residual gates, mixed attention, router, shared branch, squared-ReLU, expert norms, and logits dtype semantics from `MODEL_ARCHITECTURE.md`.
- Do not touch the layer-1 tuner, restart services, or score its test split. Its test gate remains deferred until all validation choices freeze.

## Repository/source boundary

- Upstream Colibri base: `main` at `bfa71fcafa0cb11b0a8873b1fe72ec956244bd50`.
- Expected initial Ergo area: `c/ergo/` or another isolated model-specific directory agreed with maintainers. Avoid refactoring unrelated GLM/Qwen code.
- Existing experimental changes included in this branch: `c/st.h`, `c/Makefile`, `c/ergo_stream.h`, `c/tests/test_ergo_stream.c`, `c/tools/ergo_stream_probe.c`. Treat the MXFP4 loader as a hypothesis; first compare its shape contract against actual artifact headers.
- Design details: `MODEL_ARCHITECTURE.md`, `WEIGHT_FORMAT_CONTRACT.md`, `INFERENCE_DESIGN.md`.

## Work packages and acceptance criteria

### WP1 — Safetensors catalogue and typed expert slice reader

**Likely files:** `c/st.h`, a new Ergo catalogue module, `c/tests/test_st.c`, new `c/tests/test_ergo_catalog.c`, `c/Makefile`.

1. Parse every source header/index entry without reading tensor payloads. Reconcile all 1,149 tensor keys to the 65 shards; store dtype, rank, shape, offsets, name, shard, bytes.
2. Add checked typed reads for BF16/F16/F32 plus raw U8; permit expert-axis slices only when header proves contiguous axis 0, expected byte length, safe arithmetic, and valid expert ID.
3. Build synthetic Safetensors fixtures for correct slice and invalid dtype/rank/shape/range/offset/short-read cases.
4. Probe one real BF16 expert slice from a real shard and verify byte count/hash against the source slice. No full expert stack read.

**Done when:** metadata-only load touches no tensor payload; all fixture tests pass; real-slice hash/size matches; malformed metadata fails closed.

### WP2 — Exact BF16 Ergo reference model inventory

**Likely files:** new `c/ergo/config.*`, `c/ergo/model.*`, tests, build targets.

1. Parse model config and derive exact 64-layer attention/MLP kinds. Validate all special tensor keys and shapes against `MODEL_ARCHITECTURE.md` and actual headers.
2. Implement tokenizer/token-ID parity and a metadata-only CLI validation command.
3. Implement bounded CPU primitives and one layer at a time; preserve branch dtypes/FP32 reductions and all residual/gating order.
4. Create deterministic tiny fixtures for attention/masks/rotary, squared-ReLU MLP, router scoring/correction, expert RMSNorm, shared branch, residual gate, and logits accumulation.

**Done when:** each fixture passes against an independent reference, with shape/max-error diagnostics; checkpoint index/header audit passes. This gate alone does not establish full forward parity.

### WP3 — Packed/factorized format adapters

**Likely files:** new `c/ergo/formats/*`, synthetic tests, format manifests/docs.

1. Define a versioned format registry and shared manifest validation contract.
2. Implement BF16 reference first; add LittleBit candidate separately using the exact NPZ arrays, bit order, FP16 scales, matrix orientation, `X @ W` operation, and source formula in `WEIGHT_FORMAT_CONTRACT.md`.
3. Add MXFP4 only after a real artifact header confirms payload orientation, nibble order, E2M1 table, scale exponent convention, block size, and per-layer names. Update or reject the experimental loader assumptions accordingly.
4. For each format, serialize/reload known vectors and compare against an independent reference decoder. Measure effective bpw from actual file bytes, not requested target bpw.
5. If the original user sub-bit method is identified, add it as its own format ID and reference decoder; do not alias it to an existing candidate.

**Current verified slice:** `c/ergo_littlebit.h` implements only the in-memory CPU factor-space operator for `ergo-littlebit-expert-v1`. `make -B test-c` passed the full C test target, including this synthetic dense-oracle fixture and the MXFP4 slice-loader fixture. No NPZ parsing, serialized artifact reload in C, adapter application, real artifact header, or Ergo layer/model forward is implemented or validated. The scratch Python NPZ/operator suite was attempted with CPU/offline settings and failed during import with `ModuleNotFoundError: No module named 'numpy'`; the active host `python3` also lacks `safetensors` and `transformers`. No serialized-artifact test pass is established.

**Done when:** malformed manifests fail; exact fixtures cover all byte/scale axes; real artifact decode passes before cache integration.

### WP4 — Byte-accounted packed/expanded expert cache

**Likely files:** new `c/ergo/cache.*`, cache tests, metrics.

1. Implement explicit DISK_ONLY/QUEUED/READING/PACKED_READY/EXPANDING/EXPANDED_READY/EVICTING lifecycle and in-flight deduplication.
2. Charge payload, scales, factors, adapters, expanded tensors, staging, and scratch against explicit independent budgets.
3. Add reference counting/pinning for active compute; LRU touch on resident hits; correct evicted reload; exact free-byte accounting.
4. Test cold read, cache hit/no read, duplicated miss, read failure/cancel, version key separation, budget eviction, active-entry protection, eviction/reload output identity, and concurrent access.

**Done when:** all tests pass, cache counters reconcile exactly with allocated bytes, no entry is visible until fully loaded, and repeated eviction/reload has identical outputs.

### WP5 — Full Ergo CPU execution and BF16 parity

**Likely files:** new `c/ergo/` model execution modules and test oracle tooling.

1. Match the pinned reference layer-by-layer: first dense block; sliding attention; full attention; router logits/top-k/weights; single expert; expert norm; shared branch; postnorm/residual gate; final norm/LM head.
2. Verify all 64 layer dispatches, including global-attention indices `3,7,...,63`, and per-layer KV semantics.
3. Compare deterministic prompts and intermediate tensors. Do not loosen tolerance without checking tensor orientation, dtype, max absolute/relative error, and route changes.
4. Only after every boundary passes, run a short deterministic full-model decode and compare token IDs/logits under the same precision path.

**Done when:** exact route IDs and declared dtype-appropriate numerical tolerances pass at all intermediate boundaries and full short decode. Header inventory or a single-layer pass is insufficient.

### WP6 — Quantized expert execution and adapter overlays

**Likely files:** format kernels/adapters, per-expert cache integration, parity and quality reports.

1. Use real serialized artifacts, not in-memory optimizer state. Validate source revision and manifest.
2. Execute LittleBit in factor space with the saved per-expert up/down residual adapters where present; keep adapter hashes/bytes separate.
3. Execute MXFP4 fused-packed when possible; otherwise use one bounded projection/tile expansion and release or account it in expanded cache.
4. Compare with BF16 on identical model-native activations. Report weight error separately from output relative L2/MSE, cosine distribution, norm ratio, routing stability, exact file bpw, peak resident bytes, and latency.
5. Validation selects; test is scored once only after the format/selection freezes. Never claim FP4-equivalent quality without direct same-activation FP4 measurement.

**Done when:** no-cache and cache outputs match; serialization round-trip matches reference; quality metrics are reported honestly with sample/model scope; the current LittleBit candidate is not misrepresented as the original method.

### WP7 — Bounded full inference, measurements, then serving

**Likely files:** CLI, tests, benchmark/report scripts; later server.

1. Run one bounded short-context prompt from tokenizer through LM head under explicit memory cap with one request, cold cache; then warm cache.
2. Record TTFT, prompt/decode rate, disk bytes, cold/warm latency, per-layer route union, cache hits/misses/evictions, queue bytes, KV bytes, peak RSS/GTT, and full logs.
3. Sweep microbatch and packed/expanded budgets with byte-based backpressure; test more unique experts than fit in cache.
4. Add ROCm kernels only after CPU parity and measured benefit. Add OpenAI-compatible serving only after local inference passes; make KV budget/admission explicit per session.

**Done when:** complete generation under caps with no missing tensors, memory stays within measured budget, cold/warm results are separately reproducible, and server concurrency/backpressure tests pass if serving is included.

## Validation command sequence

Adapt to final target names, but retain staged proof boundaries:

```bash
cd c
make tests/test_ergo_stream
./tests/test_ergo_stream
make test-c
make check
```

Then run new metadata/slice, format, cache, exact-layer, full-decode, and bounded-memory tests by their dedicated targets. Do not report the experimental `test_ergo_stream` fixture as real MXFP4 compatibility or inference.

## Implementation discipline

- Work in a feature branch of this private clone; preserve upstream Colibri history/remotes.
- One work package at a time; tests-first for new behavior; inspect every staged diff; commit after each verified package.
- No broad unrelated refactors. Keep model-specific logic isolated.
- After any remote change, read back the exact branch/artifact and compare commit IDs.
- If a format question materially changes behavior and is not answerable from pinned files, stop and ask the user. Do not invent a sub-bit method.
