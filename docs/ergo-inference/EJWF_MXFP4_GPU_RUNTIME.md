# EJWF-MXFP4 GPU runtime

## Scope and representation

This is a standalone hybrid checkpoint runtime. It replaces 126 dense expert `up_proj`/`down_proj` tensors in layers 1–63 with MXFP4-coded EJWF factors; it does not quantize unrelated shared, attention, embedding, output-head, router, norm, or dense-layer tensors. Those retained tensors remain at their packaged source precision. This is not a fully MXFP4 checkpoint.

Each `ejwf_mxfp4/layer_NN.safetensors` contains six U8 tensors with a leading expert axis of 256:

- `A_up_mxfp4 [256,8192,256]`; `A_up_scale [256,8192,16]`.
- `B_shared_mxfp4 [256,512,2048]`; `B_shared_scale [256,512,128]`.
- `A_downT_mxfp4 [256,512,4096]`; `A_downT_scale [256,512,256]`.

Values use E2M1, two 4-bit values per byte, low nibble first. Scales use U8 E8M0, one scale per 32 values, multiplier `2^(scale_byte - 127)`; scale byte 255 is rejected. Per-expert payload order is A_up, A_up scales, B_shared, B_shared scales, A_downT, A_downT scales. A_downT is stored `[rank,hidden]` and transposed at GPU decode to runtime `[hidden,rank]`. The three factors are decoded on GPU into the BF16 factor cache layout before projection.

The operator preserves the nonlinear EJWF graph:

```text
r = FP32(x @ A_up)
u = r @ B_shared
v = ReLU(u)^2
q = v @ B_shared.T
y = q @ A_downT.T
```

Factor projections/intermediates accumulate in FP32 without a BF16 round between projections. The final output is cast to BF16 at the existing expert-down boundary, then the retained expert-output RMSNorm is applied. It is not equivalent to quantizing or collapsing the original dense matrix.

## Implementation map

- `c/ergo/formats/ejwf_mxfp4_v1.{h,c}` — payload sizes, header/view/CRC validation and independent CPU reference decoder.
- `c/ergo/formats/ejwf_mxfp4_package.c` — manifest checks and single-file Safetensors expert-slice reads.
- `c/ergo/weight_provider.{h,c}`, `c/ergo/checkpoint_model.c` — strict MXFP4 source resolution, lazy payload reads, cache-first static BF16 tensor access, per-layer host router/norm retention, lazy selected-expert norm caching, and source/cache telemetry.
- `c/ergo/moe_cpu.c` — MXFP4 expert validation and dispatch; router scoring is parallel across independent experts when OpenMP threads are enabled; once the current layer's routes are known, it advises at most the next two selected expert factor payloads with `POSIX_FADV_WILLNEED`; no silent BF16 fallback or future-layer route guess.
- `c/ergo/rocm_linear.hip` — GPU E2M1/E8M0 decode kernels, decoded-factor cache, EJWF-MXFP4 forward and counters.
- `c/tools/ergo_ejwf_mxfp4_hello_world.c` — real-package greedy smoke, atomic progress sidecar, and JSON report with static BF16 reuse, host caches, expert norms, bounded read-ahead and per-layer route summaries.

The package manifest is `ergo_ejwf_mxfp4_manifest.json`; it records the source identities, factor-layer digests and explicit replacement scope. The provider validates the manifest schema/status, layer/expert coverage, dimensions, file lengths, tensor keys/dtypes/shapes, and computes a CRC for each expert slice before use. The manifest does not supply an expected per-expert CRC: the runtime CRC binds the decoded cache key and catches inconsistent slice reads; the independent full-package verifier/checksum comparison is the full-file integrity gate.

## GPU cache and residency

The runner requests automatic cache sizing (`SIZE_MAX`). Backend initialization caps the GPU LRU at `min(requested, 80% of initial HIP free memory)`, leaving the remaining 20% as reserve where possible; it re-samples HIP memory before allocations and evicts unpinned LRU entries under pressure. The cache is byte-bounded and has a 4096-entry ceiling.

Keys bind config/index identity, manifest/layer digests, layer, expert, dimensions and payload CRC. All three decoded factors are one cache entry. For the packaged dimensions, one packed expert slice is 5,570,560 B (5.31 MiB); its decoded BF16 cache entry is 20,971,520 B (20 MiB), about 3.76× larger, and the two byte counts are tracked separately. The provider checks/pins the entry before reading the layer Safetensors file: a ready hit skips the factor-file read. On a miss it reads only the routed expert’s six slices, validates the view/CRC, reserves the decoded entry before upload, stages packed bytes, decodes three matrices on GPU, synchronizes, releases staging, and marks the entry ready. The operator holds its own temporary cache pin through decode and the synchronized forward, including cold misses; the provider's pin/unpin holds active routed experts across the call. If the cache is full and all entries are pinned, reservation fails before packed-byte upload. Stats separate cache, scratch, transient staging, uploads, decode launches, evictions, failed frees and accounting errors.

Eviction is now aging LFU with LRU ties: a successful cache hit raises that entry's score; scores are halved every 8,192 cache acquisitions, and ties evict the least-recently-used entry first. After the router has selected the current row batch, the runner issues `POSIX_FADV_WILLNEED` for every selected expert, then reads/decodes each selected factor into the bounded GPU LRU and pins the staged set through that batch's MoE work. The current smoke uses two-row prefill chunks (at most 16 distinct routes) and one-row decode (at most 8), so the selected working set is small relative to the dynamic budget. If any stage fails, partial pins are released and the whole batch falls back to the existing on-demand path; this preserves correctness rather than trapping the batch with a partial pinned set. The final report records stage attempts, successes, cache hits, decoded bytes and failures. WILLNEED bytes remain advice, not proof of completed physical I/O.


The output-head tensor is a 4 GiB BF16 matrix for this model. The previous completed comparator report recorded zero output-head cache hits and 5,412,872,454,768 ns of output-head wall time across its run. In the completed OMP-16/cache-pinned MXFP4 run, the head was uploaded once, hit 127 times, read 4 GiB total, and accumulated 8,342,666,935 ns of output-head wall time. The run scopes differ, so this verifies the cache-pin behavior rather than an end-to-end speedup. Once cached, the backend pins the entry until backend destruction so LRU traffic from expert/layer weights cannot evict it between token steps. A ROCm fixture forces cache pressure and verifies the head remains a hit after competing BF16 entries churn.

The backend also marks always-used BF16 projection keys persistent after their first successful upload: per-layer attention QKV/output, layer-0 dense up/down, and the shared-MoE up/down matrices in layers 1–63. From the indexed dimensions this is 37,312,528,384 B across 256 entries; with the 4 GiB output head, the static target is 41,607,495,680 B across 257 persistent entries. Against the historical 51,192,456,806 B cache cap, that leaves 9,584,961,126 B for the routed MXFP4 LRU. The actual cap is startup-dependent and is emitted by each run. The layer provider now checks for a ready static BF16 entry before reading/materializing the source tensor; cache hits therefore avoid repeated host reads and full-tensor finite scans. `checkpoint_io.static_weight_logical_bytes_skipped` counts logical tensor bytes bypassed, not physical disk bytes.

The separate host-side cache retains about 279,018,496 B (266.1 MiB) of per-layer router/norm/dense scale data when all 64 layers are visited. The lazy selected-expert norm cache is bounded by the model inventory at 528,482,304 B (504 MiB); only routed rows are allocated. These malloc-backed tables are distinct from the pinned BF16 GPU-visible matrices and the host-resident KV cache. No duplicate full projection bank is retained in host RAM. The route summary's expert dispatch counts are per expert-load call/batch, not per-token selection counts; `prefetch_willneed_bytes` records advice requested, not completed storage reads. Correlate physical I/O with worker `/proc/<pid>/io` and NVMe sector deltas.

The full checkpoint/expert bank is never expanded into RAM or VRAM. An NVMe package remains disk-resident data, not an in-memory model.

## Hybrid execution, CPU parallelism, and reusable memory

The current runner is deliberately hybrid: `ergo_model_cpu_greedy` owns token/layer sequencing, KV updates, routing, normalization, and CPU-side elementwise work; the ROCm vtable handles BF16 linear projections, MXFP4 factor decode/forward, and the output-head GEMM/reduction. This is not a fully GPU-native attention/decoder. The hot router-score loop now parallelizes the 256 independent expert dot products with OpenMP while preserving each expert's accumulation order and the serial deterministic top-k tie-break. The Strix Halo has 16 physical cores; the MXFP4 Make target defaults to `OMP_NUM_THREADS=16` (`ERGO_ROCM10_OMP_THREADS` overrides it), and enables verbose stage logging by default.

The run target now publishes a progress-sidecar update after each completed generated-token position instead of every 16 tokens. `ERGO_VERBOSE_PROGRESS=1` also emits output-head weight-read chunks and stage timing, so long logit work is visible rather than looking like a silent stall.

The KV cache is already retained in host RAM across decode steps (`malloc`-backed BF16 K/V arrays); it is not GPU-resident in this implementation. For this bounded run, capacity is 181 positions, with 64 layers, 8 KV heads, head dimension 128: approximately 47,448,064 bytes (45.25 MiB), plus small position/validity metadata. A longer context increases KV storage linearly and can eventually become a major budget item.

For routed-factor residency, one decoded EJWF-MXFP4 expert entry is 20 MiB. Do not pin a factor bank across layers: layers execute sequentially, and the real active set is controlled by the per-layer routes plus the bounded LRU. Static BF16 projection matrices and the output head consume about 38.75 GiB before scratch; with the historical cache cap, roughly 8.93 GiB (about 457 factor entries) remains for routed experts. The current run's cap may differ and must be read from its report. A 256-expert bank across 63 layers would require 315 GiB of decoded factors alone. Keep all factors dynamic, use selected routes for read-ahead, and leave the complete checkpoint disk-resident.

## Prompt, progress and timing contract

The smoke uses the same chat-template fixture: `Hello, world!`, 52 tokens, SHA-256 `ea5991acf39f79974b60bfbd25226c81c8b03c4315b60d5364decca87a321e17`, greedy decoding, EOS IDs `[1,248]`, 128-token cap, and `CHUNK_ROWS=2`. The runner also requires the pinned `generation_config.json` SHA-256 `b769a629ffad9bd136f50c70322ab3fa97c965d7d24712db7abc784e56db6356`. The `<REPORT_PATH>.progress.json` sidecar contains counts/phase/layer/position only, never prompt text or token IDs. Final token IDs and timings are in the report; decode those IDs with the packaged tokenizer for human review.

`prefill_to_last_layer_callback` is an observed stage boundary: it ends after the last prompt layer callback and before the first output-head selection. It is not isolated kernel time. Report total wall time, that stage boundary, source bytes, cache counters, output count and EOS-vs-cap termination.

The previous BF16-vs-EJWF run used the same prompt/cap and took `79:55:14` for the sequential two-variant, teacher-forced-plus-greedy comparison, from USB storage. That is historical context, not an apples-to-apples single-variant NVMe latency baseline. Do not claim speedup without matching variant scope, storage and cache conditions.

## Build and run on Strix Halo

The isolated source/build tree is `/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261225-v1` on `/home` (NVMe). The exact package is `/home/leite/ergo-ejwf-mxfp4-standalone-20261225-v1`; `/home/leite/models` resolves to USB and is not the target.

```bash
RUN=/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261225-v1
VENV=/home/leite/venvs/ergo-rocm102-gfx1151-20261213
PKG=/home/leite/ergo-ejwf-mxfp4-standalone-20261225-v1
REPORT=$RUN/reports/hello_world_ejwf_mxfp4.json
mkdir -p "$RUN/reports"
make -C "$RUN/c" ergo-rocm10-run-mxfp4 \
  ERGO_ROCM10_VENV="$VENV" ERGO_ROCM10_BUILD_DIR="$RUN/build/rocm10" \
  PACKAGE_DIR="$PKG" REPORT_PATH="$REPORT"
```

The MXFP4 run target defaults to 16 OpenMP threads and verbose progress; override with `ERGO_ROCM10_OMP_THREADS` and `ERGO_VERBOSE_PROGRESS` when comparing configurations. A currently running process keeps the environment and cache budget captured at startup; changing these settings affects only a later launch.

Before launch, resolve the package path and confirm `findmnt -T` is NVMe; require the completed checksum comparison and package verifier. Use `/usr/bin/time` for process wall/RSS metadata. After exit, parse the JSON and sidecar; validate exit status, layer/step coverage, nonzero MXFP4 forward/decode counters, device accounting and report SHA-256. Decode `generated_token_ids` with the same packaged tokenizer and `skip_special_tokens=True`, preserving the raw decoded output.

## Validation and live-run status

- `make -C /opt/data/colibri/c test-ergo EXE=_ejwf_mxfp4_20261225` passed after MXFP4 expert validation/dispatch changes.
- Strix Halo ROCm 10.2/gfx1151 GPU test passed decode-vs-independent-reference, header-only cache hit, cache-entry pinning across the synchronized forward, pinned-entry eviction protection, LRU eviction/reload and device-byte accounting. Test binary SHA-256: `7b1512c93858de55078eed9e192913a28d74c5bc2404ff75ec16a253994567eb`.
- In that fixture HIP reported 28,816,482,304 bytes initially free; the 80% cap was 23,053,185,843 bytes and reserve 5,763,296,461 bytes. This is a fixture snapshot, not a performance result.
- `ergo-rocm10-integration-test` passed on gfx1151: attention, sparse MoE and dense FFN fixtures.
- The ROCm prefill/reset/decode cache fixture initially failed because its four-token prompt fit in the default 16-row batch, so its first prefill could not produce a cache hit. The cache-specific fixture now uses two-row chunks; rerun passed with 4 teacher-prefill hits, 2 decode hits and 160/4096 cache bytes. This was a test-fixture sizing fix, not a runtime change.
- The MXFP4 OpenMP router and persistent output-head pin changes passed the CPU Ergo suite with both `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=16`. Strix Halo ROCm linear/cache tests passed, including the output-head LRU-pressure fixture (`output_head_uploads=1`, `output_head_cache_hits=2`); integration and prefill/reset/decode tests also passed with 16 OpenMP threads.
- The original runner (`867902eb8e0b1af68888bc0a3d3dcac3d42eaa641165cfaa962affdc597a6d52`) was superseded at its 32/128-token milestone and produced no validated final result. A fresh process check at 2026-12-26 01:34:45 UTC confirmed PID `1382477` exited. Preserve its sidecar and logs; an exit code alone is not a completed inference.
- The NVMe-package tokenizer preflight used Transformers 5.25.0 / `ErgoTokenizer` and reproduced the exact 52-token prompt hash. This only validates the tokenizer files, not the Safetensors copy.
- The NVMe package checksum comparison exited 0 with an empty diff log (excluding destination-specific `build_status.json`); the target resolves to `/dev/nvme0n1p3[/home]`.
- Three idle Gufo system services (`gufo-gemma4`, `gufo-tts`, `gufo-asr`) were stopped after confirming no client TCP connections. They remain inactive, not disabled. GTT usage fell from 85.4% to 34.9%, and the standalone inference process remained alive; stopping them after backend creation does not increase that process's fixed startup cache cap.
- **Completed bounded real-package run (verified 2026-12-26 01:34:45 UTC):** the improved runner above exited successfully from the NVMe package; wrapper and worker PIDs `1384626`/`1384628` are both gone. Report: `/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261225-v1/reports/hello_world_ejwf_mxfp4_omp16_cachepin_20261225.json`, SHA-256 `eced2013091d3732b0b0fd61e11a9b3fefb226998bc2d23f525e8ba76b6cbc07`; `time.txt` exit status 0; progress sidecar says `completed`/`run_complete`. Prompt: `Hello, world!`, 52 tokens, fixture SHA-256 `ea5991acf39f79974b60bfbd25226c81c8b03c4315b60d5364decca87a321e17`, verified with Transformers 5.25.0 / `ErgoTokenizer`. Scope: 64 layers, 128 generated tokens, stopped at token cap (not EOS), 11,456 token-layer callbacks.
- **Timing and resources:** `/usr/bin/time` wall `2:53:46`, max RSS `1,467,860 KiB`, CPU `371%`, no swaps. Report process total `10,426.753 s`; prefill boundary `818.831 s`; decode/finalization approximate `9,607.899 s`; end-to-end rate `0.7366 tokens/min`. Cumulative checkpoint source reads `5,203,098,697,728 B`. GPU cache cap `51,192,456,806 B`, peak `50,981,765,120 B`; factor cache counters: 15,364 hits / 69,757 misses / 69,253 evictions (high churn). The output head read/uploaded 4 GiB once, then hit 127 times; its accumulated wall time was `8.343 s`.
- **Human-readable and comparison artifacts:** `/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261225-v1/reports/hello_world_ejwf_mxfp4_omp16_cachepin_20261225.decoded.txt` (SHA-256 `6d21669475d4c6962d839c89fc09aad9ef8951c002d18498dd0892f5ed7758b7`) and `.comparison.json` (SHA-256 `7ad19a12438f41669b08ab5a2c67aa5f4753ba96c309350d87b9aa24f4bf40c2`). With the same tokenizer, the MXFP4 sequence shares only its first generated token with either previous result. It differs from BF16 at zero-based index 1 (107 mismatches over 113 shared positions; BF16 ended at EOS after 113 tokens) and from the prior EJWF candidate at index 1 (126 mismatches over 128; both reached cap).

A GPU fixture validates the decoder/cache state machine, not model quality. The completed run is a bounded single-prompt smoke, not full-model quality validation. The historical `79:55:14` comparison was a two-variant sequential USB run with teacher-forced and greedy phases, so it is not a matched end-to-end latency baseline for this single-variant NVMe run. Do not claim parity or speedup without a declared tolerance and matched comparison conditions.

## Static-residency/loader-reuse rerun (completed 2026-12-26)

- **Run identity:** Same NVMe package `/home/leite/ergo-ejwf-mxfp4-standalone-20261225-v1`, same config/index/manifest hashes as the previous OMP-16/cache-pinned baseline, same 52-token prompt hash, 64 layers, greedy cap 128, EOS IDs `[1,248]`, and `OMP_NUM_THREADS=16`. New runner SHA-256: `d7f6840be77d284609b09e9277b3f9e93298bbd039ff2b45bb3dfa494ef190b5`.
- **Completion/output:** Worker and `/usr/bin/time` exited successfully (`Exit status: 0`). Sidecar is `completed` / `run_complete`, 64 layers, 11,456 token-layer callbacks, 128 generated IDs, stopped at `token_cap` (not EOS). The output token IDs exactly match the previous bounded MXFP4 run: common prefix 128, zero mismatches, same token-cap termination. This checks that the cache/loader changes preserved the prior sequence; it does not establish BF16 parity or answer quality. Tokenizer read-back used `ErgoTokenizer` with Transformers 5.25.0. The decoded file has SHA-256 `6d21669475d4c6962d839c89fc09aad9ef8951c002d18498dd0892f5ed7758b7`.
- **Timing:** New process wall `2:20:40.33` (`process_total=8,440.332 s`) versus prior matched run `2:53:46.75` (`process_total=10,426.753 s`): 33:06.42 shorter (19.05%). `greedy_total` fell from `10,426.730 s` to `8,440.312 s`. The observed prefill-to-last-layer boundary was `815.025 s` versus `818.831 s` (0.46% shorter); decode/finalization approximate was `7,625.286 s` versus `9,607.899 s` (20.64% shorter). End-to-end throughput including prefill rose from `0.7366` to `0.9099` generated tokens/minute; decode/finalization rate rose from `0.7993` to `1.0072` tokens/minute. These are matched single-prompt run measurements, not a general service benchmark.
- **Source/cache effect:** Logical `checkpoint_io.source_bytes_read` fell from `5,203,098,697,728 B` to `426,475,191,296 B` (91.80% lower); this is provider logical reads, not total physical disk traffic. The loader reported 256 static BF16 source reads totaling `37,312,528,384 B`, then skipped `4,738,691,104,768 B` of repeated logical static-weight reads. Host per-layer tables retained `279,018,496 B`; selected-expert norm rows used `292,192,256 B` for 8,917 misses and 76,204 hits. The backend retained 41,607,495,680 B across 257 persistent entries (256 static projections plus the 4 GiB output head). Effective cache cap was `51,192,456,806 B`, peak `50,981,765,120 B`. BF16 cache: 39,039 hits, 257 misses, zero evictions, 256 weight uploads. The output head uploaded once, hit 127 times, and accumulated `8.327 s` wall time.
- **Remaining factor churn:** MXFP4 factor cache had 15,364 hits, 69,757 misses and 69,311 evictions. Factor misses/evictions remained high; this run did not demonstrate that route look-ahead reduced factor churn. The memory saved by cache-first static access is not an increase in the cache limit.
- **Read-ahead caveat:** The run recorded 53,257 successful `POSIX_FADV_WILLNEED` calls / `296,671,313,920 B` advised, 14,138 cache-hit skips, and 8,087 nonfatal prefetch failures. Failure reasons are not split in this report, so do not attribute them or claim a prefetch speedup. A post-run provider check on eight selected layer/expert samples returned all six slices (5,570,560 B) successfully; that small sample does not explain the aggregate failures. The advice-byte counter is not completed I/O. During one 30-second prompt interval, process `read_bytes` and NVMe sector deltas both indicated about 86 MB/s while the device was ~3.7% busy; this is a short physical-I/O sample, not a whole-run total or disk-saturation finding.
- **Resources/validation:** `/usr/bin/time` recorded max RSS `1,468,384 KiB` and 437% CPU. During the run, GTT stayed near the bounded cache budget and sampled process swap later decreased; no service was restarted. Cache accounting errors and device-free failures were both zero. Local Ergo tests, strict `-Werror -Wformat=2` syntax checks, remote ROCm linear/cache, integration, and prefill/decode fixtures all passed.
- **Artifacts:** Report `/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261226-v2/reports/hello_world_ejwf_mxfp4_loader_reuse_prefetch_omp16_20261226.json`, SHA-256 `8c65b0469c0b4c7d15a55af154af9a62b75ceedc8f111fad9bad82524c5ddc5b`; sidecar SHA-256 `0f4f3894e5509454d522ce37d8215b45c974c007177173c4e214ce14c425762b`; `.time.log` SHA-256 `9e050fd9202395f06444456fe89fafa60aec450662668f87291253aa610ae2f3`; `.comparison.json` SHA-256 `81c694461bc9bb7bca66beb231179001107fb938032b6aa65783d45a5f870c8e`.

## Aging LFU and current-batch staging run (completed 2026-12-26)

- **Contract/completion:** Same verified NVMe package, 52-token prompt fixture, 64 layers, OMP-16 and 128-token greedy cap as the loader-reuse run. The runner and `/usr/bin/time` exited 0; the sidecar says `completed`/`complete`, with 11,456 token-layer steps. All 128 generated token IDs match the prior run exactly; termination was `token_cap`, not EOS. This verifies output preservation for this one bounded prompt, not model quality or BF16 parity.
- **Timing:** `greedy_total=6,695.422 s` (`1:51:35.42`), prefill-to-last-layer callback `1,249.898 s` (`20:49.90`), decode/finalization approximation `5,445.524 s` (`1:30:45.52`). Relative to the matched loader-reuse run (`8,440.312 s`, prefill `815.025 s`, decode/finalization `7,625.286 s`), total time was 20.67% lower and decode/finalization 28.59% lower, while prefill was 53.36% slower. End-to-end throughput was `1.147` generated tokens/min; decode/finalization proxy was `1.410` tokens/min. The prefill regression is material; the total improvement does not imply every phase improved.
- **Cache/staging:** Cache cap remained `51,192,456,806 B`, peak `50,981,765,120 B`, persistent weights `41,607,495,680 B`. Across 85,121 expert forwards, 67,863 were ready cache hits (79.73%) versus 15,364 (18.05%) in the prior run. The GPU `mxfp4_misses=69,405` includes 52,147 cold fills performed by stage-ahead; subtracting those leaves 17,258 forward misses. There were 68,959 evictions, so churn remains high. The route-stage callback succeeded 76,204 / 85,121 attempts (89.52%), had 24,057 already-cached stage hits and 8,917 failures; failed stages use the on-demand fallback. Failure causes are not classified.
- **Data movement/interpretation:** Logical source reads fell only from `426,475,191,296 B` to `424,514,354,176 B` (0.46%); MXFP4 factor upload bytes fell about 0.50%. The run is faster overall, but the source-byte reduction is small and the changes were bundled, so do not attribute the end-to-end gain solely to LFU or staging. `POSIX_FADV_WILLNEED` remains advice, not proof of physical read completion.
- **Artifacts:** Report `/home/leite/ergo-run-output/ergo-ejwf-mxfp4-runtime-20261226-v2/reports/hello_world_ejwf_mxfp4_lfu_stage_omp16_20261226.json`, SHA-256 `374d5e2928aa3ed3c2a9e7e91031096f47a2edbcd6c44aa5f2e05aab9c789b1b`; decoded file SHA-256 `1d633505f9ba9174c0d56edbbbcce61d1bd2609f53247adeb4a595ac5b41315b`; ROCm runner binary SHA-256 `60ded4581c51b9bf23ed8390f4c47d5b85140261c59c32bc611cb79e416098a7`. ROCm 10.2/gfx1151 cache, integration, and prefill/decode fixtures passed; local Ergo suite and strict C syntax checks also passed.
