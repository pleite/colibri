# Ergo weight-format contract and variants

## Non-negotiable distinction

The user's original sub-1-bit tensor-quantization method has **not been identified from the retained source history or code**. “Below 1 bit/weight” alone is not a serialization or kernel specification. Do not label LittleBit, MXFP4, or low-rank binary factors as the user's original method. The runtime may be designed with a format registry now, but implementing the original format requires its exact source revision/spec, codebook, packing, scales, axes, and decoder. If that pointer is unavailable, the agent must ask rather than substitute.

Historical-session searches did surface a separate Kimi/MXFP4 discussion of 2-bit base codes plus two auxiliary bitmaps. That proposal is a multi-bit representation (the session's entropy estimate was about 3.67 bits/value including its scale coding), not the unidentified below-1-bit tensor-in-place method and not an Ergo artifact.

## Common manifest required for every artifact family

Every converted weight set must be accompanied by a versioned manifest recording:

- format ID/version and exact quantizer/source revision, method license, and artifact checksum;
- checkpoint repo/revision and original tensor key, shape, dtype, shard, and content hash;
- layer ID, expert ID when routed, projection or tensor role, and matrix orientation (`X @ W` dimensions explicitly named as input/output);
- serialization layout: packed element type, bit/nibble order, endian/bit order, padding rule, tensor axis order, block/group dimensions, scale shape/axis/dtype/encoding, zero-point/codebook details, and reconstruction semantics;
- exact file sizes and `effective_bits_per_original_weight`, calculated from actual serialized bytes including scales, indices, padding, and metadata; provide analytic payload bpw separately;
- runtime compute dtype, adapter/overlay identity, and whether values are packed, factorized, expanded, or staged to a device;
- all shape and hash validation results. Missing metadata is an error, not a reason to guess.

Keep source Safetensors immutable. Artifacts live outside Git; commit only a small, sanitized manifest or test fixture if it contains no prompt/user data.

## Variant 0 — BF16/F32 reference

This is the numerical oracle and fallback. Use the actual per-tensor dtype from Safetensors headers: the config says BF16, but the inspected embeddings, final norm, router bias, expert norms, and residual scales include F32 tensors. Dense/expert matrix orientation and exact names are specified in `MODEL_ARCHITECTURE.md`. No conversion or lossy expansion is allowed in the reference path.

## Variant 1 — user's original sub-bit method (TBD; do not fake it)

Expected runtime integration boundary:

1. A format reader validates the complete tensor/scale manifest and streams one tensor or expert slice from disk.
2. A reference decoder returns the same mathematical operator as the original implementation.
3. A CPU correctness kernel evaluates the operator without materializing the full BF16 matrix unless only as a bounded test oracle.
4. Optional native/ROCm kernels implement identical semantics and pass the same fixtures.

Unresolved until the user supplies or the agent locates a pinned implementation: bit allocation/codebook, group size, scale dtype and axis, zero point, signed-value semantics, padding, matrix transpose convention, and whether “sub-bit” refers only to packed codes or includes all scales/metadata. Never invent these details.

## Variant 2 — LittleBit factor candidate, format `ergo-littlebit-expert-v1`

This is the separately tested candidate based on `SamsungLabs/LittleBit`, revision `2d4c9f5bdcae75ff3971904bc2df6f59fad39f79`, using `LittleBitLinear + STEBinary`. Its reference implementation is marked CC-BY-NC-4.0; do not vendor that code into Colibri without checking license obligations. The candidate is not the user's original method and is not proven equivalent to a full-model FP4 baseline.

### Files

One expert bundle is stored separately outside the model source tree as:

```text
layer_{L}/expert_{E}/
  up_proj.littlebit.npz
  down_proj.littlebit.npz
  manifest.json
```

Current quantizer manifest identifies `format`, method/revision/license, source revision/shard/dtype, layer/expert, target bpw, compute device, and projection stats. It explicitly says that no Ergo forward/runtime is validated by artifact creation alone.

### NPZ array contract (format version 1)

- `U_bits`: packed binary signs, little bit order; unpacked matrix shape `[D0, rank]`.
- `V_bits`: packed binary signs, little bit order; unpacked matrix shape `[rank, D1]`.
- `scale_out`: FP16 vector `[D0]`.
- `scale_rank`: FP16 vector `[rank]`.
- `scale_in`: FP16 vector `[D1]`.
- `original_shape`: int64 `[D0,D1]`, exactly the original sliced matrix shape.
- `rank`: scalar int64.
- `format_version`: scalar int64 `1`.

### Colibri binary export contract (`ergo-littlebit-colibri-v1`, `.elbb`)

`c/tools/ergo_littlebit_export.py` converts the above NPZ bundle into two per-projection `.elbb` files plus a manifest. This is a serialization adapter; it does not quantize, validate a real model forward, or recover the unidentified original method.

The 56-byte header is little-endian:

- bytes `0..3`: ASCII `ELBB`; `4..5`: version `1` (`u16`); `6..7`: header size `56` (`u16`);
- `8..11`: input width; `12..15`: output width; `16..19`: rank; `20..23`: flags `0` (all `u32`);
- `24..31`: U byte count; `32..39`: V byte count; `40..47`: scale byte count (all `u64`);
- `48..51`: CRC-32/ISO-HDLC over the entire payload; `52..55`: reserved zero bytes.

Payload has no gaps: U rows `[input,ceil(rank/8)]`, V rows `[rank,ceil(output/8)]`, then `scale_out[input]`, `scale_rank[rank]`, and `scale_in[output]` as IEEE FP16 little-endian. Zero high padding bits are required. The C loader verifies header/version, dimensions and exact lengths, CRC, zero padding, finite scales, and EOF before publishing buffers; it converts scales to float32 for the factor-space operator. Manifest records source and output SHA-256, source revisions/license, layer/expert, dimensions, and actual artifact bits per original weight. The `.elbb` bpw includes its fixed header and payload; the JSON manifest is separate.

The C fixture validates the file loader against an independently computed dense oracle, CRC corruption, and trailing data. It does not establish compatibility with any real Ergo LittleBit artifact or prove model-level fidelity. Do not copy real data or outputs into the Colibri repository.

The current local quantizer serializes `U_bits` and `V_bits` as byte arrays using `np.packbits(..., axis=1, bitorder="little")`: `U_bits` shape is `[D0, ceil(rank/8)]`, and `V_bits` shape is `[rank, ceil(D1/8)]`. Bits are least-significant-bit first within each byte; zero padding fills the unused high bits of the final byte in a row. This is the custom NPZ contract for `ergo-littlebit-expert-v1`; it is **not** the upstream LittleBit `state_dict` packing, which uses row-major 32-bit words. Do not treat those layouts as interchangeable.

Unpacked signs are `1 - 2*bit`. The reconstructed matrix is:

`W_hat = ((U_sign * scale_out[:,None]) @ (V_sign * scale_rank[:,None])) * scale_in[None,:]`

Axis naming needs care: the local Ergo quantizer passes the source matrix `[D0,D1]` to a temporary `torch.nn.Linear(in_features=D1, out_features=D0)` only to run LittleBit's factor decomposition. It does not call `LittleBitLinear.forward` as the Ergo projection. Ergo's pinned checkpoint stores these expert matrices input-major and its forward uses `X @ W`; the exported factors are interpreted as `[input,rank]` and `[rank,output]` and the Colibri reference computes that operator directly. Reusing the upstream module's `nn.Linear` forward without an explicit transpose/parity check would reverse the operation's axes.

For Ergo expert operators, the reference call is `Y = X @ W_hat`, with `D0=input_width` and `D1=output_width`. Thus an Ergo `up_proj` uses `original_shape=[8192,4096]`; `down_proj` uses `[4096,8192]`. This is the saved matrix order in the existing operator path, not PyTorch `nn.Linear.weight` order.

The non-expanded execution is:

`Y = ((X @ (U_sign * scale_out[:,None])) @ (V_sign * scale_rank[:,None])) * scale_in[None,:]`

Do not form `W_hat` in the normal inference path. A fully decoded matrix may be used for small parity tests and only as a bounded fallback.

`target_bpw` is a requested quantizer target, not a guarantee. Report separately:

- analytic bit payload from ranks/signs/scales;
- actual file bytes and `artifact_bpw = npz_file_bytes * 8 / (D0*D1)`;
- model-native output fidelity after serialize/reload.

For the checked-in quantizer formula at target `0.8` and dimensions `8192×4096` (or the reverse), the estimator gives `2165.713...`, rounded down to rank `2160`. The analytic payload is `rank*(D0+D1+16)+16*(D0+D1) = 26,773,248` bits over `33,554,432` original weights, or `0.7979049683 bpw`. This is a source-derived payload estimate, not a measured artifact rate. A prior note's `0.8109504451 bpw` cannot be reproduced from this formula/rank and is unverified; do not use it as a measured rate. Compute `artifact_bpw` from actual NPZ bytes when an authorized artifact is available, and do not extrapolate this candidate to dense, shared, attention, embeddings, or LM head.

## Variant 3 — LittleBit plus optional low-rank residual overlay

A prior session note described a selected rank-2 residual experiment, but no corresponding artifact is present in the allowed local repository/scratch trees and the separate Strix run was not inspected. The local tuner source supports a configurable residual rank and writes NPZ keys `A`, `B`, and `metadata_json`; `A`/`B` are serialized FP16 and its operator adds:

`Y = X @ W_hat + (X @ A) @ B`

The local source initializes `A:[input_width,rank]`, `B:[rank,output_width]` and validates these against the base projection. This describes the generator contract only; it does not establish that a current run selected rank 2, that a particular saved file has this schema, or that the adapter has been validated after serialization. Keep adapter hashes/bytes separate and never blend or rescale the correction unless the saved reference operator says so. The C inference path does not yet load or apply adapters.

Test scoring remains deferred until all validation choices freeze; the inference branch must not score or tune against the test split.

## Variant 4 — MXFP4 candidate (experimental)

The current Python reference helper pins an Ergo MXFP4 source revision `368c86648a928e769539f3f720a42aa85450d1eb`. Its described per-expert 2-D representation is U8 packed E2M1 nibbles plus U8 E8M0 scale bytes per block of 32 values:

- code lookup in the current decoder, low nibble first then high nibble: `[+0,+0.5,+1,+1.5,+2,+3,+4,+6,-0,-0.5,-1,-1.5,-2,-3,-4,-6]`;
- scale multiplier `2^(scale_byte - 127)` per 32 decoded values;
- packed projection `[rows, columns/2]`; scale tensor `[rows, columns/32]`.

The existing uncommitted C helper assumes stacked Safetensors U8 layouts:

- up payload `[E, intermediate, hidden/2]`, up scale `[E, intermediate, hidden/32]`;
- down payload `[E, hidden, intermediate/2]`, down scale `[E, hidden, intermediate/32]`.

For Ergo dimensions, that gives up `[256,4096,4096]` with scales `[256,4096,256]`, down `[256,8192,2048]` with scales `[256,8192,128]`. These are **the helper's assumptions**, not evidence that a real target artifact has these headers. They are transposed relative to source BF16 up `[256,8192,4096]` / down `[256,4096,8192]`; prove which orientation the real MXFP4 converter stores and how its forward applies each matrix before using this loader. No real MXFP4 layer-2 artifact/scale pair has been validated here. Never infer format compatibility from the synthetic fixture.

Use a unique format ID for any variant that changes nibble order, E2M1 codebook, scale encoding, block size, transpose, or padding. “FP4” alone is not precise enough.

## Variant 5 — future dense/shared quantization

Dense layer-0 and always-active shared experts may later use BF16, MXFP4, or the user's verified sub-bit method. Keep these separate artifact families with their own quality/performance gates. No current layer-1 routed-expert result validates the dense/shared weights; do not claim a whole-model rate or quality from extrapolated bpw.

## Runtime storage/cache variants

Format and runtime state are separate axes:

1. **Disk**: immutable Safetensors or per-expert artifact files.
2. **Packed cache**: original packed codes, scales, factors, and adapter bytes, with exact byte accounting.
3. **Expanded/factor cache**: decoded factors or one projection/tile at the selected compute dtype; optional and budgeted.
4. **Working/staging**: current expert/projection plus bounded I/O and compute buffers; initial mode processes one expert at a time.

Preferred execution is packed fused matmul for MXFP4 and factor-space matmul for LittleBit. If unavailable, decode a single expert/projection or tile, measure peak RSS, and release or cache the allocation explicitly. FP16/BF16 expansion can erase the on-disk size reduction; FP32 can cost more. Never call expanded size “quantized memory.”
