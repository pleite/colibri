---
name: ergo-inference
description: "Use when implementing Ergo inference in Colibri."
version: 1.0.0
author: Murderbot
license: MIT
metadata:
  hermes:
    tags: [ergo, inference, quantization, colibri]
    category: software-development
---

# Ergo inference in Colibri

## When to Use

Use this skill before changing Ergo model execution, artifact readers, quantized formats, caches, or accelerator dispatch in Colibri.

## Required context

Before changing code, read `docs/ergo-inference/INFERENCE_DESIGN.md`, `MODEL_ARCHITECTURE.md`, `WEIGHT_FORMAT_CONTRACT.md`, and `IMPLEMENTATION_PLAN.md`. Confirm the current branch and worktree state. Keep model weights, candidate artifacts, traces, and run outputs outside Git.

## Preserve method boundaries

- The user's original in-place sub-bit method remains unidentified. Never label LittleBit, MXFP4, or low-rank binary factors as that method.
- Treat `ergo-littlebit-expert-v1` as a separate candidate only. Its reference implementation is CC-BY-NC-4.0; do not copy it into Colibri without checking licensing.
- Keep format versions, source revisions, matrix axes, scale axes, and effective serialized bpw explicit. A requested target bpw is not a measured artifact rate.

## LittleBit candidate contract

For Ergo's input-major projection `W[D0=input,D1=output]`:

- `U_bits` unpacks to `[D0,rank]`; `V_bits` to `[rank,D1]`.
- Rows are packed in C order, least-significant bit first; bit 0 means +1 and bit 1 means -1.
- `scale_out` is FP16 `[D0]`, `scale_rank` FP16 `[rank]`, and `scale_in` FP16 `[D1]`; `original_shape` is int64 `[D0,D1]`, with scalar int64 `rank` and `format_version=1`.
- Reconstruct only for tiny parity oracles: `W_hat=((U_sign*scale_out[:,None])@(V_sign*scale_rank[:,None]))*scale_in[None,:]`.
- Runtime must evaluate `Y=((X@(U_sign*scale_out[:,None]))@(V_sign*scale_rank[:,None]))*scale_in[None,:]` directly in factor space. Do not materialize dense W for normal inference.
- `c/ergo_littlebit.h` is a CPU in-memory kernel; the caller must validate/read NPZ arrays and convert FP16 scales to float. It is not a file loader or full Ergo runtime.

## Optional residual adapter

The local generator source writes NPZ keys `A`, `B`, and `metadata_json`; A/B are FP16 and the source operator is `Y += (X@A)@B`. Treat a rank-2 configuration as historical/provisional unless a matching artifact and manifest are available. Validate A/B dimensions against the exact projection before use; keep adapter identity and bytes separate.

## Hardware policy

- Establish deterministic CPU parity first.
- Existing ROCm format IDs 0–3 are float32, int8, int4, and int2 row-wise matmul; they are not LittleBit's two-factor operator. Add a dedicated factor-space kernel rather than silently coercing the artifact.
- Existing AIE2P NPU kernels are exact-shape INT8 kernels. The build does not provide the one-row decode kernel, and its documented Qwen projection shapes do not match Ergo's low-rank factors. Do not claim NPU decode or NPU→GPU zero-copy. Only consider NPU work after matching kernels, activation conversion, buffer ownership/visibility, synchronization, and end-to-end timing are demonstrated.
- Prefer fused/direct factor-space GPU math over expanding a full dense matrix. Treat any NPU expansion proposal as unverified until measured.

## Safety and verification

- Keep the separate user-managed Strix Halo quantization/tuning run independent: do not inspect its artifacts/outputs, alter them, restart services, or score its test split.
- Use synthetic CPU fixtures first with accelerator visibility disabled. Report fixture success separately from real-artifact compatibility, model parity, and end-to-end inference.
- Never infer a real serialized format from a synthetic fixture. If no approved local artifact/header is available, mark that gate blocked rather than searching active output paths.
- Run targeted tests; inspect the full staged diff; commit only explicit paths; verify the pushed branch ref against local HEAD.
