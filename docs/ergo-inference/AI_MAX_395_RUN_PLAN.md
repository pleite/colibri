# Ergo LittleBit on AI Max+ 395 — run plan and machine requests

## Target

Run the Ergo 55B checkpoint on a Ryzen AI Max+ 395 host with 64 GB system RAM,
streaming weights and using `ergo-littlebit-expert-v1` for the routed expert
projection factors. The exact upstream user quantization method remains
unidentified; this plan uses the separately named LittleBit candidate and does
not claim it is the user's original method.

## Verified state in this checkout

- The Ergo path is not a model runner yet: there is no Ergo catalogue, real
  LittleBit artifact reader, full CPU forward, cache, or CLI.
- `c/ergo_littlebit.h` evaluates packed factors directly without forming dense
  weights. Its test is synthetic. The operator now parallelizes independent
  batch rows with OpenMP while retaining one rank-sized workspace per worker.
- There are no Ergo LittleBit NPZ/manifest artifacts or model index in this
  checkout. Do not copy model weights, user prompts, or active run outputs into
  Git.
- This execution environment is an Intel Xeon with 7.5 GiB RAM and has no
  `/dev/accel`, `/dev/dri`, ROCm tools, Vulkan tools, or AIE compiler. It cannot
  validate the requested target hardware.
- The account's `vnni-int8-matmul` sample supplies XDNA2 runtime/kernel
  examples, but its fixed INT8 shapes are not evidence of LittleBit factor
  acceleration. Its NPU path cannot handle one-row decode with the checked-in
  kernel set. The ROCm/Vulkan toolbox repositories provide GPU environment
  examples, not an Ergo LittleBit executor.

## Implementation sequence

1. **Artifact contract and reader:** implement a bounded, versioned NPZ loader
   for the documented LittleBit arrays; validate dtype, shape, padding, hash,
   checkpoint revision, and layer/expert identity.
2. **Safetensors catalogue and source validation:** reconcile the source index
   and headers; verify one read-only BF16 expert slice without loading the
   checkpoint.
3. **CPU oracle:** implement and validate exact Ergo BF16 layer primitives and
   full-model routing/logits before comparing quantized operators.
4. **LittleBit execution:** connect the real serialized factors and optional
   residual adapters to the expert path; validate round-trip output against a
   dense oracle on bounded fixtures and model-native activations.
5. **64 GB memory plan:** stream one active expert at a time; separately cap
   KV, packed factors, activations, staging, and runtime headroom. Measure RSS
   and I/O; never infer fit from nominal 64 GB alone.
6. **GPU:** after CPU parity, add a dedicated ROCm factor-space kernel that
   consumes packed signs/scales and computes both products without expanding
   or materializing dense weights. Compare outputs and end-to-end benefit on
   the AI Max+ 395.
7. **NPU:** consider only batched prefill after compiling exact LittleBit
   factor shapes and proving conversion, synchronization, buffer ownership,
   and benefit. No one-row decode claim; reject unsupported shapes explicitly.
8. **Run and report:** short deterministic generation first, then cold/warm
   runs under explicit memory caps. Keep quality, throughput, peak RSS/GTT,
   bytes read, and cache accounting as separate measurements.

## Requests for the model running on the AI Max+ host

Please return sanitized command output and paths/metadata only. Keep source
checkpoints and quantized artifacts outside this repository. Do not inspect,
change, restart, or score a separate active tuning run or its test split.

### [ASK-HW] Confirm device/runtime visibility

Run on the target host and provide the output:

```sh
uname -a
lscpu
free -h
ls -l /dev/accel/accel0 /dev/dri/renderD* 2>&1
lspci -nn | grep -iE '17f0|1002|amd|display|vga' || true
lsmod | grep -E 'amdxdna|amdgpu' || true
rocminfo 2>&1 | head -80
vulkaninfo --summary 2>&1 | head -100
```

Also report the host kernel, ROCm version, Mesa/Vulkan driver, and whether the
process runs directly on the host or in Podman/Docker.

### [ASK-MODEL] Identify the exact local inputs

Provide the Ergo checkpoint directory path, its pinned revision, and the paths
to the Safetensors index and LittleBit expert artifacts/manifest. Do not upload
weights. Confirm the artifact format is `ergo-littlebit-expert-v1` and provide
the manifest's format version, source checkpoint revision, quantizer revision,
projection dimensions, selected rank, file sizes, and hashes.

If the artifacts do not exist on the target, say so and provide the quantizer
command/source revision used to create them. Do not run conversion against a
test split or overwrite an existing output directory.

### [ASK-RUN] State the intended inference envelope

Provide the desired maximum context length, prefill batch size, generation
length, process memory cap, model/artifact filesystem type, and whether GPU
acceleration is required or optional. Do not include private prompts; a
synthetic or public smoke prompt is sufficient.

## Acceptance gate before a target run

Do not report Ergo inference, NPU use, or GPU use as working until all are
demonstrated independently: real source-header reconciliation; real serialized
LittleBit load and hash/shape checks; exact CPU layer parity; serialized
LittleBit output parity on captured model-native activations; accelerator
dispatch telemetry proving a hardware kernel ran; and bounded end-to-end
generation on the target host. Missing device/artifact information is a blocker,
not a CPU-fallback success.
