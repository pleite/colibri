# Ergo model architecture and checkpoint contract

## Identity and evidence

- Checkpoint: `Amazon-FMR-Ergo-bf16`; model revision `f47e685ec4b5095a0880e05cc514a4026859f9ed`.
- Config `model_type="ergo"`, `architectures=["ErgoForCausalLM"]`, `model_flavor="55b"`, `torch_dtype="bfloat16"`.
- Reference implementation inspected: `transformers.models.ergo.modeling_ergo` / `configuration_ergo`, Transformers **5.25.0**. Treat this pinned source plus the checkpoint config/headers as the numerical authority for the first CPU implementation.
- Checkpoint index: 65 Safetensors shards, 1,149 named tensors, `metadata.total_size=2,215,668,481,024` bytes. The entire directory was about 2.292 TB in the prior inventory. Do not load it as one model tensor set.
- Raw config does not store expanded `layer_types`/`mlp_layer_types`; `ErgoConfig` derives them. Reproduce the derivation or record the resolved arrays in the runtime manifest.

## Dimensions and layer topology

| Property | Value |
|---|---:|
| Transformer blocks | 64, indices 0–63 |
| Dense MLP blocks | 1: layer 0 |
| MoE MLP blocks | 63: layers 1–63 |
| Hidden width | 8,192 |
| Vocabulary | 262,144 |
| Query heads | 64 |
| KV heads | 8 |
| Head dimension | 128 |
| Routed experts per MoE layer | 256 |
| Routed experts per token | top-8 |
| Routed expert intermediate width | 4,096 |
| Shared expert intermediate width | 8,192 |
| Layer-0 dense intermediate width | 32,768 |
| Sliding attention window | 512 tokens |
| Max positions in this checkpoint config | 1,048,576 |
| RMS norm epsilon | `1e-12` |
| RoPE theta | `1,000,000` |

`mlp_layer_types` is dense at index 0 and sparse at 1–63. `layer_types` is full attention at zero-based indices `3, 7, 11, …, 63` (every fourth layer); the other 48 blocks use sliding attention. Sliding attention uses RoPE with the configured theta and a 512-token window. Full attention uses the complete context and no position embeddings. `global_attention_scale` is null for this checkpoint, so do not add a global-attention logit scale.

The model is grouped-query causal self-attention: fused QKV projection size `(64 + 2×8)×128 = 10,240`, followed by Q/K RMSNorm, sliding-layer RoPE where applicable, causal/full or sliding mask, and an output projection. Attention weights have no linear bias. KV state is per layer and must respect full-vs-sliding semantics; one generic fixed-window cache is not correct for all layers.

## Exact block computation

### Attention branch

1. Apply `attention_norm` to the residual stream.
2. Project fused QKV, reshape into 64 Q heads and 8 K/V heads of width 128.
3. Apply per-head-dimension RMSNorm to Q and K.
4. Apply rotary embeddings to Q/K only for sliding-attention blocks. Full-attention blocks do not receive position embeddings.
5. Update the correct per-layer KV state using cache positions, apply the causal full/sliding mask, scaled dot-product attention (`head_dim**-0.5`), and `wo`. Keep cache positions/order separate from RoPE `position_ids`; padded rows may have repeated position IDs even though cache positions remain ordered.
6. Apply `post_attention_norm`; combine branch and residual using the learned elementwise `post_attention_residual.scale` gate:

   `branch_gate = sigmoid(w)`

   `residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(w))`

   `hidden = branch_gate * normalized_attention + residual_gate * residual`

### Feed-forward branch

1. Apply `pre_feedforward_layernorm` (checkpoint key: `ffn_norm.weight`).
2. Layer 0: `down(relu(x @ up))`, where `relu2(x)=relu(x)^2`; no gate projection.
3. Layers 1–63: compute router logits in FP32, `scores=sigmoid(logits)`, select top-8 indices using `scores + router_bias` for selection, gather the **uncorrected** sigmoid scores for selected experts, normalize selected weights by `(sum + 1e-20)`, and multiply by `moe_routed_scaling_factor=sqrt(8)=2.8284271247461903`.
4. For each routed expert, compute `down(relu2(x @ up_proj))`, then apply that expert's learned RMSNorm scale. Weight the normalized route outputs and sum over top-8.
5. Independently compute the always-active shared path `shared_down(relu2(x @ shared_up))`, followed by its RMSNorm; add it to the routed sum.
6. Apply `post_feedforward_layernorm` (checkpoint key `post_ffn_norm.weight`), then the learned `post_ffn_residual.scale` gate using the same formula as the attention branch.

The expert matrices use the Ergo forward's `X @ W` order: `up_proj[e]` is `[input=8192, output=4096]`, `down_proj[e]` is `[input=4096, output=8192]`. The checkpoint's `gate_kernel`, `shared_up_proj`, and `shared_down_proj` are also input-first; Transformers v5.25.0's checkpoint conversion mapping explicitly transposes them when loading into ordinary `nn.Linear` modules. A direct checkpoint reader should therefore compute `X @ W` for these raw input-first tensors, while ordinary attention and dense-MLP `nn.Linear` weights remain stored output-first. Evidence: [Transformers PR #51575, Ergo checkpoint conversion mapping](https://github.com/huggingface/transformers/pull/51575/files). Do not infer axes from square shapes or `nn.Linear` names; use the conversion mapping and forward expression.

The full model applies the final RMSNorm and an untied LM head (`tie_word_embeddings=false`). Router logits and LM logits are produced with FP32 accumulation by the reference `ErgoLinearWithFP32Output` path. Preserve the reference's float handling for gates, norms, router bias, and logits even though most matrix payloads are BF16.

## Checkpoint keys and observed headers

Root tensors:

- `tok_embeddings.weight`: `(262144,8192)`, F32 in the inspected checkpoint.
- `output.weight`: `(262144,8192)`, BF16.
- `norm.weight`: `(8192,)`, F32.

Each layer has these observed attention/norm keys:

- `layers.{L}.attention.wqkv.weight`: `(10240,8192)`, BF16.
- `layers.{L}.attention.wo.weight`: `(8192,8192)`, BF16.
- `layers.{L}.attention.q_norm.weight`, `k_norm.weight`: `(128,)` each.
- `layers.{L}.attention_norm.weight`, `post_attention_norm.weight`, `ffn_norm.weight`, `post_ffn_norm.weight`: `(8192,)` each.
- `layers.{L}.post_attention_residual.scale`, `post_ffn_residual.scale`: `(8192,)` each; F32 in observed headers.

Layer 0 dense MLP:

- `layers.0.feed_forward.up.weight`: `(32768,8192)`, BF16; forward consumes hidden width 8,192 and emits 32,768.
- `layers.0.feed_forward.down.weight`: `(8192,32768)`, BF16.

Every sparse MoE layer `L=1..63` has:

- `layers.{L}.feed_forward.up_proj`: `(256,8192,4096)`, BF16 in the source checkpoint.
- `layers.{L}.feed_forward.down_proj`: `(256,4096,8192)`, BF16.
- `layers.{L}.feed_forward.gate_kernel`: `(8192,256)`, BF16.
- `layers.{L}.feed_forward.router_bias`: `(256,)`, F32.
- `layers.{L}.feed_forward.expert_output_norm.scale`: `(256,8192)`, F32.
- `layers.{L}.feed_forward.shared_up_proj`, `shared_down_proj`: `(8192,8192)`, BF16.
- `layers.{L}.feed_forward.shared_expert_output_norm.scale`: `(8192,)`, F32.

Observed key names are at the root (`layers.*`, `tok_embeddings.weight`, `output.weight`, `norm.weight`), not `model.layers.*`. Always reconcile all index entries with Safetensors headers before building the catalogue. Shard placement is storage, not layer topology; layer-2 weights in the inspected source were in `model-00004-of-00065.safetensors`.

## Special tokens and dimensions

`bos_token_id=2`, `eos_token_id=1`, `pad_token_id=0`; vocabulary size 262,144. The implementation must use the checkpoint tokenizer and template, not assume a generic tokenizer or tied head. This design describes the text causal-LM path only.

## Required validation boundaries

- Header/index compatibility is not a forward pass.
- A one-expert Safetensors slice is not a dequantization test.
- A layer-1 activation-trace test is not a full decoder parity test.
- Exact BF16 reference routing and logits are required before quantized runtime quality is discussed.
- Keep all source weights read-only; quantized artifacts and adapters are overlays with pinned source and method revisions.
