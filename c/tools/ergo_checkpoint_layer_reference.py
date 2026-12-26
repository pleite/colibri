#!/usr/bin/env python3
"""Tiny real-checkpoint BF16 layer oracle, following Transformers v5.25.0.

This streams only the token-embedding rows and tensors for layers 0..3. The
checkpoint is not loaded as a complete model; inputs are two fixed token IDs.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

HIDDEN = 8192
HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
EXPERTS = 256
TOP_K = 8
EPS = 1e-12
ROPE_THETA = 1_000_000.0
ROUTED_SCALE = 2.8284271247461903
TOKEN_IDS = (2, 3)


class CheckpointReader:
    def __init__(self, root):
        self.root = Path(root)
        self.index_bytes = (self.root / "model.safetensors.index.json").read_bytes()
        self.config_bytes = (self.root / "config.json").read_bytes()
        self.index = json.loads(self.index_bytes)
        self.weight_map = self.index["weight_map"]
        self.handles = {}

    def _handle(self, key):
        shard = self.weight_map[key]
        if shard not in self.handles:
            self.handles[shard] = safe_open(self.root / shard, framework="pt", device="cpu")
        return self.handles[shard]

    def tensor(self, key):
        return self._handle(key).get_tensor(key)

    def slice(self, key, index):
        return self._handle(key).get_slice(key)[index]

    def close(self):
        self.handles.clear()


def rms_norm(x, scale=None):
    if scale is None:
        return F.rms_norm(x.float(), (x.shape[-1],), eps=EPS)
    return F.rms_norm(x.float(), (x.shape[-1],), scale.float(), EPS)


def gated_residual(branch, residual, gate_weight):
    weight = gate_weight.float()
    branch_gate = weight.sigmoid()
    residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))
    return branch_gate * branch + residual_gate * residual


def rotate_half(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def apply_sliding_rope(q, k, positions):
    dtype = q.dtype
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    )
    freqs = positions[..., None].double() * inv_freq.double()[None, :]
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos().to(dtype=q.dtype)
    sin = emb.sin().to(dtype=q.dtype)
    qf, kf = q.float(), k.float()
    q = (qf * cos[None, :, :]) + (rotate_half(qf) * sin[None, :, :])
    k = (kf * cos[None, :, :]) + (rotate_half(kf) * sin[None, :, :])
    return q.to(dtype=dtype), k.to(dtype=dtype)


def reference_attention(reader, layer, hidden, positions, sliding):
    prefix = f"layers.{layer}"
    branch_dtype = torch.bfloat16
    residual = hidden
    x = rms_norm(hidden, reader.tensor(prefix + ".attention_norm.weight")).to(branch_dtype)
    qkv_weight = reader.tensor(prefix + ".attention.wqkv.weight")
    qkv = F.linear(x, qkv_weight)
    qkv_trace = qkv.reshape(hidden.shape[0], -1).float()
    qkv = qkv.reshape(hidden.shape[0], HEADS + 2 * KV_HEADS, HEAD_DIM)
    q, k, v = qkv.split((HEADS, KV_HEADS, KV_HEADS), dim=1)
    q = rms_norm(q, reader.tensor(prefix + ".attention.q_norm.weight")).to(branch_dtype)
    k = rms_norm(k, reader.tensor(prefix + ".attention.k_norm.weight")).to(branch_dtype)
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    if sliding:
        q, k = apply_sliding_rope(q, k, positions)

    query_trace = q.transpose(0, 1).contiguous().reshape(hidden.shape[0], -1).float()
    key_trace = k.transpose(0, 1).contiguous().reshape(hidden.shape[0], -1).float()
    value_trace = v.transpose(0, 1).contiguous().reshape(hidden.shape[0], -1).float()

    groups = HEADS // KV_HEADS
    k = k.repeat_interleave(groups, dim=0)
    v = v.repeat_interleave(groups, dim=0)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (HEAD_DIM ** -0.5)
    qpos = positions[:, None]
    kpos = positions[None, :]
    masked = kpos > qpos
    if sliding:
        masked = masked | ((qpos - kpos) >= 512)
    scores = scores.float().masked_fill(masked[None, :, :], torch.finfo(torch.float32).min)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(branch_dtype)
    cache_capacity = 512 if sliding else len(positions)
    probability_trace = torch.zeros(
        (hidden.shape[0], HEADS, cache_capacity), dtype=branch_dtype
    )
    for row in range(hidden.shape[0]):
        probability_trace[row, :, :len(positions)] = probabilities[:, row, :]
    context = torch.matmul(probabilities, v).transpose(0, 1).contiguous()
    context = context.reshape(hidden.shape[0], HIDDEN)
    projected = F.linear(context, reader.tensor(prefix + ".attention.wo.weight"))
    normalized = rms_norm(projected.float(), reader.tensor(prefix + ".post_attention_norm.weight"))
    hidden = gated_residual(normalized, residual,
                            reader.tensor(prefix + ".post_attention_residual.scale"))
    return (hidden, context.float(), projected.float(), qkv_trace,
            query_trace, key_trace, value_trace, probability_trace.float())


def reference_dense(reader, hidden):
    prefix = "layers.0"
    residual = hidden
    x = rms_norm(hidden, reader.tensor(prefix + ".ffn_norm.weight")).to(torch.bfloat16)
    up = F.linear(x, reader.tensor(prefix + ".feed_forward.up.weight"))
    mid = F.relu(up).square()
    branch = F.linear(mid, reader.tensor(prefix + ".feed_forward.down.weight"))
    normalized = rms_norm(branch.float(), reader.tensor(prefix + ".post_ffn_norm.weight"))
    return gated_residual(normalized, residual,
                          reader.tensor(prefix + ".post_ffn_residual.scale"))


def routed_reference(reader, layer, hidden, c_route_ids):
    prefix = f"layers.{layer}.feed_forward"
    residual = hidden
    x = rms_norm(hidden, reader.tensor(f"layers.{layer}.ffn_norm.weight")).to(torch.bfloat16)
    gate = reader.tensor(prefix + ".gate_kernel")
    bias = reader.tensor(prefix + ".router_bias").float()
    scores = torch.sigmoid(x.float() @ gate.float())
    selection = torch.topk(scores + bias, TOP_K, dim=-1, sorted=False).indices
    route_weights = scores.gather(1, selection)
    route_weights = (route_weights / (route_weights.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE)
    route_weights = route_weights.to(x.dtype).float()

    # The C dispatcher orders the selected set deterministically; align only the
    # reduction order. IDs/weights are still checked against the pinned top-k set.
    route_ids = c_route_ids.to(torch.long)
    for row in range(route_ids.shape[0]):
        if set(route_ids[row].tolist()) != set(selection[row].tolist()):
            raise AssertionError(f"layer {layer} route set mismatch at row {row}")
    selected_weights = route_weights.new_zeros(route_weights.shape)
    for row in range(route_ids.shape[0]):
        selected_weights[row] = scores[row, route_ids[row]]
    selected_weights = (selected_weights / (selected_weights.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE)
    selected_weights = selected_weights.to(x.dtype).float()

    routed = torch.zeros_like(x, dtype=torch.float32)
    for row in range(x.shape[0]):
        weighted = []
        for slot in range(TOP_K):
            expert = int(route_ids[row, slot])
            up = reader.slice(prefix + ".up_proj", expert)
            down = reader.slice(prefix + ".down_proj", expert)
            expert_scale = reader.slice(prefix + ".expert_output_norm.scale", expert).float()
            mid = x[row:row+1] @ up
            mid = F.relu(mid).square()
            expert_out = mid @ down
            expert_out = rms_norm(expert_out, None) * expert_scale
            expert_out = expert_out.to(x.dtype)
            weighted.append(expert_out[0].float() * selected_weights[row, slot])
        routed[row] = torch.stack(weighted, dim=0).sum(dim=0).to(x.dtype).float()

    shared_up = reader.tensor(prefix + ".shared_up_proj")
    shared_down = reader.tensor(prefix + ".shared_down_proj")
    shared = (x @ shared_up)
    shared = F.relu(shared).square()
    shared = shared @ shared_down
    shared_scale = reader.tensor(prefix + ".shared_expert_output_norm.scale").float()
    shared = (rms_norm(shared, None) * shared_scale).to(x.dtype)
    branch = (routed.to(x.dtype) + shared).to(x.dtype)
    normalized = rms_norm(branch.float(), reader.tensor(f"layers.{layer}.post_ffn_norm.weight"))
    output = gated_residual(normalized, residual,
                            reader.tensor(f"layers.{layer}.post_ffn_residual.scale"))
    return output, route_ids, selected_weights, branch


def metrics(reference, candidate):
    a = reference.double().reshape(-1)
    b = candidate.double().reshape(-1)
    delta = b - a
    denom = torch.linalg.vector_norm(a).item()
    anorm = torch.linalg.vector_norm(a).item()
    bnorm = torch.linalg.vector_norm(b).item()
    cosine = torch.dot(a, b).item() / (anorm * bnorm) if anorm and bnorm else 0.0
    return {
        "elements": a.numel(),
        "max_abs": delta.abs().max().item(),
        "relative_l2": (torch.linalg.vector_norm(delta).item() / denom) if denom else 0.0,
        "cosine": max(-1.0, min(1.0, cosine)),
        "norm_ratio": (bnorm / anorm) if anorm else 0.0,
    }


def probability_distribution_metrics(reference, candidate):
    delta = (candidate.double() - reference.double()).abs()
    per_query_total_variation = 0.5 * delta.sum(dim=-1)
    return {
        "queries": per_query_total_variation.numel(),
        "mean_total_variation": per_query_total_variation.mean().item(),
        "max_total_variation": per_query_total_variation.max().item(),
        "max_abs_probability": delta.max().item(),
    }


def load_c_output(root, layer):
    return load_c_hidden_file(root, f"layer_{layer:02d}.bin")


def load_c_hidden_file(root, filename):
    path = Path(root) / filename
    raw = bytearray(path.read_bytes())
    expected_bytes = 2 * HIDDEN * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"bad C layer output size {path}: {len(raw)} != {expected_bytes}")
    return torch.frombuffer(raw, dtype=torch.float32).reshape(2, HIDDEN).clone()


def load_c_bf16_file(root, filename, width=HIDDEN):
    raw = bytearray((Path(root) / filename).read_bytes())
    if len(raw) != 2 * width * 2:
        raise ValueError(f"bad C BF16 tensor size {filename}: {len(raw)}")
    bits = torch.frombuffer(raw, dtype=torch.uint16).reshape(2, width).to(torch.int32)
    return (bits << 16).view(torch.float32)


def read_c_routes(root, layer):
    root = Path(root)
    ids_raw = bytearray((root / f"routes_layer_{layer:02d}.u32").read_bytes())
    weights_raw = bytearray((root / f"route_weights_layer_{layer:02d}.f32").read_bytes())
    branch_raw = bytearray((root / f"branch_layer_{layer:02d}.bf16").read_bytes())
    ids = torch.frombuffer(ids_raw, dtype=torch.int32).reshape(2, TOP_K).to(torch.long).clone()
    weights = torch.frombuffer(weights_raw, dtype=torch.float32).reshape(2, TOP_K).clone()
    branch = torch.frombuffer(branch_raw, dtype=torch.uint16).reshape(2, HIDDEN).clone()
    branch_f32 = (branch.to(torch.int32) << 16).view(torch.float32)
    return ids, weights, branch_f32


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("c_output_dir")
    parser.add_argument("report")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--c-probe-sha256", default="unknown")
    args = parser.parse_args()
    if Path(args.report).exists():
        parser.error("report path must be fresh; refusing to overwrite")
    torch.set_num_threads(args.threads)
    reader = CheckpointReader(args.checkpoint)
    hidden = torch.stack([reader.slice("tok_embeddings.weight", token) for token in TOKEN_IDS]).float()
    positions = torch.arange(len(TOKEN_IDS), dtype=torch.long)
    results = []

    for layer in range(4):
        sliding = layer % 4 != 3
        (reference_attention_output, reference_context, reference_projected,
         reference_qkv, reference_q, reference_k, reference_v,
         reference_probabilities) = reference_attention(
            reader, layer, hidden, positions, sliding)
        c_attention_output = load_c_hidden_file(
            args.c_output_dir, f"after_attention_layer_{layer:02d}.f32")
        c_context = load_c_bf16_file(
            args.c_output_dir, f"attention_context_layer_{layer:02d}.bf16")
        c_projected = load_c_bf16_file(
            args.c_output_dir, f"attention_projected_layer_{layer:02d}.bf16")
        c_qkv = load_c_bf16_file(args.c_output_dir, f"qkv_layer_{layer:02d}.bf16", 10240)
        c_q = load_c_bf16_file(args.c_output_dir, f"query_layer_{layer:02d}.bf16")
        c_k = load_c_bf16_file(args.c_output_dir, f"key_layer_{layer:02d}.bf16", 1024)
        c_v = load_c_bf16_file(args.c_output_dir, f"value_layer_{layer:02d}.bf16", 1024)
        cache_capacity = 512 if sliding else len(positions)
        c_probabilities = load_c_bf16_file(
            args.c_output_dir,
            f"attention_probabilities_layer_{layer:02d}.bf16",
            HEADS * cache_capacity,
        ).reshape(len(TOKEN_IDS), HEADS, cache_capacity)
        if layer == 0:
            expected = reference_dense(reader, c_attention_output)
            routes = None
        else:
            c_ids, c_weights, c_branch = read_c_routes(args.c_output_dir, layer)
            expected, ref_ids, ref_weights, ref_branch = routed_reference(
                reader, layer, c_attention_output, c_ids)
            routes = {
                "id_set_equal": True,
                "weights_relative_l2": metrics(c_weights, ref_weights)["relative_l2"],
                "branch": metrics(ref_branch, c_branch),
            }
        candidate = load_c_output(args.c_output_dir, layer)
        results.append({
            "layer": layer,
            "mlp": "dense" if layer == 0 else "sparse",
            "attention": "full" if layer % 4 == 3 else "sliding",
            "qkv": metrics(reference_qkv, c_qkv),
            "query_after_norm_rope": metrics(reference_q, c_q),
            "key_after_norm_rope": metrics(reference_k, c_k),
            "value_projection": metrics(reference_v, c_v),
            "attention_probabilities": metrics(reference_probabilities, c_probabilities),
            "probability_distribution": probability_distribution_metrics(
                reference_probabilities, c_probabilities),
            "attention_context": metrics(reference_context, c_context),
            "attention_projected": metrics(reference_projected, c_projected),
            "attention_output": metrics(reference_attention_output, c_attention_output),
            "hidden": metrics(expected, candidate),
            "route": routes,
        })
        # Feed the next local comparison the exact C hidden state that the C
        # probe consumed. This isolates each block; it is not reference-chain parity.
        hidden = candidate

    report = {
        "status": "completed_measured_not_gated",
        "scope": "layers_0_to_3_bf16_only_no_candidate_overlay",
        "input_token_ids": list(TOKEN_IDS),
        "input_provenance": "layer 0 uses checkpoint tok_embeddings rows; layers 1-3 use preceding C outputs; two fixed token IDs, not tokenizer output",
        "same_input_policy": "attention oracle uses the exact C layer input; MLP oracle uses the exact C post-attention hidden state",
        "transformers_reference": "v5.25.0 source semantics; source at https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/ergo/modeling_ergo.py",
        "runtime_versions": {
            "torch": torch.__version__,
            "transformers_installed": importlib.metadata.version("transformers"),
            "transformers_model_class_imported": False,
        },
        "probe_binary_sha256": args.c_probe_sha256,
        "reference_script_sha256": sha256(Path(__file__).read_bytes()),
        "config_sha256": sha256(reader.config_bytes),
        "index_sha256": sha256(reader.index_bytes),
        "c_artifact_sha256": {
            path.name: sha256(path.read_bytes())
            for path in sorted(Path(args.c_output_dir).iterdir())
            if path.is_file()
        },
        "layers": results,
        "limitations": [
            "two fixed embedding rows only; not a natural prompt or activation distribution",
            "layer outputs are same-input block checks; the Python reference chain is not recursively fed its own outputs",
            "attention mask is causal and pad-free for this fixture",
            "C top-k reduction is aligned to deterministic C order; selected set is checked",
            "no tokenizer, final norm, LM head, prefill/decode, candidate, or model-quality claim",
        ],
    }
    Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    reader.close()


if __name__ == "__main__":
    main()
