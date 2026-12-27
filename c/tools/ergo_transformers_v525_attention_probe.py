#!/usr/bin/env python3
"""Compare Colibri traces with pinned Transformers Ergo source classes.

This is deliberately layer-bounded: four attention modules, one dense layer, and one selected row from each sampled sparse layer are populated from checkpoint tensors. The checkpoint is streamed by Safetensors; no complete model or full sparse expert bank is instantiated.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo import modeling_ergo
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention,
    ErgoRMSNorm,
    ErgoRotaryEmbedding,
    ErgoExperts,
    ErgoSharedExpert,
    ErgoTopkRouter,
)

from ergo_checkpoint_layer_reference import (
    CheckpointReader,
    metrics,
    probability_distribution_metrics,
    read_c_routes,
    load_c_bf16_file,
    load_c_hidden_file,
)

HIDDEN = 8192
HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
TOKEN_IDS = (2, 3)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def compare_router_class(reader, config, output, layer):
    post_attention = load_c_hidden_file(output, f"after_attention_layer_{layer:02d}.f32")
    norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
    with torch.no_grad():
        norm.weight.copy_(reader.tensor(f"layers.{layer}.ffn_norm.weight"))
    router_input = norm(post_attention.unsqueeze(0)).to(torch.bfloat16)

    router = ErgoTopkRouter(config).eval()
    with torch.no_grad():
        gate = reader.tensor(f"layers.{layer}.feed_forward.gate_kernel")
        router.linear.weight.copy_(gate.T.float())
        router.e_score_correction_bias.copy_(
            reader.tensor(f"layers.{layer}.feed_forward.router_bias").float()
        )
    with torch.inference_mode():
        _logits, class_weights, class_ids = router(router_input)
    c_ids, c_weights, _branch = read_c_routes(output, layer)

    aligned_weights = torch.empty_like(c_weights)
    for row in range(c_ids.shape[0]):
        if set(class_ids[row].tolist()) != set(c_ids[row].tolist()):
            raise AssertionError(f"layer {layer} official router ID set differs at row {row}")
        by_expert = {
            int(expert): class_weights[row, slot]
            for slot, expert in enumerate(class_ids[row].tolist())
        }
        aligned_weights[row] = torch.stack([
            by_expert[int(expert)] for expert in c_ids[row].tolist()
        ])
    return {
        "route_id_set_equal": True,
        "gate_weights_aligned_to_c_order": metrics(aligned_weights, c_weights),
    }


def compare_sparse_moe_classes(reader, config, output, layer=1, row=0):
    post_attention = load_c_hidden_file(output, f"after_attention_layer_{layer:02d}.f32")
    ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
    with torch.no_grad():
        ffn_norm.weight.copy_(reader.tensor(f"layers.{layer}.ffn_norm.weight"))
    expert_input = ffn_norm(post_attention[row:row + 1]).to(torch.bfloat16)

    router = ErgoTopkRouter(config).eval()
    with torch.no_grad():
        gate = reader.tensor(f"layers.{layer}.feed_forward.gate_kernel")
        router.linear.weight.copy_(gate.T.float())
        router.e_score_correction_bias.copy_(
            reader.tensor(f"layers.{layer}.feed_forward.router_bias").float()
        )
    with torch.inference_mode():
        _logits, route_weights, route_ids = router(expert_input)
    c_ids, _c_weights, c_branch = read_c_routes(output, layer)
    if set(route_ids[0].tolist()) != set(c_ids[row].tolist()):
        raise AssertionError(f"layer {layer} official router ID set differs at row {row}")

    selected_ids = route_ids[0].tolist()
    small_config = copy.deepcopy(config)
    small_config.num_experts = len(selected_ids)
    with torch.device("meta"):
        experts = ErgoExperts(small_config)
        shared = ErgoSharedExpert(config)
    up_key = f"layers.{layer}.feed_forward.up_proj"
    down_key = f"layers.{layer}.feed_forward.down_proj"
    scale_key = f"layers.{layer}.feed_forward.expert_output_norm.scale"
    up = torch.stack([reader.slice(up_key, expert) for expert in selected_ids])
    down = torch.stack([reader.slice(down_key, expert) for expert in selected_ids])
    scales = torch.stack([reader.slice(scale_key, expert) for expert in selected_ids])
    experts.up_proj = torch.nn.Parameter(up, requires_grad=False)
    experts.down_proj = torch.nn.Parameter(down, requires_grad=False)
    experts.post_expert_norm.weight = torch.nn.Parameter(scales, requires_grad=False)

    shared_up = reader.tensor(f"layers.{layer}.feed_forward.shared_up_proj")
    shared_down = reader.tensor(f"layers.{layer}.feed_forward.shared_down_proj")
    shared.up_proj.weight = torch.nn.Parameter(shared_up.T, requires_grad=False)
    shared.down_proj.weight = torch.nn.Parameter(shared_down.T, requires_grad=False)
    shared.norm.weight = torch.nn.Parameter(
        reader.tensor(f"layers.{layer}.feed_forward.shared_expert_output_norm.scale"),
        requires_grad=False,
    )
    experts.eval()
    shared.eval()

    local_ids = torch.arange(len(selected_ids), dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        routed = experts(expert_input, local_ids, route_weights)
        shared_out = shared(expert_input)
        combined = routed + shared_out
    return {
        "layer": layer,
        "row": row,
        "selected_experts": len(selected_ids),
        "route_ids_equal_as_set": True,
        "route_weights": metrics(route_weights, torch.stack([
            _c_weights[row, (c_ids[row] == expert).nonzero(as_tuple=True)[0][0]]
            for expert in selected_ids
        ]).unsqueeze(0)),
        "expert_plus_shared_branch_vs_c": metrics(
            combined[0].float(), c_branch[row]
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("c_output_dir")
    parser.add_argument("report")
    parser.add_argument("--c-probe-sha256", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    report_path = Path(args.report)
    if report_path.exists():
        parser.error("report path must be fresh; refusing to overwrite")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint = Path(args.checkpoint)
    output = Path(args.c_output_dir)
    reader = CheckpointReader(checkpoint)
    config = ErgoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    rotary = ErgoRotaryEmbedding(config, device="cpu")
    position_ids = torch.arange(len(TOKEN_IDS), dtype=torch.long).unsqueeze(0)
    token_rows = torch.stack([
        reader.slice("tok_embeddings.weight", token) for token in TOKEN_IDS
    ]).float()
    report_layers = []

    for layer in range(4):
        if layer == 0:
            residual = token_rows
        else:
            residual = load_c_hidden_file(output, f"layer_{layer - 1:02d}.bin")

        norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        with torch.no_grad():
            norm.weight.copy_(reader.tensor(f"layers.{layer}.attention_norm.weight"))
        attention_input = norm(residual.unsqueeze(0)).to(torch.bfloat16)

        attention = ErgoAttention(config, layer).eval()
        attention.qkv_proj.to(dtype=torch.bfloat16)
        attention.o_proj.to(dtype=torch.bfloat16)
        with torch.no_grad():
            attention.qkv_proj.weight.copy_(reader.tensor(f"layers.{layer}.attention.wqkv.weight"))
            attention.o_proj.weight.copy_(reader.tensor(f"layers.{layer}.attention.wo.weight"))
            attention.q_norm.weight.copy_(reader.tensor(f"layers.{layer}.attention.q_norm.weight"))
            attention.k_norm.weight.copy_(reader.tensor(f"layers.{layer}.attention.k_norm.weight"))

        layer_type = config.layer_types[layer]
        if layer_type == "sliding_attention":
            cos, sin = rotary(attention_input, position_ids, layer_type)
            position_embeddings = (cos, sin)
        else:
            position_embeddings = None

        seq_len = len(TOKEN_IDS)
        attention_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=torch.float32)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        attention_mask.masked_fill_(causal[None, None, :, :], torch.finfo(torch.float32).min)

        captured = {}
        def save_qkv(_module, _inputs, result):
            captured["qkv"] = result.detach()
        def save_context(_module, inputs, _result):
            captured["context"] = inputs[0].detach()
        qkv_hook = attention.qkv_proj.register_forward_hook(save_qkv)
        context_hook = attention.o_proj.register_forward_hook(save_context)

        with torch.inference_mode():
            projected, probabilities = attention(
                hidden_states=attention_input,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
            )
        qkv_hook.remove()
        context_hook.remove()

        qkv = captured["qkv"].reshape(1, seq_len, HEADS + 2 * KV_HEADS, HEAD_DIM)
        q, k, v = qkv.split((HEADS, KV_HEADS, KV_HEADS), dim=2)
        v = v.transpose(1, 2).transpose(1, 2).contiguous().reshape(seq_len, KV_HEADS * HEAD_DIM)
        # Query/key after normalization and RoPE are captured by wrapping only the
        # source utility; the ErgoAttention class still performs all surrounding work.
        # Recompute these traces from the exact module operations for stable ordering.
        q_norm = attention.q_norm(q).transpose(1, 2)
        k_norm = attention.k_norm(k).transpose(1, 2)
        if position_embeddings is not None:
            q_norm, k_norm = modeling_ergo.apply_rotary_pos_emb(
                q_norm, k_norm, *position_embeddings
            )
        q_trace = q_norm.transpose(1, 2).contiguous().reshape(seq_len, HEADS * HEAD_DIM)
        k_trace = k_norm.transpose(1, 2).contiguous().reshape(seq_len, KV_HEADS * HEAD_DIM)
        context = captured["context"].reshape(seq_len, HIDDEN)
        probabilities = probabilities[0]

        sliding = layer_type == "sliding_attention"
        cache_capacity = config.sliding_window if sliding else seq_len
        padded_probabilities = torch.zeros(
            (seq_len, HEADS, cache_capacity), dtype=probabilities.dtype
        )
        padded_probabilities[:, :, :seq_len] = probabilities.transpose(0, 1)

        c_qkv = load_c_bf16_file(output, f"qkv_layer_{layer:02d}.bf16", 10240)
        c_q = load_c_bf16_file(output, f"query_layer_{layer:02d}.bf16")
        c_k = load_c_bf16_file(output, f"key_layer_{layer:02d}.bf16", KV_HEADS * HEAD_DIM)
        c_v = load_c_bf16_file(output, f"value_layer_{layer:02d}.bf16", KV_HEADS * HEAD_DIM)
        c_probs = load_c_bf16_file(
            output, f"attention_probabilities_layer_{layer:02d}.bf16",
            HEADS * cache_capacity,
        ).reshape(seq_len, HEADS, cache_capacity)
        c_context = load_c_bf16_file(output, f"attention_context_layer_{layer:02d}.bf16")
        c_projected = load_c_bf16_file(output, f"attention_projected_layer_{layer:02d}.bf16")

        report_layers.append({
            "layer": layer,
            "layer_type": layer_type,
            "qkv": metrics(captured["qkv"].reshape(seq_len, 10240).float(), c_qkv),
            "query_after_norm_rope": metrics(q_trace.float(), c_q),
            "key_after_norm_rope": metrics(k_trace.float(), c_k),
            "value": metrics(v.float(), c_v),
            "attention_probability_distribution": probability_distribution_metrics(
                padded_probabilities.float(), c_probs,
            ),
            "attention_context": metrics(context.float(), c_context),
            "attention_projected": metrics(projected[0].float(), c_projected),
            "router_source_class": (
                compare_router_class(reader, config, output, layer) if layer > 0 else None
            ),
        })

    # Instantiate the pinned full decoder-layer class on meta first so the
    # large dense MLP parameters are populated from checkpoint storage without
    # allocating an additional random 32-bit copy.
    with torch.device("meta"):
        dense_layer = modeling_ergo.ErgoDecoderLayer(config, 0)
    dense_layer.eval()

    def replace_parameter(module, name, key):
        setattr(module, name, torch.nn.Parameter(reader.tensor(key), requires_grad=False))

    replace_parameter(dense_layer.input_layernorm, "weight", "layers.0.attention_norm.weight")
    replace_parameter(dense_layer.post_attention_layernorm, "weight", "layers.0.post_attention_norm.weight")
    replace_parameter(dense_layer.pre_feedforward_layernorm, "weight", "layers.0.ffn_norm.weight")
    replace_parameter(dense_layer.post_feedforward_layernorm, "weight", "layers.0.post_ffn_norm.weight")
    replace_parameter(dense_layer.attention_residual_gate, "weight", "layers.0.post_attention_residual.scale")
    replace_parameter(dense_layer.feedforward_residual_gate, "weight", "layers.0.post_ffn_residual.scale")
    replace_parameter(dense_layer.self_attn.qkv_proj, "weight", "layers.0.attention.wqkv.weight")
    replace_parameter(dense_layer.self_attn.o_proj, "weight", "layers.0.attention.wo.weight")
    replace_parameter(dense_layer.self_attn.q_norm, "weight", "layers.0.attention.q_norm.weight")
    replace_parameter(dense_layer.self_attn.k_norm, "weight", "layers.0.attention.k_norm.weight")
    replace_parameter(dense_layer.mlp.up_proj, "weight", "layers.0.feed_forward.up.weight")
    replace_parameter(dense_layer.mlp.down_proj, "weight", "layers.0.feed_forward.down.weight")

    layer0_positions = position_ids
    layer0_cos, layer0_sin = rotary(
        token_rows.unsqueeze(0).to(torch.bfloat16), layer0_positions, config.layer_types[0]
    )
    layer0_mask = torch.zeros((1, 1, len(TOKEN_IDS), len(TOKEN_IDS)), dtype=torch.float32)
    layer0_causal = torch.triu(
        torch.ones((len(TOKEN_IDS), len(TOKEN_IDS)), dtype=torch.bool), diagonal=1
    )
    layer0_mask.masked_fill_(
        layer0_causal[None, None, :, :], torch.finfo(torch.float32).min
    )
    captured_dense = {}
    def save_post_attention(_module, inputs):
        captured_dense["post_attention_hidden"] = inputs[0].detach()
    post_attention_hook = dense_layer.pre_feedforward_layernorm.register_forward_pre_hook(
        save_post_attention
    )
    with torch.inference_mode():
        dense_class_output = dense_layer(
            token_rows.unsqueeze(0),
            position_embeddings=(layer0_cos, layer0_sin),
            attention_mask=layer0_mask,
            cache=None,
        )
    post_attention_hook.remove()
    post_attention_hidden = captured_dense["post_attention_hidden"][0]
    c_dense_output = load_c_hidden_file(output, "layer_00.bin")
    c_after_attention = load_c_hidden_file(output, "after_attention_layer_00.f32")
    dense_residual = post_attention_hidden
    dense_input = F.rms_norm(
        dense_residual.float(), (HIDDEN,),
        dense_layer.pre_feedforward_layernorm.weight.float(), config.rms_norm_eps,
    ).to(dense_layer.mlp.up_proj.weight.dtype)
    dense_mid = F.relu(F.linear(dense_input, dense_layer.mlp.up_proj.weight)).square()
    dense_branch = F.linear(dense_mid, dense_layer.mlp.down_proj.weight)
    dense_normalized = F.rms_norm(
        dense_branch.float(), (HIDDEN,),
        dense_layer.post_feedforward_layernorm.weight.float(), config.rms_norm_eps,
    )
    dense_gate = dense_layer.feedforward_residual_gate.weight.float()
    dense_branch_gate = dense_gate.sigmoid()
    dense_residual_gate = torch.sqrt(1.0 + dense_branch_gate) * torch.exp(
        -0.5 * F.softplus(dense_gate)
    )
    dense_formula_output = dense_branch_gate * dense_normalized + dense_residual_gate * dense_residual

    manifest = {
        "status": "pinned_transformers_source_class_measurement_not_gated",
        "scope": "ErgoAttention for layers 0-3, ErgoTopkRouter for sparse layers 1-3, ErgoExperts plus ErgoSharedExpert for row 0 of sparse layers 1-3, and full ErgoDecoderLayer for dense layer 0; BF16 real-checkpoint weights; two fixed embedding rows",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "attention_implementation": "eager",
        "checkpoint_config_sha256": sha256(reader.config_bytes),
        "checkpoint_index_sha256": sha256(reader.index_bytes),
        "c_probe_sha256": args.c_probe_sha256,
        "reference_script_sha256": sha256(Path(__file__).read_bytes()),
        "input_token_ids": list(TOKEN_IDS),
        "input_policy": "layer 0 uses checkpoint embedding rows; layers 1-3 use preceding C layer output",
        "dense_layer0_decoder_class_output": metrics(
            dense_class_output[0].float(), c_dense_output
        ),
        "dense_layer0_post_attention_residual": metrics(
            post_attention_hidden.float(), c_after_attention
        ),
        "dense_layer0_decoder_class_vs_same_input_formula": metrics(
            dense_class_output[0].float(), dense_formula_output
        ),
        "sparse_moe_source_classes": [
            compare_sparse_moe_classes(reader, config, output, layer=layer, row=0)
            for layer in (1, 2, 3)
        ],
        "source_class_runtime_note": "Transformers emitted `You tried to access the ExpertsInterface with a config._experts_implementation set to None`. Its message identifies standalone expert modules as an expected case; the run completed with exit 0.",
        "sparse_moe_class_policy": "For row 0 of each sampled sparse layer 1-3, the official router selected 8 actual experts; the official ErgoExperts submodule was given those 8 slices reindexed 0-7, and ErgoSharedExpert was run on the same input. Combined branches were compared with the C MoE branches. No other experts were loaded.",
        "layers": report_layers,
        "limitations": [
            "the full sparse ErgoMoE wrapper was not instantiated; source `ErgoExperts` and `ErgoSharedExpert` were exercised for row 0 of layers 1-3 using only each row's eight selected slices",
            "two embedding rows are not tokenizer output or a natural activation distribution",
            "eager attention is explicit; backend-specific kernels may differ",
            "no acceptance tolerance was provided, so results are measurements, not a parity pass",
            "no candidate overlay, final norm, LM head, prefill/decode, or model-quality claim",
        ],
    }
    report_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(manifest, indent=2, allow_nan=False))
    reader.close()


if __name__ == "__main__":
    main()
