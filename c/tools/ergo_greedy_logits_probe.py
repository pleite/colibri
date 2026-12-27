#!/usr/bin/env python3
"""Run an explicit Ergo package/source and capture greedy argmax/EOS logits."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


def flat_ids(encoded):
    if hasattr(encoded, "get"):
        encoded = encoded.get("input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and len(encoded) == 1 and isinstance(
            encoded[0], (list, tuple)):
        encoded = encoded[0]
    if not isinstance(encoded, (list, tuple)) or not all(type(x) is int for x in encoded):
        raise ValueError(f"unexpected tokenizer output: {type(encoded).__name__}")
    return list(encoded)


def eos_ids_from_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    values = config.get("eos_token_id")
    if isinstance(values, int):
        values = [values]
    if not isinstance(values, list) or not values or any(type(x) is not int for x in values):
        raise ValueError("generation_config.json must provide integer eos_token_id(s)")
    return values


def package_hashes(directory):
    result = {}
    for name in ("config.json", "tokenizer_config.json", "generation_config.json",
                 "chat_template.jinja"):
        path = directory / name
        if path.is_file():
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path, help="ROCm probe executable")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--overlay-dir", type=Path,
                        help="defaults to model-dir; MXFP4 packages normally use themselves")
    parser.add_argument("--source", required=True, choices=("bf16", "ejwf_mxfp4"))
    parser.add_argument("--tokenizer-dir", type=Path,
                        help="defaults to model-dir; pin deployed tokenizer for cross-package tests")
    parser.add_argument("--prompt", default="Write the first 5 prime numbers")
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--score-eos-id", type=int, default=248,
                        help="EOS candidate scored without changing greedy selection")
    parser.add_argument("--expected-prompt-tokens", type=int, default=56)
    parser.add_argument("--expected-output-id-sha256",
                        help="optional SHA-256 of little-endian uint32 output IDs")
    parser.add_argument("--trace", required=True, type=Path, help="fresh JSONL path")
    parser.add_argument("--status", required=True, type=Path, help="atomic progress JSON path")
    parser.add_argument("--summary", required=True, type=Path, help="fresh JSON summary path")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve(strict=True)
    overlay_dir = (args.overlay_dir or args.model_dir).resolve(strict=True)
    tokenizer_dir = (args.tokenizer_dir or args.model_dir).resolve(strict=True)
    if not args.probe.is_file() or not args.probe.stat().st_mode & 0o111:
        raise SystemExit(f"probe is not an executable file: {args.probe}")
    if args.context <= 0 or args.max_new_tokens <= 0 or args.score_eos_id < 0:
        raise SystemExit("context, output cap, and EOS target must be positive")
    for path in (args.trace, args.summary):
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing artifact: {path}")
    if len({args.trace.resolve(), args.status.resolve(), args.summary.resolve()}) != 3:
        raise SystemExit("trace, status, and summary must be distinct paths")
    args.trace.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.status.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.summary.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    model_hashes = package_hashes(model_dir)
    tokenizer_hashes = package_hashes(tokenizer_dir)
    if (model_hashes.get("chat_template.jinja") and
            tokenizer_hashes.get("chat_template.jinja") and
            model_hashes["chat_template.jinja"] != tokenizer_hashes["chat_template.jinja"]):
        raise SystemExit("model and selected tokenizer package use different chat templates")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Transformers is required in this Python environment") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": args.prompt}]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, reasoning_effort=None)
    prompt_ids = flat_ids(encoded)
    if not prompt_ids:
        raise SystemExit("chat template produced an empty prompt")
    if args.expected_prompt_tokens and len(prompt_ids) != args.expected_prompt_tokens:
        raise SystemExit(
            f"prompt token count mismatch: got {len(prompt_ids)}, "
            f"expected {args.expected_prompt_tokens}")

    eos_ids = eos_ids_from_config(model_dir / "generation_config.json")
    if args.score_eos_id not in eos_ids:
        raise SystemExit(f"scored EOS ID {args.score_eos_id} is absent from {eos_ids}")
    if len(prompt_ids) + args.max_new_tokens > args.context:
        raise SystemExit("prompt plus output cap exceeds the selected context limit")

    prompt_hash = hashlib.sha256(struct.pack(f"<{len(prompt_ids)}I", *prompt_ids)).hexdigest()
    payload = " ".join(map(str, [len(eos_ids), *eos_ids,
                                  len(prompt_ids), *prompt_ids])) + "\n"
    command = [str(args.probe.resolve()), str(model_dir), str(overlay_dir),
               args.source, str(args.context), str(args.max_new_tokens),
               str(args.score_eos_id), str(args.trace.resolve()),
               str(args.status.resolve())]
    completed = subprocess.run(command, input=payload, text=True, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"greedy-logit probe failed with exit code {completed.returncode}")

    records = [json.loads(line) for line in args.trace.read_text(encoding="utf-8").splitlines()]
    header = next(row for row in records if row.get("type") == "header")
    tokens = [row for row in records if row.get("type") == "token"]
    result_record = next(row for row in records if row.get("type") == "summary")
    runtime_metrics = next((row for row in records if row.get("type") == "runtime_metrics"), {})
    token_ids = [row["selected_id"] for row in tokens]
    output_id_hash = hashlib.sha256(
        struct.pack(f"<{len(token_ids)}I", *token_ids)).hexdigest()
    visible_text = tokenizer.decode(token_ids, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
    raw_text = tokenizer.decode(token_ids, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    first_answer_step = None
    for end in range(1, len(token_ids) + 1):
        prefix = tokenizer.decode(token_ids[:end], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        if re.search(r"2\s*,\s*3\s*,\s*5\s*,\s*7\s*,\s*11", prefix):
            first_answer_step = end - 1
            break
    summary = {
        "source": args.source,
        "model_dir": str(model_dir),
        "overlay_dir": str(overlay_dir),
        "tokenizer_dir": str(tokenizer_dir),
        "prompt": args.prompt,
        "prompt_tokens": len(prompt_ids),
        "prompt_token_ids_sha256_le_u32": prompt_hash,
        "context_limit": args.context,
        "max_new_tokens": args.max_new_tokens,
        "prefill_chunk_rows": header.get("prefill_chunk_rows"),
        "eos_ids": eos_ids,
        "scored_eos_id": args.score_eos_id,
        "generated_tokens": len(tokens),
        "output_token_ids_sha256_le_u32": output_id_hash,
        "expected_output_id_sha256_le_u32": args.expected_output_id_sha256,
        "output_ids_match_baseline": (
            output_id_hash == args.expected_output_id_sha256
            if args.expected_output_id_sha256 else None),
        "argmax_matches": result_record["argmax_matches"],
        "all_selected_ids_equal_argmax": all(row["argmax_matches"] for row in tokens),
        "finish_reason": result_record["finish_reason"],
        "first_24_token_ids_and_strings": [
            {"id": token, "piece": tokenizer.convert_ids_to_tokens(token)}
            for token in token_ids[:24]],
        "first_complete_answer_step_zero_based": first_answer_step,
        "decoded_visible_text": visible_text,
        "decoded_with_special_tokens": raw_text,
        "eos_logprob_at_answer_step": (
            tokens[first_answer_step]["eos_logprob"]
            if first_answer_step is not None else None),
        "eos_logprob_after_answer": (
            [row["eos_logprob"] for row in tokens[first_answer_step + 1:]]
            if first_answer_step is not None else []),
        "runtime_metrics": runtime_metrics,
        "trace_header": header,
        "model_package_sha256": model_hashes,
        "tokenizer_package_sha256": tokenizer_hashes,
        "trace_path": str(args.trace.resolve()),
        "status_path": str(args.status.resolve()),
        "summary_path": str(args.summary.resolve()),
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
