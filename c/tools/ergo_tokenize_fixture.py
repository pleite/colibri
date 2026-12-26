#!/usr/bin/env python3
"""Generate one fixed Ergo chat-token fixture from the pinned HF tokenizer.

The serialized fixture contains token IDs and source identities, not prompt
text. Run with Transformers 5.25.0 and local checkpoint files only.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import transformers
from transformers import AutoTokenizer, GenerationConfig

MESSAGES = [{"role": "user", "content": "Hello, world!"}]
CONTINUATION_TEXT = "OK."


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output path must be fresh; refusing to overwrite")

    checkpoint = Path(args.checkpoint)
    required = [
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ]
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if missing:
        parser.error("checkpoint is missing tokenizer/config files: " + ", ".join(missing))

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=False
    )
    generation = GenerationConfig.from_pretrained(
        str(checkpoint), local_files_only=True
    )
    vocab_reader = getattr(tokenizer, "get_vocab", None)
    if not callable(vocab_reader):
        parser.error("tokenizer does not expose its token-ID vocabulary")
    valid_token_ids = set(vocab_reader().values())
    eos_token_ids = generation.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = []
    elif isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    else:
        eos_token_ids = [int(token) for token in eos_token_ids]
    if not eos_token_ids or any(token not in valid_token_ids for token in eos_token_ids):
        parser.error("generation config returned empty or out-of-vocabulary EOS IDs")
    encoded = tokenizer.apply_chat_template(
        MESSAGES, tokenize=True, add_generation_prompt=True, return_dict=True
    )
    input_ids = encoded["input_ids"]
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        if len(input_ids) != 1:
            parser.error("fixture tokenizer unexpectedly returned a batch")
        input_ids = input_ids[0]
    input_ids = [int(token) for token in input_ids]
    if not input_ids or any(token not in valid_token_ids for token in input_ids):
        parser.error("tokenizer returned empty or out-of-vocabulary IDs")

    continuation_ids = [
        int(token) for token in tokenizer.encode(
            CONTINUATION_TEXT, add_special_tokens=False
        )
    ]
    if not continuation_ids or any(token not in valid_token_ids for token in continuation_ids):
        parser.error("tokenizer returned empty or out-of-vocabulary continuation IDs")
    token_bytes = b"".join(struct.pack("<I", token) for token in input_ids)
    continuation_bytes = b"".join(struct.pack("<I", token) for token in continuation_ids)
    source_hashes = {name: sha256_file(checkpoint / name) for name in required}
    report = {
        "status": "token_fixture_generated",
        "tokenizer_class": type(tokenizer).__name__,
        "transformers_version": transformers.__version__,
        "token_count": len(input_ids),
        "input_ids": input_ids,
        "input_ids_le_u32_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "continuation_count": len(continuation_ids),
        "continuation_ids": continuation_ids,
        "continuation_ids_le_u32_sha256": hashlib.sha256(continuation_bytes).hexdigest(),
        "generation_mode": "greedy",
        "generation_eos_token_ids": eos_token_ids,
        "sources": source_hashes,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": report["status"],
        "tokenizer_class": report["tokenizer_class"],
        "transformers_version": report["transformers_version"],
        "token_count": report["token_count"],
        "input_ids_le_u32_sha256": report["input_ids_le_u32_sha256"],
        "continuation_count": report["continuation_count"],
        "continuation_ids_le_u32_sha256": report["continuation_ids_le_u32_sha256"],
        "generation_mode": report["generation_mode"],
        "generation_eos_token_ids": report["generation_eos_token_ids"],
        "sources": report["sources"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
