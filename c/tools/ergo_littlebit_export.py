#!/usr/bin/env python3
"""Export one legacy LittleBit NPZ expert into Colibri's .elbb bundle.

This stdlib-only serializer adapter does not quantize weights and does not
identify the user's original sub-bit method.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import zipfile
import zlib

HEADER = struct.Struct("<4sHHIIIIQQQI4s")
FORMAT = "ergo-littlebit-colibri-v1"
NPZ_FORMAT = "ergo-littlebit-expert-v1"
ARRAY_KEYS = {"U_bits", "V_bits", "scale_out", "scale_rank", "scale_in", "original_shape", "rank", "format_version"}


def _dtype_parts(descriptor: str) -> tuple[str, str, int]:
    match = re.fullmatch(r"([<>=|]?)([iuf])([0-9]+)", descriptor)
    if not match:
        raise ValueError(f"unsupported simple NPY dtype: {descriptor!r}")
    endian, kind, width = match.groups()
    return endian or "=", kind, int(width)


def _npy_array(raw: bytes) -> tuple[str, tuple[int, ...], bytes]:
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid NPY member")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_length = struct.unpack_from("<H", raw, 8)[0]
        start = 10
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError("truncated NPY header")
        header_length = struct.unpack_from("<I", raw, 8)[0]
        start = 12
    else:
        raise ValueError(f"unsupported NPY format version {major}.{minor}")
    if header_length > 1024 * 1024 or start + header_length > len(raw):
        raise ValueError("invalid NPY header length")
    header = ast.literal_eval(raw[start:start + header_length].decode("latin1").strip())
    if not isinstance(header, dict) or header.get("fortran_order") is not False:
        raise ValueError("Fortran-ordered or malformed NPY arrays are unsupported")
    descriptor, shape = header.get("descr"), header.get("shape")
    if not isinstance(descriptor, str) or not isinstance(shape, tuple):
        raise ValueError("invalid NPY dtype or shape")
    if any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError("invalid NPY dimensions")
    _, _, itemsize = _dtype_parts(descriptor)
    count = 1
    for dim in shape:
        count *= dim
    data = raw[start + header_length:]
    if len(data) != count * itemsize:
        raise ValueError("NPY data length does not match dtype and shape")
    return descriptor, shape, data


def _endian_prefix(endian: str) -> str:
    if endian == "=":
        return "<" if sys.byteorder == "little" else ">"
    return "<" if endian == "|" else endian


def _read_npz(npz_path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    with zipfile.ZipFile(npz_path, "r") as archive:
        names = archive.namelist()
        keys = [name[:-4] for name in names if name.endswith(".npy") and "/" not in name and "\\" not in name]
        if len(keys) != len(names) or len(keys) != len(set(keys)) or set(keys) != ARRAY_KEYS:
            raise ValueError(f"NPZ keys mismatch: expected {sorted(ARRAY_KEYS)}, got {sorted(keys)}")
        return {key: _npy_array(archive.read(f"{key}.npy")) for key in keys}


def _int_array(array: tuple[str, tuple[int, ...], bytes], shape: tuple[int, ...], name: str) -> list[int]:
    descriptor, actual_shape, data = array
    endian, kind, width = _dtype_parts(descriptor)
    if actual_shape != shape or kind != "i" or width != 8:
        raise ValueError(f"{name} must be int64 with shape {shape}")
    return [value[0] for value in struct.iter_unpack(_endian_prefix(endian) + "q", data)]


def _fp16_le(array: tuple[str, tuple[int, ...], bytes], shape: tuple[int, ...], name: str) -> bytes:
    descriptor, actual_shape, data = array
    endian, kind, width = _dtype_parts(descriptor)
    if actual_shape != shape or kind != "f" or width != 2:
        raise ValueError(f"{name} must be float16 with shape {shape}")
    prefix = _endian_prefix(endian)
    converted = bytearray()
    for (value,) in struct.iter_unpack(prefix + "e", data):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain only finite scales")
        converted.extend(struct.pack("<e", value))
    return bytes(converted)


def encode_npz(npz_path: Path) -> tuple[bytes, dict]:
    arrays = _read_npz(npz_path)
    input_width, output_width = _int_array(arrays["original_shape"], (2,), "original_shape")
    rank = _int_array(arrays["rank"], (), "rank")[0]
    version = _int_array(arrays["format_version"], (), "format_version")[0]
    if version != 1:
        raise ValueError("format_version must be scalar int64 1")
    if min(input_width, output_width, rank) <= 0 or max(input_width, output_width, rank) > 0x7FFFFFFF:
        raise ValueError("matrix dimensions and rank must fit positive signed 32-bit values")

    u_stride, v_stride = (rank + 7) // 8, (output_width + 7) // 8
    u_desc, u_shape, u_bits = arrays["U_bits"]
    v_desc, v_shape, v_bits = arrays["V_bits"]
    if _dtype_parts(u_desc)[1:] != ("u", 1) or u_shape != (input_width, u_stride):
        raise ValueError("U_bits must be uint8 [input_width,ceil(rank/8)]")
    if _dtype_parts(v_desc)[1:] != ("u", 1) or v_shape != (rank, v_stride):
        raise ValueError("V_bits must be uint8 [rank,ceil(output_width/8)]")
    for bits, width, label in ((u_bits, rank, "U_bits"), (v_bits, output_width, "V_bits")):
        unused = width & 7
        stride = (width + 7) // 8
        if unused and any(bits[row * stride + stride - 1] & (0xFF ^ ((1 << unused) - 1))
                          for row in range(len(bits) // stride)):
            raise ValueError(f"{label} has non-zero padding bits")

    scales = [
        _fp16_le(arrays["scale_out"], (input_width,), "scale_out"),
        _fp16_le(arrays["scale_rank"], (rank,), "scale_rank"),
        _fp16_le(arrays["scale_in"], (output_width,), "scale_in"),
    ]
    payload = u_bits + v_bits + b"".join(scales)
    u_bytes, v_bytes = len(u_bits), len(v_bits)
    scale_bytes = sum(map(len, scales))
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = HEADER.pack(b"ELBB", 1, HEADER.size, input_width, output_width,
                         rank, 0, u_bytes, v_bytes, scale_bytes, crc, b"\0" * 4)
    info = {"input_width": input_width, "output_width": output_width, "rank": rank,
            "u_bytes": u_bytes, "v_bytes": v_bytes, "scale_bytes": scale_bytes,
            "payload_crc32": f"{crc:08x}", "artifact_bytes": len(header) + len(payload)}
    return header + payload, info


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_expert(source_dir: Path, output_dir: Path) -> dict:
    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    if not source_dir.is_dir() or output_dir.exists():
        raise FileExistsError("source expert must exist and output expert must not exist")
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("output expert must be separate from the source bundle")
    source_manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("format") != NPZ_FORMAT:
        raise ValueError("source bundle is not ergo-littlebit-expert-v1")
    layer, expert = source_manifest.get("layer"), source_manifest.get("expert")
    projections = source_manifest.get("projections")
    if type(layer) is not int or layer <= 0 or type(expert) is not int or expert < 0:
        raise ValueError("source layer/expert identity is invalid")
    if not isinstance(projections, dict) or set(projections) != {"up_proj", "down_proj"}:
        raise ValueError("source manifest must contain exactly up_proj and down_proj")
    method_revision = source_manifest.get("method_revision")
    method_license = source_manifest.get("method_license")
    source_revision = source_manifest.get("source_revision")
    if not all(isinstance(value, str) and value for value in (method_revision, method_license, source_revision)):
        raise ValueError("source manifest must pin method revision/license and checkpoint revision")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        exported = {}
        for projection in ("up_proj", "down_proj"):
            source_file = source_dir / f"{projection}.littlebit.npz"
            source_info = projections[projection]
            if not isinstance(source_info, dict) or not source_file.is_file():
                raise FileNotFoundError(source_file)
            if source_info.get("artifact_bytes") != source_file.stat().st_size:
                raise ValueError(f"source artifact size disagrees with manifest: {source_file.name}")
            payload, info = encode_npz(source_file)
            if source_info.get("shape") != [info["input_width"], info["output_width"]] or source_info.get("rank") != info["rank"]:
                raise ValueError(f"source artifact dimensions disagree with manifest: {source_file.name}")
            source_sha256 = sha256_file(source_file)
            target = staging / f"{projection}.elbb"
            with target.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            original_count = info["input_width"] * info["output_width"]
            exported[projection] = {
                **info,
                "file": target.name,
                "sha256": sha256_file(target),
                "source_file": source_file.name,
                "source_sha256": source_sha256,
                "effective_bits_per_original_weight": len(payload) * 8 / original_count,
            }
        manifest = {
            "format": FORMAT,
            "source_format": NPZ_FORMAT,
            "method": source_manifest.get("method"),
            "method_revision": method_revision,
            "method_license": method_license,
            "source_revision": source_revision,
            "source_shard": source_manifest.get("source_shard"),
            "layer": layer,
            "expert": expert,
            "matrix_orientation": "input-major; X @ W; W[input,output]",
            "bit_semantics": "LSB-first per byte; 0=+1; 1=-1; zero high padding bits",
            "scale_encoding": "FP16 little-endian; scale_out[input], scale_rank[rank], scale_in[output]",
            "header": "ELBB v1, 56-byte fixed little-endian header; CRC-32/ISO-HDLC over payload",
            "projections": exported,
        }
        manifest_path = staging / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(staging, output_dir)
        directory_fd = os.open(output_dir.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_expert_dir", type=Path)
    parser.add_argument("output_expert_dir", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(export_expert(args.source_expert_dir, args.output_expert_dir), indent=2))
        return 0
    except Exception as exc:
        parser.exit(2, f"ERGO_LITTLEBIT_EXPORT_FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
