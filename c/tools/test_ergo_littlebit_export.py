from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
import zipfile

SCRIPT = Path(__file__).with_name("ergo_littlebit_export.py")
spec = importlib.util.spec_from_file_location("ergo_littlebit_export", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load exporter module from {SCRIPT}")
exporter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exporter
spec.loader.exec_module(exporter)


def npy(descriptor: str, shape: tuple[int, ...], payload: bytes) -> bytes:
    header = repr({"descr": descriptor, "fortran_order": False, "shape": shape})
    prefix_len = 10
    padding = (-((prefix_len + len(header) + 1) % 16)) % 16
    header_bytes = (header + " " * padding + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes + payload


def write_npz(path: Path, bad_padding: bool = False, bad_scale: bool = False) -> None:
    input_width, output_width, rank = 5, 4, 3
    u_data = bytearray([0b00000010, 0b00000001, 0b00000100, 0b00000011, 0b00000110])
    if bad_padding:
        u_data[0] |= 0x80
    scale_out = [0x3800, 0x3c00, 0x3e00, 0x3400, 0x4000]
    if bad_scale:
        scale_out[0] = 0x7e00
    arrays = {
        "U_bits": npy("|u1", (input_width, 1), bytes(u_data)),
        "V_bits": npy("|u1", (rank, 1), bytes([0b00001010, 0b00000101, 0b00001100])),
        "scale_out": npy("<f2", (input_width,), struct.pack("<5H", *scale_out)),
        "scale_rank": npy("<f2", (rank,), struct.pack("<3H", 0x3d00, 0x3a00, 0x4000)),
        "scale_in": npy("<f2", (output_width,), struct.pack("<4H", 0x3c00, 0x3800, 0x4000, 0x3400)),
        "original_shape": npy("<i8", (2,), struct.pack("<2q", input_width, output_width)),
        "rank": npy("<i8", (), struct.pack("<q", rank)),
        "format_version": npy("<i8", (), struct.pack("<q", 1)),
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in arrays.items():
            archive.writestr(name + ".npy", value)


class LittleBitExportTest(unittest.TestCase):
    def test_encode_header_payload_crc_and_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.npz"
            write_npz(path)
            artifact, info = exporter.encode_npz(path)
            fields = exporter.HEADER.unpack_from(artifact)
            self.assertEqual(fields[:7], (b"ELBB", 1, 56, 5, 4, 3, 0))
            self.assertEqual(info["artifact_bytes"], len(artifact))
            self.assertEqual(zlib.crc32(artifact[56:]) & 0xFFFFFFFF, fields[10])
            self.assertEqual(len(artifact), 56 + 5 + 3 + 24)

    def test_exported_file_loads_in_c_reader_when_built(self) -> None:
        c_loader = SCRIPT.parents[1] / "tests" / "test_ergo_littlebit_file"
        if not c_loader.is_file():
            self.skipTest("build c/tests/test_ergo_littlebit_file for cross-language validation")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "source", root / "output"
            source.mkdir()
            projections = {}
            for name in ("up_proj", "down_proj"):
                path = source / f"{name}.littlebit.npz"
                write_npz(path)
                projections[name] = {"artifact_bytes": path.stat().st_size, "shape": [5, 4], "rank": 3}
            (source / "manifest.json").write_text(json.dumps({
                "format": "ergo-littlebit-expert-v1", "method": "fixture",
                "method_revision": "fixture-method", "method_license": "fixture-license",
                "source_revision": "fixture-model", "layer": 1, "expert": 0,
                "projections": projections,
            }))
            exporter.export_expert(source, output)
            result = subprocess.run([str(c_loader), str(output / "up_proj.elbb")],
                                    check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("input=5 output=4 rank=3", result.stdout)

    def test_rejects_nonzero_padding_and_nonfinite_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_padding = root / "padding.npz"
            write_npz(bad_padding, bad_padding=True)
            with self.assertRaisesRegex(ValueError, "padding bits"):
                exporter.encode_npz(bad_padding)
            bad_scale = root / "scale.npz"
            write_npz(bad_scale, bad_scale=True)
            with self.assertRaisesRegex(ValueError, "finite scales"):
                exporter.encode_npz(bad_scale)

    def test_export_is_complete_hashed_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            projection_info = {}
            for name in ("up_proj", "down_proj"):
                path = source / f"{name}.littlebit.npz"
                write_npz(path)
                projection_info[name] = {"artifact_bytes": path.stat().st_size, "shape": [5, 4], "rank": 3}
            (source / "manifest.json").write_text(json.dumps({
                "format": "ergo-littlebit-expert-v1",
                "method": "LittleBit candidate",
                "method_revision": "fixture-method-rev",
                "method_license": "fixture license",
                "source_revision": "fixture-model-rev",
                "source_shard": "fixture.safetensors",
                "layer": 1,
                "expert": 7,
                "projections": projection_info,
            }))
            result = exporter.export_expert(source, output)
            self.assertEqual(result["format"], "ergo-littlebit-colibri-v1")
            self.assertEqual(result["layer"], 1)
            self.assertEqual(result["expert"], 7)
            for name in ("up_proj", "down_proj"):
                entry = result["projections"][name]
                artifact_path = output / entry["file"]
                self.assertEqual(hashlib.sha256(artifact_path.read_bytes()).hexdigest(), entry["sha256"])
                self.assertEqual(entry["artifact_bytes"], artifact_path.stat().st_size)
                self.assertEqual(entry["source_sha256"], hashlib.sha256((source / entry["source_file"]).read_bytes()).hexdigest())
            self.assertTrue((output / "manifest.json").is_file())
            with self.assertRaisesRegex(FileExistsError, "output expert must not exist"):
                exporter.export_expert(source, output)
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ["down_proj.elbb", "manifest.json", "up_proj.elbb"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
