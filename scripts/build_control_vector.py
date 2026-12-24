#!/usr/bin/env python3
"""
Portable `.safetensors` Runtime Control Vector packer, inspector, and validator
for NemoChonk-Nano-95B (`nemochonk-rs --control-vector`).

Packs per-block activation steering directions (from PCA / difference-of-means /
repeng / PyTorch numpy arrays) into a compact, upload-ready `.safetensors` file
with embedded metadata and Mistral 5 Ecosystem Open-Weight License attribution.

Examples:
  # Pack a (44, 3072) or (44, 3, 3072) .npy/.npz array into BF16 .safetensors
  python scripts/build_control_vector.py pack \
      --input my_directions.npy \
      --output vectors/concise_coding.safetensors \
      --name "concise-coding" \
      --description "Steers responses toward terse, code-first output" \
      --dtype bf16 \
      --normalize

  # Inspect & validate any .safetensors control vector before uploading
  python scripts/build_control_vector.py inspect vectors/concise_coding.safetensors
"""

import argparse
import json
import os
import struct
import sys
from typing import Dict, Tuple

import numpy as np

STEER_DIM = 3072
STEER_STREAMS = 3
DEFAULT_NUM_BLOCKS = 44
MISTRAL5_LICENSE = "Mistral 5 Ecosystem Open-Weight License (Copyright 2026 - Mistral)"


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32.astype(np.uint64) + 0x7FFF + lsb
    bf16 = (rounded >> 16).astype(np.uint16)
    return bf16.tobytes()


def write_safetensors(
    path: str,
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Dict[str, str],
) -> None:
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    chunks = []
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


def load_input_directions(input_path: str) -> Dict[int, np.ndarray]:
    """Load per-block arrays from .npy (stacked) or .npz (per-layer or stacked)."""
    ext = os.path.splitext(input_path)[1].lower()
    out: Dict[int, np.ndarray] = {}
    if ext == ".npy":
        arr = np.load(input_path)
        if arr.ndim == 2 and arr.shape[1] == STEER_DIM:
            for bi in range(arr.shape[0]):
                if np.any(arr[bi] != 0):
                    out[bi] = arr[bi].astype(np.float32)
        elif arr.ndim == 3 and arr.shape[1:] == (STEER_STREAMS, STEER_DIM):
            for bi in range(arr.shape[0]):
                if np.any(arr[bi] != 0):
                    out[bi] = arr[bi].astype(np.float32)
        else:
            raise ValueError(f"Unsupported .npy shape {arr.shape}; expected (N, 3072) or (N, 3, 3072)")
    elif ext == ".npz":
        z = np.load(input_path)
        for k in z.files:
            arr = z[k]
            if k in ("directions", "vectors", "control_vector", "steering_vectors"):
                if arr.ndim == 2 and arr.shape[1] == STEER_DIM:
                    for bi in range(arr.shape[0]):
                        if np.any(arr[bi] != 0):
                            out[bi] = arr[bi].astype(np.float32)
                elif arr.ndim == 3 and arr.shape[1:] == (STEER_STREAMS, STEER_DIM):
                    for bi in range(arr.shape[0]):
                        if np.any(arr[bi] != 0):
                            out[bi] = arr[bi].astype(np.float32)
            else:
                digits = "".join(ch for ch in k.split(".")[-1] if ch.isdigit())
                if digits:
                    bi = int(digits)
                    if arr.shape in ((STEER_DIM,), (STEER_STREAMS, STEER_DIM)):
                        out[bi] = arr.astype(np.float32)
    else:
        raise ValueError(f"Unsupported input format '{ext}' (use .npy or .npz)")
    if not out:
        raise ValueError("No non-zero steering directions found in input")
    return out


def cmd_pack(args: argparse.Namespace) -> None:
    dirs = load_input_directions(args.input)
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    dtype_tag = {"f32": "F32", "bf16": "BF16", "f16": "F16"}[args.dtype.lower()]

    for bi, vec in sorted(dirs.items()):
        if args.layer_start is not None and bi < args.layer_start:
            continue
        if args.layer_end is not None and bi > args.layer_end:
            continue
        v = vec.astype(np.float32, copy=True)
        if args.normalize:
            if v.ndim == 1:
                n = float(np.linalg.norm(v))
                if n > 1e-8:
                    v /= n
            else:
                for s in range(v.shape[0]):
                    n = float(np.linalg.norm(v[s]))
                    if n > 1e-8:
                        v[s] /= n
        if dtype_tag == "F32":
            raw = np.ascontiguousarray(v, dtype=np.float32).tobytes()
        elif dtype_tag == "BF16":
            raw = f32_to_bf16_bytes(v)
        else:
            raw = np.ascontiguousarray(v, dtype=np.float16).tobytes()
        tensors[f"layers.{bi}"] = (dtype_tag, tuple(v.shape), raw)

    if not tensors:
        raise SystemExit("Error: no blocks remained after applying layer range filter.")

    active_ids = sorted(int(k.split(".")[1]) for k in tensors)
    metadata = {
        "format": "nemochonk-control-vector-v1",
        "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "name": args.name,
        "description": args.description,
        "author": args.author,
        "license": MISTRAL5_LICENSE,
        "recommended_scale": f"{args.recommended_scale:.3f}",
        "layer_start": str(active_ids[0]),
        "layer_end": str(active_ids[-1]),
    }
    write_safetensors(args.output, tensors, metadata)
    sz_kb = os.path.getsize(args.output) / 1024.0
    print(f"[OK] Wrote {args.output} ({sz_kb:.1f} KB | {len(tensors)} blocks [{active_ids[0]}..={active_ids[-1]}] | {dtype_tag})")


def cmd_inspect(args: argparse.Namespace) -> None:
    with open(args.file, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.pop("__metadata__", {})
    print(f"File: {args.file} ({os.path.getsize(args.file) / 1024.0:.1f} KB)")
    if meta:
        print("Metadata:")
        for k, v in sorted(meta.items()):
            print(f"  {k}: {v}")
    print(f"Tensors ({len(hdr)}):")
    for k in sorted(hdr.keys(), key=lambda s: (len(s), s)):
        t = hdr[k]
        print(f"  {k:18s} dtype={t['dtype']:4s} shape={t['shape']}")


def main() -> None:
    p = argparse.ArgumentParser(description="Pack & inspect NemoChonk .safetensors runtime control vectors")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pack", help="Pack .npy/.npz directions into uploadable .safetensors")
    sp.add_argument("--input", required=True, help="Input .npy or .npz file")
    sp.add_argument("--output", required=True, help="Output .safetensors path")
    sp.add_argument("--name", default="custom-steering", help="Short control vector name")
    sp.add_argument("--description", default="", help="Human-readable description")
    sp.add_argument("--author", default="", help="Author / handle")
    sp.add_argument("--dtype", choices=["bf16", "f16", "f32"], default="bf16")
    sp.add_argument("--normalize", action="store_true", help="Unit-normalize each layer direction")
    sp.add_argument("--recommended-scale", type=float, default=1.0)
    sp.add_argument("--layer-start", type=int, default=None)
    sp.add_argument("--layer-end", type=int, default=None)
    sp.set_defaults(func=cmd_pack)

    si = sub.add_parser("inspect", help="Inspect and validate a .safetensors control vector")
    si.add_argument("file", help="Path to .safetensors control vector")
    si.set_defaults(func=cmd_inspect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
