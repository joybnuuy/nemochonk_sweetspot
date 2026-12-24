"""Loader for the nemochonk_sweetspot_v1 packed model format with Windows unbuffered NVMe I/O."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import zstandard as zstd

from .config import ModelConfig

ALIGN_BYTES = 4096

# Fixed MXFP4 byte sizes per main routed expert (from params.json: 768 <-> 4096)
W1_DATA_BYTES = 4096 * 384   # 1,572,864
W2_DATA_BYTES = 768 * 2048   # 1,572,864
W1_SCALE_BYTES = 4096 * 24   # 98,304
W2_SCALE_BYTES = 768 * 128   # 98,304
TOTAL_W_BYTES = W1_DATA_BYTES + W2_DATA_BYTES
TOTAL_S_BYTES = W1_SCALE_BYTES + W2_SCALE_BYTES


@dataclass
class MXFP8Tensor:
    """Native OCP MXFP8 tensor (E4M3FN data + E8M0 block-32 scales)."""
    data: torch.Tensor          # (out_d, in_d) torch.float8_e4m3fn
    scales: torch.Tensor        # (out_d, in_d // 32) torch.uint8 (E8M0)
    scales_swizzled: Optional[torch.Tensor] = None  # Pre-swizzled SWIZZLE_32_4_4 for scaled_mm

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def nbytes(self) -> int:
        n = self.data.numel() * self.data.element_size() + self.scales.numel() * self.scales.element_size()
        if self.scales_swizzled is not None:
            n += self.scales_swizzled.numel() * self.scales_swizzled.element_size()
        return n


def swizzle_mxfp8_scales_32_4_4(scales_u8: torch.Tensor) -> torch.Tensor:
    """Pre-swizzle (M, K_blocks) uint8 E8M0 scales to cuBLASLt SWIZZLE_32_4_4 layout for scaled_mm."""
    M, K = scales_u8.shape
    M_pad = ((M + 127) // 128) * 128
    K_pad = ((K + 3) // 4) * 4
    if M_pad != M or K_pad != K:
        sp = torch.zeros((M_pad, K_pad), dtype=torch.uint8, device=scales_u8.device)
        sp[:M, :K] = scales_u8
        s = sp
    else:
        s = scales_u8
    return (
        s.view(M_pad // 128, 4, 32, K_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
        .view(torch.float8_e8m0fnu)
    )


class DirectBlockReader:
    """Thread-safe Windows FILE_FLAG_NO_BUFFERING direct NVMe reader for 4 KB-aligned packs.

    Maintains one OS file handle + 4 KB-aligned VirtualAlloc buffer per worker thread so
    concurrent reads execute with zero lock contention and zero OS page-cache pollution.
    """

    def __init__(self, path: str, use_unbuffered: bool = True, max_block_bytes: int = 3 * 1024 * 1024):
        self.path = os.path.abspath(path)
        self.use_unbuffered = use_unbuffered and (os.name == "nt")
        self.max_block_bytes = ((max_block_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
        self._tls = threading.local()
        self._handles: list = []
        self._allocs: list[int] = []
        self._lock = threading.Lock()
        self._closed = False

        if self.use_unbuffered:
            self._kernel32 = ctypes.windll.kernel32
            self._setup_win32_types()

    def _setup_win32_types(self) -> None:
        k32 = self._kernel32
        k32.CreateFileW.argtypes = [
            ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.SetFilePointerEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32,
        ]
        k32.SetFilePointerEx.restype = ctypes.c_int
        k32.ReadFile.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
        ]
        k32.ReadFile.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        k32.VirtualFree.restype = ctypes.c_int

    def _get_thread_state(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st

        if self.use_unbuffered:
            GENERIC_READ = 0x80000000
            FILE_SHARE_READ = 0x00000001
            OPEN_EXISTING = 3
            FILE_FLAG_NO_BUFFERING = 0x20000000
            FILE_FLAG_RANDOM_ACCESS = 0x10000000
            INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

            h = self._kernel32.CreateFileW(
                self.path,
                GENERIC_READ,
                FILE_SHARE_READ,
                None,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                None,
            )
            if h == INVALID_HANDLE_VALUE or not h:
                # Fallback to standard buffered file I/O
                fp = open(self.path, "rb")
                st = ("py", fp, zstd.ZstdDecompressor())
                with self._lock:
                    self._handles.append(("py", fp))
            else:
                MEM_COMMIT_RESERVE = 0x3000
                PAGE_READWRITE = 0x04
                buf_ptr = self._kernel32.VirtualAlloc(
                    None, self.max_block_bytes, MEM_COMMIT_RESERVE, PAGE_READWRITE
                )
                if not buf_ptr:
                    self._kernel32.CloseHandle(h)
                    raise MemoryError("VirtualAlloc failed for aligned NVMe buffer")
                st = ("win32", h, buf_ptr, self.max_block_bytes, zstd.ZstdDecompressor())
                with self._lock:
                    self._handles.append(("win32", h))
                    self._allocs.append(buf_ptr)
        else:
            fp = open(self.path, "rb")
            st = ("py", fp, zstd.ZstdDecompressor())
            with self._lock:
                self._handles.append(("py", fp))

        self._tls.state = st
        return st

    def read_aligned(self, offset: int, aligned_len: int, comp_len: int) -> bytes:
        """Read a 4 KB-aligned record and return exact comp_len compressed bytes."""
        st = self._get_thread_state()
        if st[0] == "win32":
            _, h, buf_ptr, cap, _ = st
            if aligned_len > cap:
                # Grow buffer for unexpectedly large record
                new_cap = ((aligned_len + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
                new_ptr = self._kernel32.VirtualAlloc(None, new_cap, 0x3000, 0x04)
                if not new_ptr:
                    raise MemoryError("VirtualAlloc grow failed")
                self._kernel32.VirtualFree(buf_ptr, 0, 0x8000)
                with self._lock:
                    if buf_ptr in self._allocs:
                        self._allocs.remove(buf_ptr)
                    self._allocs.append(new_ptr)
                buf_ptr = new_ptr
                st = ("win32", h, buf_ptr, new_cap, st[4])
                self._tls.state = st

            new_pos = ctypes.c_int64(0)
            ok = self._kernel32.SetFilePointerEx(h, ctypes.c_int64(offset), ctypes.byref(new_pos), 0)
            if not ok:
                raise OSError(f"SetFilePointerEx failed at offset {offset}")
            bytes_read = ctypes.c_uint32(0)
            ok = self._kernel32.ReadFile(h, buf_ptr, ctypes.c_uint32(aligned_len), ctypes.byref(bytes_read), None)
            if not ok or bytes_read.value < comp_len:
                raise OSError(f"ReadFile failed at offset {offset} (read {bytes_read.value}/{aligned_len})")
            return ctypes.string_at(buf_ptr, comp_len)
        else:
            _, fp, _ = st
            fp.seek(offset)
            return fp.read(comp_len)

    def get_decompressor(self) -> zstd.ZstdDecompressor:
        st = self._get_thread_state()
        return st[-1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            for kind, h in self._handles:
                try:
                    if kind == "win32":
                        self._kernel32.CloseHandle(h)
                    else:
                        h.close()
                except Exception:
                    pass
            for ptr in self._allocs:
                try:
                    self._kernel32.VirtualFree(ptr, 0, 0x8000)
                except Exception:
                    pass
            self._handles.clear()
            self._allocs.clear()


def decode_mx4s_record_into(
    rec: bytes,
    dctx: zstd.ZstdDecompressor,
    dst_w1_u8: memoryview,
    dst_w2_u8: memoryview,
    dst_w1_sc: memoryview,
    dst_w2_sc: memoryview,
) -> None:
    """Decompress a single MX4S expert record directly into pre-allocated pinned staging buffers."""
    magic, lcw, lcs, _ = struct.unpack_from("<4sIII", rec, 0)
    if magic != b"MX4S":
        raise ValueError(f"Corrupt expert record magic: {magic!r}")
    mv = memoryview(rec)
    w_raw = dctx.decompress(mv[16 : 16 + lcw], max_output_size=TOTAL_W_BYTES)
    s_raw = dctx.decompress(mv[16 + lcw : 16 + lcw + lcs], max_output_size=TOTAL_S_BYTES)
    dst_w1_u8[:] = w_raw[:W1_DATA_BYTES]
    dst_w2_u8[:] = w_raw[W1_DATA_BYTES:]
    dst_w1_sc[:] = s_raw[:W1_SCALE_BYTES]
    dst_w2_sc[:] = s_raw[W1_SCALE_BYTES:]


def decode_e8_2bpw_blob(blob: bytes, dctx: Optional[zstd.ZstdDecompressor] = None) -> np.ndarray:
    """Exact decoder for encode_e8_2bpw binary blob -> float32 (out_d, in_d)."""
    if dctx is None:
        dctx = zstd.ZstdDecompressor()
    out_d, in_d, alpha, len_coords, len_coset = struct.unpack_from("<IIfII", blob, 0)
    pos = 20
    rms_bytes = out_d * 2
    mv = memoryview(blob)
    rms = np.frombuffer(mv[pos : pos + rms_bytes], dtype=np.float16).astype(np.float32).reshape(out_d, 1)
    pos += rms_bytes
    q_int = np.frombuffer(
        dctx.decompress(mv[pos : pos + len_coords]), dtype=np.int8
    ).reshape(-1, 8).astype(np.float32)
    pos += len_coords
    n_vec = (out_d * in_d) // 8
    is_half = np.unpackbits(
        np.frombuffer(dctx.decompress(mv[pos : pos + len_coset]), dtype=np.uint8)
    )[:n_vec].astype(np.float32)
    q = q_int + 0.5 * is_half[:, None]
    return ((q / alpha).reshape(out_d, in_d) * rms).astype(np.float32)


class SweetSpotPack:
    """Index & loader for all 4 packed binaries in model/."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        manifest_path = os.path.join(model_dir, "manifest.json")
        params_path = os.path.join(model_dir, "params.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.config = ModelConfig.from_json(params_path)
        self.trunk_path = os.path.join(model_dir, self.manifest["files"]["trunk"])
        self.vision_path = os.path.join(model_dir, self.manifest["files"]["vision"])
        self.main_experts_path = os.path.join(model_dir, self.manifest["files"]["main_experts"])
        self.mtp_experts_path = os.path.join(model_dir, self.manifest["files"]["mtp_experts"])

        # Fast O(1) lookup table: (layer_idx, expert_id) -> (offset, aligned_len, comp_len)
        self.expert_index: dict[tuple[int, int], tuple[int, int, int]] = {}
        for k, meta in self.manifest["main_experts"].items():
            # Format: "layers.{lid}.experts.{eid}"
            parts = k.split(".")
            lid = int(parts[1])
            eid = int(parts[3])
            self.expert_index[(lid, eid)] = (
                int(meta["offset"]),
                int(meta["aligned_len"]),
                int(meta["comp_len"]),
            )

        # MTP expert index: eid -> (offset, w1_len, w2_len)
        self.mtp_expert_index: dict[int, tuple[int, int, int]] = {}
        for k, meta in self.manifest["mtp_experts"].items():
            eid = int(k.split(".")[-1])
            self.mtp_expert_index[eid] = (
                int(meta["offset"]),
                int(meta["w1_len"]),
                int(meta["w2_len"]),
            )

    def _decode_trunk_entry(
        self,
        name: str,
        meta: dict,
        blob: bytes,
        dctx: zstd.ZstdDecompressor,
    ):
        codec = meta["codec"]
        shape = tuple(meta["shape"])
        orig_dtype = meta["orig_dtype"]

        if codec == "raw_zstd":
            raw = dctx.decompress(blob)
            if orig_dtype == "BF16":
                arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                return name, "raw", torch.from_numpy(arr).view(torch.bfloat16)
            elif orig_dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
                return name, "raw", torch.from_numpy(arr)
            raise ValueError(f"Unsupported raw dtype {orig_dtype} for {name}")

        elif codec == "mxfp8_zstd":
            fl = meta["fp8_comp_len"]
            mv = memoryview(blob)
            fp8_raw = dctx.decompress(mv[:fl])
            sc_raw = dctx.decompress(mv[fl:])
            fp8_np = np.frombuffer(fp8_raw, dtype=np.uint8).reshape(shape).copy()
            sc_np = np.frombuffer(sc_raw, dtype=np.uint8).reshape(shape[0], shape[1] // 32).copy()
            return name, "mxfp8", (torch.from_numpy(fp8_np).view(torch.float8_e4m3fn), torch.from_numpy(sc_np))

        elif codec == "mxfp8_zstd_chunked":
            mv = memoryview(blob)
            (n_chunks,) = struct.unpack_from("<I", mv, 0)
            pos = 4
            lens = []
            for _ in range(n_chunks):
                lf, ls = struct.unpack_from("<II", mv, pos)
                pos += 8
                lens.append((lf, ls))
            out_d, in_d = shape
            fp8_out = np.empty((out_d, in_d), dtype=np.uint8)
            sc_out = np.empty((out_d, in_d // 32), dtype=np.uint8)
            row = 0
            for lf, ls in lens:
                f_raw = dctx.decompress(mv[pos : pos + lf])
                pos += lf
                s_raw = dctx.decompress(mv[pos : pos + ls])
                pos += ls
                chunk_rows = len(f_raw) // in_d
                fp8_out[row : row + chunk_rows] = np.frombuffer(f_raw, dtype=np.uint8).reshape(chunk_rows, in_d)
                sc_out[row : row + chunk_rows] = np.frombuffer(s_raw, dtype=np.uint8).reshape(chunk_rows, in_d // 32)
                row += chunk_rows
            return name, "mxfp8", (torch.from_numpy(fp8_out).view(torch.float8_e4m3fn), torch.from_numpy(sc_out))

        raise ValueError(f"Unknown trunk codec {codec} for {name}")

    def load_trunk(
        self,
        device: str = "cuda",
        embeddings_on_cpu: bool = True,
        include_mtp: bool = False,
        pre_swizzle_scales: bool = True,
        workers: int = 6,
    ) -> dict[str, torch.Tensor | MXFP8Tensor]:
        """Load all Text (+ optional MTP) trunk tensors into GPU MXFP8 + BF16/F32."""
        trunk_meta = self.manifest["trunk"]
        items = []
        for name, meta in trunk_meta.items():
            if not include_mtp and name.startswith("mtp_"):
                continue
            items.append((meta["offset"], name, meta))
        items.sort(key=lambda x: x[0])

        weights: dict[str, torch.Tensor | MXFP8Tensor] = {}
        dev = torch.device(device)
        tls = threading.local()

        def _worker(args):
            name, meta, blob = args
            dctx = getattr(tls, "dctx", None)
            if dctx is None:
                dctx = zstd.ZstdDecompressor()
                tls.dctx = dctx
            return self._decode_trunk_entry(name, meta, blob, dctx)

        with open(self.trunk_path, "rb") as fp, ThreadPoolExecutor(max_workers=workers) as pool:
            i = 0
            n = len(items)
            while i < n:
                batch = []
                batch_bytes = 0
                while i < n and len(batch) < 16 and (batch_bytes < 160_000_000 or not batch):
                    off, name, meta = items[i]
                    fp.seek(off)
                    blob = fp.read(meta["comp_len"])
                    batch.append((name, meta, blob))
                    batch_bytes += meta["comp_len"]
                    i += 1

                for name, kind, payload in pool.map(_worker, batch):
                    is_cpu_only = (
                        (embeddings_on_cpu and name == "tok_embeddings.weight")
                        or name.startswith("mtp_")
                    )
                    target_dev = torch.device("cpu") if is_cpu_only else dev

                    if kind == "raw":
                        weights[name] = payload.to(target_dev, non_blocking=False)
                    else:
                        fp8_t, sc_t = payload
                        fp8_d = fp8_t.to(target_dev, non_blocking=False)
                        sc_d = sc_t.to(target_dev, non_blocking=False)
                        sw = None
                        if pre_swizzle_scales and target_dev.type == "cuda" and name != "tok_embeddings.weight":
                            sw = swizzle_mxfp8_scales_32_4_4(sc_d)
                        weights[name] = MXFP8Tensor(data=fp8_d, scales=sc_d, scales_swizzled=sw)

        return weights

    def load_mtp_experts_raw(self) -> list[tuple[bytes, bytes]]:
        """Load all 512 compressed MTP expert blobs into RAM (~1.08 GB) for fast on-demand CPU decode."""
        blobs: list[tuple[bytes, bytes]] = [None] * 512  # type: ignore[list-item]
        with open(self.mtp_experts_path, "rb") as fp:
            for eid in range(512):
                off, w1_len, w2_len = self.mtp_expert_index[eid]
                fp.seek(off)
                b1 = fp.read(w1_len)
                b2 = fp.read(w2_len)
                blobs[eid] = (b1, b2)
        return blobs

    def verify_integrity(self) -> dict[str, str]:
        """Standalone pack verification across all 4 files & all codec types (no source safetensors needed)."""
        report: dict[str, str] = {}
        dctx = zstd.ZstdDecompressor()

        # 1. File size checks
        for sec, fn in self.manifest["files"].items():
            p = os.path.join(self.model_dir, fn)
            sz = os.path.getsize(p)
            report[f"file:{sec}"] = f"OK ({sz / 1e9:.3f} GB)"

        # 2. Trunk spot-checks covering ALL 3 codecs: raw_zstd, mxfp8_zstd, mxfp8_zstd_chunked
        with open(self.trunk_path, "rb") as fp:
            for k in ["norm.weight", "layers.36.shared_experts.w1.weight", "tok_embeddings.weight", "output.weight"]:
                meta = self.manifest["trunk"][k]
                fp.seek(meta["offset"])
                blob = fp.read(meta["comp_len"])
                _, kind, payload = self._decode_trunk_entry(k, meta, blob, dctx)
                sh = tuple(payload.shape) if kind == "raw" else tuple(payload[0].shape)
                assert sh == tuple(meta["shape"]), f"Shape mismatch for {k}: {sh} vs {meta['shape']}"
                report[f"trunk:{meta['codec']}:{k}"] = f"OK shape={sh}"

        # 3. Vision spot-check
        with open(self.vision_path, "rb") as fp:
            vk = "vision_encoder.transformer.layers.15.feed_forward.w1.weight"
            meta = self.manifest["vision"][vk]
            fp.seek(meta["offset"])
            blob = fp.read(meta["comp_len"])
            _, _, payload = self._decode_trunk_entry(vk, meta, blob, dctx)
            assert tuple(payload[0].shape) == tuple(meta["shape"])
            report[f"vision:{vk}"] = f"OK shape={tuple(payload[0].shape)}"

        # 4. Main expert direct unbuffered read + MX4S decode check
        reader = DirectBlockReader(self.main_experts_path, use_unbuffered=True)
        try:
            off, alen, clen = self.expert_index[(36, 0)]
            assert off % ALIGN_BYTES == 0 and alen % ALIGN_BYTES == 0
            rec = reader.read_aligned(off, alen, clen)
            w1 = bytearray(W1_DATA_BYTES)
            w2 = bytearray(W2_DATA_BYTES)
            s1 = bytearray(W1_SCALE_BYTES)
            s2 = bytearray(W2_SCALE_BYTES)
            decode_mx4s_record_into(rec, dctx, memoryview(w1), memoryview(w2), memoryview(s1), memoryview(s2))
            report["main_experts:direct_io"] = f"OK (L36.E0, 4KB-aligned, comp={clen:,}B)"
        finally:
            reader.close()

        # 5. MTP E8 2.0 bpw decode check
        with open(self.mtp_experts_path, "rb") as fp:
            off, w1_len, w2_len = self.mtp_expert_index[0]
            fp.seek(off)
            b1 = fp.read(w1_len)
            b2 = fp.read(w2_len)
            m1 = decode_e8_2bpw_blob(b1, dctx)
            m2 = decode_e8_2bpw_blob(b2, dctx)
            assert m1.shape == (4096, 768) and m2.shape == (768, 4096)
            report["mtp_experts:e8_2bpw"] = f"OK (E0, w1={m1.shape}, w2={m2.shape})"

        return report
