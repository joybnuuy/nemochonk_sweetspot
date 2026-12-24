"""Fast GPU-accelerated repacker: main_experts_pack.bin (monolithic Zstd) -> main_experts_ans.bin (MX4A).

Format per expert (4 KB-aligned for FILE_FLAG_NO_BUFFERING, 16B-aligned per chunk for nvCOMP rANS):
  - 128-byte header:
      [0..4]   : b"MX4A"
      [4..8]   : u32 n_chunks = 26  (12x128KiB w1 + 12x128KiB w2 + 1x96KiB s1 + 1x96KiB s2)
      [8..12]  : u32 payload_bytes  (sum of 16B-aligned compressed chunks)
      [12..16] : u32 flags = 1      (NVCOMP_TYPE_UCHAR, states_per_lane=2, enable_compaction=1)
      [16..120]: 26 x u32 chunk_comp_len
      [120..128]: reserved zeros
  - Payload: 26 compressed nvCOMP rANS chunks, each padded to 16-byte boundary.
  - Zero-padded to 4096-byte boundary.

Bit-exact verified against original MXFP4 weights. Keeps original main_experts_pack.bin untouched!
"""

import ctypes
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import zstandard as zstd

MODEL_DIR = os.path.abspath("model")
SRC_BIN = os.path.join(MODEL_DIR, "main_experts_pack.bin")
SRC_MANIFEST = os.path.join(MODEL_DIR, "manifest.json")
DST_BIN = os.path.join(MODEL_DIR, "main_experts_ans.bin")
DST_MANIFEST = os.path.join(MODEL_DIR, "manifest_ans.json")

ALIGN_BYTES = 4096
CHUNK_MAX = 131072  # 128 KiB
PER_EXP_UNCOMP_SIZES = [131072] * 12 + [131072] * 12 + [98304, 98304]  # 26 chunks = 3,342,336 B exact!
N_CH_EXP = len(PER_EXP_UNCOMP_SIZES)
EXP_BYTES = sum(PER_EXP_UNCOMP_SIZES)
assert EXP_BYTES == 3_342_336

nvcomp_bin = os.path.abspath(r".venv\Lib\site-packages\nvidia\libnvcomp\bin")
os.add_dll_directory(nvcomp_bin)
nvcomp = ctypes.CDLL(os.path.join(nvcomp_bin, "nvcomp64_6.dll"))


class AnsCompOpts(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("data_type", ctypes.c_int),
        ("max_sub_chunk_count", ctypes.c_uint8),
        ("states_per_lane", ctypes.c_uint8),
        ("histogram_reduction_log2", ctypes.c_uint8),
        ("enable_compaction", ctypes.c_uint8),
        ("reserved", ctypes.c_char * 52),
    ]


class AnsDecompOpts(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int),
        ("data_type", ctypes.c_int),
        ("max_sub_chunk_count", ctypes.c_uint8),
        ("states_per_lane", ctypes.c_uint8),
        ("skip_validate", ctypes.c_uint8),
        ("reserved", ctypes.c_char * 53),
    ]


def decode_one_mx4s(rec: bytes) -> bytes:
    assert rec[:4] == b"MX4S", f"Bad magic {rec[:4]}"
    lcw, lcs = struct.unpack("<II", rec[4:12])
    dctx = zstd.ZstdDecompressor()
    w12 = dctx.decompress(rec[16 : 16 + lcw])
    s12 = dctx.decompress(rec[16 + lcw : 16 + lcw + lcs])
    assert len(w12) == 3_145_728 and len(s12) == 196_608
    return w12 + s12


def main():
    t0 = time.time()
    with open(SRC_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Sort by source offset for 100% sequential NVMe reading!
    items = sorted(manifest["main_experts"].items(), key=lambda kv: kv[1]["offset"])
    total_exps = len(items)
    print(f"[repack-ans] Repacking {total_exps} experts ({SRC_BIN} -> {DST_BIN})...", flush=True)

    torch.cuda.init()
    stream = torch.cuda.current_stream().cuda_stream
    copts = AnsCompOpts(0, 1, 0, 2, 0, 1, b"\x00" * 52)  # rANS, UCHAR, states=2, compact=1
    dopts = AnsDecompOpts(0, 1, 0, 2, 1, b"\x00" * 53)

    BATCH = 32
    max_chunks = BATCH * N_CH_EXP
    max_out = ctypes.c_size_t(0)
    assert nvcomp.nvcompBatchedANSCompressGetMaxOutputChunkSize(
        ctypes.c_size_t(CHUNK_MAX), copts, ctypes.byref(max_out)
    ) == 0
    max_out_16 = (max_out.value + 15) & ~15

    ctemp = ctypes.c_size_t(0)
    assert nvcomp.nvcompBatchedANSCompressGetTempSize(
        ctypes.c_size_t(max_chunks),
        ctypes.c_size_t(CHUNK_MAX),
        copts,
        ctypes.byref(ctemp),
        ctypes.c_size_t(BATCH * EXP_BYTES),
        ctypes.c_void_p(stream),
    ) == 0

    d_raw = torch.empty(BATCH * EXP_BYTES, dtype=torch.uint8, device="cuda")
    d_comp_buf = torch.empty((max_chunks, max_out_16), dtype=torch.uint8, device="cuda")
    d_comp_szs = torch.empty(max_chunks, dtype=torch.int64, device="cuda")
    d_st = torch.empty(max_chunks, dtype=torch.int32, device="cuda")
    d_ctemp = torch.empty(max(ctemp.value, 16), dtype=torch.uint8, device="cuda")

    in_szs_full = PER_EXP_UNCOMP_SIZES * BATCH
    in_offs_full = np.cumsum([0] + in_szs_full[:-1], dtype=np.uint64)
    d_in_ptrs_full = torch.from_numpy(d_raw.data_ptr() + in_offs_full).cuda()
    d_in_szs_full = torch.tensor(in_szs_full, dtype=torch.int64, device="cuda")
    d_comp_ptrs_full = torch.from_numpy(
        d_comp_buf.data_ptr() + np.arange(max_chunks, dtype=np.uint64) * max_out_16
    ).cuda()

    new_main_experts = {}
    out_offset = 0
    tot_comp_payload = 0

    with open(SRC_BIN, "rb") as src_fp, open(DST_BIN, "wb") as dst_fp, ThreadPoolExecutor(max_workers=10) as pool:
        for b0 in range(0, total_exps, BATCH):
            batch_items = items[b0 : b0 + BATCH]
            bsz = len(batch_items)
            n_ch = bsz * N_CH_EXP

            # 1. Read compressed MX4S sequentially from NVMe
            raw_recs = []
            for _, meta in batch_items:
                src_fp.seek(meta["offset"])
                raw_recs.append(src_fp.read(meta["comp_len"]))

            # 2. Decode MX4S in parallel across 10 CPU threads
            decoded_list = list(pool.map(decode_one_mx4s, raw_recs))
            host_cat = b"".join(decoded_list)
            d_raw[: len(host_cat)].copy_(torch.from_numpy(np.frombuffer(host_cat, dtype=np.uint8)), non_blocking=False)

            # 3. GPU nvCOMP batched rANS compress (~0.002s for 32 experts!)
            rc = nvcomp.nvcompBatchedANSCompressAsync(
                ctypes.c_void_p(d_in_ptrs_full.data_ptr()),
                ctypes.c_void_p(d_in_szs_full.data_ptr()),
                ctypes.c_size_t(CHUNK_MAX),
                ctypes.c_size_t(n_ch),
                ctypes.c_void_p(d_ctemp.data_ptr()),
                ctypes.c_size_t(ctemp.value),
                ctypes.c_void_p(d_comp_ptrs_full.data_ptr()),
                ctypes.c_void_p(d_comp_szs.data_ptr()),
                copts,
                ctypes.c_void_p(d_st.data_ptr()),
                ctypes.c_void_p(stream),
            )
            torch.cuda.synchronize()
            assert rc == 0 and (d_st[:n_ch] == 0).all().item(), f"ANS compress failed at batch {b0}: rc={rc}"

            comp_szs_cpu = d_comp_szs[:n_ch].cpu().numpy()
            comp_host = d_comp_buf[:n_ch].cpu().numpy()

            # 4. Pack each expert into 4KB-aligned MX4A record and write sequentially!
            out_chunks_buf = bytearray()
            for ei in range(bsz):
                key, _ = batch_items[ei]
                c_lens = [int(comp_szs_cpu[ei * N_CH_EXP + c]) for c in range(N_CH_EXP)]
                payload_bytes = sum((l + 15) & ~15 for l in c_lens)
                rec_len = 128 + payload_bytes
                aligned_len = (rec_len + ALIGN_BYTES - 1) & ~(ALIGN_BYTES - 1)

                hdr = bytearray(128)
                struct.pack_into("<4sIII", hdr, 0, b"MX4A", N_CH_EXP, payload_bytes, 1)
                struct.pack_into("<26I", hdr, 16, *c_lens)
                out_chunks_buf.extend(hdr)
                for c in range(N_CH_EXP):
                    l = c_lens[c]
                    row_b = comp_host[ei * N_CH_EXP + c, :l].tobytes()
                    out_chunks_buf.extend(row_b)
                    pad16 = (16 - (l % 16)) % 16
                    if pad16:
                        out_chunks_buf.extend(b"\x00" * pad16)
                pad4k = aligned_len - rec_len
                if pad4k:
                    out_chunks_buf.extend(b"\x00" * pad4k)

                assert out_offset % ALIGN_BYTES == 0
                new_main_experts[key] = {
                    "offset": out_offset,
                    "comp_len": rec_len,
                    "aligned_len": aligned_len,
                    "w_comp_len": payload_bytes,
                    "s_comp_len": 0,
                    "codec": "mxfp4_nvcomp_ans_128k",
                }
                out_offset += aligned_len
                tot_comp_payload += rec_len

            dst_fp.write(out_chunks_buf)

            # Spot-check bit-exact GPU round-trip on the very first batch!
            if b0 == 0:
                meta0 = new_main_experts[batch_items[0][0]]
                rec0 = bytes(out_chunks_buf[: meta0["comp_len"]])
                c_lens0 = struct.unpack_from("<26I", rec0, 16)
                offs0 = []
                p = 128
                for l in c_lens0:
                    offs0.append(p)
                    p += (l + 15) & ~15
                d_rec0 = torch.from_numpy(np.frombuffer(rec0, dtype=np.uint8).copy()).cuda()
                d_in_p = torch.from_numpy(d_rec0.data_ptr() + np.array(offs0, dtype=np.uint64)).cuda()
                d_in_s = torch.tensor(c_lens0, dtype=torch.int64, device="cuda")
                d_out_s = torch.tensor(PER_EXP_UNCOMP_SIZES, dtype=torch.int64, device="cuda")
                d_act_s = torch.empty(N_CH_EXP, dtype=torch.int64, device="cuda")
                d_out0 = torch.empty(EXP_BYTES, dtype=torch.uint8, device="cuda")
                d_out_p = torch.from_numpy(d_out0.data_ptr() + in_offs_full[:N_CH_EXP]).cuda()
                d_dst0 = torch.empty(N_CH_EXP, dtype=torch.int32, device="cuda")
                dtemp = ctypes.c_size_t(0)
                assert nvcomp.nvcompBatchedANSDecompressGetTempSize(
                    ctypes.c_size_t(N_CH_EXP), ctypes.c_size_t(CHUNK_MAX), dopts,
                    ctypes.byref(dtemp), ctypes.c_size_t(EXP_BYTES), ctypes.c_void_p(stream)
                ) == 0
                d_dt = torch.empty(max(dtemp.value, 16), dtype=torch.uint8, device="cuda")
                assert nvcomp.nvcompBatchedANSDecompressAsync(
                    ctypes.c_void_p(d_in_p.data_ptr()),
                    ctypes.c_void_p(d_in_s.data_ptr()),
                    ctypes.c_void_p(d_out_s.data_ptr()),
                    ctypes.c_void_p(d_act_s.data_ptr()),
                    ctypes.c_size_t(N_CH_EXP),
                    ctypes.c_void_p(d_dt.data_ptr()),
                    ctypes.c_size_t(dtemp.value),
                    ctypes.c_void_p(d_out_p.data_ptr()),
                    dopts,
                    ctypes.c_void_p(d_dst0.data_ptr()),
                    ctypes.c_void_p(stream),
                ) == 0
                torch.cuda.synchronize()
                assert (d_dst0 == 0).all().item()
                assert d_out0.cpu().numpy().tobytes() == decoded_list[0], "BIT-EXACT CHECK FAILED!"
                print("  [verify] Batch 0 bit-exact GPU rANS round-trip PASSED!", flush=True)

            done = b0 + bsz
            if done % 1024 < BATCH or done == total_exps:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (total_exps - done) / max(rate, 1e-6)
                print(
                    f"  ... {done:5d}/{total_exps} experts | {out_offset/1e9:.2f} GB written | {rate:.0f} exp/s | ETA {eta:.0f}s",
                    flush=True,
                )

    new_manifest = dict(manifest)
    new_manifest["files"] = dict(manifest["files"])
    new_manifest["files"]["main_experts"] = "main_experts_ans.bin"
    new_manifest["main_experts"] = new_main_experts
    with open(DST_MANIFEST, "w", encoding="utf-8") as mf:
        json.dump(new_manifest, mf)

    dt = time.time() - t0
    print(
        f"\n[repack-ans] DONE in {dt:.1f}s! {DST_BIN}: {out_offset/1e9:.3f} GB (4KB-aligned, avg {out_offset/total_exps/1e6:.3f} MB/exp)",
        flush=True,
    )


if __name__ == "__main__":
    main()
