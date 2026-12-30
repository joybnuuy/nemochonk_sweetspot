import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json, struct, math, ctypes
import numpy as np
import zstandard as zstd

# Set Windows process priority to BELOW_NORMAL (0x4000) so live OpenCode server is 100% untouched
try:
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.kernel32.SetPriorityClass(h, 0x00004000)
except Exception:
    pass

# Exact OCP FP8 E4M3FN LUT
FP8_LUT = np.zeros(256, dtype=np.float32)
for i in range(256):
    sign = -1.0 if (i & 0x80) else 1.0
    exp = (i >> 3) & 0x0F
    mant = i & 0x07
    if exp == 0:
        val = mant / 512.0
    elif exp == 15 and mant == 7:
        val = 0.0
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    FP8_LUT[i] = sign * val

E8M0_LUT = np.zeros(256, dtype=np.float32)
for i in range(256):
    E8M0_LUT[i] = 0.0 if i == 255 else (2.0 ** (i - 127))

def bf16_to_f32(b: bytes) -> np.ndarray:
    u16 = np.frombuffer(b, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)

with open("model/manifest_ans.json", "r") as f:
    man = json.load(f)
trunk_meta = man["trunk"]
dctx = zstd.ZstdDecompressor()

def read_tensor(fp, name):
    m = trunk_meta[name]
    fp.seek(m["offset"])
    blob = fp.read(m["comp_len"])
    codec = m["codec"]
    if codec == "raw_zstd":
        raw = dctx.decompress(blob, max_output_size=m["raw_len"] + 64)
        dt = m["orig_dtype"].upper()
        if "BF16" in dt or "BFLOAT16" in dt:
            arr = bf16_to_f32(raw)
        elif "F32" in dt or "FLOAT32" in dt:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif "F16" in dt or "FLOAT16" in dt:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(dt)
        return arr.reshape(m["shape"])
    elif codec == "mxfp8_zstd":
        rows, cols = m["shape"]
        fl = m["fp8_comp_len"]
        data = np.frombuffer(dctx.decompress(blob[:fl], max_output_size=rows*cols), dtype=np.uint8).reshape(rows, cols)
        sc = np.frombuffer(dctx.decompress(blob[fl:], max_output_size=rows*(cols//32)), dtype=np.uint8).reshape(rows, cols // 32)
        w = FP8_LUT[data].reshape(rows, cols // 32, 32) * E8M0_LUT[sc][:, :, None]
        return w.reshape(rows, cols)
    else:
        raise ValueError(codec)

# Find all MoE layers
moe_layers = sorted(set(
    int(k.split(".")[1])
    for k in trunk_meta
    if k.startswith("layers.") and k.endswith(".routed_expert_norm.weight")
))

trunk_path = os.path.join("model", man["files"]["trunk"])
with open(trunk_path, "rb") as fp:
    print(f"Found {len(moe_layers)} MoE layers: {moe_layers}")
    print("\n=== 1. ALL 28 MoE LAYERS: 3-Band HyperConnection + exp_norm(768) + router_bias ===")
    print(f"{'Lyr':>3} | {'ReadW(3-band)':>18} | {'WriteW(3-band)':>18} | {'Retent(3)':>18} | {'SC_Rd(3)':>18} | {'ExpNorm min/med/max/CV':>24} | {'RtrBias std':>10}")
    print("-" * 126)
    for l in moe_layers:
        p = f"layers.{l}"
        rd = read_tensor(fp, f"{p}.ffn_connection.reader.read_logit").ravel()
        wr = read_tensor(fp, f"{p}.ffn_connection.writer.write_logit").ravel()
        rt = read_tensor(fp, f"{p}.ffn_connection.writer.discount.retention_logit").ravel()
        sc = read_tensor(fp, f"{p}.shortcut_moe_reader.read_logit").ravel()
        en = read_tensor(fp, f"{p}.routed_expert_norm.weight").ravel()
        rb = read_tensor(fp, f"{p}.router_biases").ravel()
        # softmax/sigmoid conventions for visibility
        rd_s = np.exp(rd - rd.max()); rd_s /= rd_s.sum()
        sc_s = np.exp(sc - sc.max()); sc_s /= sc_s.sum()
        rt_s = 1.0 / (1.0 + np.exp(-rt))
        en_abs = np.abs(en)
        cv = en_abs.std() / (en_abs.mean() + 1e-9)
        print(
            f"{l:>3} | "
            f"{rd_s[0]:.2f},{rd_s[1]:.2f},{rd_s[2]:.2f}       | "
            f"{wr[0]:+.2f},{wr[1]:+.2f},{wr[2]:+.2f} | "
            f"{rt_s[0]:.2f},{rt_s[1]:.2f},{rt_s[2]:.2f}       | "
            f"{sc_s[0]:.2f},{sc_s[1]:.2f},{sc_s[2]:.2f}       | "
            f"{en_abs.min():.2f}/{np.median(en_abs):.2f}/{en_abs.max():.2f} ({cv:.2f}) | "
            f"{rb.std():>10.4f}"
        )

    # Sample 6 representative depths for SVD & channel gain of down_proj (768x3072) & up_proj (3072x768)
    sample_layers = [moe_layers[0], moe_layers[4], moe_layers[10], moe_layers[16], moe_layers[22], moe_layers[-1]]
    print(f"\n=== 2. 768-DIM BOTTLENECK SPECTROSCOPY (down_proj, up_proj, exp_norm*up_proj) on {sample_layers} ===")
    print(f"{'Lyr':>3} | {'Down EffRank(90/99%)':>20} | {'Down s1/s50/s768':>18} | {'Up EffRank(90/99%)':>18} | {'ChanGain max/med/min (CV)':>26} | {'Top50% E_frac':>13} | {'Up*Down cos':>11}")
    print("-" * 126)
    for l in sample_layers:
        p = f"layers.{l}"
        wd = read_tensor(fp, f"{p}.routed_expert_down_proj.weight") # (768, 3072)
        wu = read_tensor(fp, f"{p}.routed_expert_up_proj.weight")   # (3072, 768)
        en = read_tensor(fp, f"{p}.routed_expert_norm.weight").ravel() # (768,)

        # Gram matrix (768x768) eigenvalues = singular values^2 — super fast on 1 CPU core!
        g_d = wd @ wd.T
        ev_d = np.maximum(np.linalg.eigvalsh(g_d)[::-1], 0.0)
        sv_d = np.sqrt(ev_d)
        c_d = np.cumsum(ev_d) / (ev_d.sum() + 1e-12)
        r90_d = int(np.searchsorted(c_d, 0.90)) + 1
        r99_d = int(np.searchsorted(c_d, 0.99)) + 1

        # Effective up-projection scaled by exp_norm: wu_eff[:, i] = wu[:, i] * en[i]
        wu_eff = wu * en[None, :]
        g_u = wu_eff.T @ wu_eff
        ev_u = np.maximum(np.linalg.eigvalsh(g_u)[::-1], 0.0)
        c_u = np.cumsum(ev_u) / (ev_u.sum() + 1e-12)
        r90_u = int(np.searchsorted(c_u, 0.90)) + 1
        r99_u = int(np.searchsorted(c_u, 0.99)) + 1

        # Per-channel gain ||wu[:, i] * en[i]||_2 across the 768 bottleneck coordinates
        ch_gain = np.linalg.norm(wu_eff, axis=0)
        ch_e = np.sort(ch_gain ** 2)[::-1]
        top50_frac = ch_e[:384].sum() / (ch_e.sum() + 1e-12) * 100.0
        cg_cv = ch_gain.std() / (ch_gain.mean() + 1e-9)

        # Subspace alignment between down_proj row-space and up_proj col-space!
        # Trace(wd @ wu) / (||wd||_F ||wu||_F)
        tr_align = float(np.sum(wd * wu.T) / (np.linalg.norm(wd) * np.linalg.norm(wu) + 1e-12))

        print(
            f"{l:>3} | {r90_d:>4} / {r99_d:>4} / 768     | "
            f"{sv_d[0]:5.2f}/{sv_d[49]:4.2f}/{sv_d[-1]:4.2f} | "
            f"{r90_u:>4} / {r99_u:>4} / 768   | "
            f"{ch_gain.max():5.2f}/{np.median(ch_gain):5.2f}/{ch_gain.min():4.2f} ({cg_cv:.2f}) | "
            f"{top50_frac:>11.1f}%  | "
            f"{tr_align:>+10.4f}"
        )

    # Also check subspace overlap between down_proj (768) and shared_expert.w1 (4096) on L5 and L48!
    print("\n=== 3. SUBSPACE ORTHOGONALITY: Does routed 768-dim avoid shared_expert? ===")
    for l in [moe_layers[0], moe_layers[14], moe_layers[-1]]:
        p = f"layers.{l}"
        wd = read_tensor(fp, f"{p}.routed_expert_down_proj.weight") # (768, 3072)
        sw1 = read_tensor(fp, f"{p}.shared_experts.w1.weight")      # (4096, 3072)
        # Orthonormal basis Q_d of down_proj row space (3072, 768)
        q_d, _ = np.linalg.qr(wd.T, mode="reduced")
        proj = sw1 @ q_d # (4096, 768)
        frac_in_768 = float(np.sum(proj ** 2) / (np.sum(sw1 ** 2) + 1e-12)) * 100.0
        # Random 768-dim subspace in 3072-dim captures exactly 768/3072 = 25.0% of energy!
        print(f"  L{l:>2}: shared_expert.w1 energy lying inside routed 768-D subspace = {frac_in_768:5.2f}% (random isotropic baseline = 25.00%)")
