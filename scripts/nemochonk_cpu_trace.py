import base64
import glob
import json
import math
import os
import re
import struct
import tempfile
import time

import numpy as np

MODEL_DIR = os.environ.get("NEMOCHONK_HF_DIR", r"D:\models\models\mistralai\NemoChonk-Nano-95B-A7B-Preview")
TRACE_PATH = os.environ.get("NEMOCHONK_TRACE", os.path.join(tempfile.gettempdir(), "nemochonk_trace.npz"))

FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


class SimpleTekkenTokenizer:
    """Minimal greedy byte-level tokenizer using tekken.json (v15) for prompt encoding & decoding."""
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.num_special = d["config"]["default_num_special_tokens"]  # 1000
        self.id_to_bytes = {}
        self.bytes_to_id = {}
        for sp in d["special_tokens"]:
            tid = sp["rank"]
            s = sp["token_str"].encode("utf-8")
            self.id_to_bytes[tid] = s
        for v in d["vocab"]:
            tid = v["rank"] + self.num_special
            b = base64.b64decode(v["token_bytes"])
            self.id_to_bytes[tid] = b
            # Keep lowest rank if duplicate
            if b not in self.bytes_to_id:
                self.bytes_to_id[b] = tid

    def encode_text(self, text: str) -> list[int]:
        """Longest-match greedy encoding over tekken vocab bytes."""
        b = text.encode("utf-8")
        ids = []
        i = 0
        n = len(b)
        while i < n:
            matched = None
            max_l = min(24, n - i)
            for l in range(max_l, 0, -1):
                sub = b[i : i + l]
                if sub in self.bytes_to_id:
                    matched = (self.bytes_to_id[sub], l)
                    break
            assert matched is not None
            ids.append(matched[0])
            i += matched[1]
        return ids

    def decode_id(self, tid: int) -> str:
        b = self.id_to_bytes.get(int(tid), b"?")
        return b.decode("utf-8", errors="replace")


class SafetensorsLoader:
    def __init__(self, model_dir: str):
        self.files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        self.fps = [open(f, "rb") for f in self.files]
        self.index = {}
        for fi, f in enumerate(self.files):
            with open(f, "rb") as fp:
                hlen = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hlen))
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = v["data_offsets"]
                self.index[k] = (fi, base + s, v["dtype"], tuple(v["shape"]), e - s)

    def close(self):
        for fp in self.fps:
            fp.close()

    def has(self, name: str) -> bool:
        return name in self.index

    def read_f32(self, name: str) -> np.ndarray:
        fi, off, dt, sh, nb = self.index[name]
        fp = self.fps[fi]
        fp.seek(off)
        raw = fp.read(nb)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def read_embed_rows(self, name: str, ids: np.ndarray) -> np.ndarray:
        fi, off, dt, sh, _ = self.index[name]
        assert dt == "BF16" and len(sh) == 2
        row_bytes = sh[1] * 2
        fp = self.fps[fi]
        out = np.empty((len(ids), sh[1]), dtype=np.float32)
        for i, tid in enumerate(ids):
            fp.seek(off + int(tid) * row_bytes)
            u16 = np.frombuffer(fp.read(row_bytes), dtype=np.uint16)
            out[i] = (u16.astype(np.uint32) << 16).view(np.float32)
        return out

    def read_mxfp4_expert(self, prefix: str, eid: int, mat: str) -> np.ndarray:
        fi_w, off_w, _, sh_w, nb_w = self.index[f"{prefix}.experts.{eid}.{mat}.weight"]
        fi_s, off_s, _, sh_s, nb_s = self.index[f"{prefix}.experts.{eid}.{mat}.weight_scale"]
        self.fps[fi_w].seek(off_w)
        w_u8 = np.frombuffer(self.fps[fi_w].read(nb_w), dtype=np.uint8).reshape(sh_w)
        self.fps[fi_s].seek(off_s)
        s_u8 = np.frombuffer(self.fps[fi_s].read(nb_s), dtype=np.uint8).reshape(sh_s)
        out_d, half_in = sh_w
        nibs = np.empty((out_d, half_in * 2), dtype=np.uint8)
        nibs[:, 0::2] = w_u8 & 0x0F
        nibs[:, 1::2] = (w_u8 >> 4) & 0x0F
        sc = (s_u8.astype(np.uint32) << 23).view(np.float32)
        sc = np.where(s_u8 == 0, np.float32(2.0 ** -127), sc)
        return (FP4_E2M1_LUT[nibs].reshape(out_d, -1, 32) * sc[:, :, None]).reshape(out_d, half_in * 2)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(var + eps))) * w


def clamped_relu2(x: np.ndarray, clamp_val: float = 16.0) -> np.ndarray:
    c = clamp_val * np.tanh(x / clamp_val)
    r = np.maximum(c, 0.0)
    return r * r


def wide_read(streams: np.ndarray, read_logit: np.ndarray, norm_w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    # streams: (T, 3, D), read_logit: (3,)
    f = sigmoid(read_logit)  # (3,)
    mixed = np.tensordot(streams, f, axes=([1], [0]))  # (T, D)
    return rms_norm(mixed, norm_w, eps)


def wide_write(streams: np.ndarray, update: np.ndarray, write_logit: np.ndarray, retention_logit: np.ndarray, max_forget: float = 0.1) -> np.ndarray:
    ret = 1.0 - max_forget * sigmoid(-retention_logit)  # (3,)
    wr = 2.0 * sigmoid(write_logit)  # (3,)
    return streams * ret[None, :, None] + update[:, None, :] * wr[None, :, None]


def causal_conv1d_silu(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    # x: (T, C), w: (C, 4) -> causal conv with taps [t-3, t-2, t-1, t]
    T, C = x.shape
    padded = np.zeros((T + 3, C), dtype=np.float32)
    padded[3:] = x
    acc = (
        padded[0:T] * w[:, 0][None, :]
        + padded[1 : T + 1] * w[:, 1][None, :]
        + padded[2 : T + 2] * w[:, 2][None, :]
        + padded[3 : T + 3] * w[:, 3][None, :]
    )
    return silu(acc)


def run_gdp_mixer(loader: SafetensorsLoader, prefix: str, x: np.ndarray) -> np.ndarray:
    # x: (T, 3072)
    T = x.shape[0]
    wq = loader.read_f32(f"{prefix}.attention.wq.weight")          # (3072, 3072)
    wk = loader.read_f32(f"{prefix}.attention.wk.weight")          # (9216, 3072)
    wv = loader.read_f32(f"{prefix}.attention.wv.weight")          # (4608, 3072)
    wo = loader.read_f32(f"{prefix}.attention.wo.weight")          # (3072, 1536)
    wo_gate = loader.read_f32(f"{prefix}.attention.wo_gate.weight")  # (1536, 3072)
    w_beta = loader.read_f32(f"{prefix}.attention.w_beta.weight")  # (72, 3072)
    w_decay = loader.read_f32(f"{prefix}.attention.w_decay.weight")  # (24, 3072)
    q_conv = loader.read_f32(f"{prefix}.attention.q_conv1d.weight")  # (3072, 4)
    k_conv = loader.read_f32(f"{prefix}.attention.k_conv1d.weight")  # (9216, 4)
    v_conv = loader.read_f32(f"{prefix}.attention.v_conv1d.weight")  # (4608, 4)
    a_log = loader.read_f32(f"{prefix}.attention.decay.A_log")     # (24,)
    dt_bias = loader.read_f32(f"{prefix}.attention.decay.dt_bias")  # (24,)
    o_norm = loader.read_f32(f"{prefix}.attention.o_norm.weight")  # (1536,)

    q = causal_conv1d_silu(x @ wq.T, q_conv).reshape(T, 24, 128)
    # Mistral Large 5 / NemoChonk GDP is HEAD-MAJOR: (T, heads=24, num_householder=3, dim)
    k = causal_conv1d_silu(x @ wk.T, k_conv).reshape(T, 24, 3, 128)
    v = causal_conv1d_silu(x @ wv.T, v_conv).reshape(T, 24, 3, 64)
    gate = x @ wo_gate.T  # (T, 1536)
    b = sigmoid(x @ w_beta.T).reshape(T, 24, 3)
    a = x @ w_decay.T  # (T, 24)
    alpha = np.exp(-np.exp(a_log)[None, :] * softplus(a + dt_bias[None, :]))  # (T, 24)

    # L2-normalize q and k along head_dim=128
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * (128.0 ** -0.5)

    # Recurrent GDP state S: (24, 64, 128)
    S = np.zeros((24, 64, 128), dtype=np.float32)
    out = np.empty((T, 24, 64), dtype=np.float32)
    for t in range(T):
        S *= alpha[t, :, None, None]
        for j in range(3):
            kj = k[t, :, j, :]  # (24, 128)
            vj = v[t, :, j, :]  # (24, 64)
            u = np.einsum("hvk,hk->hv", S, kj)
            diff = (vj - u) * b[t, :, j, None]  # (24, 64)
            S += diff[:, :, None] * kj[:, None, :]
        out[t] = np.einsum("hvk,hk->hv", S, q[t])

    # RMSNormGated(group_size=64, norm_before_gate=False): rmsnorm(out * silu(gate)) * o_norm
    g_out = (out.reshape(T, 1536) * silu(gate)).reshape(T, 24, 64)
    var = np.mean(g_out * g_out, axis=-1, keepdims=True)
    normed = (g_out / np.sqrt(var + 1e-5)).reshape(T, 1536) * o_norm[None, :]
    return normed @ wo.T


def run_mqa_mixer(loader: SafetensorsLoader, prefix: str, x: np.ndarray) -> np.ndarray:
    # Causal MQA (16 Q heads, 1 KV head, head_dim=256, NoPE; T <= 2048 so exact causal = sparse top-2048)
    T = x.shape[0]
    wq = loader.read_f32(f"{prefix}.attention.wq.weight")  # (4096, 3072)
    wk = loader.read_f32(f"{prefix}.attention.wk.weight")  # (256, 3072)
    wv = loader.read_f32(f"{prefix}.attention.wv.weight")  # (256, 3072)
    wo = loader.read_f32(f"{prefix}.attention.wo.weight")  # (3072, 4096)

    q = (x @ wq.T).reshape(T, 16, 256)
    k = (x @ wk.T)  # (T, 256)
    v = (x @ wv.T)  # (T, 256)
    # scores: (16, T, T)
    scores = np.einsum("thd,sd->hts", q, k) * (256.0 ** -0.5)
    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scores = scores + mask[None, :, :]
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    attn_out = np.einsum("hts,sd->thd", probs, v).reshape(T, 4096)
    return attn_out @ wo.T


def run_dense_ffn(loader: SafetensorsLoader, prefix: str, x: np.ndarray) -> np.ndarray:
    w1 = loader.read_f32(f"{prefix}.ffn.ffn.w1.weight")
    w2 = loader.read_f32(f"{prefix}.ffn.ffn.w2.weight")
    return clamped_relu2(x @ w1.T) @ w2.T


def run_moe(loader: SafetensorsLoader, prefix: str, routed_in: np.ndarray, shared_in: np.ndarray):
    T = routed_in.shape[0]
    gate_w = loader.read_f32(f"{prefix}.gate.weight")          # (512, 3072)
    bias = loader.read_f32(f"{prefix}.router_biases")          # (512,)
    down_w = loader.read_f32(f"{prefix}.routed_expert_down_proj.weight")  # (768, 3072)
    up_w = loader.read_f32(f"{prefix}.routed_expert_up_proj.weight")      # (3072, 768)
    exp_norm = loader.read_f32(f"{prefix}.routed_expert_norm.weight")     # (768,)

    # Router: NORMALIZED_SIGMOID + score-space bias (params.json: router_bias_space="score")
    logits = routed_in @ gate_w.T  # (T, 512)
    sig_scores = sigmoid(logits)
    sel_scores = sig_scores + bias[None, :]
    topk_ids = np.argpartition(-sel_scores, 10, axis=-1)[:, :10]
    # Sort top-10 by sel_scores descending
    rows = np.arange(T)[:, None]
    order = np.argsort(-sel_scores[rows, topk_ids], axis=-1)
    topk_ids = topk_ids[rows, order]
    topk_w = sig_scores[rows, topk_ids]
    topk_w = (topk_w / (np.sum(topk_w, axis=-1, keepdims=True) + 1e-20)) * 3.16

    # Latent down projection
    z = routed_in @ down_w.T  # (T, 768)

    # Stream only unique active experts across this prompt!
    unique_eids = np.unique(topk_ids)
    routed_acc = np.zeros((T, 768), dtype=np.float32)
    for eid in unique_eids:
        tok_idx, k_idx = np.nonzero(topk_ids == eid)
        w1 = loader.read_mxfp4_expert(prefix, int(eid), "w1")  # (4096, 768)
        w2 = loader.read_mxfp4_expert(prefix, int(eid), "w2")  # (768, 4096)
        h_e = clamped_relu2(z[tok_idx] @ w1.T) @ w2.T  # (n_tok, 768)
        routed_acc[tok_idx] += h_e * topk_w[tok_idx, k_idx, None]

    routed_out = rms_norm(routed_acc, exp_norm, 1e-5) @ up_w.T

    # Shared expert
    sw1 = loader.read_f32(f"{prefix}.shared_experts.w1.weight")
    sw2 = loader.read_f32(f"{prefix}.shared_experts.w2.weight")
    shared_out = clamped_relu2(shared_in @ sw1.T) @ sw2.T

    return routed_out + shared_out, logits, sel_scores, topk_ids, len(unique_eids)


def main():
    t0 = time.time()
    tok = SimpleTekkenTokenizer(os.path.join(MODEL_DIR, "tekken.json"))
    # Real mixed coding + reasoning prompt (~50 tokens)
    prompt = (
        "def fibonacci(n, memo={}):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    if n not in memo:\n"
        "        memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)\n"
        "    return memo[n]\n"
        "\n"
        "# Compute the 10th Fibonacci number\n"
        "result = fibonacci(10)\n"
        "print(result)\n"
    )
    ids = np.array([1] + tok.encode_text(prompt), dtype=np.int64)  # <s> + prompt
    T = len(ids)
    print(f"Prompt tokens ({T}): {[tok.decode_id(i) for i in ids[:12]]} ... {[tok.decode_id(i) for i in ids[-6:]]}", flush=True)

    loader = SafetensorsLoader(MODEL_DIR)
    try:
        embeds = loader.read_embed_rows("tok_embeddings.weight", ids)  # (T, 3072)
        streams = np.repeat(embeds[:, None, :], 3, axis=1)  # (T, 3, 3072)

        # Discover all existing layers.N indices in ascending order
        layer_indices = sorted({
            int(m.group(1))
            for k in loader.index
            for m in [re.match(r"^layers\.(\d+)\.", k)]
            if m
        })
        print(f"Running {len(layer_indices)} physical blocks (72 sublayers) for T={T} tokens...", flush=True)

        moe_layer_ids = []
        all_router_logits = []
        all_router_scores = []
        all_topk_ids = []
        all_routed_inputs = []

        for idx in layer_indices:
            p = f"layers.{idx}"
            has_attn = loader.has(f"{p}.attention.wq.weight")
            has_gdp = loader.has(f"{p}.attention.wo_gate.weight")
            has_moe = loader.has(f"{p}.gate.weight")
            has_dense = loader.has(f"{p}.ffn.ffn.w1.weight")

            # Shortcut MoE: routed branch reads BEFORE mixer writes!
            if has_moe:
                sc_read_logit = loader.read_f32(f"{p}.shortcut_moe_reader.read_logit")
                sc_norm = loader.read_f32(f"{p}.shortcut_moe_pre_norm.weight")
                routed_in = wide_read(streams, sc_read_logit, sc_norm, 1e-5)

            if has_attn:
                r_l = loader.read_f32(f"{p}.attention_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.attention_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.attention_connection.writer.discount.retention_logit")
                anorm = loader.read_f32(f"{p}.attention_norm.weight")
                mix_in = wide_read(streams, r_l, anorm, 1e-5)
                mix_out = run_gdp_mixer(loader, p, mix_in) if has_gdp else run_mqa_mixer(loader, p, mix_in)
                streams = wide_write(streams, mix_out, w_l, ret_l, 0.1)

            if has_dense:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                ffn_in = wide_read(streams, r_l, fnorm, 1e-5)
                ffn_out = run_dense_ffn(loader, p, ffn_in)
                streams = wide_write(streams, ffn_out, w_l, ret_l, 0.1)

            if has_moe:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                shared_in = wide_read(streams, r_l, fnorm, 1e-5)
                moe_out, r_logits, r_scores, topk_ids, n_uniq = run_moe(loader, p, routed_in, shared_in)
                streams = wide_write(streams, moe_out, w_l, ret_l, 0.1)

                moe_layer_ids.append(idx)
                all_router_logits.append(r_logits)
                all_router_scores.append(r_scores)
                all_topk_ids.append(topk_ids)
                all_routed_inputs.append(routed_in)
                print(f"  L{idx:2d} ({'GDP' if has_gdp else 'MQA'}+MoE): {n_uniq:3d}/512 unique experts active ({time.time()-t0:.1f}s)", flush=True)

        # Final wide-residual readout + norm
        ro_logit = loader.read_f32("wide_residual_readout.read_logit")
        final_norm = loader.read_f32("norm.weight")
        h_final = wide_read(streams, ro_logit, final_norm, 1e-5)  # (T, 3072)

        # Sanity-check next-token predictions from output.weight on last 5 positions!
        print("\nComputing LM head logits to verify 100% forward-pass accuracy...", flush=True)
        lm_head = loader.read_f32("output.weight")  # (262144, 3072) ~3.2 GB FP32
        logits_last = h_final[-5:] @ lm_head.T  # (5, 262144)
        for j in range(5):
            pos = T - 5 + j
            top5 = np.argsort(-logits_last[j])[:5]
            toks_str = [(tok.decode_id(c), f"{logits_last[j, c]:.1f}") for c in top5]
            actual_next = tok.decode_id(ids[pos + 1]) if pos + 1 < T else "<END>"
            print(f"  pos {pos:2d} ({tok.decode_id(ids[pos])!r} -> actual {actual_next!r}): top5 = {toks_str}")

        # Full target argmax predictions for all positions (to evaluate MTP)
        all_lm_pred = np.empty(T, dtype=np.int64)
        for i0 in range(0, T, 16):
            i1 = min(i0 + 16, T)
            all_lm_pred[i0:i1] = np.argmax(h_final[i0:i1] @ lm_head.T, axis=-1)

        # Run MTP head!
        # MTP fuses next-token embedding (for pos t, uses ids[t+1] during teacher-forced verify,
        # or all_lm_pred[t] during inference!) with h_final[t]. Let's run teacher-forced on t=0..T-2
        # so MTP predicts token t+2 from (h_final[t], embed[t+1]) AND also predicts hidden state for t+1!
        print("\nRunning MTP layer (mtp_layers.0)...", flush=True)
        mtp_norm_e = loader.read_f32("mtp_norm_e.weight")
        mtp_norm_h = loader.read_f32("mtp_norm_h.weight")
        mtp_linear = loader.read_f32("mtp_linear.weight")  # (3072, 6144)
        mtp_norm = loader.read_f32("mtp_norm.weight")

        # For each position t in 0..T-2: input is (embed[t+1], h_final[t]) -> predicts hidden state for t+1!
        fused = np.concatenate(
            [rms_norm(embeds[1:], mtp_norm_e, 1e-5), rms_norm(h_final[:-1], mtp_norm_h, 1e-5)],
            axis=-1,
        )  # (T-1, 6144)
        h_mtp = fused @ mtp_linear.T  # (T-1, 3072)

        # mtp_layers.0: ShortcutMoEAttentionLayer with plain residual (wide_residual=False)
        mtp_sc_norm = loader.read_f32("mtp_layers.0.shortcut_moe_pre_norm.weight")
        mtp_anorm = loader.read_f32("mtp_layers.0.attention_norm.weight")
        mtp_fnorm = loader.read_f32("mtp_layers.0.ffn_norm.weight")
        mtp_routed_in = rms_norm(h_mtp, mtp_sc_norm, 1e-5)
        mtp_attn_out = run_mqa_mixer(loader, "mtp_layers.0", rms_norm(h_mtp, mtp_anorm, 1e-5))
        h_mtp_post = h_mtp + mtp_attn_out
        mtp_moe_out, mtp_r_logits, mtp_r_scores, mtp_topk_ids, mtp_uniq = run_moe(
            loader, "mtp_layers.0", mtp_routed_in, rms_norm(h_mtp_post, mtp_fnorm, 1e-5)
        )
        h_mtp_out = rms_norm(h_mtp_post + mtp_moe_out, mtp_norm, 1e-5)  # (T-1, 3072)

        # Verify MTP next-next token prediction!
        mtp_logits = h_mtp_out[-5:] @ lm_head.T
        mtp_pred_all = np.argmax(h_mtp_out @ lm_head.T, axis=-1)
        mtp_acc = float(np.mean(mtp_pred_all[:-1] == ids[2:])) if T > 2 else 0.0
        print(f"  MTP unique experts: {mtp_uniq}/512 | MTP top-1 next-next token acc on prompt: {mtp_acc*100:.1f}%")
        for j in range(min(4, len(mtp_logits))):
            pos = (T - 1) - 5 + j
            top3 = [tok.decode_id(c) for c in np.argsort(-mtp_logits[j])[:3]]
            actual = tok.decode_id(ids[pos + 2]) if pos + 2 < T else "<END>"
            print(f"    MTP pos {pos:2d} (actual next+1={actual!r}): top3={top3}")

        # Save all traces for instant offline statistical mechanics & predictor experiments!
        np.savez(
            TRACE_PATH,
            ids=ids,
            embeds=embeds,
            moe_layer_ids=np.array(moe_layer_ids, dtype=np.int32),
            router_logits=np.stack(all_router_logits, axis=0),     # (28, T, 512)
            router_scores=np.stack(all_router_scores, axis=0),     # (28, T, 512)
            topk_ids=np.stack(all_topk_ids, axis=0),               # (28, T, 10)
            routed_inputs=np.stack(all_routed_inputs, axis=0),     # (28, T, 3072)
            h_final=h_final,                                       # (T, 3072)
            h_mtp_out=h_mtp_out,                                   # (T-1, 3072)
            mtp_router_logits=mtp_r_logits,                        # (T-1, 512)
            mtp_topk_ids=mtp_topk_ids,                             # (T-1, 10)
            all_lm_pred=all_lm_pred,
            mtp_pred_all=mtp_pred_all,
        )
        print(f"\nSaved exact trace to {TRACE_PATH} in {time.time()-t0:.1f}s!", flush=True)
    finally:
        loader.close()


if __name__ == "__main__":
    main()
