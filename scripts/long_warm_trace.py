import math
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc

MODEL_DIR = nc.MODEL_DIR
LONG_TRACE_PATH = os.environ.get("NEMOCHONK_LONG_TRACE", os.path.join(tempfile.gettempdir(), "nemochonk_long_trace.npz"))


def fd_probs(scores, beta=25.0, K=10):
    s = scores.astype(np.float64)
    lo, hi = s.min() - 30.0 / beta, s.max() + 30.0 / beta
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mid), -60, 60)))
        if p.sum() > K:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mu), -60, 60)))


def main():
    t0 = time.time()
    tok = nc.SimpleTekkenTokenizer(os.path.join(MODEL_DIR, "tekken.json"))

    # Build a realistic 360-token mixed technical prose + shell/code session from local workspace files
    with open(r"D:\models\mistral5_nano_experiments.md", encoding="utf-8") as f:
        md_txt = f.read()[:1100]
    with open(r"D:\models\rebuild.sh", encoding="utf-8") as f:
        sh_txt = f.read()[:1400]
    full_prompt = md_txt + "\n\n```bash\n" + sh_txt + "\n```\n"
    raw_ids = [1] + tok.encode_text(full_prompt)
    ids = np.array(raw_ids[:360], dtype=np.int64)
    T = len(ids)
    print(f"Long session prompt: T={T} tokens (mixed technical markdown + bash code)", flush=True)

    loader = nc.SafetensorsLoader(MODEL_DIR)
    try:
        embeds = loader.read_embed_rows("tok_embeddings.weight", ids)
        streams = np.repeat(embeds[:, None, :], 3, axis=1)
        layer_indices = sorted({
            int(m.group(1))
            for k in loader.index
            for m in [re.match(r"^layers\.(\d+)\.", k)]
            if m
        })
        moe_layer_ids = []
        all_scores = []
        all_topk = []
        all_routed_in = []

        print(f"Running exact 72-sublayer pass for T={T} tokens...", flush=True)
        for idx in layer_indices:
            p = f"layers.{idx}"
            has_attn = loader.has(f"{p}.attention.wq.weight")
            has_gdp = loader.has(f"{p}.attention.wo_gate.weight")
            has_moe = loader.has(f"{p}.gate.weight")
            has_dense = loader.has(f"{p}.ffn.ffn.w1.weight")

            if has_moe:
                sc_rl = loader.read_f32(f"{p}.shortcut_moe_reader.read_logit")
                sc_n = loader.read_f32(f"{p}.shortcut_moe_pre_norm.weight")
                routed_in = nc.wide_read(streams, sc_rl, sc_n, 1e-5)

            if has_attn:
                r_l = loader.read_f32(f"{p}.attention_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.attention_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.attention_connection.writer.discount.retention_logit")
                anorm = loader.read_f32(f"{p}.attention_norm.weight")
                mix_in = nc.wide_read(streams, r_l, anorm, 1e-5)
                mix_out = nc.run_gdp_mixer(loader, p, mix_in) if has_gdp else nc.run_mqa_mixer(loader, p, mix_in)
                streams = nc.wide_write(streams, mix_out, w_l, ret_l, 0.1)

            if has_dense:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                ffn_in = nc.wide_read(streams, r_l, fnorm, 1e-5)
                streams = nc.wide_write(streams, nc.run_dense_ffn(loader, p, ffn_in), w_l, ret_l, 0.1)

            if has_moe:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                shared_in = nc.wide_read(streams, r_l, fnorm, 1e-5)
                moe_out, _, r_scores, topk_ids, n_uniq = nc.run_moe(loader, p, routed_in, shared_in)
                streams = nc.wide_write(streams, moe_out, w_l, ret_l, 0.1)

                moe_layer_ids.append(idx)
                all_scores.append(r_scores.astype(np.float16))
                all_topk.append(topk_ids.astype(np.int16))
                all_routed_in.append(routed_in.astype(np.float16))
                if idx in (5, 16, 30, 45, 59, 66):
                    print(f"  ... L{idx:2d}: {n_uniq:3d}/512 unique experts ({time.time()-t0:.1f}s)", flush=True)

        ro_l = loader.read_f32("wide_residual_readout.read_logit")
        fn = loader.read_f32("norm.weight")
        h_final = nc.wide_read(streams, ro_l, fn, 1e-5)

        # Run MTP to get exact mtp_margin & mtp_conf for all T tokens
        print("Running MTP head for confidence margins...", flush=True)
        mtp_norm_e = loader.read_f32("mtp_norm_e.weight")
        mtp_norm_h = loader.read_f32("mtp_norm_h.weight")
        mtp_linear = loader.read_f32("mtp_linear.weight")
        mtp_norm = loader.read_f32("mtp_norm.weight")
        mtp_sc_norm = loader.read_f32("mtp_layers.0.shortcut_moe_pre_norm.weight")
        mtp_anorm = loader.read_f32("mtp_layers.0.attention_norm.weight")
        mtp_fnorm = loader.read_f32("mtp_layers.0.ffn_norm.weight")

        fused = np.concatenate(
            [nc.rms_norm(embeds[1:], mtp_norm_e, 1e-5), nc.rms_norm(h_final[:-1], mtp_norm_h, 1e-5)],
            axis=-1,
        )
        h_mtp = fused @ mtp_linear.T
        mtp_routed_in = nc.rms_norm(h_mtp, mtp_sc_norm, 1e-5)
        mtp_attn = nc.run_mqa_mixer(loader, "mtp_layers.0", nc.rms_norm(h_mtp, mtp_anorm, 1e-5))
        h_mtp_post = h_mtp + mtp_attn
        mtp_moe, _, _, _, _ = nc.run_moe(loader, "mtp_layers.0", mtp_routed_in, nc.rms_norm(h_mtp_post, mtp_fnorm, 1e-5))
        h_mtp_out = nc.rms_norm(h_mtp_post + mtp_moe, mtp_norm, 1e-5)

        lm_head = loader.read_f32("output.weight")
        mtp_margin = np.zeros(T, dtype=np.float32)
        mtp_conf = np.zeros(T, dtype=np.float32)
        # Chunked LM head matmul
        for i0 in range(0, T - 2, 32):
            i1 = min(i0 + 32, T - 2)
            lg = h_mtp_out[i0:i1] @ lm_head.T
            for j in range(i1 - i0):
                l = lg[j].astype(np.float64)
                top2 = np.partition(l, -2)[-2:]
                mtp_margin[i0 + j + 2] = float(top2[1] - top2[0])
                mtp_conf[i0 + j + 2] = float(1.0 / np.sum(np.exp(np.clip(l - top2[1], -60, 0))))
        del lm_head

        # Precompute 1-layer lookahead FD probabilities before closing loader
        L = len(moe_layer_ids)
        router_scores = np.stack(all_scores, axis=0).astype(np.float32)  # (28, T, 512)
        topk_ids = np.stack(all_topk, axis=0).astype(np.int32)           # (28, T, 10)
        routed_inputs = np.stack(all_routed_in, axis=0).astype(np.float32)

        pred_p = np.zeros((L, T, 512), dtype=np.float32)
        for l in range(L):
            idx = int(moe_layer_ids[l])
            g = loader.read_f32(f"layers.{idx}.gate.weight")
            b = loader.read_f32(f"layers.{idx}.router_biases")
            sn = loader.read_f32(f"layers.{idx}.shortcut_moe_pre_norm.weight")
            x = nc.rms_norm(embeds if l == 0 else routed_inputs[l - 1], sn)
            sc = nc.sigmoid(x @ g.T) + b[None, :]
            for t in range(T):
                pred_p[l, t] = fd_probs(sc[t], beta=25.0, K=10)

        np.savez(
            LONG_TRACE_PATH,
            ids=ids,
            moe_layer_ids=np.array(moe_layer_ids, dtype=np.int32),
            topk_ids=topk_ids,
            router_scores=router_scores.astype(np.float16),
            mtp_margin=mtp_margin,
            mtp_conf=mtp_conf,
            pred_p=pred_p.astype(np.float16),
        )
        print(f"Saved long trace ({T} tokens) to {LONG_TRACE_PATH} in {time.time()-t0:.1f}s!", flush=True)
    finally:
        loader.close()

    # ==========================================================================
    # WARM-CACHE EVALUATION (warm up t=0..239, evaluate steady-state t=240..359!)
    # ==========================================================================
    K = 10
    top32_ids = np.argpartition(-router_scores, 32, axis=-1)[:, :, :32]
    rl = np.arange(L)[:, None, None]
    rt = np.arange(T)[None, :, None]
    o32 = np.argsort(-router_scores[rl, rt, top32_ids], axis=-1)
    top32_ids = top32_ids[rl, rt, o32]
    top32_sc = router_scores[rl, rt, top32_ids]
    LOG_MIN_P = -math.log(0.005)

    # First show hit-rate warm-up curve over 60-token windows!
    print("\n=== 1. CACHE HIT-RATE WARM-UP CURVE (14 GB GPU = 1890 + 6 GB RAM = 2270 = 4160 slots, Exact LRU) ===")
    vram_u, ram_u = OrderedDict(), OrderedDict()
    win_hits = win_tot = 0
    for t in range(T):
        for l in range(L):
            for r in range(K):
                key = (l, int(topk_ids[l, t, r]))
                win_tot += 1
                if key in vram_u:
                    vram_u.move_to_end(key); win_hits += 1
                elif key in ram_u:
                    ram_u.pop(key); vram_u[key] = True; win_hits += 1
                    if len(vram_u) > 1890:
                        ev, _ = vram_u.popitem(last=False); ram_u[ev] = True
                        if len(ram_u) > 2270: ram_u.popitem(last=False)
                else:
                    vram_u[key] = True
                    if len(vram_u) > 1890:
                        ev, _ = vram_u.popitem(last=False); ram_u[ev] = True
                        if len(ram_u) > 2270: ram_u.popitem(last=False)
        if (t + 1) % 60 == 0:
            print(f"  Tokens {t-58:3d}..{t+1:3d}: exact cache hit = {win_hits/win_tot*100:5.1f}% | cache fill = {len(vram_u)+len(ram_u)}/4160")
            win_hits = win_tot = 0

    def sim_warm(d_min, d_max, gamma, protect_k, expert_mb=2.640, prefetch=True, idle_l2=False, vram_cap=1890, ram_cap=2270, warmup=240, nvme_gbps=4.1, layer_comp_ms=0.70):
        t_read = expert_mb / nvme_gbps
        vram, ram = OrderedDict(), OrderedDict()

        def touch(key):
            if key in vram:
                vram.move_to_end(key); return True
            if key in ram:
                ram.pop(key); vram[key] = True
                if len(vram) > vram_cap:
                    ev, _ = vram.popitem(last=False); ram[ev] = True
                    if len(ram) > ram_cap: ram.popitem(last=False)
                return True
            return False

        def insert(key):
            if key in vram:
                vram.move_to_end(key); return
            if key in ram:
                ram.pop(key)
            vram[key] = True
            if len(vram) > vram_cap:
                ev, _ = vram.popitem(last=False); ram[ev] = True
                if len(ram) > ram_cap: ram.popitem(last=False)

        for t in range(warmup):
            for l in range(L):
                for r in range(K):
                    k = (l, int(topk_ids[l, t, r]))
                    if not touch(k): insert(k)

        tot_wait = tot_comp = 0.0
        tot_hits = tot_calls = tot_subs = 0
        for t in range(warmup, T):
            c_t = (min(max(float(mtp_margin[t]) / LOG_MIN_P, 0.0), 1.0)) ** gamma
            delta = d_min + (d_max - d_min) * c_t
            gpu_t = nvme_free_t = 0.0
            inflight = {}

            for l in range(L):
                ids32 = top32_ids[l, t]
                sc32 = top32_sc[l, t]
                chosen = list(ids32[:protect_k])
                if protect_k < K:
                    rem_ids = ids32[protect_k:]
                    rem_sc = sc32[protect_k:].copy()
                    for j, eid in enumerate(rem_ids):
                        key = (l, int(eid))
                        if key in vram or key in ram or key in inflight:
                            rem_sc[j] += delta
                    pick_idx = np.argsort(-rem_sc)[: (K - protect_k)]
                    chosen.extend(int(rem_ids[j]) for j in pick_idx)

                orig_set = set(int(x) for x in ids32[:K])
                tot_subs += sum(1 for e in chosen if int(e) not in orig_set)
                tot_calls += K

                urgent = []
                for eid in chosen:
                    key = (l, int(eid))
                    if key in inflight:
                        ready = inflight.pop(key)
                        if ready > gpu_t:
                            tot_wait += (ready - gpu_t); gpu_t = ready
                        insert(key); tot_hits += 1
                        continue
                    if touch(key):
                        tot_hits += 1
                    else:
                        urgent.append(key)

                if urgent:
                    if nvme_free_t > gpu_t + t_read:
                        inflight = {k: rt for k, rt in inflight.items() if rt <= gpu_t + t_read}
                        nvme_free_t = max(gpu_t, max(inflight.values(), default=gpu_t))
                    start_t = max(gpu_t, nvme_free_t)
                    end_t = start_t + len(urgent) * t_read
                    tot_wait += (end_t - gpu_t)
                    gpu_t = nvme_free_t = end_t
                    for key in urgent: insert(key)

                if prefetch and l + 1 < L:
                    p_next = pred_p[l + 1, t]
                    cand = [int(i) for i in np.argsort(-p_next)[:16] if p_next[i] >= 0.5]
                    issued = 0
                    for eid in cand:
                        key = (l + 1, eid)
                        if key in vram or key in ram or key in inflight: continue
                        if (nvme_free_t - gpu_t) > layer_comp_ms * 1.5: break
                        start_t = max(gpu_t, nvme_free_t)
                        nvme_free_t = start_t + t_read
                        inflight[key] = nvme_free_t
                        issued += 1
                    # Idle-slot L+2 prefetch if NVMe still idle!
                    if idle_l2 and issued == 0 and l + 2 < L and nvme_free_t <= gpu_t + 0.1:
                        p_l2 = pred_p[l + 2, t]
                        for eid in [int(i) for i in np.argsort(-p_l2)[:10] if p_l2[i] >= 0.75]:
                            key = (l + 2, eid)
                            if key in vram or key in ram or key in inflight: continue
                            if (nvme_free_t - gpu_t) > layer_comp_ms: break
                            start_t = max(gpu_t, nvme_free_t)
                            nvme_free_t = start_t + t_read
                            inflight[key] = nvme_free_t

                gpu_t += layer_comp_ms
                tot_comp += layer_comp_ms

        n_tok = T - warmup
        w_ms = tot_wait / n_tok
        tps = 1000.0 / (w_ms + tot_comp / n_tok)
        wpct = w_ms / (280 * 3.342 / nvme_gbps) * 100.0
        return tot_hits / tot_calls * 100, tot_subs / tot_calls * 100, w_ms, wpct, tps

    print("\n=== 2. WARMED STEADY-STATE NVMe STALL (120 eval tokens after 240-tok warm-up, 14 GB GPU + 6 GB RAM) ===")
    hdr = f"{'Policy':<48} | {'Hit%':>6} | {'Sub%':>5} | {'SSD Wait':>8} | {'WAIT%':>6} | {'Est tok/s':>9}"
    print(hdr)
    print("-" * len(hdr))
    for label, dm, dx, gm, pk, emb, pf, l2, rc in [
        ("1. Exact Demand-only (uncompressed 3.34 MB)",   0.00, 0.00, 2.0, 10, 3.342, False, False, 1795),
        ("2. Exact Demand-only (lossless rANS 2.99 MB)",  0.00, 0.00, 2.0, 10, 2.992, False, False, 2005),
        ("3. Exact + FD p>=0.5 (Snap +/-0.5, 2.64 MB)",   0.00, 0.00, 2.0, 10, 2.640, True,  False, 2270),
        ("4. Exact + FD + Idle L+2 (2.64 MB)",            0.00, 0.00, 2.0, 10, 2.640, True,  True,  2270),
        ("5. Sweet  MTP-PSR (0.02->0.10, g=1.5, p6)",     0.02, 0.10, 1.5,  6, 2.640, True,  True,  2270),
        ("6. Strong MTP-PSR (0.02->0.15, g=1.5, p5)",     0.02, 0.15, 1.5,  5, 2.640, True,  True,  2270),
        ("7. Ultra-Safe MTP-PSR (0.00->0.25, g=2.0, p4)", 0.00, 0.25, 2.0,  4, 2.640, True,  True,  2270),
        ("8. Max    MTP-PSR (0.03->0.20, g=1.5, p4)",     0.03, 0.20, 1.5,  4, 2.640, True,  True,  2270),
    ]:
        h, su, wms, wp, tps = sim_warm(dm, dx, gm, pk, emb, pf, l2, 1890, rc)
        print(f"{label:<48} | {h:>5.1f}% | {su:>4.1f}% | {wms:>5.1f} ms | {wp:>5.1f}% | {tps:>7.1f}/s")

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
