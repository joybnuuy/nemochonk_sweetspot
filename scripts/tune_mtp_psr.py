import glob
import json
import math
import os
import struct
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc

tr = np.load(nc.TRACE_PATH)
topk_ids = tr["topk_ids"]            # (28, 76, 10)
router_scores = tr["router_scores"]  # (28, 76, 512)
routed_inputs = tr["routed_inputs"]
moe_layer_ids = tr["moe_layer_ids"]
L, T, K = topk_ids.shape

loader = nc.SafetensorsLoader(nc.MODEL_DIR)
lm_head = loader.read_f32("output.weight")

# Compute MTP top1-top2 logit margin (Delta_MTP) for t=2..75
mtp_logits = tr["h_mtp_out"][:-1] @ lm_head.T  # (74, V) predicts t=2..75
mtp_margin = np.zeros(T, dtype=np.float32)
mtp_conf = np.zeros(T, dtype=np.float32)
for i in range(len(mtp_logits)):
    l = mtp_logits[i].astype(np.float64)
    top2 = np.partition(l, -2)[-2:]
    mtp_margin[i + 2] = float(top2[1] - top2[0])
    z = l - top2[1]
    mtp_conf[i + 2] = float(1.0 / np.sum(np.exp(np.clip(z, -60, 0))))
del lm_head, mtp_logits

# Precompute 1-layer lookahead Fermi-Dirac probabilities for prefetching
def fd_probs(scores, beta=25.0, K=10):
    s = scores.astype(np.float64)
    lo, hi = s.min() - 30.0 / beta, s.max() + 30.0 / beta
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mid), -60, 60)))
        if p.sum() > K:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mu), -60, 60)))


pred_p = np.zeros((L, T, 512), dtype=np.float32)
for l in range(L):
    idx = int(moe_layer_ids[l])
    g = loader.read_f32(f"layers.{idx}.gate.weight")
    b = loader.read_f32(f"layers.{idx}.router_biases")
    sn = loader.read_f32(f"layers.{idx}.shortcut_moe_pre_norm.weight")
    x = nc.rms_norm(tr["embeds"] if l == 0 else routed_inputs[l - 1], sn)
    sc = nc.sigmoid(x @ g.T) + b[None, :]
    for t in range(T):
        pred_p[l, t] = fd_probs(sc[t], beta=25.0, K=10)
loader.close()

# Precompute top-32 scores/ids per (L, T) for fast exact PSR simulation
top32_ids = np.argpartition(-router_scores, 32, axis=-1)[:, :, :32]
rl = np.arange(L)[:, None, None]
rt = np.arange(T)[None, :, None]
o32 = np.argsort(-router_scores[rl, rt, top32_ids], axis=-1)
top32_ids = top32_ids[rl, rt, o32]
top32_sc = router_scores[rl, rt, top32_ids]

LOG_MIN_P = -math.log(0.005)  # 5.2983


def sim_mtp_psr(d_min, d_max, gamma, protect_k, vram_cap=1890, ram_cap=2270, expert_mb=2.640, nvme_gbps=4.1, layer_comp_ms=0.70):
    t_read = expert_mb / nvme_gbps
    vram = {}
    ram = {}
    step = 0

    def touch(key, cur_step):
        if key in vram:
            vram[key] = cur_step
            return True
        if key in ram:
            ram.pop(key)
            vram[key] = cur_step
            if len(vram) > vram_cap:
                ev = min(vram, key=vram.get)
                ram[ev] = vram.pop(ev)
                if len(ram) > ram_cap:
                    ram.pop(min(ram, key=ram.get))
            return True
        return False

    def insert(key, cur_step):
        if key in vram:
            vram[key] = cur_step
            return
        if key in ram:
            ram.pop(key)
        vram[key] = cur_step
        if len(vram) > vram_cap:
            ev = min(vram, key=vram.get)
            ram[ev] = vram.pop(ev)
            if len(ram) > ram_cap:
                ram.pop(min(ram, key=ram.get))

    # Warm up t=0..37 exact
    for t in range(38):
        for l in range(L):
            step += 1
            for r in range(K):
                k = (l, int(topk_ids[l, t, r]))
                if not touch(k, step):
                    insert(k, step)

    tot_wait_ms = 0.0
    tot_comp_ms = 0.0
    tot_subs = 0
    tot_calls = 0
    score_loss_hard = []  # c_t < 0.3
    score_loss_easy = []  # c_t >= 0.8
    subs_hard = subs_easy = calls_hard = calls_easy = 0

    for t in range(38, T):
        # Smooth certainty c_t in [0, 1] from MTP min_p margin!
        c_t = (min(max(float(mtp_margin[t]) / LOG_MIN_P, 0.0), 1.0)) ** gamma
        delta = d_min + (d_max - d_min) * c_t

        gpu_t = 0.0
        nvme_free_t = 0.0
        inflight = {}

        for l in range(L):
            step += 1
            ids32 = top32_ids[l, t]
            sc32 = top32_sc[l, t]

            # Build PSR-biased selection:
            # Top `protect_k` are ALWAYS protected (exact); remaining (10 - protect_k) slots
            # pick highest (score + delta * is_resident_or_inflight) from ranks [protect_k..31]!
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
            orig_sum = float(np.sum(sc32[:K]))
            # Score of chosen set (unbiased!)
            id_to_sc = {int(ids32[j]): float(sc32[j]) for j in range(32)}
            chosen_sum = sum(id_to_sc[int(e)] for e in chosen)
            s_loss = (orig_sum - chosen_sum) / max(orig_sum, 1e-6) * 100.0
            n_sub = sum(1 for e in chosen if int(e) not in orig_set)
            tot_subs += n_sub
            tot_calls += K
            if c_t < 0.3:
                score_loss_hard.append(s_loss); subs_hard += n_sub; calls_hard += K
            elif c_t >= 0.8:
                score_loss_easy.append(s_loss); subs_easy += n_sub; calls_easy += K

            # Execute chosen experts on NVMe timeline
            urgent = []
            for eid in chosen:
                key = (l, int(eid))
                if key in inflight:
                    ready = inflight.pop(key)
                    if ready > gpu_t:
                        tot_wait_ms += (ready - gpu_t)
                        gpu_t = ready
                    insert(key, step)
                    continue
                if not touch(key, step):
                    urgent.append(key)

            if urgent:
                if nvme_free_t > gpu_t + t_read:
                    inflight = {k: rt for k, rt in inflight.items() if rt <= gpu_t + t_read}
                    nvme_free_t = max(gpu_t, max(inflight.values(), default=gpu_t))
                start_t = max(gpu_t, nvme_free_t)
                end_t = start_t + len(urgent) * t_read
                tot_wait_ms += (end_t - gpu_t)
                gpu_t = end_t
                nvme_free_t = end_t
                for key in urgent:
                    insert(key, step)

            # Fermi-Dirac prefetch for l+1 (p >= 0.5)
            if l + 1 < L:
                p_next = pred_p[l + 1, t]
                cand = [int(i) for i in np.argsort(-p_next)[:16] if p_next[i] >= 0.5]
                for eid in cand:
                    key = (l + 1, eid)
                    if key in vram or key in ram or key in inflight:
                        continue
                    if (nvme_free_t - gpu_t) > layer_comp_ms * 1.5:
                        break
                    start_t = max(gpu_t, nvme_free_t)
                    end_t = start_t + t_read
                    inflight[key] = end_t
                    nvme_free_t = end_t

            gpu_t += layer_comp_ms
            tot_comp_ms += layer_comp_ms

    n_tok = T - 38
    w_ms = tot_wait_ms / n_tok
    tps = 1000.0 / (w_ms + tot_comp_ms / n_tok)
    wait_pct = w_ms / (280 * 3.342 / nvme_gbps) * 100.0
    sub_h = subs_hard / max(calls_hard, 1) * 100
    sub_e = subs_easy / max(calls_easy, 1) * 100
    return w_ms, wait_pct, tps, tot_subs / tot_calls * 100, sub_h, sub_e, float(np.mean(score_loss_hard)), float(np.mean(score_loss_easy))


print("MTP-CONFIDENCE-MODULATED PSR SWEEP (14 GB GPU + 6 GB RAM, 2.64 MB/exp, FD p>=0.5 prefetch):")
print("Formula: s_tilde_i = s_i + (d_min + (d_max - d_min) * clip(Delta_MTP / 5.30, 0, 1)^gamma) * 1[i in cache], protect top-k\n")
hdr = f"{'Config (d_min, d_max, gamma, prot_k)':<38} | {'SSD Wait':>8} | {'WAIT%':>6} | {'tok/s':>6} | {'Sub% All(H/E)':>15} | {'ScoreLoss H/E':>13}"
print(hdr)
print("-" * len(hdr))
for label, dm, dx, gm, pk in [
    ("0. Exact baseline (no PSR)",           0.00, 0.00, 2.0, 10),
    ("1. Static PSR (d=0.05, prot=6)",       0.05, 0.05, 1.0,  6),
    ("2. Gentle MTP-PSR (0.00->0.08, g=2,p6)", 0.00, 0.08, 2.0, 6),
    ("3. Sweet  MTP-PSR (0.02->0.10, g=1.5,p6)", 0.02, 0.10, 1.5, 6),
    ("4. Strong MTP-PSR (0.02->0.15, g=1.5,p5)", 0.02, 0.15, 1.5, 5),
    ("5. Max    MTP-PSR (0.03->0.20, g=1.5,p4)", 0.03, 0.20, 1.5, 4),
    ("6. Ultra  MTP-PSR (0.00->0.25, g=2.0,p4)", 0.00, 0.25, 2.0, 4),
]:
    wms, wp, tps, sa, sh, se, lh, le = sim_mtp_psr(dm, dx, gm, pk)
    print(f"{label:<38} | {wms:>5.1f} ms | {wp:>5.1f}% | {tps:>5.1f} | {sa:4.1f}%({sh:3.1f}/{se:4.1f}) | {lh:4.2f}% / {le:4.2f}%")
