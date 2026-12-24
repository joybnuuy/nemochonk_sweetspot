import math
import os
import tempfile
from collections import OrderedDict

import numpy as np

tr = np.load(os.environ.get("NEMOCHONK_LONG_TRACE", os.path.join(tempfile.gettempdir(), "nemochonk_long_trace.npz")))
topk_ids = tr["topk_ids"].astype(np.int32)
router_scores = tr["router_scores"].astype(np.float32)
mtp_margin = tr["mtp_margin"].astype(np.float32)
pred_p = tr["pred_p"].astype(np.float32)
L, T, K = topk_ids.shape

top32_ids = np.argpartition(-router_scores, 32, axis=-1)[:, :, :32]
rl = np.arange(L)[:, None, None]
rt = np.arange(T)[None, :, None]
o32 = np.argsort(-router_scores[rl, rt, top32_ids], axis=-1)
top32_ids = top32_ids[rl, rt, o32]
top32_sc = router_scores[rl, rt, top32_ids]
LOG_MIN_P = -math.log(0.005)


def run_sim(vram_cap, ram_cap, d_min, d_max, gamma, prot_k, expert_mb=2.640, prefetch=True, idle_l2=True, warmup=240, nvme_gbps=4.1, layer_comp_ms=0.70):
    t_read = expert_mb / nvme_gbps
    vram, ram = OrderedDict(), OrderedDict()

    def touch(k):
        if k in vram:
            vram.move_to_end(k)
            return "vram"
        if k in ram:
            ram.pop(k)
            vram[k] = True
            if len(vram) > vram_cap:
                ev, _ = vram.popitem(last=False)
                ram[ev] = True
                if len(ram) > ram_cap:
                    ram.popitem(last=False)
            return "ram"
        return "miss"

    def ins(k):
        if k in vram:
            vram.move_to_end(k)
            return
        if k in ram:
            ram.pop(k)
        vram[k] = True
        if len(vram) > vram_cap:
            ev, _ = vram.popitem(last=False)
            ram[ev] = True
            if len(ram) > ram_cap:
                ram.popitem(last=False)

    for t in range(warmup):
        for l in range(L):
            for r in range(K):
                k = (l, int(topk_ids[l, t, r]))
                if touch(k) == "miss":
                    ins(k)

    tot_wait = tot_comp = 0.0
    tot_vh = tot_rh = tot_pfh = tot_calls = tot_subs = 0
    for t in range(warmup, T):
        c_t = (min(max(float(mtp_margin[t]) / LOG_MIN_P, 0.0), 1.0)) ** gamma
        delta = d_min + (d_max - d_min) * c_t
        gpu_t = nvme_free_t = 0.0
        inflight = {}
        for l in range(L):
            ids32 = top32_ids[l, t]
            sc32 = top32_sc[l, t]
            chosen = list(ids32[:prot_k])
            if prot_k < K:
                rem_ids = ids32[prot_k:]
                rem_sc = sc32[prot_k:].copy()
                for j, eid in enumerate(rem_ids):
                    key = (l, int(eid))
                    if key in vram or key in ram or key in inflight:
                        rem_sc[j] += delta
                pick_idx = np.argsort(-rem_sc)[: (K - prot_k)]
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
                        tot_wait += (ready - gpu_t)
                        gpu_t = ready
                    ins(key)
                    tot_pfh += 1
                    continue
                h = touch(key)
                if h == "vram":
                    tot_vh += 1
                elif h == "ram":
                    tot_rh += 1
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
                for key in urgent:
                    ins(key)
            if prefetch and l + 1 < L:
                p_next = pred_p[l + 1, t]
                issued = 0
                for eid in [int(i) for i in np.argsort(-p_next)[:16] if p_next[i] >= 0.5]:
                    key = (l + 1, eid)
                    if key in vram or key in ram or key in inflight:
                        continue
                    if (nvme_free_t - gpu_t) > layer_comp_ms * 1.5:
                        break
                    nvme_free_t = max(gpu_t, nvme_free_t) + t_read
                    inflight[key] = nvme_free_t
                    issued += 1
                if idle_l2 and issued == 0 and l + 2 < L and nvme_free_t <= gpu_t + 0.1:
                    p_l2 = pred_p[l + 2, t]
                    for eid in [int(i) for i in np.argsort(-p_l2)[:10] if p_l2[i] >= 0.75]:
                        key = (l + 2, eid)
                        if key in vram or key in ram or key in inflight:
                            continue
                        if (nvme_free_t - gpu_t) > layer_comp_ms:
                            break
                        nvme_free_t = max(gpu_t, nvme_free_t) + t_read
                        inflight[key] = nvme_free_t
            gpu_t += layer_comp_ms
            tot_comp += layer_comp_ms

    n = T - warmup
    w_ms = tot_wait / n
    tps = 1000.0 / (w_ms + tot_comp / n)
    wp = w_ms / (280 * 3.342 / nvme_gbps) * 100.0
    hit_cache = (tot_vh + tot_rh) / tot_calls * 100
    hit_eff = (tot_vh + tot_rh + tot_pfh) / tot_calls * 100
    return tot_vh / tot_calls * 100, tot_rh / tot_calls * 100, hit_cache, hit_eff, tot_subs / tot_calls * 100, w_ms, wp, tps


print("360-TOKEN WARMED STEADY-STATE (t=240..359) WITH MXFP8 / ECF8 TRUNK (14 GB GPU + 6 GB RAM, 2.64 MB/exp):")
hdr = f"{'Setup (VRAM + RAM slots)':<48} | {'VRAM%':>5} | {'Cache%':>6} | {'EffHit%':>7} | {'Sub%':>4} | {'SSD Wait':>8} | {'WAIT%':>5} | {'tok/s':>5}"
print(hdr)
print("-" * len(hdr))
rows = [
    ("DF11 Trunk (1890+2270=4160) Exact+FD", 1890, 2270, 0.00, 0.00, 2.0, 10),
    ("MXFP8 Raw  (2400+2270=4670) Exact+FD", 2400, 2270, 0.00, 0.00, 2.0, 10),
    ("MXFP8 ECF8 (2720+2270=4990) Exact+FD", 2720, 2270, 0.00, 0.00, 2.0, 10),
    ("--- With Sweet MTP-PSR (0.02->0.10, p6) ---", 0, 0, 0, 0, 0, 0),
    ("DF11 Trunk (1890+2270=4160) Sweet MTP-PSR", 1890, 2270, 0.02, 0.10, 1.5, 6),
    ("MXFP8 Raw  (2400+2270=4670) Sweet MTP-PSR", 2400, 2270, 0.02, 0.10, 1.5, 6),
    ("MXFP8 ECF8 (2720+2270=4990) Sweet MTP-PSR", 2720, 2270, 0.02, 0.10, 1.5, 6),
    ("--- With Strong MTP-PSR (0.02->0.15, p5) --", 0, 0, 0, 0, 0, 0),
    ("MXFP8 Raw  (2400+2270=4670) Strong MTP-PSR", 2400, 2270, 0.02, 0.15, 1.5, 5),
    ("MXFP8 ECF8 (2720+2270=4990) Strong MTP-PSR", 2720, 2270, 0.02, 0.15, 1.5, 5),
    ("MXFP8 ECF8 (2720+1965*MTP)  Strong MTP-PSR", 2720, 1965, 0.02, 0.15, 1.5, 5),
    ("--- With Max MTP-PSR (0.03->0.20, p4) -----", 0, 0, 0, 0, 0, 0),
    ("MXFP8 Raw  (2400+2270=4670) Max MTP-PSR", 2400, 2270, 0.03, 0.20, 1.5, 4),
    ("MXFP8 ECF8 (2720+2270=4990) Max MTP-PSR", 2720, 2270, 0.03, 0.20, 1.5, 4),
    ("MXFP8 ECF8 (2720+1965*MTP)  Max MTP-PSR", 2720, 1965, 0.03, 0.20, 1.5, 4),
]
for label, vc, rc, dm, dx, gm, pk in rows:
    if vc == 0:
        print(label)
        continue
    vh, rh, hc, he, su, wms, wp, tps = run_sim(vc, rc, dm, dx, gm, pk)
    print(f"{label:<48} | {vh:>4.1f}% | {hc:>5.1f}% | {he:>6.1f}% | {su:>3.1f}% | {wms:>5.1f} ms | {wp:>4.1f}% | {tps:>5.1f}")
