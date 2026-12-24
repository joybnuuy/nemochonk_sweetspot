import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc
import logit_minp_eval as lme

MODEL_DIR = nc.MODEL_DIR


def run_moe_miss_arms(loader, prefix, routed_ins, shared_ins, arm_specs, calib_split=35):
    """Run MoE for all 5 miss-handling arms in ONE disk-read pass over active experts!
    arm_specs modes:
      - 'exact': top-10 exact
      - 'drop2': drop #9-#10 (8/10)
      - 'drop3': drop #8-#10 (7/10)
      - 'psr_sub2': replace #9-#10 with #11-#12 (10/10 boundary substitution!)
      - 'mone_novice2': replace #9-#10 with 768-d mean output novice vector calibrated on t < calib_split!
    """
    gate_w = loader.read_f32(f"{prefix}.gate.weight")
    bias = loader.read_f32(f"{prefix}.router_biases")
    down_w = loader.read_f32(f"{prefix}.routed_expert_down_proj.weight")
    up_w = loader.read_f32(f"{prefix}.routed_expert_up_proj.weight")
    exp_norm = loader.read_f32(f"{prefix}.routed_expert_norm.weight")
    sw1 = loader.read_f32(f"{prefix}.shared_experts.w1.weight")
    sw2 = loader.read_f32(f"{prefix}.shared_experts.w2.weight")

    n_arms = len(arm_specs)
    T = routed_ins[0].shape[0]
    rows = np.arange(T)[:, None]

    zs = []
    arm_ids = []
    arm_ws = []
    arm_novice_slots = []  # for mone_novice2: list of (t, eid, weight) on t >= calib_split
    union_eids = set()

    for a, spec in enumerate(arm_specs):
        mode = spec["mode"]
        ri = routed_ins[a]
        sig_s = nc.sigmoid(ri @ gate_w.T)
        sel_s = sig_s + bias[None, :]
        tk12 = np.argpartition(-sel_s, 12, axis=-1)[:, :12]
        ord12 = np.argsort(-sel_s[rows, tk12], axis=-1)
        tk12 = tk12[rows, ord12]
        tw12 = sig_s[rows, tk12]

        nov_slots = []
        if mode == "exact":
            tk = tk12[:, :10]
            tw = tw12[:, :10]
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
        elif mode == "drop2":
            tk = tk12[:, :8]
            tw = tw12[:, :8]
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
        elif mode == "drop3":
            tk = tk12[:, :7]
            tw = tw12[:, :7]
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
        elif mode == "psr_sub2":
            # Keep #1-#8, swap #9-#10 -> #11-#12!
            tk = np.concatenate([tk12[:, :8], tk12[:, 10:12]], axis=-1)
            tw = np.concatenate([tw12[:, :8], tw12[:, 10:12]], axis=-1)
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
        elif mode == "mone_novice2":
            # Exact on t < calib_split (to calibrate novice vectors), novice on #9-#10 for t >= calib_split
            tk = tk12[:, :10].copy()
            tw = tw12[:, :10].copy()
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
            for t in range(calib_split, T):
                for r in (8, 9):
                    nov_slots.append((t, int(tk[t, r]), float(tw[t, r])))
                    tk[t, r] = -1  # mark as replaced by novice!

        zs.append(ri @ down_w.T)
        arm_ids.append(tk)
        arm_ws.append(tw)
        arm_novice_slots.append(nov_slots)
        union_eids.update(int(x) for x in np.unique(tk) if x >= 0)

    routed_accs = [np.zeros((T, 768), dtype=np.float32) for _ in range(n_arms)]
    # Collect calibrated novice mean output vectors from Arm 0 (exact) on t < calib_split!
    novice_means = {}  # eid -> (768,) mean output vector

    for eid in sorted(union_eids):
        users = []
        for a in range(n_arms):
            tok_idx, k_idx = np.nonzero(arm_ids[a] == eid)
            if tok_idx.size > 0:
                users.append((a, tok_idx, k_idx))
        if not users:
            continue

        w1, w2 = lme.read_mxfp4_pair(loader, prefix, eid, snap_half=False)
        for a, tok_idx, k_idx in users:
            h_e = nc.clamped_relu2(zs[a][tok_idx] @ w1.T) @ w2.T  # (n_tok, 768)
            routed_accs[a][tok_idx] += h_e * arm_ws[a][tok_idx, k_idx, None]
            # Calibrate novice mean vector from exact arm on first half (t < calib_split)
            if a == 0:
                cal_mask = tok_idx < calib_split
                if np.any(cal_mask):
                    novice_means[eid] = np.mean(h_e[cal_mask], axis=0)

    # Apply MoNE novice vectors on held-out t >= calib_split!
    for a, spec in enumerate(arm_specs):
        if spec["mode"] == "mone_novice2":
            for t, eid, w in arm_novice_slots[a]:
                if eid in novice_means:
                    routed_accs[a][t] += novice_means[eid] * w
                # If unseen in calib_split, falls back to 0 (same as drop)

    outs = []
    for a in range(n_arms):
        r_out = nc.rms_norm(routed_accs[a], exp_norm, 1e-5) @ up_w.T
        s_out = nc.clamped_relu2(shared_ins[a] @ sw1.T) @ sw2.T
        outs.append(r_out + s_out)
    return outs


def main():
    t0 = time.time()
    tok = nc.SimpleTekkenTokenizer(os.path.join(MODEL_DIR, "tekken.json"))
    prompt = (
        "Explain why hash tables have O(1) average lookup time, then show a short example.\n\n"
        "A hash table maps keys to buckets using a hash function. When collisions are rare, "
        "finding an item takes constant time:\n\n"
        "```python\n"
        "counts = {'apple': 3, 'banana': 5}\n"
        "print(counts.get('apple', 0))\n"
    )
    ids = np.array([1] + tok.encode_text(prompt), dtype=np.int64)
    T = len(ids)
    calib_split = 35  # calibrate MoNE novice vectors on t=0..34, evaluate ALL arms on held-out t=35..70!

    arm_specs = [
        {"name": "0. Exact 10/10 MXFP4", "mode": "exact"},
        {"name": "1. Always Drop #9-#10 (8/10)", "mode": "drop2"},
        {"name": "2. PSR Sub #9-#10 -> #11-#12 (10/10)", "mode": "psr_sub2"},
        {"name": "3. MoNE Novice Fallback #9-#10 (22MB)", "mode": "mone_novice2"},
        {"name": "4. Aggressive Drop #8-#10 (7/10)", "mode": "drop3"},
    ]
    n_arms = len(arm_specs)

    loader = nc.SafetensorsLoader(MODEL_DIR)
    try:
        embeds = loader.read_embed_rows("tok_embeddings.weight", ids)
        streams = [np.repeat(embeds[:, None, :], 3, axis=1) for _ in range(n_arms)]
        layer_indices = sorted({
            int(m.group(1))
            for k in loader.index
            for m in [re.match(r"^layers\.(\d+)\.", k)]
            if m
        })
        print(f"Running 5 miss-handling arms through {len(layer_indices)} blocks (T={T}, held-out eval t={calib_split}..{T-1})...", flush=True)

        for idx in layer_indices:
            p = f"layers.{idx}"
            has_attn = loader.has(f"{p}.attention.wq.weight")
            has_gdp = loader.has(f"{p}.attention.wo_gate.weight")
            has_moe = loader.has(f"{p}.gate.weight")
            has_dense = loader.has(f"{p}.ffn.ffn.w1.weight")

            if has_moe:
                sc_rl = loader.read_f32(f"{p}.shortcut_moe_reader.read_logit")
                sc_n = loader.read_f32(f"{p}.shortcut_moe_pre_norm.weight")
                routed_ins = [nc.wide_read(s, sc_rl, sc_n, 1e-5) for s in streams]

            if has_attn:
                r_l = loader.read_f32(f"{p}.attention_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.attention_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.attention_connection.writer.discount.retention_logit")
                anorm = loader.read_f32(f"{p}.attention_norm.weight")
                mix_ins = [nc.wide_read(s, r_l, anorm, 1e-5) for s in streams]
                mix_outs = lme.run_gdp_multi(loader, p, mix_ins) if has_gdp else lme.run_mqa_multi(loader, p, mix_ins)
                streams = [nc.wide_write(s, mo, w_l, ret_l, 0.1) for s, mo in zip(streams, mix_outs)]

            if has_dense:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                ffn_ins = [nc.wide_read(s, r_l, fnorm, 1e-5) for s in streams]
                ffn_outs = lme.run_dense_multi(loader, p, ffn_ins)
                streams = [nc.wide_write(s, fo, w_l, ret_l, 0.1) for s, fo in zip(streams, ffn_outs)]

            if has_moe:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                shared_ins = [nc.wide_read(s, r_l, fnorm, 1e-5) for s in streams]
                moe_outs = run_moe_miss_arms(loader, p, routed_ins, shared_ins, arm_specs, calib_split=calib_split)
                streams = [nc.wide_write(s, mo, w_l, ret_l, 0.1) for s, mo in zip(streams, moe_outs)]
                if idx in (12, 36, 66):
                    print(f"  ... reached L{idx:2d} ({time.time()-t0:.1f}s)", flush=True)

        ro_l = loader.read_f32("wide_residual_readout.read_logit")
        fn = loader.read_f32("norm.weight")
        h_finals = [nc.wide_read(s, ro_l, fn, 1e-5) for s in streams]
        lm_head = loader.read_f32("output.weight")
        all_logits = [h @ lm_head.T for h in h_finals]

        print("\n" + "=" * 110)
        print(f"END-TO-END MISS-HANDLING QUALITY COMPARISON (HELD-OUT POSITIONS t={calib_split}..{T-1}, ALL 28 MoE LAYERS)")
        print("=" * 110)
        for a in range(1, n_arms):
            lme.analyze_logits(
                all_logits[0][calib_split:],
                all_logits[a][calib_split:],
                tok,
                ids[calib_split:],
                arm_specs[a]["name"],
                min_p=0.005,
            )
        print(f"\nDone in {time.time()-t0:.1f}s!")
    finally:
        loader.close()


if __name__ == "__main__":
    main()
