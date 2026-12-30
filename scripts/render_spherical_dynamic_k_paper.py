#!/usr/bin/env python3
"""
Render arXiv-styled self-contained HTML & PDF for Paper #3:
  "Spherical Rate-Distortion Water-Filling, Anderson Localization IPR, and
   PI-Damped Barostat Control for Dynamic-k Mixture-of-Experts Inference"

Reads checked-in benchmark telemetry from results/spherical_dynamic_k_results.json,
generates 4 crisp inline vector SVG figures, writes paper/spherical_dynamic_k.html,
and renders paper/spherical_dynamic_k.pdf via headless Microsoft Edge (or Chrome).
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "spherical_dynamic_k_results.json"
OUT_HTML = ROOT / "paper" / "spherical_dynamic_k.html"
OUT_PDF = ROOT / "paper" / "spherical_dynamic_k.pdf"

d = json.load(open(RES_PATH, "r", encoding="utf-8"))
phys = d["moe_phys_layers"]
exp_rms = d["exp_norm_rms"]
code_norm = d["layer_probe_drop2_kl"]["code_norm"]
cjk_norm = d["layer_probe_drop2_kl"]["cjk_norm"]
emp_avg = [0.5 * (a + b) for a, b in zip(code_norm, cjk_norm)]

wf_fair = d["wf_ipr_fair"]
meth = d["methods_ab"]
par = d["pareto_ab"]
fw = d["frameworks_ab"]


def avg4(rows, field):
    return sum(rows[k][field] for k in ["Code", "Math", "Multilingual", "CJK"]) / 4.0


def spread4(rows):
    ks = [rows[k]["gc_k"] for k in ["Code", "Math", "Multilingual", "CJK"]]
    return max(ks) - min(ks)


# ---------------------------------------------------------------------------
# Figure 1: Inverted 28-Layer Empirical KL Sensitivity vs exp_norm RMS Gain
# ---------------------------------------------------------------------------
def svg_layer_sensitivity():
    W, H = 700, 215
    ml, mr, mt, mb = 48, 52, 26, 36
    pw, ph = W - ml - mr, H - mt - mb
    sx = lambda i: ml + (i / 27.0) * pw
    sy_w = lambda v: mt + ph - ((v - 0.60) / 0.95) * ph
    sy_e = lambda v: mt + ph - ((v - 1.0) / 13.5) * ph

    p = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    p.append(f'<text x="{ml+pw/2:.1f}" y="15" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#111">Figure 1: Inverted 28-Layer Tail-Drop KL Sensitivity vs. routed_expert_norm Gain (Pure 4-Bit Exact Probe)</text>')

    # Shaded Regime I valley vs Regime II jump
    x_v0, x_v1 = sx(5), sx(17)
    x_r2 = sx(18)
    p.append(f'<rect x="{x_v0:.1f}" y="{mt}" width="{x_v1-x_v0:.1f}" height="{ph}" fill="#e8f5e9" opacity="0.55"/>')
    p.append(f'<rect x="{x_r2:.1f}" y="{mt}" width="{ml+pw-x_r2:.1f}" height="{ph}" fill="#ffebee" opacity="0.50"/>')
    p.append(f'<text x="{(x_v0+x_v1)/2:.1f}" y="{mt+12}" text-anchor="middle" font-size="7.6" fill="#1b5e20" font-style="italic">Regime I Valley (L16–L43)</text>')
    p.append(f'<text x="{(x_r2+ml+pw)/2-8:.1f}" y="{mt+12}" text-anchor="middle" font-size="7.6" fill="#b71c1c" font-style="italic">Regime II (L45–L66)</text>')

    for wv in [0.7, 0.9, 1.1, 1.3, 1.5]:
        y = sy_w(wv)
        p.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#ddd" stroke-dasharray="2,2"/>')
        p.append(f'<text x="{ml-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.0" fill="#1565c0">{wv:.1f}×</text>')
    for ev in [2, 5, 8, 11, 14]:
        y = sy_e(ev)
        p.append(f'<text x="{ml+pw+6}" y="{y+3:.1f}" text-anchor="start" font-size="8.0" fill="#c62828">{ev}×</text>')
    for i in range(0, 28, 3):
        x = sx(i)
        p.append(f'<text x="{x:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.8" fill="#444">L{phys[i]}</text>')
    p.append(f'<text x="{sx(27):.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.8" fill="#444">L66</text>')

    # Mean 1.0x reference line
    y1 = sy_w(1.0)
    p.append(f'<line x1="{ml}" y1="{y1:.1f}" x2="{ml+pw}" y2="{y1:.1f}" stroke="#888" stroke-width="0.8" stroke-dasharray="3,2"/>')
    p.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')

    # exp_norm bars/area line (right axis, red dashed)
    pts_e = [(sx(i), sy_e(v)) for i, v in enumerate(exp_rms)]
    path_e = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_e))
    p.append(f'<path d="{path_e}" fill="none" stroke="#c62828" stroke-width="1.6" stroke-dasharray="4,2"/>')
    for x, y in pts_e:
        p.append(f'<rect x="{x-1.8:.1f}" y="{y-1.8:.1f}" width="3.6" height="3.6" fill="#c62828"/>')

    # CJK empirical sensitivity (solid blue)
    pts_cjk = [(sx(i), sy_w(v)) for i, v in enumerate(cjk_norm)]
    path_cjk = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_cjk))
    p.append(f'<path d="{path_cjk}" fill="none" stroke="#1565c0" stroke-width="1.9"/>')
    for x, y in pts_cjk:
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="#1565c0"/>')

    # Code empirical sensitivity (solid teal)
    pts_code = [(sx(i), sy_w(v)) for i, v in enumerate(code_norm)]
    path_code = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_code))
    p.append(f'<path d="{path_code}" fill="none" stroke="#00838f" stroke-width="1.3" opacity="0.85"/>')

    # Callout annotations on L16 valley, L45 phase jump, and L66 peak (non-overlapping)
    p.append(f'<text x="{sx(5):.1f}" y="{sy_w(0.7462)+12:.1f}" text-anchor="middle" font-size="7.3" font-weight="bold" fill="#1b5e20">L16: 0.75×</text>')
    p.append(f'<text x="{sx(18)-5:.1f}" y="{sy_w(1.3157)+2:.1f}" text-anchor="end" font-size="7.3" font-weight="bold" fill="#1565c0">L45 jump: 1.32×</text>')
    p.append(f'<text x="{sx(27)-6:.1f}" y="{sy_w(1.4352)+14:.1f}" text-anchor="end" font-size="7.3" font-weight="bold" fill="#1565c0">L66 peak: 1.44×</text>')

    # Legend
    lx, ly = ml + 8, mt + 17
    p.append(f'<rect x="{lx}" y="{ly}" width="175" height="42" fill="#fff" fill-opacity="0.93" stroke="#bbb" stroke-width="0.6"/>')
    p.append(f'<line x1="{lx+5}" y1="{ly+10}" x2="{lx+20}" y2="{ly+10}" stroke="#1565c0" stroke-width="1.9"/><circle cx="{lx+12.5}" cy="{ly+10}" r="2.1" fill="#1565c0"/><text x="{lx+24}" y="{ly+13}" font-size="7.8" fill="#111">CJK Drop-2 KL Sensitivity (left)</text>')
    p.append(f'<line x1="{lx+5}" y1="{ly+22}" x2="{lx+20}" y2="{ly+22}" stroke="#00838f" stroke-width="1.3"/><text x="{lx+24}" y="{ly+25}" font-size="7.8" fill="#111">Code Drop-2 KL Sensitivity (left)</text>')
    p.append(f'<line x1="{lx+5}" y1="{ly+34}" x2="{lx+20}" y2="{ly+34}" stroke="#c62828" stroke-width="1.6" stroke-dasharray="4,2"/><text x="{lx+24}" y="{ly+37}" font-size="7.8" fill="#111">exp_norm RMS Gain (right)</text>')

    p.append(f'<text x="{ml+pw/2:.1f}" y="{H-6}" text-anchor="middle" font-size="8.6" fill="#222">MoE Layer Depth (Physical Layer Index, 28 Routed MoE Layers)</text>')
    p.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="8.4" fill="#1565c0" transform="rotate(-90 12 {mt+ph/2:.1f})">Normalized ΔKL Sensitivity</text>')
    p.append(f'<text x="{W-11}" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="8.4" fill="#c62828" transform="rotate(90 {W-11} {mt+ph/2:.1f})">exp_norm RMS Gain</text>')
    p.append("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# Figure 2: 4-Domain Speed vs Fidelity Pareto Frontier (EvalTPS vs Mean KL)
# ---------------------------------------------------------------------------
def svg_pareto():
    W, H = 345, 205
    ml, mr, mt, mb = 46, 14, 22, 32
    pw, ph = W - ml - mr, H - mt - mb
    # x: EvalTPS 28..45, y: KL 0.000..0.022 (lower is better -> inverted or standard with lower=better)
    sx = lambda t: ml + ((t - 28.0) / 17.0) * pw
    sy = lambda k: mt + ph - (min(k, 0.022) / 0.022) * ph

    p = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    p.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#111">(a) 4-Domain Speed–Fidelity Pareto Frontier</text>')

    for kv in [0.000, 0.005, 0.010, 0.015, 0.020]:
        y = sy(kv)
        p.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e3e3e3" stroke-dasharray="2,2"/>')
        p.append(f'<text x="{ml-5}" y="{y+3:.1f}" text-anchor="end" font-size="7.8" fill="#444">{kv:.3f}</text>')
    for tv in [30, 34, 38, 42]:
        x = sx(tv)
        p.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#e3e3e3" stroke-dasharray="2,2"/>')
        p.append(f'<text x="{x:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.8" fill="#444">{tv}</text>')
    p.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')

    # Pareto curve connecting optimal points
    pareto_pts = [
        (avg4(par["E. Pure-4b Unweighted RS-LRFU (vs HYPREX)"], "tps"), avg4(par["E. Pure-4b Unweighted RS-LRFU (vs HYPREX)"], "kl")),
        (avg4(meth["2. New Default (Clamped PSR + PI)"], "tps"), avg4(meth["2. New Default (Clamped PSR + PI)"], "kl")),
        (avg4(wf_fair["B. Pure WF + Barostat (c=0.00, l0=.015, k*=8.8)"], "tps"), avg4(wf_fair["B. Pure WF + Barostat (c=0.00, l0=.015, k*=8.8)"], "kl")),
        (avg4(fw["8. Hybrid WF+IPR+Barostat (k*=8.5, emp w_L)"], "tps"), avg4(fw["8. Hybrid WF+IPR+Barostat (k*=8.5, emp w_L)"], "kl")),
        (avg4(fw["5. Method 1+2: Waterfill (exp_norm^0.35, l=.055)"], "tps"), avg4(fw["5. Method 1+2: Waterfill (exp_norm^0.35, l=.055)"], "kl")),
    ]
    ppath = " ".join(f"{'M' if i==0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pareto_pts))
    p.append(f'<path d="{ppath}" fill="none" stroke="#1565c0" stroke-width="1.4" stroke-dasharray="3,2" opacity="0.75"/>')

    # Points: (label, tps, kl, color, shape, dx, dy, anchor) — cleanly separated, zero overlap!
    pts = [
        ("Pure-4b RS-LRFU", 29.8, 0.0026, "#2e7d32", "c", 5, -6, "start"),
        ("HYPREX 4b Pin-3", 30.2, 0.0024, "#757575", "x", 6, 9, "start"),
        ("HYPREX 2D8 Pin-3", 37.0, 0.0090, "#757575", "x", -6, 14, "end"),
        ("Fixed k=10 (PI)", 37.8, 0.0093, "#5c6bc0", "c", -6, -8, "end"),
        ("GC Alpha (k=9.23)", 38.7, 0.0099, "#ef6c00", "s", 0, -10, "middle"),
        ("Static k=9", 39.5, 0.0141, "#c62828", "t", -6, -3, "end"),
        ("S^767 WF + Barostat", 40.1, 0.0095, "#0d47a1", "star", 4, 13, "middle"),
        ("WF+IPR Baro (k=8.16)", 41.3, 0.0131, "#00838f", "c", -5, -5, "end"),
        ("WF (k=6.94)", 42.6, 0.0186, "#00838f", "c", -4, -6, "end"),
    ]
    for lbl, tv, kv, col, sh, dx, dy, anc in pts:
        x, y = sx(tv), sy(kv)
        if sh == "star":
            p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        elif sh == "t":
            p.append(f'<polygon points="{x:.1f},{y-4:.1f} {x-3.8:.1f},{y+3.2:.1f} {x+3.8:.1f},{y+3.2:.1f}" fill="{col}"/>')
        elif sh == "s":
            p.append(f'<rect x="{x-2.8:.1f}" y="{y-2.8:.1f}" width="5.6" height="5.6" fill="{col}"/>')
        elif sh == "x":
            p.append(f'<path d="M{x-3:.1f},{y-3:.1f} L{x+3:.1f},{y+3:.1f} M{x+3:.1f},{y-3:.1f} L{x-3:.1f},{y+3:.1f}" stroke="{col}" stroke-width="1.6"/>')
        else:
            p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{col}"/>')
        fw_w = "bold" if sh == "star" else "normal"
        p.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="{anc}" font-size="7.1" font-weight="{fw_w}" fill="{col}">{lbl}</text>')

    p.append(f'<text x="{ml+pw-4:.1f}" y="{mt+ph-6:.1f}" text-anchor="end" font-size="7.4" fill="#1b5e20" font-style="italic">Lower KL &amp; Higher TPS = Better ↘</text>')
    p.append(f'<text x="{ml+pw/2:.1f}" y="{H-6}" text-anchor="middle" font-size="8.4" fill="#222">4-Domain Mean Verify Speed (EvalTPS, tok/s)</text>')
    p.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="8.4" fill="#222" transform="rotate(-90 12 {mt+ph/2:.1f})">4-Domain Mean KL (nats)</text>')
    p.append("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# Figure 3: CJK KL Breakdown + Cross-Domain Barostat Spread
# ---------------------------------------------------------------------------
def svg_cjk_barostat():
    W, H = 345, 205
    ml, mr, mt, mb = 44, 12, 22, 46
    pw, ph = W - ml - mr, H - mt - mb
    bars = [
        ("Static\nk=9", 0.0196, "#c62828"),
        ("Pure IPR\n(k=8.79)", 0.0120, "#fb8c00"),
        ("GC Alpha\n(k=9.15)", 0.0113, "#8e24aa"),
        ("Fixed\nk=10", 0.0108, "#5c6bc0"),
        ("WF+IPR\nc=0.85", 0.0109, "#00838f"),
        ("S^767 WF\n(k=8.78)", 0.0094, "#0d47a1"),
    ]
    sy = lambda v: mt + ph - (v / 0.022) * ph
    bw = pw / len(bars)

    p = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    p.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#111">(b) CJK Domain KL Divergence (Lower = Better)</text>')
    for kv in [0.000, 0.005, 0.010, 0.015, 0.020]:
        y = sy(kv)
        p.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e3e3e3" stroke-dasharray="2,2"/>')
        p.append(f'<text x="{ml-5}" y="{y+3:.1f}" text-anchor="end" font-size="7.8" fill="#444">{kv:.3f}</text>')
    p.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')

    for i, (lbl, val, col) in enumerate(bars):
        cx = ml + (i + 0.5) * bw
        w = bw * 0.58
        y = sy(val)
        p.append(f'<rect x="{cx-w/2:.1f}" y="{y:.1f}" width="{w:.1f}" height="{mt+ph-y:.1f}" fill="{col}" opacity="0.88"/>')
        p.append(f'<text x="{cx:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="7.5" font-weight="bold" fill="{col}">{val:.4f}</text>')
        for li, part in enumerate(lbl.split("\n")):
            p.append(f'<text x="{cx:.1f}" y="{mt+ph+12+li*10}" text-anchor="middle" font-size="7.3" fill="#222">{part}</text>')

    # Reduction callout
    p.append(f'<text x="{ml+pw-4:.1f}" y="{mt+14:.1f}" text-anchor="end" font-size="7.6" font-weight="bold" fill="#0d47a1">−52% vs Static k=9 | −22% vs Pure IPR</text>')
    p.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="8.4" fill="#222" transform="rotate(-90 12 {mt+ph/2:.1f})">CJK Mean KL (nats)</text>')
    p.append("</svg>")
    return "\n".join(p)


# ---------------------------------------------------------------------------
# Figure 4: Emergent 28-Layer Per-Layer Dynamic-k Allocation Profile
# ---------------------------------------------------------------------------
def svg_per_layer_k():
    W, H = 700, 170
    ml, mr, mt, mb = 46, 18, 22, 30
    pw, ph = W - ml - mr, H - mt - mb
    sx = lambda i: ml + (i / 27.0) * pw
    sy = lambda k: mt + ph - ((k - 3.5) / 7.0) * ph

    wf_b = wf_fair["B. Pure WF + Barostat (c=0.00, l0=.015, k*=8.8)"]
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    p.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="10.0" font-weight="bold" fill="#111">Figure 3: Emergent Per-Layer Active Expert Allocation k<tspan dy="2" font-size="7.2">L</tspan><tspan dy="-2"> Under S</tspan><tspan dy="-3" font-size="7.2">767</tspan><tspan dy="3"> Spherical Water-Filling + Barostat (k* = 8.8)</tspan></text>')

    for kv in [4, 5, 6, 7, 8, 9, 10]:
        y = sy(kv)
        p.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e3e3e3" stroke-dasharray="2,2"/>')
        p.append(f'<text x="{ml-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.0" fill="#444">{kv}</text>')
    for i in range(0, 28, 3):
        p.append(f'<text x="{sx(i):.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.8" fill="#444">L{phys[i]}</text>')
    p.append(f'<text x="{sx(27):.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.8" fill="#444">L66</text>')

    # Barostat target k*=8.8 dashed line
    yt = sy(8.8)
    p.append(f'<line x1="{ml}" y1="{yt:.1f}" x2="{ml+pw}" y2="{yt:.1f}" stroke="#444" stroke-width="0.9" stroke-dasharray="4,3"/>')
    p.append(f'<text x="{ml+pw-4:.1f}" y="{yt-4:.1f}" text-anchor="end" font-size="7.4" fill="#333">Barostat target k* = 8.8</text>')
    p.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')

    dom_styles = [
        ("Code (k=8.80)", "Code", "#1565c0", ""),
        ("Math (k=8.81)", "Math", "#2e7d32", "4,2"),
        ("Multilingual (k=8.76)", "Multilingual", "#ef6c00", "2,2"),
        ("CJK (k=8.78)", "CJK", "#c62828", ""),
    ]
    for lbl, dk, col, dash in dom_styles:
        vals = wf_b[dk]["per_layer_k"]
        pts = [(sx(i), sy(v)) for i, v in enumerate(vals)]
        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        sw = "1.8" if dk in ("Code", "CJK") else "1.3"
        da = f'stroke-dasharray="{dash}"' if dash else ""
        p.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="{sw}" {da} opacity="0.9"/>')
        if dk == "CJK":
            for x, y in pts:
                p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.0" fill="{col}"/>')

    # Annotations (cleanly placed away from data curves)
    p.append(f'<text x="{sx(2):.1f}" y="{sy(9.35):.1f}" text-anchor="middle" font-size="7.1" fill="#222">Early flat layers: 10.0</text>')
    p.append(f'<text x="{sx(7)+6:.1f}" y="{sy(4.3)+2:.1f}" text-anchor="start" font-size="7.2" font-weight="bold" fill="#c62828">L21: 4.3–4.7</text>')
    p.append(f'<text x="{sx(21.5):.1f}" y="{sy(7.9):.1f}" text-anchor="middle" font-size="7.1" font-weight="bold" fill="#1565c0">L45–L66 protected: 9.7–10.0</text>')

    lx, ly = ml + pw - 140, mt + ph - 52
    p.append(f'<rect x="{lx}" y="{ly}" width="134" height="46" fill="#fff" fill-opacity="0.93" stroke="#bbb" stroke-width="0.6"/>')
    for idx, (lbl, dk, col, dash) in enumerate(dom_styles):
        yy = ly + 9 + idx * 10
        da = f'stroke-dasharray="{dash}"' if dash else ""
        p.append(f'<line x1="{lx+5}" y1="{yy}" x2="{lx+20}" y2="{yy}" stroke="{col}" stroke-width="1.6" {da}/>')
        p.append(f'<text x="{lx+24}" y="{yy+3}" font-size="7.5" fill="#111">{lbl}</text>')

    p.append(f'<text x="{ml+pw/2:.1f}" y="{H-5}" text-anchor="middle" font-size="8.4" fill="#222">MoE Layer Depth (Physical Layer Index)</text>')
    p.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="8.4" fill="#222" transform="rotate(-90 12 {mt+ph/2:.1f})">Mean Active Experts k_L</text>')
    p.append("</svg>")
    return "\n".join(p)


HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Spherical Rate-Distortion Water-Filling, Anderson Localization IPR, and PI-Damped Barostat Control for Dynamic-k MoE Inference</title>
<style>
  @page {{
    size: A4;
    margin: 10.5mm 13.5mm 11mm 13.5mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Computer Modern Serif", "Cambria", "Georgia", serif;
      font-size: 8.5pt;
      color: #444;
    }}
  }}
  body {{
    font-family: "Computer Modern Serif", "Cambria", "Georgia", "Times New Roman", serif;
    font-size: 8.45pt;
    line-height: 1.25;
    color: #111;
    max-width: 750px;
    margin: 0 auto;
    padding: 0;
  }}
  h1.title {{
    font-size: 13.6pt;
    text-align: center;
    line-height: 1.22;
    margin: 0 0 4px 0;
    font-weight: 700;
  }}
  .author {{
    text-align: center;
    font-size: 8.9pt;
    margin-bottom: 7px;
    color: #222;
  }}
  .author .sub {{ font-size: 8.0pt; color: #555; font-family: "Consolas", monospace; }}
  .abstract {{
    margin: 0 16px 8px 16px;
    font-size: 8.2pt;
    line-height: 1.29;
    text-align: justify;
  }}
  .abstract-title {{
    text-align: center;
    font-weight: 700;
    font-size: 8.8pt;
    margin-bottom: 2px;
  }}
  h2 {{
    font-size: 10.3pt;
    margin: 8px 0 3px 0;
    border-bottom: 0.5pt solid #ccc;
    padding-bottom: 1px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.2pt;
    margin: 5px 0 2px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.5px 0; text-align: justify; }}
  ul, ol {{ margin: 1.5px 0 4.5px 0; padding-left: 17px; }}
  li {{ margin-bottom: 2px; text-align: justify; }}
  .eq {{
    text-align: center;
    margin: 4px 0 5px 0;
    font-size: 9.1pt;
    font-style: italic;
  }}
  .prop {{
    background: #f7f9fc;
    border-left: 2.5pt solid #1565c0;
    padding: 4px 8px;
    margin: 5px 0;
    font-size: 8.4pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 5px 0;
    font-size: 7.45pt;
  }}
  th, td {{
    padding: 1.8px 3.5px;
    border-bottom: 0.4pt solid #ddd;
  }}
  th {{
    border-top: 1.0pt solid #222;
    border-bottom: 0.8pt solid #222;
    text-align: right;
    background: #fafafa;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{ text-align: right; }}
  tr.hl {{ background: #e8f0fe; font-weight: bold; }}
  tr.sep td {{ border-top: 0.8pt solid #888; }}
  .fig-row {{
    display: flex;
    gap: 8px;
    margin: 5px 0;
    page-break-inside: avoid;
  }}
  .fig-box {{
    margin: 5px 0;
    page-break-inside: avoid;
  }}
  .cap {{
    font-size: 7.7pt;
    color: #333;
    margin-top: 2px;
    text-align: justify;
  }}
  code {{
    font-family: "Consolas", monospace;
    font-size: 8.0pt;
    background: #f3f4f6;
    padding: 0 2px;
    border-radius: 2px;
  }}
  .cols {{
    column-count: 2;
    column-gap: 14px;
  }}
</style>
</head>
<body>

<h1 class="title">Spherical Rate-Distortion Water-Filling, Anderson Localization IPR, and PI-Damped Barostat Control for Dynamic-<i>k</i> Mixture-of-Experts Inference</h1>
<div class="author">
  <b>Joey Benelli</b><br/>
  <span class="sub">Independent Researcher · https://github.com/joybnuuy/nemochonk-sweetspot · December 2026</span>
</div>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  Offloaded Mixture-of-Experts (MoE) inference on consumer GPUs suffers from two coupled inefficiencies: (1) <i>canonical fixed-k over-fetching</i>, where pretrained routers force every token to execute all <i>k</i><sub>max</sub> experts (e.g., <i>k</i> = 10) even when 4–6 localized experts already carry the signal, and (2) <i>Kramers-escape repetition collapse</i>, where undamped cache-aware expert substitution (PSR) latches onto VRAM-resident experts over long contexts (up to 1M tokens) and traps generation in infinite cycles. Extending our prior Fermi–Dirac occupancy calibration work, we study dynamic-<i>k</i> expert allocation and closed-loop cache stabilization on Mistral 5 Nano (<code>NemoChonk-Nano-95B-A7B-Preview</code>, <i>L</i> = 28 MoE layers, <i>N</i> = 512, <i>k</i><sub>max</sub> = 10) across 100+ live RTX 5060 Ti 16 GB runs spanning Code, Math, 8-language Multilingual, and CJK corpora.
  First, condensed-matter weight spectroscopy and a 28-layer single-layer drop-2 KL probe reveal that NemoChonk's 768-dim latent bottleneck forms an isotropic Marchenko–Pastur <i>O</i>(768) spherical frame whose <code>routed_expert_norm</code> gain jumps 2.5× at layer L45 (1.88× → 12.33× → 13.58×), <b>inverting</b> textbook descending layer sensitivity: deep layers L45 (1.32×) and L66 (1.44×) are nearly 2× more sensitive to tail pruning than the Regime I valley (L16 = 0.75×). Second, exploiting post-norm spherical geometry on <i>S</i><sup>767</sup>, we unify Rate-Distortion squared-variance water-filling and Anderson Localization Inverse Participation Ratio (<i>k</i><sub>IPR</sub> = 1 / &Sigma;<i>p<sub>i</sub></i><sup>2</sup>) into a single zero-transcendental criterion—drop expert <i>i</i> iff <i>w<sub>L</sub> p<sub>i</sub></i><sup>2</sup> <i>k</i><sub>IPR</sub>(<i>x</i>) &lt; &lambda;<sub><i>t</i></sub> (~2 ns/layer)—coupled to a <b>PI-Frozen Online Dual-Ascent Barostat</b> that locks &lang;<i>k</i>&rang; = 8.8 across all four domains within a 0.05 spread while pausing whenever a per-layer 512-bit Jaccard Proportional–Integral (PI) dampener detects nascent repetition. Evaluated head-to-head against Fixed <i>k</i>=10, Static <i>k</i>=9, Grand Canonical &alpha;-statistics, Pure IPR, and OXIL/HYPREX early-layer pinning, Spherical Water-Filling + Barostat matches Fixed <i>k</i>=10 fidelity (<b>KL = 0.0095</b>, <b>CJK = 0.0094</b>, <b>Top-1 = 96.62%</b>, <b>Top-5 = 100.0%</b>) while accelerating decode from <b>37.8 → 40.1 tok/s</b> and cutting KL by <b>&minus;32.6%</b> overall (<b>&minus;52% on CJK</b>) versus Static <i>k</i>=9.
</div>

<h2>1. Introduction: From Canonical Prefetching to Grand Canonical Dynamic-<i>k</i></h2>
<p>In our earlier work on <i>Fermi–Dirac Occupancy Calibration</i> (Paper I) and <i>Dynamic On-GPU Eviction Requantization</i> (Paper II), we showed that Top-<i>K</i> MoE routing obeys Pauli exclusion and that async warp-register <code>2D-Abs8</code> eviction quantization enables 95.2B-parameter streaming inside 16 GB VRAM. However, two fundamental limits remained in the <i>routing</i> layer itself:</p>
<ol>
  <li><b>Canonical Fixed-<i>k</i> Tax:</b> Executing all <i>k</i><sub>max</sub> = 10 experts on every token wastes NVMe/OCuLink bandwidth and evicts hot VRAM residents to fetch low-weight "padding" experts. Conversely, crude static truncation (e.g., <code>moe_active_k = 9</code>) degrades KL divergence by +52% overall (0.0093 → 0.0141) and +81% on CJK (0.0108 → 0.0196).</li>
  <li><b>Closed-Loop Repetition Latching:</b> Cache-biased routing (Predictive Speculative Routing, PSR, or "expert nudging") boosts VRAM hit rate on short benchmarks (&le;64K), yet gating substitution on Multi-Token Prediction (MTP) confidence creates a positive feedback loop (gain <i>G</i>(<i>q</i>) &ge; 1): repetitive text drives MTP certainty to 1.0, which maximizes substitution toward the exact VRAM-resident experts that produced the repetition, latching into 16,384-token infinite loops in real 90K-context agentic sessions (<code>PSR-Sub</code> spiking 3× from 22% → 63.4%).</li>
</ol>
<p>We resolve both challenges through a unified statistical-mechanics framework: (i) <b>Spherical Rate-Distortion Water-Filling</b> fused with <b>Anderson Localization IPR</b> on NemoChonk's <i>S</i><sup>767</sup> bottleneck, (ii) a zero-calibration weight-derived sensitivity profile <i>w<sub>L</sub></i> &prop; <code>exp_norm</code><sub><i>L</i></sub><sup>0.35</sup>, (iii) an <b>Online Dual-Ascent Barostat</b> that holds macroscopic &lang;<i>k</i>&rang; = <i>k</i><sup>*</sup> across domains, and (iv) a <b>Per-Layer Jaccard PI Dampener</b> + <code>LoopGuard</code> watchdog that guarantees <i>G</i>(<i>q</i>) &lt; 1 everywhere and freezes barostat tightening during loop escape.</p>

<h2>2. Weight Spectroscopy &amp; Inverted 28-Layer Sensitivity on <i>S</i><sup>767</sup></h2>
<p>Probing <code>trunk_mxfp8.bin</code> across all 28 MoE layers (<code>scripts/probe_physics_768.py</code>) reveals why naive dynamic-<i>k</i> heuristics fail on Shortcut LatentMoE architectures:</p>
<ul>
  <li><b>Isotropic Marchenko–Pastur <i>O</i>(768) Frame:</b> Both <code>down_proj</code> (768&times;3072) and <code>up_proj</code> (3072&times;768) exhibit flat singular-value bulk ratios <i>s</i><sub>max</sub>/<i>s</i><sub>min</sub> &approx; 3.4–4.0&times; (matching the theoretical Marchenko–Pastur ratio (1+&radic;0.25)/(1&minus;&radic;0.25) = 3.0&times;), effective rank 750–756/768 at 99% energy, 1–3% channel-gain CV, and Tr(<i>W</i><sub>down</sub><i>W</i><sub>up</sub>) &approx; 0. Routed experts are therefore nearly orthogonal, making dropped-expert error behave as an <i>L</i><sub>2</sub> <i>variance sum</i> rather than an <i>L</i><sub>1</sub> sum.</li>
  <li><b>3-Band HyperConnection Track Inversion &amp; 7.3&times; Gain Jump at L45:</b> In Regime I (L5–L41), routed experts read Band 0, the shared expert reads Band 1, Band 2 acts as an express memory bus, and <code>routed_expert_norm</code> (<code>exp_norm</code>) rises gently (1.88&times; → 4.16&times;). At <b>L45 (<code>moe[18]</code>)</b>, both branches snap 100% onto Band 2 and <code>exp_norm</code> jumps 2.5&times; (4.97&times; → 12.33&times;), peaking at <b>13.58&times;</b> in L66 (<code>moe[27]</code>).</li>
</ul>

<div class="fig-box">
  {svg_layer_sensitivity()}
  <div class="cap"><b>Empirical Verification (<code>--probe-layer-kl</code>, Pure 4-bit exact, 1 prefill + 28 checkpointed rewinds):</b> Dropping the 2 lowest-weight experts in one layer at a time proves NemoChonk's sensitivity is <i>inverted</i> relative to textbook descending schedules (ReMoE/AdaMoE). On CJK, sensitivity troughs in the Regime I valley (<code>moe[5]</code>/L16 = 0.746&times;, <code>moe[9]</code>/L25 = 0.821&times;) and peaks sharply at the L45 phase jump (<code>moe[18]</code> = 1.316&times;) and final layer L66 (<code>moe[27]</code> = 1.435&times;, 1.92&times; L16).</div>
</div>

<h2>3. Mathematical Formulation: Unifying Water-Filling, IPR, Barostat &amp; PI Damping</h2>

<div class="prop">
  <b>Proposition 1 (Spherical Angular Variance on <i>S</i><sup>767</sup>).</b> Let routed experts <i>E<sub>L,i</sub></i>(<i>x</i>) be approximately orthogonal with mean norm &eta;&#772;<sub><i>L</i></sub>, normalized onto the hypersphere <i>S</i><sup>767</sup> by <code>routed_expert_norm</code> before <code>up_proj</code>. Then &Vert;&Sigma;<sub><i>j</i>=1</sub><sup><i>k</i><sub>max</sub></sup> <i>p<sub>j</sub> E<sub>L,j</sub></i>(<i>x</i>)&Vert;<sub>2</sub><sup>2</sup> &approx; &eta;&#772;<sub><i>L</i></sub><sup>2</sup> &Sigma;<sub><i>j</i></sub> <i>p<sub>j</sub></i><sup>2</sup> = &eta;&#772;<sub><i>L</i></sub><sup>2</sup> / <i>k</i><sub>IPR</sub>(<i>x</i>), where <i>k</i><sub>IPR</sub>(<i>x</i>) = 1 / &Sigma;<sub><i>j</i>=1</sub><sup><i>k</i><sub>max</sub></sup> <i>p<sub>j</sub></i><sup>2</sup> is the Anderson Localization Inverse Participation Ratio (R&eacute;nyi-2 perplexity). Consequently, the squared angular drift on <i>S</i><sup>767</sup> caused by dropping expert <i>i</i> is:
  <div class="eq">&Delta;&theta;<sub><i>L</i></sub><sup>2</sup>(<i>i</i>) &approx; <i>p<sub>i</sub></i><sup>2</sup> / &Sigma;<sub><i>j</i>=1</sub><sup>10</sup> <i>p<sub>j</sub></i><sup>2</sup> = <i>p<sub>i</sub></i><sup>2</sup> &middot; <i>k</i><sub>IPR</sub>(<i>x</i>).</div>
</div>

<h3>3.1 Unified Spherical Water-Filling Criterion</h3>
<p>Weighting angular variance by each layer's sensitivity <i>w<sub>L</sub></i> &prop; (<code>exp_norm_rms</code><sub><i>L</i></sub> / median)<sup>0.35</sup> (zero offline calibration, computed in &lt;0.1 ms at model load) yields the KKT optimal drop rule under global budget &lambda;<sub><i>t</i></sub>:</p>
<div class="eq">Drop expert <i>i</i> at layer <i>L</i> &nbsp;&Longleftrightarrow;&nbsp; <i>w<sub>L</sub></i> &middot; <i>p<sub>i</sub></i><sup>2</sup> &middot; <i>k</i><sub>IPR</sub>(<i>x</i>) &lt; &lambda;<sub><i>t</i></sub> &nbsp;&nbsp;(keeping at least <i>k</i><sub>min</sub> = 4).</div>
<p>Unlike Grand Canonical &alpha;-statistics (<i>n<sub>i</sub></i> = <i>s<sub>i</sub></i><sup>&beta;</sup> / (<i>s</i><sub>0</sub><sup>&beta;</sup> + &alpha;<i>s<sub>i</sub></i><sup>&beta;</sup>)), which requires per-expert <code>powf</code> calls and suffers "double-pruning" cliffs when bosonic sharpening (&alpha; &lt; 0) stacks with a ratio floor, the spherical criterion requires only 10 FMAs (~2 ns/layer) and naturally protects flat/hard tokens: when <i>p<sub>i</sub></i> = 0.1 for all 10 experts, <i>p<sub>i</sub></i><sup>2</sup> <i>k</i><sub>IPR</sub> = 0.10 &gg; &lambda;<sub><i>t</i></sub> &approx; 0.015 (a 6.7&times; safety margin keeping all 10 experts automatically). Surviving weights apply soft renormalization <i>s</i> = 3.16 / (&Sigma;<sub>all</sub> &middot; (<i>S</i><sub>kept</sub>/<i>S</i><sub>all</sub>)<sup>0.5</sup>), and dropped experts (<i>w</i> = 0) skip <b>both</b> NVMe/RAM fetches and GPU launches.</p>

<h3>3.2 Online Dual-Ascent Barostat Coupled to Jaccard PI Dampener</h3>
<p>Because Code, Math, Multilingual, and CJK exhibit different baseline routing entropies, a fixed threshold drifts across domains. Following molecular-dynamics barostats, we update log &lambda;<sub><i>t</i></sub> once per 28-layer token:</p>
<div class="eq">log &lambda;<sub><i>t</i>+1</sub> = clip( log &lambda;<sub><i>t</i></sub> + &eta;(<i>k<sub>t</sub></i> &minus; <i>k</i><sup>*</sup>), &minus;7.0, 0.5 ) &nbsp;&nbsp;(&eta; = 0.04, &lambda;<sub>0</sub> = 0.015, <i>k</i><sup>*</sup> = 8.8).</div>
<p>To prevent Kramers-escape repetition latching—where cache-affinity loop gain <i>G</i>(<i>q</i>) = &rho; + &gamma;&alpha;<i>f'</i>(<i>q</i>) crosses 1—each MoE layer maintains a 512-bit POPCNT <b>Jaccard EMA</b> <i>J<sub>t</sub></i> between consecutive true Top-10 sets and a leaky <b>Substitution Debt</b> <i>D<sub>t</sub></i> = 0.94<i>D</i><sub><i>t</i>&minus;1</sub> + &Delta;<i>m<sub>t</sub></i>, gating PSR substitution by &alpha;<sub><i>t</i></sub> = exp(&minus;6(<i>J<sub>t</sub></i> &minus; 0.35)<sub>+</sub> &minus; 2.5<i>D<sub>t</sub></i>) with three guardrails: (A) Drop-only below &alpha; = 0.35, (B) 16-step per-expert refractory ban after 6 substitute uses in 32 steps, and (C) Exact-fetch (<i>k</i>=10) escape below &alpha; = 0.15. <b>Mandatory Barostat Guardrail:</b> log &lambda;<sub><i>t</i></sub> updates <b>freeze</b> whenever mean &alpha;<sub><i>t</i></sub> &lt; 0.5 or <code>LoopGuard</code> fires, preventing the barostat from tightening &lambda; against the PI dampener.</p>

<h2>4. Experimental Evaluation (RTX 5060 Ti 16 GB, 4 Domains)</h2>
<p>We evaluate all routing and caching schemes in realistic 4-token MTP-verify batches (<code>eval-kl-ref</code>, 96 teacher-forced steps per domain against exact Pure-4b <code>--no-psr</code> references) across <b>Code</b> (6.5K tok), <b>Math</b> (5.2K tok), <b>8-Language Multilingual</b> (3.8K tok), and dedicated <b>CJK</b> (3.8K tok, Korean/Japanese/Chinese). We also test <b>OXIL/HYPREX-style early-layer pinning</b> (<code>--pin-early-layers 3</code>) in both <code>2D-Abs8</code> and 0-ULP Pure-4b modes.</p>

<div class="fig-row">
  <div style="flex:1">{svg_pareto()}</div>
  <div style="flex:1">{svg_cjk_barostat()}</div>
</div>

<table>
  <thead>
    <tr>
      <th>Method / Configuration (RTX 5060 Ti, 2D-Abs8 r=0.45 unless noted)</th>
      <th>Avg <i>k</i></th>
      <th>&Delta;<i>k</i></th>
      <th>4-Dom KL</th>
      <th>Code</th>
      <th>Math</th>
      <th>Multi</th>
      <th>CJK</th>
      <th>Top-1</th>
      <th>Top-5</th>
      <th>EvalTPS</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl">
      <td>S<sup>767</sup> Spherical Waterfill (w<sub>L</sub> p<sub>i</sub><sup>2</sup> k<sub>IPR</sub> &ge; &lambda;) + Barostat (k*=8.8, expnorm)</td>
      <td>8.79</td><td>0.05</td><td>0.0095</td><td>0.0108</td><td>0.0029</td><td>0.0149</td><td>0.0094</td><td>96.62%</td><td>100.0%</td><td>40.1</td>
    </tr>
    <tr>
      <td>Hybrid WF + IPR Floor (c=0.85, &lambda;<sub>0</sub>=0.015) + Barostat (k*=8.8, expnorm)</td>
      <td>8.79</td><td>0.05</td><td>0.0097</td><td>0.0103</td><td>0.0032</td><td>0.0142</td><td>0.0109</td><td>96.62%</td><td>100.0%</td><td>39.9</td>
    </tr>
    <tr>
      <td>Pure Anderson IPR + Barostat (k*=8.8, zero-calib expnorm)</td>
      <td>8.79</td><td>0.03</td><td>0.0100</td><td>0.0107</td><td>0.0027</td><td>0.0145</td><td>0.0120</td><td>96.10%</td><td>100.0%</td><td>40.1</td>
    </tr>
    <tr>
      <td>Pure Anderson IPR + Barostat (k*=8.8, empirical w<sub>L</sub>)</td>
      <td>8.79</td><td>0.03</td><td>0.0094</td><td>0.0115</td><td>0.0028</td><td>0.0132</td><td>0.0102</td><td>96.62%</td><td>100.0%</td><td>40.0</td>
    </tr>
    <tr>
      <td>Pure Anderson IPR (c=1.02, uniform w<sub>L</sub>, no Barostat)</td>
      <td>8.46</td><td>0.23</td><td>0.0103</td><td>0.0102</td><td>0.0038</td><td>0.0153</td><td>0.0121</td><td>95.05%</td><td>100.0%</td><td>40.4</td>
    </tr>
    <tr>
      <td>Hybrid WF + IPR + Barostat (k*=8.5, empirical w<sub>L</sub>, cold &lambda;<sub>0</sub>)</td>
      <td>8.16</td><td>0.06</td><td>0.0131</td><td>0.0145</td><td>0.0058</td><td>0.0196</td><td>0.0126</td><td>95.58%</td><td>100.0%</td><td>41.3</td>
    </tr>
    <tr>
      <td>GC &alpha;-Statistics (g=0.12, &alpha;=&minus;0.25, &beta;=1.0, descending)</td>
      <td>9.23</td><td>0.19</td><td>0.0099</td><td>0.0107</td><td>0.0027</td><td>0.0148</td><td>0.0113</td><td>96.10%</td><td>100.0%</td><td>38.7</td>
    </tr>
    <tr>
      <td>GC &alpha;-Statistics Aggressive (g=0.20, &alpha;=&minus;0.50 — double-pruning cliff)</td>
      <td>5.78</td><td>0.19</td><td>0.0391</td><td>0.0425</td><td>0.0123</td><td>0.0521</td><td>0.0496</td><td>90.62%</td><td>99.8%</td><td>43.5</td>
    </tr>
    <tr class="sep">
      <td>Fixed k=10 (Clamped PSR d<sub>max</sub>=0.16 + Jaccard PI)</td>
      <td>10.00</td><td>—</td><td>0.0093</td><td>0.0088</td><td>0.0026</td><td>0.0149</td><td>0.0108</td><td>96.10%</td><td>100.0%</td><td>37.8</td>
    </tr>
    <tr>
      <td>Legacy Undamped PSR (d<sub>max</sub>=0.20, no PI, pk<sub>adj</sub> bug)</td>
      <td>10.00</td><td>—</td><td>0.0095</td><td>0.0095</td><td>0.0024</td><td>0.0157</td><td>0.0103</td><td>95.83%</td><td>100.0%</td><td>42.3</td>
    </tr>
    <tr>
      <td>Static <code>moe_active_k = 9</code> (Clamped PSR + PI)</td>
      <td>9.00</td><td>—</td><td>0.0141</td><td>0.0122</td><td>0.0041</td><td>0.0206</td><td>0.0196</td><td>94.80%</td><td>100.0%</td><td>39.5</td>
    </tr>
    <tr class="sep">
      <td>HYPREX Early-Layer Pin-3 + 2D-Abs8 (Fixed k=10)</td>
      <td>10.00</td><td>—</td><td>0.0090</td><td>0.0110</td><td>0.0031</td><td>0.0123</td><td>0.0097</td><td>95.58%</td><td>100.0%</td><td>37.0</td>
    </tr>
    <tr>
      <td>HYPREX Pure-4b Pin-3 (0-ULP slab, no eviction quant)</td>
      <td>10.00</td><td>—</td><td>0.0024</td><td>0.0024</td><td>0.0008</td><td>0.0041</td><td>0.0023</td><td>97.40%</td><td>100.0%</td><td>30.2</td>
    </tr>
    <tr>
      <td>Our Pure-4b Unweighted RS-LRFU (0-ULP, no pinning)</td>
      <td>10.00</td><td>—</td><td>0.0026</td><td>0.0020</td><td>0.0011</td><td>0.0044</td><td>0.0027</td><td>97.95%</td><td>100.0%</td><td>29.8</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  {svg_per_layer_k()}
  <div class="cap"><b>Emergent Architecture Discovery:</b> With zero hardcoded layer rules, <i>S</i><sup>767</sup> Spherical Water-Filling + Barostat (<code>expnorm</code>) automatically preserves 10.0 experts across early flat layers (L5–L14) and 9.7–10.0 across the sensitive Regime II gain ramp (L45–L66), while selectively pruning localized Regime I middle layers (L16: 6.0–6.9, L21: 4.3–4.7, L25: 5.4–6.4, L36: 5.3–7.5) and alternating cleanly across hybrid GDP/MQA boundaries.</div>
</div>

<h3>4.1 Key Experimental Findings &amp; Forced-Attractor Loop Verification</h3>
<ul>
  <li><b>Spherical Water-Filling Beats Pure IPR at Matched <i>k</i> = 8.79:</b> Once initialized at its true equilibrium (&lambda;<sub>0</sub> = 0.015), <i>S</i><sup>767</sup> Spherical Water-Filling outperformed Pure IPR on both 4-domain KL (<b>0.0095 vs. 0.0100</b>; <b>&minus;22% on CJK: 0.0094 vs. 0.0120</b>) and Top-1 (<b>96.62% vs. 96.10%</b>) at identical <b>40.1 tok/s</b>, because weighting by <i>w<sub>L</sub> p<sub>i</sub></i><sup>2</sup> protects the L45 phase jump at 9.7–9.9 experts (vs. 9.4–9.6 under IPR).</li>
  <li><b>Dominance Over Static <i>k</i> = 9 &amp; OXIL/HYPREX Pinning:</b> At fewer active experts than Static <i>k</i>=9 (8.79 vs. 9.00), Spherical Water-Filling cuts KL by <b>&minus;32.6%</b> overall and <b>&minus;52% on CJK</b> while running faster (40.1 vs. 39.5 tok/s). Conversely, HYPREX early-layer pinning degrades Top-1 (96.62% → 95.58%) and speed (40.1 → 37.0 tok/s) by stealing hot slots from Zipfian deep layers, and omitting eviction requantization (0-ULP Pure-4b) sacrifices <b>&minus;9.9 tok/s (&minus;24.7%)</b>.</li>
  <li><b>Forced-Attractor Stress Test (100-Token Repetitive JSON &rarr; Topic Shift, <i>T</i>=0.0):</b> Enabling Clamped PSR + Jaccard PI Dampener reduced <code>PSR-Sub</code> from <b>15.3% → 9.9%</b> (<code>PI-esc = 2</code>), lifting MTP draft acceptance from <b>54.3% → 59.1%</b> (2.12 → 2.31 tok/step) and 1-Fork Tree rescue rate from <b>4% → 20%</b>. On positive-logit forced <code>period=1</code> attractors (+20.0 stuck logit vs. &minus;4.0 valid text), <code>LoopGuard</code> broke out on escape token #1 with 0% normal-token overhead.</li>
</ul>

<h2>5. Conclusion &amp; Reproducibility</h2>
<p>Unifying spherical rate-distortion geometry (<i>S</i><sup>767</sup>), Anderson localization IPR, inverted weight-derived sensitivity (<code>exp_norm</code><sup>0.35</sup>), a PI-frozen online dual-ascent barostat, and Jaccard PI loop damping solves both fixed-<i>k</i> over-fetching and 1M-context cache-substitution collapse with ~2 ns/layer overhead and zero offline calibration. All telemetry, spectroscopy, and plotting scripts are checked into <code>nemochonk-rs</code>: <code>scripts/probe_physics_768.py</code>, <code>scripts/eval_spherical_dynamic_k.py</code>, <code>scripts/render_spherical_dynamic_k_paper.py</code>, and <code>results/spherical_dynamic_k_results.json</code>.</p>

</body>
</html>
"""

OUT_HTML.write_text(HTML, encoding="utf-8")
print(f"Wrote {OUT_HTML} ({len(HTML)} bytes)")

# Render PDF automatically via headless Microsoft Edge (or Chrome) if available
import tempfile
for browser in [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]:
    if browser.exists():
        prof = Path(tempfile.gettempdir()) / "edge_pdf_profile"
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={prof}",
            f"--print-to-pdf={OUT_PDF}",
            OUT_HTML.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and OUT_PDF.exists():
            print(f"Rendered {OUT_PDF} ({OUT_PDF.stat().st_size} bytes) via {browser.name}")
        else:
            print(f"[WARN] PDF render returned {res.returncode}: {res.stderr[:250]}")
        break
