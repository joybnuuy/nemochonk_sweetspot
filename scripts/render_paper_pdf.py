#!/usr/bin/env python3
"""Render arXiv-styled self-contained HTML preview of the Fermi-Dirac paper (100% offline, SVG vector plots)."""
import json
import os

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "fermi_dirac_paper_results.json"
OUT_HTML = ROOT / "paper" / "preview.html"

d = json.load(open(RES_PATH, "r", encoding="utf-8"))
p4 = d["4k"]["predictors"]["EMA_SpatioTemporal"]
p8 = d["8k"]["predictors"]["EMA_SpatioTemporal"]

def svg_reliability():
    W, H = 335, 235
    ml, mr, mt, mb = 44, 12, 24, 34
    pw, ph = W - ml - mr, H - mt - mb
    sx = lambda x: ml + x * pw
    sy = lambda y: mt + ph - y * ph
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    parts.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#111">(a) Reliability Diagram (4K EMA, 9,240 Events)</text>')
    for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x, y = sx(v), sy(v)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#ddd" stroke-dasharray="2,2"/>')
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#ddd" stroke-dasharray="2,2"/>')
        parts.append(f'<text x="{ml-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.5" fill="#444">{v:.1f}</text>')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="8.5" fill="#444">{v:.1f}</text>')
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')
    # Ideal line
    parts.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#666" stroke-width="1.1" stroke-dasharray="2,3"/>')
    # Boltzmann & FD
    for m, col, dash in [("Boltzmann_PerLayerT", "#c62828", "4,3"), ("FermiDirac_PerLayerT", "#1565c0", "")]:
        bins = [b for b in p4["models"][m]["reliability_bins"] if b["count"] >= 20]
        pts = [(sx(b["mean_p"]), sy(b["emp_hit"])) for b in bins]
        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="1.8" {"stroke-dasharray=\""+dash+"\"" if dash else ""}/>')
        for x, y in pts:
            if dash:
                parts.append(f'<rect x="{x-2.3:.1f}" y="{y-2.3:.1f}" width="4.6" height="4.6" fill="{col}"/>')
            else:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')
    # Legend box
    lx, ly = ml + 7, mt + 6
    parts.append(f'<rect x="{lx}" y="{ly}" width="128" height="42" fill="#fff" fill-opacity="0.92" stroke="#bbb" stroke-width="0.6"/>')
    parts.append(f'<line x1="{lx+5}" y1="{ly+10}" x2="{lx+20}" y2="{ly+10}" stroke="#1565c0" stroke-width="1.8"/><circle cx="{lx+12.5}" cy="{ly+10}" r="2.2" fill="#1565c0"/><text x="{lx+24}" y="{ly+13}" font-size="8.2" fill="#111">Fermi-Dirac (Per-Layer T)</text>')
    parts.append(f'<line x1="{lx+5}" y1="{ly+22}" x2="{lx+20}" y2="{ly+22}" stroke="#c62828" stroke-width="1.8" stroke-dasharray="3,2"/><rect x="{lx+10.5}" y="{ly+20}" width="4" height="4" fill="#c62828"/><text x="{lx+24}" y="{ly+25}" font-size="8.2" fill="#111">Boltzmann (Per-Layer T)</text>')
    parts.append(f'<line x1="{lx+5}" y1="{ly+34}" x2="{lx+20}" y2="{ly+34}" stroke="#666" stroke-width="1.1" stroke-dasharray="2,2"/><text x="{lx+24}" y="{ly+37}" font-size="8.2" fill="#333">Ideal calibration (y = x)</text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{H-5}" text-anchor="middle" font-size="9" fill="#222">Predicted Inclusion Probability p</text>')
    parts.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9" fill="#222" transform="rotate(-90 12 {mt+ph/2:.1f})">Empirical Hit Frequency</text>')
    parts.append("</svg>")
    return "\n".join(parts)

def svg_budget():
    W, H = 335, 235
    ml, mr, mt, mb = 44, 12, 24, 34
    pw, ph = W - ml - mr, H - mt - mb
    sx = lambda b: ml + ((b - 60.0) / 300.0) * pw
    sy = lambda r: mt + ph - ((r - 8.0) / 36.0) * ph
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    parts.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#111">(b) Cross-Layer Global vs. Uniform Budgeting</text>')
    for r in [10, 18, 26, 34, 42]:
        y = sy(r)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#ddd" stroke-dasharray="2,2"/>')
        parts.append(f'<text x="{ml-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.5" fill="#444">{r}%</text>')
    budgets = [70, 140, 210, 280, 350]
    for b in budgets:
        x = sx(b)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#ddd" stroke-dasharray="2,2"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="8.5" fill="#444">{b}</text>')
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')
    series = [
        ("4K FD Global", "#1565c0", "", [p4["models"]["FermiDirac_PerLayerT"]["budget_recall"][str(b)] for b in budgets], "c"),
        ("4K Uniform B/L", "#1565c0", "4,3", [p4["uniform_budget_recall"][str(b)] for b in budgets], "o"),
        ("8K FD Global", "#e65100", "", [p8["models"]["FermiDirac_PerLayerT"]["budget_recall"][str(b)] for b in budgets], "s"),
        ("8K Uniform B/L", "#e65100", "4,3", [p8["uniform_budget_recall"][str(b)] for b in budgets], "os"),
    ]
    for name, col, dash, vals, mk in series:
        pts = [(sx(b), sy(v)) for b, v in zip(budgets, vals)]
        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="{"1.3" if dash else "1.9"}" {"stroke-dasharray=\""+dash+"\"" if dash else ""}/>')
        for x, y in pts:
            if mk == "c": parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')
            elif mk == "o": parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="#fff" stroke="{col}" stroke-width="1.2"/>')
            elif mk == "s": parts.append(f'<rect x="{x-2.3:.1f}" y="{y-2.3:.1f}" width="4.6" height="4.6" fill="{col}"/>')
            else: parts.append(f'<rect x="{x-2.1:.1f}" y="{y-2.1:.1f}" width="4.2" height="4.2" fill="#fff" stroke="{col}" stroke-width="1.1"/>')
    lx, ly = ml + pw - 108, mt + ph - 58
    parts.append(f'<rect x="{lx}" y="{ly}" width="102" height="52" fill="#fff" fill-opacity="0.92" stroke="#bbb" stroke-width="0.6"/>')
    for idx, (name, col, dash, _, _) in enumerate(series):
        yy = ly + 10 + idx * 11
        parts.append(f'<line x1="{lx+5}" y1="{yy}" x2="{lx+20}" y2="{yy}" stroke="{col}" stroke-width="{"1.3" if dash else "1.9"}" {"stroke-dasharray=\""+dash+"\"" if dash else ""}/>')
        parts.append(f'<text x="{lx+24}" y="{yy+3}" font-size="8.0" fill="#111">{name}</text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{H-5}" text-anchor="middle" font-size="9" fill="#222">Global Prefetch Budget B (Experts / Token)</text>')
    parts.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9" fill="#222" transform="rotate(-90 12 {mt+ph/2:.1f})">Active Expert Recall (%)</text>')
    parts.append("</svg>")
    return "\n".join(parts)

def svg_entropy_layers():
    W, H = 680, 195
    ml, mr, mt, mb = 48, 48, 24, 34
    pw, ph = W - ml - mr, H - mt - mb
    tl = p8["per_layer_temps"]
    sx = lambda i: ml + (i / 27.0) * pw
    sy_e = lambda e: mt + ph - ((e - 5.5) / 3.0) * ph
    sy_b = lambda b: mt + ph - ((b - 2.0) / 3.0) * ph
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:Georgia,serif;background:#fff">']
    parts.append(f'<text x="{ml+pw/2:.1f}" y="14" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#111">Per-Layer Routing Entropy H<tspan dy="2" font-size="7.5">ℓ</tspan><tspan dy="-2"> vs. Fitted Fermi-Dirac Inverse Temperature β</tspan><tspan dy="2" font-size="7.5">ℓ</tspan><tspan dy="-2"> (8K Trace, 28 MoE Layers)</tspan></text>')
    for e in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5]:
        y = sy_e(e)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e2e2" stroke-dasharray="2,2"/>')
        parts.append(f'<text x="{ml-6}" y="{y+3:.1f}" text-anchor="end" font-size="8.2" fill="#1b5e20">{e:.1f}</text>')
    for b in [2.5, 3.0, 3.5, 4.0, 4.5]:
        y = sy_b(b)
        parts.append(f'<text x="{ml+pw+6}" y="{y+3:.1f}" text-anchor="start" font-size="8.2" fill="#6a1b9a">{b:.1f}</text>')
    for i in range(0, 28, 3):
        x = sx(i)
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="8.2" fill="#444">L{tl[i]["phys_layer"]}</text>')
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="0.9"/>')
    pts_e = [(sx(x["moe_idx"]), sy_e(x["entropy_bits"])) for x in tl]
    pts_b = [(sx(x["moe_idx"]), sy_b(x["beta_fd"])) for x in tl]
    pe = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_e))
    pb = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_b))
    parts.append(f'<path d="{pe}" fill="none" stroke="#2e7d32" stroke-width="1.9"/>')
    parts.append(f'<path d="{pb}" fill="none" stroke="#6a1b9a" stroke-width="1.6" stroke-dasharray="4,3"/>')
    for x, y in pts_e: parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" fill="#2e7d32"/>')
    for x, y in pts_b: parts.append(f'<rect x="{x-2.1:.1f}" y="{y-2.1:.1f}" width="4.2" height="4.2" fill="#6a1b9a"/>')
    lx, ly = ml + 10, mt + ph - 32
    parts.append(f'<rect x="{lx}" y="{ly}" width="215" height="26" fill="#fff" fill-opacity="0.92" stroke="#bbb" stroke-width="0.6"/>')
    parts.append(f'<line x1="{lx+6}" y1="{ly+9}" x2="{lx+22}" y2="{ly+9}" stroke="#2e7d32" stroke-width="1.9"/><text x="{lx+26}" y="{ly+12}" font-size="8.2" fill="#1b5e20">Empirical Routing Entropy H<tspan dy="1.8" font-size="6.4">ℓ</tspan><tspan dy="-1.8"> (bits, left axis)</tspan></text>')
    parts.append(f'<line x1="{lx+6}" y1="{ly+20}" x2="{lx+22}" y2="{ly+20}" stroke="#6a1b9a" stroke-width="1.6" stroke-dasharray="4,2"/><text x="{lx+26}" y="{ly+23}" font-size="8.2" fill="#6a1b9a">Fermi-Dirac Inverse Temp β<tspan dy="1.8" font-size="6.4">ℓ</tspan><tspan dy="-1.8"> = 1/T</tspan><tspan dy="1.8" font-size="6.4">ℓ</tspan><tspan dy="-1.8"> (right axis)</tspan></text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{H-5}" text-anchor="middle" font-size="9" fill="#222">MoE Layer Depth (Physical Layer ID L5 .. L66)</text>')
    parts.append(f'<text x="13" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9" fill="#1b5e20" transform="rotate(-90 13 {mt+ph/2:.1f})">Entropy (bits)</text>')
    parts.append(f'<text x="{W-11}" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="9" fill="#6a1b9a" transform="rotate(90 {W-11} {mt+ph/2:.1f})">Inverse Temp</text>')
    parts.append("</svg>")
    return "\n".join(parts)

def build_table1_rows():
    specs = [
        ("4k", "EMA_SpatioTemporal", "4K <code>EMA</code>", True),
        ("4k", "PrevTok_Temporal", "4K <code>PrevTok</code>", False),
        ("8k", "EMA_SpatioTemporal", "8K <code>EMA</code>", False),
        ("8k", "PrevTok_Temporal", "8K <code>PrevTok</code>", False),
    ]
    rows = []
    for idx, (tk, pk, label, full) in enumerate(specs):
        p = d[tk]["predictors"][pk]
        u = p["uniform_budget_recall"]
        cls = ' class="mid"' if idx > 0 else ""
        rows.append(
            f'<tr{cls}><td>{label}</td><td>Uniform <i class="m">B/L</i></td>'
            f'<td>—</td><td>—</td><td>—</td>'
            f'<td>{u["70"]:.2f}%</td><td>{u["140"]:.2f}%</td><td>{u["280"]:.2f}%</td><td>{u["350"]:.2f}%</td></tr>'
        )
        model_list = (
            [
                ("Boltzmann_T1", 'Boltzmann (<i class="m">T</i>=1.0)', False),
                ("Boltzmann_GlobalT", 'Boltzmann (Global <i class="m">T</i><sup>*</sup>)', False),
                ("Boltzmann_PerLayerT", 'Boltzmann (Per-Layer <i class="m">T</i><sub>ℓ</sub>)', False),
                ("FermiDirac_GlobalT", 'Fermi-Dirac (Global <i class="m">T</i><sup>*</sup>)', False),
                ("FermiDirac_PerLayerT", 'Fermi-Dirac (Per-Layer <i class="m">T</i><sub>ℓ</sub>)', True),
            ]
            if full
            else [
                ("Boltzmann_PerLayerT", 'Boltzmann (Per-Layer <i class="m">T</i><sub>ℓ</sub>)', False),
                ("FermiDirac_PerLayerT", 'Fermi-Dirac (Per-Layer <i class="m">T</i><sub>ℓ</sub>)', True),
            ]
        )
        for mk, mlabel, bold in model_list:
            m = p["models"][mk]
            b = m["budget_recall"]
            fmt = (lambda s: f"<b>{s}</b>") if bold else (lambda s: s)
            bce_s = f"{m['bce_nats']:.3f}"
            brier_s = f"{m['brier']:.3f}"
            ece_s = f"{m['ece']:.5f}"
            b70_s = f"{b['70']:.2f}%"
            b140_s = f"{b['140']:.2f}%"
            b280_s = f"{b['280']:.2f}%"
            b350_s = f"{b['350']:.2f}%"
            rows.append(
                f"<tr><td></td><td>{fmt(mlabel)}</td>"
                f"<td>{fmt(bce_s)}</td><td>{fmt(brier_s)}</td><td>{fmt(ece_s)}</td>"
                f"<td>{fmt(b70_s)}</td><td>{fmt(b140_s)}</td><td>{fmt(b280_s)}</td><td>{fmt(b350_s)}</td></tr>"
            )
    return "\n    ".join(rows)

def build_table2_rows():
    specs = [
        ("4k", "EMA_SpatioTemporal", "4K <code>EMA_SpatioTemporal</code>"),
        ("4k", "PrevTok_Temporal", "4K <code>PrevTok_Temporal</code>"),
        ("8k", "EMA_SpatioTemporal", "8K <code>EMA_SpatioTemporal</code>"),
        ("8k", "PrevTok_Temporal", "8K <code>PrevTok_Temporal</code>"),
    ]
    rows = []
    for tk, pk, label in specs:
        c = d[tk]["predictors"][pk]["canonical_vs_grand_canonical"]
        rows.append(
            f'<tr><td>{label}</td><td>{c["n_events"]:,}</td>'
            f'<td>{c["bce_gc"]:.3f}</td><td>{c["bce_exact_canon"]:.3f}</td>'
            f'<td><b>{c["mean_abs_diff"]:.6f}</b></td><td>{c["max_abs_diff"]:.4f}</td></tr>'
        )
    return "\n    ".join(rows)

table1_rows = build_table1_rows()
table2_rows = build_table2_rows()

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Fermi-Dirac Occupancy Calibration for Cross-Layer Mixture-of-Experts Prefetching</title>
<style>
  @page {{
    size: A4;
    margin: 14.5mm 16mm 15.5mm 16mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Computer Modern Serif", "Cambria", "Georgia", serif;
      font-size: 9pt;
      color: #444;
    }}
  }}
  body {{
    font-family: "Computer Modern Serif", "Cambria", "Georgia", "Times New Roman", serif;
    font-size: 9.45pt;
    line-height: 1.35;
    color: #111;
    max-width: 730px;
    margin: 0 auto;
    padding: 0;
  }}
  h1.title {{
    font-size: 14.8pt;
    text-align: center;
    line-height: 1.22;
    margin: 0 0 6px 0;
    font-weight: 700;
  }}
  .author {{
    text-align: center;
    font-size: 9.5pt;
    margin-bottom: 10px;
    color: #222;
  }}
  .author .sub {{ font-size: 8.5pt; color: #555; font-family: "Consolas", monospace; }}
  .abstract {{
    margin: 0 22px 10px 22px;
    font-size: 8.75pt;
    line-height: 1.33;
    text-align: justify;
  }}
  .abstract-title {{
    text-align: center;
    font-weight: 700;
    font-size: 9.4pt;
    margin-bottom: 3px;
  }}
  h2 {{
    font-size: 11.2pt;
    margin: 10px 0 4px 0;
    font-weight: 700;
    border-bottom: 0.5pt solid #ccc;
    padding-bottom: 1.5px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    margin: 8px 0 3px 0;
    font-weight: 700;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 5.5px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 6px 18px; padding: 0; }}
  li {{ margin-bottom: 2.5px; text-align: justify; }}
  .eq {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5px 0;
    padding: 2.5px 10px;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }}
  .eq-body {{ flex: 1; text-align: center; }}
  .eq-num {{ width: 32px; text-align: right; color: #444; font-size: 9pt; }}
  .prop {{
    border-left: 2.5pt solid #222;
    padding: 4.5px 9px;
    margin: 6px 0;
    background: #fafafa;
    font-size: 9.05pt;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 8px 0;
    font-size: 8.25pt;
    page-break-inside: avoid;
  }}
  caption {{
    caption-side: top;
    text-align: left;
    font-size: 8.4pt;
    margin-bottom: 3px;
    color: #222;
  }}
  th, td {{ padding: 2.6px 4.5px; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  thead tr {{ border-top: 1.2pt solid #111; border-bottom: 0.7pt solid #111; }}
  tbody tr.mid {{ border-top: 0.5pt solid #aaa; }}
  tbody tr:last-child {{ border-bottom: 1.2pt solid #111; }}
  .fig-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 7px 0 3px 0;
    page-break-inside: avoid;
  }}
  .fig-full {{ margin: 7px 0 3px 0; page-break-inside: avoid; }}
  .fig-cap {{
    font-size: 8.3pt;
    color: #222;
    margin-bottom: 7px;
    text-align: justify;
    line-height: 1.28;
  }}
  code {{ font-family: "Consolas", monospace; font-size: 8.4pt; }}
  .refs {{ font-size: 8.35pt; line-height: 1.3; }}
  .refs li {{ margin-bottom: 2px; }}
  i.m {{ font-style: italic; }}
  sub, sup {{ line-height: 0; font-size: 74%; }}
</style>
</head>
<body>

<h1 class="title">Fermi-Dirac Occupancy Calibration for Cross-Layer<br/>Mixture-of-Experts Prefetching</h1>
<div class="author">
  Joey Benelli<br/>
  Independent Researcher · December 2026<br/>
  <span class="sub">https://github.com/joybnuuy/nemochonk-sweetspot</span>
</div>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  Offloaded Mixture-of-Experts (MoE) inference—streaming cold routed experts from host RAM or NVMe storage into a constrained GPU cache—faces a <em>global cross-layer I/O budgeting problem</em> rather than independent per-layer ranking. When an inference runtime schedules speculative prefetches under a finite shared bandwidth budget <i class="m">B</i> (or cost threshold τ) across <i class="m">L</i> heterogeneous MoE layers, uncalibrated per-layer rankings waste I/O prefetching high-entropy lexical layers instead of high-certainty semantic layers. We show that calibrating Top-<i class="m">K</i> expert inclusion probabilities from arbitrary predictor scores <i class="m">s</i><sub>ℓ,i</sub> is governed by <b>Fermi-Dirac statistics</b> rather than Maxwell-Boltzmann (softmax) statistics. Because Top-<i class="m">K</i> selection imposes a <em>Pauli exclusion constraint</em> (<i class="m">n</i><sub>i</sub> ∈ &#123;0, 1&#125;, ∑<sub>i</sub> <i class="m">n</i><sub>i</sub> = <i class="m">K</i>), the maximum-entropy distribution over active <i class="m">K</i>-subsets is the Canonical Fermi-Dirac Ensemble with partition function <i class="m">Z<sub>K</sub></i>(β) = ∑<sub>|S|=K</sub> exp(β ∑<sub>i∈S</sub> <i class="m">s<sub>i</sub></i>). Its <i class="m">O</i>(<i class="m">N</i>) saddle-point relaxation—the Grand-Canonical Fermi-Dirac distribution <i class="m">p</i><sub>ℓ,i</sub> = σ(β<sub>ℓ</sub>(<i class="m">s</i><sub>ℓ,i</sub> − μ<sub>ℓ</sub>)) solving ∑<sub>i</sub> <i class="m">p</i><sub>ℓ,i</sub> = <i class="m">K</i>—preserves exact expected occupancy <i class="m">K</i>, saturates smoothly at 1, and introduces per-layer predictability temperatures <i class="m">T</i><sub>ℓ</sub> = 1/β<sub>ℓ</sub> placing all <i class="m">L</i> layers on a common probability scale. Evaluated on <b>20,832 held-out decode routing events</b> from Mistral 5 Nano (<code>NemoChonk-Nano-95B-A7B-Preview</code>, <i class="m">L</i>=28, <i class="m">N</i>=512, <i class="m">K</i>=10) across 4K and 8K sessions plus full-512 1-layer lookahead traces, Grand-Canonical Fermi-Dirac matches exact <i class="m">O</i>(<i class="m">NK</i>) Canonical <i class="m">Z<sub>K</sub></i> DP marginals to mean |Δ<i class="m">p</i>| = 2.0–2.5 × 10<sup>−4</sup> across 7,168 exact evaluations, reduces Bernoulli lost entropy (BCE) by 1.76–3.21 nats on temporal/EMA predictors and 7.0 nats on sharper 1-layer lookahead (cutting ECE by 20–54%), improves cross-layer prefetch recall by +1.3–4.1% (up to +36.6% relative at tight <i class="m">B</i>=70 budgets) and +5.6–8.7% on lookahead, and enables queue-capped NVMe prefetching (<i class="m">p</i> ≥ 0.5) that reduces exact-routing NVMe stall by 30–42% with zero head-of-line blocking.
</div>

<h2>1. Introduction</h2>
<p>Sparse Mixture-of-Experts (MoE) architectures decouple total parameter capacity from active compute per token, allowing 95B-class models such as Mistral 5 Nano (<code>NemoChonk-Nano-95B-A7B-Preview</code>, 95.2B total / 6.7B active parameters, <i class="m">L</i>=28 MoE layers, <i class="m">N</i>=512 experts, <i class="m">K</i>=10 active) to execute on a single 16 GB consumer GPU by caching hot experts in VRAM and streaming cold misses from host RAM or NVMe storage. Under consumer PCIe/NVMe bandwidth limits (4–6 GB/s), demand-miss I/O stall dominates decode latency.</p>
<p>Overlapping asynchronous expert prefetching with preceding sublayers hides this stall, yet a structural gap exists between how predictors are evaluated and how offloaded runtimes schedule I/O: (1) <b>Ranking vs. global budgeting</b>—existing prefetchers produce uncalibrated per-layer rankings and pick a fixed top-<i class="m">k</i> per layer, whereas real runtimes share one PCIe/NVMe queue across all <i class="m">L</i> layers where speculative misses trigger head-of-line blocking (on real mixed traces, naive FIFO prefetching worsens NVMe stall from 35.2 to 43.2 ms/tok); and (2) <b>Cross-layer entropy skew</b>—early lexical layers (L5–L14) spread routing across 448–466 of 512 experts (<i class="m">H</i><sub>ℓ</sub> = 7.93–8.20 bits), whereas deep semantic layers (L39, L52) concentrate on 174–176 experts (<i class="m">H</i><sub>ℓ</sub> = 5.69–6.14 bits).</p>
<p>Optimal cross-layer scheduling requires <em>calibrated marginal inclusion probabilities</em> <i class="m">p</i><sub>ℓ,i</sub> = Pr(<i class="m">i</i> ∈ <i class="m">S</i><sub>ℓ</sub>) ∈ (0, 1) directly comparable across all <i class="m">L</i> layers. By linearity of expectation, selecting the top-<i class="m">B</i> non-resident experts globally by <i class="m">p</i><sub>ℓ,i</sub> maximizes expected cache hits, and admitting only <i class="m">p</i><sub>ℓ,i</sub> ≥ τ guarantees expected precision ≥ τ. Rescaling a Boltzmann (softmax) distribution via min(1, <i class="m">K</i>·softmax(β<i class="m">s</i>)<sub>i</sub>) violates the single-occupancy (<em>Pauli exclusion</em>) constraint <i class="m">n<sub>i</sub></i> ∈ &#123;0, 1&#125; of Top-<i class="m">K</i> selection. We derive the Fermi-Dirac occupancy calibration law for Top-<i class="m">K</i> routing and verify both its tight equivalence to the exact canonical ensemble and its practical I/O gains on real 95B MoE traces.</p>

<h2>2. Related Work</h2>
<p><b>MoE Expert Prefetching (Systems).</b> Early offloading engines introduced cross-layer hidden-state lookahead (AdapMoE [5]), cross-layer gate correlation (Fate [7]), and sliding-window predictors (ProMoE [6]). Recent work advances predictor accuracy via lightweight pre-attention linear routers (Zhu et al., arXiv:2511.10676 [1]), spatio-temporal cross-layer/consecutive-token prefetching (ST-MoE; Zhao et al., arXiv:2606.15453 [3]), and router-preserving layer-specific adapters (SpecPrefetch; Kong et al., arXiv:2607.24787 [4]). All focus on improving uncalibrated score vectors <i class="m">s</i><sub>ℓ</sub>; our calibration layer is orthogonal and sits directly on top of any predictor to enable global cross-layer I/O budgeting.</p>
<p><b>Shifted-Sigmoid Differentiable Top-<i class="m">K</i> (Theory).</b> In large-scale recommendation, Zhu et al. (arXiv:2510.11472 [2]) derive a linear-time differentiable Top-<i class="m">K</i> operator via ∑<sub>i</sub> <i class="m">f</i>(<i class="m">x<sub>i</sub></i> − θ(<i class="m">x</i>)) = <i class="m">k</i> (with midpoint threshold) for end-to-end training. We identify this operator as the Grand-Canonical Fermi-Dirac relaxation of the Canonical <i class="m">K</i>-Subset Ensemble <i class="m">Z<sub>K</sub></i>(β), quantify its exact marginal approximation error (2.0–2.5 × 10<sup>−4</sup> at <i class="m">N</i>=512, <i class="m">K</i>=10), introduce per-layer inverse temperatures β<sub>ℓ</sub> for heterogeneous MoE depth, and apply it to runtime I/O scheduling.</p>

<h2>3. Statistical Mechanics of Top-<i class="m">K</i> Expert Occupancy</h2>
<p>Let <i class="m">S</i><sub>ℓ</sub> ⊂ &#123;1, …, <i class="m">N</i>&#125; denote the active expert set of fixed size |<i class="m">S</i><sub>ℓ</sub>| = <i class="m">K</i> in layer ℓ, with occupation numbers <i class="m">n<sub>i</sub></i> = <b>1</b>[<i class="m">i</i> ∈ <i class="m">S</i><sub>ℓ</sub>] ∈ &#123;0, 1&#125; and predictor scores <i class="m">s</i> = (<i class="m">s</i><sub>1</sub>, …, <i class="m">s<sub>N</sub></i>) ∈ ℝ<sup><i class="m">N</i></sup>.</p>

<h3>3.1 Pauli-Exclusion Failure of Scaled Boltzmann</h3>
<p>A single-particle Boltzmann distribution <i class="m">q<sub>i</sub></i>(β) = exp(β<i class="m">s<sub>i</sub></i>) / ∑<sub>j</sub> exp(β<i class="m">s<sub>j</sub></i>) models <i class="m">K</i>=1 or bosonic (unbounded occupancy) particles. Rescaling by <i class="m">K</i> gives <i class="m">p̂<sub>i</sub></i><sup>Boltz</sup>(β) = min(1, <i class="m">K</i>·<i class="m">q<sub>i</sub></i>(β)). Whenever sharp scores push <i class="m">K</i>·<i class="m">q<sub>i</sub></i>(β) &gt; 1, clamping breaks particle conservation (∑<sub>i</sub> <i class="m">p̂<sub>i</sub></i><sup>Boltz</sup> &lt; <i class="m">K</i>). Under proper scoring rules (BCE/Brier), avoiding harsh clipping penalties on top ranks forces β to stay artificially small, inducing a <em>two-sided distortion</em>: mid-probability experts become severely under-confident while top ranks still over-saturate.</p>

<h3>3.2 Canonical <i class="m">Z<sub>K</sub></i>(β) vs. Grand-Canonical Fermi-Dirac</h3>
<p>Maximizing Shannon entropy <i class="m">H</i>(<i class="m">P</i>) = −∑<sub>|S|=K</sub> <i class="m">P</i>(<i class="m">S</i>) log <i class="m">P</i>(<i class="m">S</i>) subject to ∑<sub>i</sub> <i class="m">n<sub>i</sub></i> = <i class="m">K</i>, Pauli exclusion <i class="m">n<sub>i</sub></i> ∈ &#123;0, 1&#125;, and expected score 𝔼[∑<sub>i</sub> <i class="m">n<sub>i</sub> s<sub>i</sub></i>] uniquely yields the <b>Canonical Fermi-Dirac Ensemble</b>:</p>
<div class="eq">
  <div class="eq-body"><i class="m">P</i><sub>can</sub>(<i class="m">S</i> | <i class="m">s</i>, β) = <i class="m">Z<sub>K</sub></i>(β)<sup>−1</sup> exp(β ∑<sub>i∈S</sub> <i class="m">s<sub>i</sub></i>), &nbsp;&nbsp;&nbsp; <i class="m">Z<sub>K</sub></i>(β) = ∑<sub>|S|=K</sub> exp(β ∑<sub>i∈S</sub> <i class="m">s<sub>i</sub></i>).</div>
  <div class="eq-num">(1)</div>
</div>
<p>Because <i class="m">Z<sub>K</sub></i>(β) is the <i class="m">K</i>-th elementary symmetric polynomial in <i class="m">w<sub>i</sub></i> = exp(β<i class="m">s<sub>i</sub></i>), all <i class="m">N</i> exact marginals <i class="m">p<sub>i</sub></i><sup>can</sup> = Pr(<i class="m">i</i> ∈ <i class="m">S</i>) can be computed in <i class="m">O</i>(<i class="m">NK</i>) via log-domain forward-backward dynamic programming (<code>fwd[i+1, k] = logaddexp(fwd[i, k], fwd[i, k−1] + βs<sub>i</sub>)</code>):</p>
<div class="eq">
  <div class="eq-body">log <i class="m">p<sub>i</sub></i><sup>can</sup> = β<i class="m">s<sub>i</sub></i> + log ∑<sub>k=0..K−1</sub> exp(fwd[<i class="m">i</i>, <i class="m">k</i>] + bwd[<i class="m">i</i>+1, <i class="m">K</i>−1−<i class="m">k</i>]) − log <i class="m">Z<sub>K</sub></i>(β).</div>
  <div class="eq-num">(2)</div>
</div>
<p>Relaxing the hard sum to expected occupancy 𝔼[∑<sub>i</sub> <i class="m">n<sub>i</sub></i>] = <i class="m">K</i> via a chemical potential μ ∈ ℝ factorizes the ensemble into <i class="m">N</i> independent Bernoulli marginals—the <b>Grand-Canonical Fermi-Dirac distribution</b>:</p>
<div class="eq">
  <div class="eq-body"><i class="m">p<sub>i</sub></i><sup>GC</sup>(β, μ) = [1 + exp(−β(<i class="m">s<sub>i</sub></i> − μ))]<sup>−1</sup> = σ(β(<i class="m">s<sub>i</sub></i> − μ)), &nbsp;&nbsp;&nbsp; ∑<sub>i=1..N</sub> σ(β(<i class="m">s<sub>i</sub></i> − μ)) = <i class="m">K</i>.</div>
  <div class="eq-num">(3)</div>
</div>

<div class="prop">
  <b>Proposition 1 (Uniqueness &amp; Limiting Regimes).</b> For any β &gt; 0 and 0 &lt; <i class="m">K</i> &lt; <i class="m">N</i>, <i class="m">g</i>(μ) = ∑<sub>i</sub> σ(β(<i class="m">s<sub>i</sub></i> − μ)) is strictly decreasing with <i class="m">g</i>′(μ) = −β ∑<sub>i</sub> <i class="m">p<sub>i</sub></i>(1 − <i class="m">p<sub>i</sub></i>) &lt; 0, yielding a unique root μ<sup>*</sup> solvable in <i class="m">O</i>(<i class="m">N</i>) (&lt;5 μs for <i class="m">N</i>=512 via 4–6 Newton steps from μ<sub>0</sub> = ½(<i class="m">s</i><sub>(K)</sub> + <i class="m">s</i><sub>(K+1)</sub>)). Moreover: (i) in the <em>dilute / weak-predictor limit</em> (β → 0, <i class="m">p<sub>i</sub></i> ≪ 1), <i class="m">p<sub>i</sub></i><sup>GC</sup> recovers scaled Boltzmann <i class="m">K</i>·softmax(β<i class="m">s</i>)<sub>i</sub>; (ii) in the <em>degenerate / sharp-predictor limit</em> (β → ∞), <i class="m">p<sub>i</sub></i><sup>GC</sup> → <b>1</b>[<i class="m">s<sub>i</sub></i> &gt; μ<sup>*</sup>] smoothly while preserving <i class="m">p<sub>i</sub></i><sup>GC</sup> ∈ (0, 1) and exact conservation ∑<sub>i</sub> <i class="m">p<sub>i</sub></i><sup>GC</sup> = <i class="m">K</i>.
</div>

<p>Fitting a per-layer inverse temperature β<sub>ℓ</sub> = 1/<i class="m">T</i><sub>ℓ</sub> via Bernoulli cross-entropy on a calibration slice aligns all <i class="m">L</i> layers on a single probability scale. Under global budget <i class="m">B</i>, picking the top-<i class="m">B</i> non-resident experts globally by <i class="m">p</i><sub>ℓ,i</sub> maximizes expected hits; under cost ratio τ = <i class="m">c</i><sub>read</sub>/<i class="m">c</i><sub>stall</sub>, admitting only <i class="m">p</i><sub>ℓ,i</sub> ≥ τ automatically suppresses wasteful low-confidence speculation.</p>

<h2>4. Experiments</h2>
<p><b>Setup.</b> We evaluate on real execution traces from Mistral 5 Nano (<code>NemoChonk-Nano-95B-A7B-Preview</code>, <i class="m">L</i>=28 MoE layers L5–L66, <i class="m">N</i>=512, <i class="m">K</i>=10): (1) <b>4K &amp; 8K OpenCode GPU traces</b> capturing exact top-16 router IDs, scores, and chosen top-10 across 4K (4,045 prompt + 530 decode tokens; <b>9,240</b> strictly held-out events after 16-tok warm-in and 50/50 chronological split) and 8K (7,116 prompt + 844 decode tokens; <b>11,592</b> held-out events), evaluated with zero-parameter causal <code>EMA_SpatioTemporal</code> (λ=0.25 + prefill log-prior) and <code>PrevTok_Temporal</code> (<i class="m">t</i>−1 → <i class="m">t</i>) predictors; and (2) a <b>full-512 1-layer lookahead trace</b> (AdapMoE-style, 57.8% top-10 recall) plus 360-token mixed markdown+bash NVMe stall simulation (1,890 hot VRAM + 2,270 warm RAM, WD SN740 @ 4.1 GB/s).</p>

<table>
  <caption><b>Table 1:</b> Held-out calibration and cross-layer global budget recall on real 4K (9,240 events) and 8K (11,592 events) OpenCode traces (50/50 chronological split).</caption>
  <thead>
    <tr><th>Trace / Predictor</th><th>Calibration Model</th><th>BCE ↓</th><th>Brier ↓</th><th>ECE ↓</th><th>B@70 ↑</th><th>B@140 ↑</th><th>B@280 ↑</th><th>B@350 ↑</th></tr>
  </thead>
  <tbody>
    {table1_rows}
  </tbody>
</table>

<div class="fig-row">
  <div>{svg_reliability()}</div>
  <div>{svg_budget()}</div>
</div>
<div class="fig-cap"><b>Figure 1:</b> (a) Held-out reliability diagram on 4K <code>EMA</code>: Boltzmann is forced down to β<sup>*</sup>=2.10 (vs. Fermi-Dirac's β<sup>*</sup>=4.28), causing severe 1.7–2.6× under-confidence on [0.1, 0.4] while still over-saturating <i class="m">p</i> ≥ 0.999 (84.2% hit vs. Fermi-Dirac's 100.0%). (b) Global cross-layer budgeting via Fermi-Dirac consistently outperforms uniform <i class="m">B/L</i> allocation, gaining +34–37% relative recall at tight <i class="m">B</i>=70 I/O budgets.</div>

<div class="fig-full">{svg_entropy_layers()}</div>
<div class="fig-cap"><b>Figure 2:</b> Empirical routing entropy <i class="m">H</i><sub>ℓ</sub> varies by &gt;2.0 bits across the 28 MoE layers (8.18 bits at L14 vs. 6.14 bits at L39 on 8K; 5.69 bits at L52 on 4K). Per-layer Fermi-Dirac inverse temperatures β<sub>ℓ</sub> automatically down-weight noisy lexical layers and allocate global prefetch budget toward sharper semantic layers.</div>

<table>
  <caption><b>Table 2:</b> Grand-Canonical <i class="m">O</i>(<i class="m">N</i>) vs. Exact Canonical <i class="m">Z</i><sub>10</sub>(β<sub>ℓ</sub>) <i class="m">O</i>(<i class="m">NK</i>) DP across 7,168 exact evaluations (3.67M individual marginals).</caption>
  <thead>
    <tr><th>Trace / Predictor</th><th>Exact DP Events</th><th>BCE (Grand-Canon)</th><th>BCE (Exact <i class="m">Z</i><sub>10</sub>)</th><th>Mean |Δ<i class="m">p</i>|</th><th>Max |Δ<i class="m">p</i>|</th></tr>
  </thead>
  <tbody>
    {table2_rows}
  </tbody>
</table>

<p><b>Degenerate-Regime Scaling &amp; NVMe Stall Reduction.</b> As predicted by Proposition 1, Fermi-Dirac's calibration advantage widens sharply with predictor SNR: from −0.62–1.76 nats on noisy <code>PrevTok</code>, to −2.81–3.21 nats on <code>EMA</code>, to <b>−7.0 nats BCE</b> and <b>+5.6–8.7% cross-layer prefetch recall</b> on sharp 1-layer hidden-state lookahead (57.8% top-10 recall), matching Exact Canonical <i class="m">Z</i><sub>10</sub> within 0.01 nats. Under a 2,733-slot VRAM LRU cache, thresholding <i class="m">p</i><sub>ℓ,i</sub> ≥ 0.50 issues 0.00 wasteful prefetches/token on temporal-only <code>EMA</code> (automatically preventing head-of-line blocking), while on sharp 1-layer lookahead in the 360-token NVMe simulation it lowers exact-routing NVMe stall from 35.2–41.9 ms/tok to <b>24.5 ms/tok</b> (−30–42% stall, 0% routing change).</p>

<h2>5. Per-Layer Smearing, Border Exchangeability &amp; Log-Energy Online Eviction</h2>
<p><b>Metallic vs. Gapped MoE Fermi Surfaces.</b> While single-token Top-<i class="m">K</i> routing obeys strict Pauli exclusion (<i class="m">n<sub>i</sub></i> ∈ &#123;0, 1&#125;) across all MoE architectures, individual layers—and model families—differ sharply in boundary geometry at μ<sub>ℓ</sub>. Measuring all 28 MoE layers of <code>NemoChonk-Nano-95B</code> on the 8K trace (23,632 decode events) shows a flat rank-10 cut (<i class="m">w</i><sub>(11)</sub>/<i class="m">w</i><sub>(10)</sub> = 0.926–0.970) with a <b>10× spread in border gap</b> Δ<sub>ℓ</sub> (0.0020 at L7 vs. 0.0195 at L45) and a <b>1.59× spread in smearing temperature</b> <i class="m">T</i><sub>ℓ</sub><sup>MLE</sup> ∈ [0.264, 0.420]: early lexical layers (L5/L7/L14, <i class="m">H</i>=8.06–8.20 bits, <i class="m">w</i><sub>(10)</sub>/<i class="m">w</i><sub>(1)</sub>=0.09–0.18) behave as an ultra-flat <em>metallic</em> band where border substitution is nearly lossless, whereas mid/deep semantic layers (L39/L45/L52/L59, <i class="m">H</i>=6.11–6.72 bits, <i class="m">w</i><sub>(10)</sub>/<i class="m">w</i><sub>(1)</sub>=0.30–0.46) exhibit steeper gaps and tighter steps. This metallic-vs-gapped contrast explains why flat-tail MoEs like <code>NemoChonk-Nano-95B</code> tolerate soft border substitution (KL ≈ 0.003 nats) while steeper gapped MoEs (e.g., <code>Qwen3.8-Flash-Next</code>) have rigid, non-exchangeable rank-<i class="m">K</i> boundaries.</p>

<p><b>Border-Exchangeability Thermometer &amp; Online Smearing.</b> If two border experts separated by predicted margin δ = <i class="m">ŝ<sub>i</sub></i> − <i class="m">ŝ<sub>j</sub></i> &gt; 0 flip across rank <i class="m">K</i> with empirical probability <i class="m">P</i><sub>swap</sub>(ℓ, δ), logistic Fermi-Dirac smearing gives a closed-form zero-training thermometer—and a 1-parameter convex online BCE update per layer:</p>
<div class="eq">
  <div class="eq-body"><i class="m">T</i><sub>ℓ</sub><sup>border</sup> = δ / [√2 · logit(1 − <i class="m">P</i><sub>swap</sub>(ℓ, δ))], &nbsp;&nbsp;&nbsp; log β<sub>ℓ</sub> ← log β<sub>ℓ</sub> − η β<sub>ℓ</sub> ∑<sub>i</sub> (<i class="m">p</i><sub>ℓ,i</sub> − <i class="m">y</i><sub>ℓ,i</sub>)(<i class="m">x</i><sub>ℓ,i</sub> − μ<sub>ℓ</sub>).</div>
  <div class="eq-num">(4)</div>
</div>
<p>Across non-saturated layers, <i class="m">T</i><sub>ℓ</sub><sup>border</sup> directly recovers <i class="m">T</i><sub>ℓ</sub><sup>MLE</sup> without fitting (L45: 0.394 vs. 0.389; L48: 0.323 vs. 0.333; L59: 0.259 vs. 0.264).</p>

<p><b>Log-Energy Online Fermi-Dirac &amp; Cross-Layer Eviction.</b> In a globally shared <i class="m">C</i>-slot VRAM cache, Belady's OPT evicts the resident expert with largest expected time-to-next-use 𝔼[τ<sub>ℓ,i</sub>] ≈ 1/<i class="m">p</i><sub>ℓ,i</sub>. Applying <em>linear</em>-energy Fermi-Dirac to Zipf-distributed LRFU scores compresses the low-probability tail (<i class="m">s</i> ≪ μ<sub>ℓ</sub>), hurting 8K eviction hit rate (88.09% → 86.99% at <i class="m">C</i>=3,950). Replacing linear energy with <b>logarithmic energy</b> <i class="m">x</i><sub>ℓ,i</sub> = log(<i class="m">s</i><sub>ℓ,i</sub> + ε) yields the scale-invariant <b>Log-Energy Fermi-Dirac</b> occupancy law:</p>
<div class="eq">
  <div class="eq-body"><i class="m">p</i><sub>ℓ,i</sub><sup>log-FD</sup> = (<i class="m">s</i><sub>ℓ,i</sub> + ε)<sup>β<sub>ℓ</sub></sup> / [(<i class="m">s</i><sub>ℓ,i</sub> + ε)<sup>β<sub>ℓ</sub></sup> + exp(β<sub>ℓ</sub> μ<sub>ℓ</sub>)].</div>
  <div class="eq-num">(5)</div>
</div>
<p>Near the top-<i class="m">K</i> Fermi surface, Eq. (5) preserves exact Pauli saturation (∑<sub>i</sub> <i class="m">p</i><sub>ℓ,i</sub> = <i class="m">K</i>); deep in the eviction tail, it reduces to a scale-invariant Zipf power law ∝ (<i class="m">s</i><sub>ℓ,i</sub> + ε)<sup>β<sub>ℓ</sub></sup> with dimensionless β<sub>ℓ</sub> ∈ [0.79, 1.46]. Paired with a two-timescale causal score (0.45·<i class="m">s</i><sub>τ=12</sub> + 0.55·<i class="m">s</i><sub>τ=120</sub>), online zero-training Log-FD drops held-out BCE by <b>−3.03 to −4.59 nats</b> below offline linear-energy FD (<b>33.74</b> on 4K, <b>34.78</b> on 8K) while cutting exact-routing 8K eviction misses by <b>−8.9%</b> (and hitting <b>90.55%</b> on 4K, matching zero-overhead Multi-Scale RS-LRFU's <b>−9.3%</b> miss reduction and closing 18.4% of the Belady OPT gap with zero extra KLD).</p>

<table>
  <caption><b>Table 3:</b> Zero-training online Log-Energy Fermi-Dirac calibration (BCE) and exact-routing cross-layer eviction hit rate at <i class="m">C</i>=3,950 VRAM slots (no PSR) on 4K (189K accesses) and 8K (236K accesses) OpenCode traces.</caption>
  <thead>
    <tr><th>Eviction / Calibration Policy</th><th>4K Hit %</th><th>8K Hit %</th><th>8K Miss Δ</th><th>Online BCE (4K / 8K)</th></tr>
  </thead>
  <tbody>
    <tr><td>LRU Baseline</td><td>89.26%</td><td>86.76%</td><td>+11.1%</td><td>—</td></tr>
    <tr><td>RS-LRFU-Bypass (τ=32, single-scale)</td><td>89.95%</td><td>88.09%</td><td>0.0%</td><td>—</td></tr>
    <tr><td>Linear-Energy Online FD (τ=32)</td><td>88.82%</td><td>86.99%</td><td>+9.3%</td><td>37.51 / 38.55</td></tr>
    <tr><td><b>Log-Energy Online FD (Multi-Scale 12+120)</b></td><td><b>90.55%</b></td><td><b>89.15%</b></td><td><b>−8.9%</b></td><td><b>33.74 / 34.78</b></td></tr>
    <tr><td><b>Multi-Scale RS-LRFU-Bypass (12+120)</b></td><td><b>90.54%</b></td><td><b>89.20%</b></td><td><b>−9.3%</b></td><td>—</td></tr>
    <tr class="mid"><td><i>Belady OPT Oracle (Theoretical Ceiling)</i></td><td><i>95.06%</i></td><td><i>94.12%</i></td><td><i>−50.6%</i></td><td>—</td></tr>
  </tbody>
</table>

<h2>6. Limitations &amp; Conclusion</h2>
<p>Our experiments focus on a single large-expert-count architecture (<code>NemoChonk-Nano-95B</code>, <i class="m">N</i>=512, <i class="m">K</i>=10); extending validation to <i class="m">N</i>=64–256 MoE models and incorporating cross-layer transition correlations are natural future steps. In summary, Top-<i class="m">K</i> expert inclusion obeys Pauli exclusion, making Fermi-Dirac statistics—not scaled softmax—the canonical probability calibration law for MoE expert load prediction. Its <i class="m">O</i>(<i class="m">N</i>) Grand-Canonical solver tracks exact <i class="m">O</i>(<i class="m">NK</i>) canonical marginals to 2.3 × 10<sup>−4</sup> and turns any router predictor into a principled, cost-aware cross-layer I/O scheduler.</p>

<h2>References</h2>
<ol class="refs">
  <li>S. Zhu, S. Bohl, R. Oester, and G. Alonso. <i>Pre-Attention Expert Prediction and Prefetching for Mixture-of-Experts Large Language Models</i>. arXiv:2511.10676, 2025.</li>
  <li>Y. Zhu, Z. Zhang, Y. Wang, et al. <i>Differentiable Fast Top-K Selection for Large-Scale Recommendation</i>. arXiv:2510.11472, 2025.</li>
  <li>Y. Zhao, R. Bunescu, A. Louri, A. Karanth, and K. Wang. <i>A Spatio-Temporal Expert Prefetching Framework for Efficient MoE-based LLM Inference</i>. arXiv:2606.15453, 2026.</li>
  <li>J. Kong, R. Meng, F. Wang, Z. Ge, et al. <i>SpecPrefetch: Parameter-Efficient Expert Prefetching for Sparse MoE Foundation Models</i>. arXiv:2607.24787, 2026.</li>
  <li>S. Zhong, L. Liang, Y. Wang, R. Wang, R. Huang, and M. Li. <i>AdapMoE: Adaptive Sensitivity-Based Expert Gating and Management for Mixture-of-Experts</i>. arXiv:2408.10284, 2024.</li>
  <li>X. Song, Z. Zhong, R. Chen, and H. Chen. <i>ProMoE: Fast MoE-based LLM Serving using Proactive Caching</i>. arXiv:2410.22134, 2024.</li>
  <li>Z. Fang et al. <i>Fate: Fast and Accurate Cross-Layer Expert Prediction for Mixture-of-Experts</i>. arXiv:2502.12224, 2025.</li>
</ol>
</body>
</html>
"""

os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)
print(f"[OK] Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")
