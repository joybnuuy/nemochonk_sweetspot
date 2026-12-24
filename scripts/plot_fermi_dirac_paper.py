#!/usr/bin/env python3
"""Print detailed Fermi-Dirac paper metrics and generate arXiv-ready vector figures."""
import json
import os
import sys
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "fermi_dirac_paper_results.json"
FIG_DIR = ROOT / "paper" / "figures"
os.makedirs(FIG_DIR, exist_ok=True)

d = json.load(open(RES_PATH, "r", encoding="utf-8"))

for k in ["4k", "8k"]:
    print(f"=== {k.upper()} EMA ===")
    p = d[k]["predictors"]["EMA_SpatioTemporal"]
    print(f"  global_beta_boltz={p['global_beta_boltz']} | global_beta_fd={p['global_beta_fd']}")
    for m in ["Boltzmann_PerLayerT", "FermiDirac_PerLayerT"]:
        md = p["models"][m]
        print(f"  {m}: sat_p999={md['sat_p999_pct']}% (emp_hit={md['sat_p999_emp_hit']}%)")
        for b in md["reliability_bins"]:
            if b["count"] > 0:
                print(f"    bin {b['bin']}: n={b['count']:7d} mean_p={b['mean_p']:.4f} emp_hit={b['emp_hit']:.4f}")
    print("  Cache-aware FD   :", p["cache_aware_prefetch"]["FermiDirac_PerLayerT"])
    print("  Cache-aware Boltz:", p["cache_aware_prefetch"]["Boltzmann_PerLayerT"])
    tl = p["per_layer_temps"]
    print("  Min entropy:", min(tl, key=lambda x: x["entropy_bits"]))
    print("  Max entropy:", max(tl, key=lambda x: x["entropy_bits"]))
    print("  Min T_fd   :", min(tl, key=lambda x: x["T_fd"]))
    print("  Max T_fd   :", max(tl, key=lambda x: x["T_fd"]))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[WARN] matplotlib not installed; skipping figure generation")
    sys.exit(0)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# --- Figure 1: Reliability Diagram (4K EMA) + Per-Layer Entropy & Effective Temperature T_L (8K) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)

p4 = d["4k"]["predictors"]["EMA_SpatioTemporal"]
for m, lbl, col, mk, ls in [
    ("FermiDirac_PerLayerT", r"Fermi-Dirac (Per-Layer $T_\ell$)", "#1f77b4", "o", "-"),
    ("Boltzmann_PerLayerT", r"Boltzmann / Softmax (Per-Layer $T_\ell$)", "#d62728", "s", "--"),
]:
    bins = [b for b in p4["models"][m]["reliability_bins"] if b["count"] >= 20]
    xs = [b["mean_p"] for b in bins]
    ys = [b["emp_hit"] for b in bins]
    ax1.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5, label=lbl)

ax1.plot([0, 1], [0, 1], color="#555555", linestyle=":", linewidth=1.2, label="Perfect Calibration ($y=x$)")
ax1.set_xlim(0.0, 1.02)
ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel(r"Predicted Inclusion Probability $\hat{p}_{\ell, i}$")
ax1.set_ylabel("Empirical Hit Frequency")
ax1.set_title("(a) Reliability Diagram (4K OpenCode, 9,240 Events)")
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

# Panel (b): Per-layer empirical entropy vs fitted Fermi-Dirac inverse temp beta_L (8K trace)
tl8 = d["8k"]["predictors"]["EMA_SpatioTemporal"]["per_layer_temps"]
l_idx = [x["moe_idx"] for x in tl8]
ent = [x["entropy_bits"] for x in tl8]
beta_fd = [x["beta_fd"] for x in tl8]

c1, c2 = "#2ca02c", "#9467bd"
ax2.plot(l_idx, ent, color=c1, marker="o", markersize=4, linewidth=1.7, label="Routing Entropy $H_\\ell$ (bits)")
ax2.set_xlabel("MoE Layer Index $\\ell$ (0 = L5, 27 = L66)")
ax2.set_ylabel("Empirical Routing Entropy (bits)", color=c1)
ax2.tick_params(axis="y", labelcolor=c1)
ax2.set_ylim(5.4, 8.6)
ax2.set_title("(b) Cross-Layer Entropy Skew vs. Fitted $\\beta_\\ell$ (8K)")

ax2r = ax2.twinx()
ax2r.grid(False)
ax2r.plot(l_idx, beta_fd, color=c2, marker="^", markersize=4, linewidth=1.5, linestyle="--", label=r"Fermi-Dirac $\beta_\ell = 1/T_\ell$")
ax2r.set_ylabel(r"Inverse Temperature $\beta_\ell = 1/T_\ell$", color=c2)
ax2r.tick_params(axis="y", labelcolor=c2)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_calibration_and_layers.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "fig1_calibration_and_layers.png"), bbox_inches="tight")
plt.close(fig)

# --- Figure 2: Cross-Layer Budget Recall (4K & 8K) + Pauli Saturation Illustration ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)

budgets = [70, 140, 210, 280, 350]
for k, marker, ls_u, ls_f, col in [
    ("4k", "o", ":", "-", "#1f77b4"),
    ("8k", "s", ":", "-", "#ff7f0e"),
]:
    pr = d[k]["predictors"]["EMA_SpatioTemporal"]
    u_vals = [pr["uniform_budget_recall"][str(b)] for b in budgets]
    fd_vals = [pr["models"]["FermiDirac_PerLayerT"]["budget_recall"][str(b)] for b in budgets]
    ax1.plot(budgets, fd_vals, marker=marker, linestyle=ls_f, color=col, linewidth=1.9, markersize=5, label=f"{k.upper()} Fermi-Dirac Global")
    ax1.plot(budgets, u_vals, marker=marker, linestyle=ls_u, color=col, linewidth=1.3, markersize=4, alpha=0.75, label=f"{k.upper()} Uniform $B/L$")

ax1.set_xlabel("Global Prefetch Budget $B$ (Experts / Token Across 28 Layers)")
ax1.set_ylabel("Active Expert Recall (%)")
ax1.set_title("(a) Cross-Layer Global Budgeting vs. Uniform Allocation")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

# Panel (b): Analytical degenerate-regime illustration (N=512, K=10, synthetic Zipf/power-law scores across beta)
ranks = np.arange(1, 513)
s_demo = 3.0 * np.exp(-ranks / 14.0)
beta_demo = 4.0
# Boltzmann clipped
z = s_demo * beta_demo
z -= z.max()
p_boltz_raw = 10.0 * np.exp(z) / np.sum(np.exp(z))
p_boltz_clip = np.clip(p_boltz_raw, 0.0, 1.0)
# Grand-canonical FD
lo, hi = s_demo.min() - 10.0, s_demo.max() + 10.0
for _ in range(40):
    mid = 0.5 * (lo + hi)
    p_fd = 1.0 / (1.0 + np.exp(-beta_demo * (s_demo - mid)))
    if p_fd.sum() > 10.0:
        lo = mid
    else:
        hi = mid
p_fd = 1.0 / (1.0 + np.exp(-beta_demo * (s_demo - 0.5 * (lo + hi))))

r_plot = ranks[:32]
ax2.plot(r_plot, p_fd[:32], color="#1f77b4", linewidth=2.1, marker="o", markersize=3.5, label=f"Fermi-Dirac ($\\sum p_i = {p_fd.sum():.2f}$)")
ax2.plot(r_plot, p_boltz_clip[:32], color="#d62728", linewidth=1.8, linestyle="--", marker="s", markersize=3.5, label=f"Clipped Boltzmann ($\\sum p_i = {p_boltz_clip.sum():.2f} < 10$)")
ax2.plot(r_plot, np.minimum(p_boltz_raw[:32], 1.45), color="#d62728", linewidth=1.0, linestyle=":", alpha=0.65, label="Unclipped $K\\cdot\\mathrm{softmax}$ ($>1$ violation)")
ax2.axhline(1.0, color="#333333", linestyle="-.", linewidth=0.9, alpha=0.7)
ax2.axvline(10.5, color="#777777", linestyle=":", linewidth=0.9)
ax2.text(11.0, 1.12, "$K=10$ boundary", fontsize=8, color="#555555")
ax2.set_xlim(1, 32)
ax2.set_ylim(-0.02, 1.38)
ax2.set_xlabel("Expert Score Rank $r$ (out of $N=512$)")
ax2.set_ylabel("Predicted Inclusion Probability $p_r$")
ax2.set_title(r"(b) Pauli-Exclusion Ceiling in the Sharp Regime ($\beta=4$)")
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_budget_and_degeneracy.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "fig2_budget_and_degeneracy.png"), bbox_inches="tight")
plt.close(fig)
print(f"[OK] Generated figures in {FIG_DIR}")
