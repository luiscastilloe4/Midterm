"""Figuras en inglés para el póster, a partir de los CSV de results/.

Uso: python poster_figures.py <carpeta_results> <carpeta_salida>
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 19, "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 17,
                     "ytick.labelsize": 17, "lines.linewidth": 2.4})


def read(name):
    with open(f"{RES}/{name}") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- E5
e5 = [r for r in read("e5_tiempo_real.csv") if r["experimento"] == "tasa"]
show = [("FCFS", "FCFS (baseline)", "#8c8c8c", "o"),
        ("LPM", "LPM [1]", "#c0803a", "s"),
        ("2-LPM", "2-LPM [2]", "#c9b458", "^"),
        ("4-LPM", "4-LPM [2]", "#8a6d3b", "v"),
        ("DFS-EDF(d=0.5,h=1.0)", "DFS-EDF windows", "#4a6fa5", "D"),
        ("DFS-EDF-R(h=0.0)", "DFS-EDF-R (ours)", "#1f7a4d", "*")]
metrics = [("pct_en_plazo", "% with TTFT ≤ W", 1.0, False),
           ("tokens_recalculados", "Recomputed tokens (M)", 1e-6, False)]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.9), sharex="col")
for col, kind in enumerate(("sesiones", "poisson")):
    for pol, lab, c, m in show:
        agg = defaultdict(list)
        for r in e5:
            if r["workload"] == kind and r["policy"] == pol:
                agg[float(r["tasa"])].append(r)
        rates = sorted(agg)
        for row, (key, _, scale, _) in enumerate(metrics):
            vals = np.array([[float(x[key]) * scale for x in agg[t]] for t in rates])
            mean = vals.mean(1)
            err = [mean - vals.min(1), vals.max(1) - mean]
            axes[row, col].errorbar(rates, mean, yerr=err, color=c, marker=m,
                                    ms=13 if m == "*" else 8, capsize=3,
                                    lw=3.2 if m == "*" else 2.0,
                                    label=lab if (row, col) == (0, 0) else None, zorder=3 if m == "*" else 2)
    axes[0, col].set_title("Sessions (locality)" if kind == "sesiones" else "Poisson (no locality)")
    axes[1, col].set_xlabel("Arrival rate (requests/s)")
for row, (_, ylab, _, logy) in enumerate(metrics):
    axes[row, 0].set_ylabel(ylab)
    for col in (0, 1):
        if logy:
            axes[row, col].set_yscale("log")
        axes[row, col].grid(axis="y", alpha=0.25)
fig.legend(loc="lower center", ncol=3, fontsize=16.5, bbox_to_anchor=(0.5, -0.005),
           handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=1.0, w_pad=1.5)
fig.savefig(f"{OUT}/fig_e5.pdf")
plt.close(fig)

# ---------------------------------------------------------------- E6
e6 = read("e6_costo_decision.csv")
q = read("e6_cola_e5.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
dfs = [r for r in e6 if r["politica"].startswith("DFS")]
P = np.array([float(r["P"]) for r in dfs]); L = np.array([float(r["L"]) for r in dfs])
t = np.array([float(r["ms_por_decision"]) for r in dfs])
A = np.c_[P, P * L]
coef, *_ = np.linalg.lstsq(A, t, rcond=None)
pr = [r for r in dfs if r["barrido"] == "P"]
xp = np.array([float(r["P"]) for r in pr]); yp = np.array([float(r["ms_por_decision"]) for r in pr])
grid = np.logspace(1, np.log10(3000), 50)
qmax = max(int(r["cola_max"]) for r in q)
a1.axvspan(1, qmax, color="#1f7a4d", alpha=0.10, lw=0)
a1.text(1.25, 2.2, f"queue in E5\n(P ≤ {qmax})", fontsize=15, color="#1f7a4d")
a1.axhline(30, color="#b03030", ls="--", lw=1.8)
a1.text(12, 36, "cheapest prefill (30 ms)", fontsize=15, color="#b03030")
a1.plot(grid, coef[0] * grid + coef[1] * grid * 1320, color="#555555", lw=1.6, ls=":")
a1.plot(xp, yp, "o", color="#1f7a4d", ms=9)
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlim(1, 4500); a1.set_ylim(0.005, 120)
a1.set_xlabel("Pending requests P  (L = 1,320)")
a1.set_ylabel("Time per decision (ms)")
lr = [r for r in dfs if r["barrido"] == "L"]
xl = np.array([float(r["L"]) for r in lr]); yl = np.array([1000 * float(r["ms_por_decision"]) / 500 for r in lr])
gl = np.linspace(0, 11000, 50)
a2.plot(gl, 1000 * coef[0] + 1000 * coef[1] * gl, color="#555555", lw=1.6, ls=":")
a2.plot(xl, yl, "o", color="#1f7a4d", ms=9)
a2.set_xlabel("Prompt length L  (P = 500)")
a2.set_ylabel("Time per request (µs)")
a2.set_ylim(0, 11); a2.set_xlim(0, 11500)
for ax in (a1, a2):
    ax.grid(alpha=0.25)
fig.tight_layout(w_pad=2.0)
fig.savefig(f"{OUT}/fig_e6.pdf")
plt.close(fig)
r2 = 1 - ((t - A @ coef) ** 2).sum() / ((t - t.mean()) ** 2).sum()
slope = np.polyfit(np.log(xp), np.log(yp), 1)[0]
print(f"alpha={1000 * coef[0]:.2f} us/request  beta={1e6 * coef[1]:.2f} ns/token  R2={r2:.4f}  slope_logP={slope:.2f}")
